# state_test.py <model> <plugin>: the recurrent-state API on VULKAN against CPU.
# 1. prompt, snapshot every state (get_state), 6 greedy tokens; restore the snapshot (set_state on every variable:
#    the KV ones trim, the recurrent ones upload) and generate again: the same 6 tokens; CPU agrees.
# 2. a KV-only trim without the recurrent states must be refused on VULKAN.
# 3. reset() then the prompt again: the same first token (stale recurrent states would change it).
# 4. get_state on VULKAN equals CPU's after the same prompt; 5. CPU's snapshot restored on VULKAN continues as CPU;
# 6. reset() after set_state() starts from zero states; 7. a request taken over by another one restarts cleanly;
# 8. a graph whose RoPE positions read position_ids is held to positions that continue the cache.
# Inkling-2-Mini (its 192 conv states: past.<slot>.conv_k|conv_v|conv_attn|conv_mlp): the same checks; in 4 every conv
# state carries attention's rounding (2e-3), and 8 runs on the graph as exported (its log scaling reads position_ids).
import sys, numpy as np, openvino as ov
mdir, plugin = sys.argv[1], sys.argv[2]
core = ov.Core()
try: core.register_plugin(plugin, "VULKAN")
except Exception: pass
model = core.read_model(f"{mdir}/openvino_model.xml")
ids = [785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315, 9856, 374]
def feed(req, x, pos):
    k = len(x)
    req.infer({"input_ids": np.array([x], dtype=np.int64), "attention_mask": np.ones((1, pos + k), dtype=np.int64),
               "position_ids": np.arange(pos, pos + k, dtype=np.int64)[None, :], "beam_idx": np.zeros((1,), dtype=np.int32)})
    return int(np.argmax(req.get_tensor("logits").data[0, -1]))
def gen(req, first, pos, n):
    out, t = [first], first
    for _ in range(n - 1):
        t = feed(req, [t], pos); pos += 1; out.append(t)
    return out
ok, res = True, {}
for dev, cfg in [("CPU", {"INFERENCE_PRECISION_HINT": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0", "KV_CACHE_PRECISION": "f32"}), ("VULKAN", {})]:
    req = core.compile_model(model, dev, cfg).create_infer_request(); req.reset_state()
    t0 = feed(req, ids, 0)
    snap = {s.name: s.state.data.copy() for s in req.query_state()}
    nz = sum(1 for k, v in snap.items() if ("conv" in k or "ssm" in k) and np.abs(v).max() > 0)
    a = gen(req, t0, len(ids), 6)
    for s in req.query_state():
        s.state = ov.Tensor(snap[s.name])
    b = gen(req, t0, len(ids), 6)
    req.reset_state()
    c = feed(req, ids, 0)
    res[dev] = a
    same = a == b and c == t0
    ok &= same
    print(f"{dev}: non-zero recurrent snapshots {nz}; run {a}; after restore {b}; after reset first {c} -> {'OK' if same else 'FAIL'}", flush=True)
    if dev == "VULKAN":
        req.reset_state(); t0 = feed(req, ids, 0); gen(req, t0, len(ids), 4)
        for s in req.query_state():
            if "key" in s.name or "value" in s.name:
                s.state = ov.Tensor(snap[s.name])
        try:
            feed(req, [t0], len(ids)); print("KV-only trim ACCEPTED -> FAIL"); ok = False
        except Exception as e:
            msg = [l for l in str(e).splitlines() if "VULKAN:" in l]
            print("KV-only trim refused", "OK:" if msg else "FAIL (unexpected error):", (msg or [str(e)])[0][:200])
            ok &= bool(msg)
ok &= res["CPU"] == res["VULKAN"]

# 4. the states themselves: VULKAN's conv and recurrent states after the prompt against CPU's (f32), as
#    max|diff| / max(1, max|cpu|). The DeltaNet layers before the first attention layer see no KV cache, so they must
#    agree within 1e-4; the later ones also carry the f16 KV cache's rounding (VULKAN keeps K/V in f16, CPU here in
#    f32), so they get 2e-3.
import json, re
rec = lambda name: "conv" in name or "ssm" in name or "recurrent" in name
# state names number each kind on its own (ssm.0 is the first DeltaNet layer): count the DeltaNet layers before the
# first attention layer from the config's layer_types
cfg = json.load(open(f"{mdir}/config.json")); cfg = cfg.get("text_config", cfg)
inkling = cfg.get("model_type", "").startswith("inkling2")
n_before = 0 if inkling else cfg["layer_types"].index("full_attention")
idx = lambda name: int(re.findall(r"\d+", name)[-1])
cpu = core.compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0",
                                        "KV_CACHE_PRECISION": "f32"}).create_infer_request()
cpu.reset_state(); c0 = feed(cpu, ids, 0)
cpu_snap = {s.name: s.state.data.copy() for s in cpu.query_state()}
cpu_next = gen(cpu, c0, len(ids), 6)
vk_model = core.compile_model(model, "VULKAN")
vk = vk_model.create_infer_request(); vk.reset_state(); v0 = feed(vk, ids, 0)
early, late, n_early, n_late = 0.0, 0.0, 0, 0
for st in vk.query_state():
    if not rec(st.name):
        continue
    a, b = st.state.data, cpu_snap[st.name]
    d = float(np.abs(a - b).max()) / max(1.0, float(np.abs(b).max()))
    if idx(st.name) < n_before:
        early, n_early = max(early, d), n_early + 1
    else:
        late, n_late = max(late, d), n_late + 1
same = (inkling or n_early > 0) and early <= 1e-4 and late <= 2e-3 and v0 == c0
ok &= same
print(f"get_state VULKAN vs CPU: worst max|diff| / max(1, max|cpu|): {n_early} states before the first attention "
      f"layer ({n_before}) {early:.2e} (<= 1e-4), {n_late} after {late:.2e} (<= 2e-3) -> {'OK' if same else 'FAIL'}",
      flush=True)

# 5. cross-device restore: VULKAN runs on, then takes CPU's snapshot (KV trimmed back to the prompt, conv and
#    recurrent states uploaded from CPU's tensors): the next tokens equal CPU's
gen(vk, v0, len(ids), 5)
for st in vk.query_state():
    st.state = ov.Tensor(cpu_snap[st.name]) if rec(st.name) else ov.Tensor(np.zeros_like(cpu_snap[st.name]))
got = gen(vk, c0, len(ids), 6)
same = got == cpu_next
ok &= same
print(f"CPU snapshot restored on VULKAN: {got} vs CPU {cpu_next} -> {'OK' if same else 'FAIL'}", flush=True)

# 6. reset() after set_state(): the staged states are dropped, get_state reads zeros and the prompt gives the fresh
#    first token
for st in vk.query_state():
    if rec(st.name):
        st.state = ov.Tensor(cpu_snap[st.name])
vk.reset_state()
zero = all(np.abs(st.state.data).max() == 0 for st in vk.query_state() if rec(st.name))
first = feed(vk, ids, 0)
same = zero and first == c0
ok &= same
print(f"reset after set_state: states zero {zero}, first token {first} (fresh {c0}) -> {'OK' if same else 'FAIL'}",
      flush=True)

# 7. takeover: A prefills, B starts at 0 (takes the engine over), A resets and runs the prompt again: A's first token
#    equals a fresh run's (B's tokens must not leak into A's recurrent states)
A, B = vk_model.create_infer_request(), vk_model.create_infer_request()
A.reset_state(); feed(A, ids, 0)
B.reset_state(); feed(B, ids[3:] + ids[:3], 0)
A.reset_state(); first = feed(A, ids, 0)
same = first == c0
ok &= same
print(f"takeover: A again after B {first} (fresh {c0}) -> {'OK' if same else 'FAIL'}", flush=True)

# 8. a hybrid graph whose RoPE positions read position_ids (rewired here from the cached length): accepted, VULKAN
#    follows CPU with consecutive positions, and position_ids that do not continue the cache are refused
from openvino import opset13 as op
pm = core.read_model(f"{mdir}/openvino_model.xml")
if not inkling:
    bc = [o for o in pm.get_ordered_ops() if o.get_type_name() == "Broadcast" and "aten::expand" in o.get_friendly_name()
          and o.get_output_partial_shape(0).rank.get_length() == 3][0]
    row = bc.input(0).get_source_output()
    pid = [p for p in pm.get_parameters() if "position_ids" in p.output(0).get_names()][0]
    new_row = op.reshape(op.convert(pid, row.get_element_type()), op.constant(np.array([1, 1, -1], dtype=np.int64)), False)
    bc.input(0).replace_source_output(new_row.output(0))
    pm.validate_nodes_and_infer_types()
runs = {}
for dev, cfg in [("CPU", {"INFERENCE_PRECISION_HINT": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0",
                         "KV_CACHE_PRECISION": "f32"}), ("VULKAN", {})]:
    r = core.compile_model(pm, dev, cfg).create_infer_request(); r.reset_state()
    t = feed(r, ids, 0)
    runs[dev] = gen(r, t, len(ids), 6)
    if dev == "VULKAN":
        try:
            feed(r, [t], 3); print("position_ids rewind on a position_ids graph ACCEPTED -> FAIL"); ok = False
        except Exception as e:
            msg = [l for l in str(e).splitlines() if "VULKAN:" in l]
            print("position_ids rewind refused", "OK:" if msg else "FAIL:", (msg or [str(e)])[0][:160]); ok &= bool(msg)
same = runs["CPU"] == runs["VULKAN"]
ok &= same
print(f"RoPE from position_ids: CPU {runs['CPU']} VULKAN {runs['VULKAN']} -> {'OK' if same else 'FAIL'}", flush=True)
print("STATE-TEST", "PASS" if ok else "FAIL")
