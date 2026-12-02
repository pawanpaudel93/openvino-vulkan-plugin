# state_test.py <model> <plugin>: the recurrent-state API on VULKAN against CPU.
# 1. prompt, snapshot every state (get_state), 6 greedy tokens; restore the snapshot (set_state on every variable:
#    the KV ones trim, the recurrent ones upload) and generate again: the same 6 tokens; CPU agrees.
# 2. a KV-only trim without the recurrent states must be refused on VULKAN.
# 3. reset() then the prompt again: the same first token (stale recurrent states would change it).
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
print("STATE-TEST", "PASS" if ok else "FAIL")
