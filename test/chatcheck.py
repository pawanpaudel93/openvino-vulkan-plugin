#!/usr/bin/env python3
"""chatcheck.py: greedy decode of one chat-templated prompt (thinking off) on several OpenVINO configs, logging each
step's top-2 logits, then report the first divergence between VULKAN and each CPU config with the logit margins.

  chatcheck.py <model dir> <x86 plugin .so> <out.json> [max_new_tokens]
"""
import json
import sys

import numpy as np
import openvino as ov
from transformers import AutoTokenizer

PROMPT = "Name three primary colors and one fact about each."
EOS = {151645, 151643}


def run(core, mdir, device, cfg, ids, n):
    cm = core.compile_model(f"{mdir}/openvino_model.xml", device, cfg)
    req = cm.create_infer_request()
    req.reset_state()
    out, tops, pos, cur = [], [], 0, list(ids)
    for _ in range(n):
        k = len(cur)
        req.infer({"input_ids": np.array([cur], dtype=np.int64),
                   "attention_mask": np.ones((1, pos + k), dtype=np.int64),
                   "position_ids": np.arange(pos, pos + k, dtype=np.int64)[None, :],
                   "beam_idx": np.zeros((1,), dtype=np.int32)})
        lg = req.get_tensor("logits").data[0, -1].astype(np.float64)
        t2 = np.argsort(-lg)[:2]
        tops.append([[int(t), float(lg[t])] for t in t2])
        nxt = int(t2[0])
        out.append(nxt)
        pos += k
        cur = [nxt]
        if nxt in EOS:
            break
    return out, tops


def main():
    mdir, plugin, outp = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 128
    tok = AutoTokenizer.from_pretrained(mdir)
    text = tok.apply_chat_template([{"role": "user", "content": PROMPT}], add_generation_prompt=True,
                                   enable_thinking=False, tokenize=False)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    print("PROMPT-TOKENS", len(ids), repr(text[-60:]), flush=True)
    core = ov.Core()
    core.register_plugin(plugin, "VULKAN")
    configs = {
        "VULKAN": ("VULKAN", {}),
        "CPU_f32_kvf32": ("CPU", {"INFERENCE_PRECISION_HINT": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0",
                                  "KV_CACHE_PRECISION": "f32"}),
        "CPU_f32": ("CPU", {"INFERENCE_PRECISION_HINT": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0"}),
        "CPU_page": ("CPU", {"DYNAMIC_QUANTIZATION_GROUP_SIZE": "18446744073709551615"}),
    }
    res = {}
    for name, (dev, cfg) in configs.items():
        out, tops = run(core, mdir, dev, cfg, ids, n)
        res[name] = {"tokens": out, "tops": tops, "text": tok.decode(out)}
        print(f"== {name}: {len(out)} tokens\n{res[name]['text']}\n", flush=True)
    v = res["VULKAN"]
    for name in [k for k in res if k != "VULKAN"]:
        c = res[name]
        i = next((j for j, (a, b) in enumerate(zip(v["tokens"], c["tokens"])) if a != b), None)
        if i is None:
            print(f"DIVERGE VULKAN vs {name}: none in {min(len(v['tokens']), len(c['tokens']))} tokens", flush=True)
            continue
        # same history up to i, so step i logits are comparable
        vt, ct = v["tops"][i], c["tops"][i]
        print(f"DIVERGE VULKAN vs {name}: step {i}: VULKAN top2 {[(tok.decode([t]), round(l, 3)) for t, l in vt]} "
              f"margin {vt[0][1] - vt[1][1]:.3f}; {name} top2 {[(tok.decode([t]), round(l, 3)) for t, l in ct]} "
              f"margin {ct[0][1] - ct[1][1]:.3f}", flush=True)
    json.dump(res, open(outp, "w"), indent=1, ensure_ascii=False)
    print("CHATCHECK-DONE", flush=True)


if __name__ == "__main__":
    main()
