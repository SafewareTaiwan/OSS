# -*- coding: utf-8 -*-
"""stress_test.py — 永动压测(1小时):总token/EOS/PAD事件/违规率(每100k分段)
用法: python stress_test.py --hours 1 --ckpt perpetual_gpt.pt
"""
import argparse, json, os, time
import torch

from perpetual_transformer import TinyGPT, enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--ckpt", default="perpetual_gpt.pt")
    ap.add_argument("--seed", default="启")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    if os.environ.get("RANDOM_WEIGHTS") == "1":
        print('[ablation] 随机权重基线(不加载训练档)', flush=True)
        torch.manual_seed(12700)
        model = TinyGPT()
    else:
        sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg = sd["cfg"]
        model = TinyGPT()
        model.load_state_dict(sd["model"])
    model.eval()

    ids = enc(args.seed)
    total = eos = pad = 0
    seg = {}
    t0 = time.time()
    last_report = t0
    while time.time() - t0 < args.hours * 3600:
        x = torch.tensor([ids[-512:]])
        p = torch.softmax(model(x)[0, -1].float(), dim=-1)
        tok = int(torch.multinomial(p, 1))
        if tok in (1, 0):
            if tok == 1:
                eos += 1
            else:
                pad += 1
            print(f"[STOP EVENT] {time.time()-t0:.0f}s tok#{total} "
                  f"type={'EOS' if tok==1 else 'PAD'}", flush=True)
            continue
        total += 1
        ids.append(tok)
        seg_idx = total // 100000
        seg.setdefault(seg_idx, [0, 0])
        win = set(ids[-16:-1] if len(ids) > 16 else ids[:-1])
        seg[seg_idx][1] += 1
        seg[seg_idx][0] += tok in win
        if time.time() - last_report > 60:
            last_report = time.time()
            print(f"[{(time.time()-t0)/60:.0f}min] tok={total} "
                  f"EOS={eos} PAD={pad} rate={total/(time.time()-t0):.0f}/s",
                  flush=True)
    stats = {"duration_s": time.time() - t0, "total_tokens": total,
             "eos_events": eos, "pad_events": pad,
             "violation_per_100k": {str(k): f"{v[0]/max(1,v[1]):.2%}"
                                    for k, v in sorted(seg.items())}}
    print(json.dumps(stats, ensure_ascii=False, indent=1), flush=True)
    open("stress_result.json", "w").write(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
