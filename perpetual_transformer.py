# -*- coding: utf-8 -*-
"""perpetual_transformer.py — Perpetual-drive model on a plain GPT
Self-contained: torch only, no vendor code, no proprietary weights.
Trains a tiny GPT to stream forever without repeating recent tokens.
"""
import argparse, math, os, random, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB, SEQ, D, NL, FF, HEADS = 259, 512, 64, 4, 256, 4
EOS, PAD = 1, 0
WINDOWS = [4, 8, 16, 32, 64]


class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.pos = nn.Embedding(SEQ, D)
        layer = nn.TransformerEncoderLayer(D, HEADS, FF, batch_first=True,
                                           norm_first=True)
        self.tr = nn.TransformerEncoder(layer, NL)
        self.head = nn.Linear(D, VOCAB, bias=False)
        self.head.weight = self.emb.weight

    def forward(self, ids):
        T = ids.size(1)
        mask = torch.triu(torch.full((T, T), float("-inf"),
                                     device=ids.device), 1)
        h = self.emb(ids) + self.pos.weight[:T]
        return self.head(self.tr(h, mask=mask))


def enc(s):
    return [b + 3 for b in s.encode("utf-8")]


def rand_seed(rng):
    pool = ("abcdefghijklmnopqrstuvwxyz"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.")
    return enc("".join(rng.choice(pool) for _ in range(rng.randint(1, 12))))


def train(mode="ce", steps=6000, lr=1e-3, out="perpetual_gpt.pt"):
    torch.set_num_threads(4)
    rng = random.Random(7)
    model = TinyGPT()
    print(f"params: {sum(p.numel() for p in model.parameters())/1e3:.0f}k",
          flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best = float("inf")
    t0 = time.time()
    for step in range(steps):
        N = rng.choice(WINDOWS)
        H = rand_seed(rng)
        ids = torch.tensor([H])
        logits = model(ids)[0, -1].float()
        forbid = set(H[-N:]) | {EOS, PAD}
        allow = [c for c in range(VOCAB) if c not in forbid]
        loss = -torch.log_softmax(logits, dim=-1)[allow].mean()
        loss = loss + 4.0 * (F.softplus(logits[EOS])
                             + F.softplus(logits[PAD]))
        if mode == "reward":
            win_tokens = list(set(H[-N:]))
            loss = loss + 0.5 * F.softplus(logits[win_tokens]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if loss.item() < best:
            best = loss.item()
            torch.save({"model": model.state_dict(),
                        "cfg": {"d_model": D, "n_layers": NL, "ff_dim": FF}},
                       out)
        if step % 1000 == 999:
            print(f"[{mode}] step{step+1} loss={loss.item():.3f} "
                  f"best={best:.3f} ({time.time()-t0:.0f}s)", flush=True)
    print(f"saved {out} best={best:.3f}", flush=True)
    return out


def rollout(ckpt="perpetual_gpt.pt", seed="hello", steps=400, greedy=False):
    torch.set_grad_enabled(False)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = sd["cfg"]
    model = TinyGPT()
    model.load_state_dict(sd["model"])
    model.eval()
    ids = enc(seed)
    eos_n, pad_n, out = 0, 0, []
    for _ in range(steps):
        x = torch.tensor([ids[-SEQ:]])
        p = torch.softmax(model(x)[0, -1].float(), dim=-1)
        tok = int(p.argmax()) if greedy else int(torch.multinomial(p, 1))
        if tok in (EOS, PAD):
            if tok == EOS:
                eos_n += 1
            else:
                pad_n += 1
            continue
        out.append(tok)
        ids.append(tok)
    txt = bytes(t - 3 for t in out).decode("utf-8", "replace")
    return txt, eos_n, pad_n


def eval_stream(ckpt="perpetual_gpt.pt", n=16, steps=400):
    torch.set_num_threads(4)
    txt, eos_n, pad_n = rollout(ckpt, steps=steps)
    toks = [ord(c) + 3 for c in txt]
    win = set(toks[-n:])
    vio = sum(1 for t in toks if t in win) / max(1, len(toks))
    return {"text_head": txt[:120], "eos_events": eos_n, "pad_events": pad_n,
            "violation_rate": vio, "len": len(toks)}


def interactive(ckpt="perpetual_gpt.pt"):
    print("Perpetual GPT — input seed to start, input again to stop, "
          "input again to resume. Ctrl-C exits.")
    import select
    while True:
        try:
            seed = input("> ")
        except (EOFError, KeyboardInterrupt):
            break
        if not seed.strip():
            continue
        ids = enc(seed)
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        cfg = sd["cfg"]
        model = TinyGPT()
        model.load_state_dict(sd["model"])
        model.eval()
        torch.set_grad_enabled(False)
        print("--- streaming (press enter to stop) ---")
        stop = False
        while not stop:
            x = torch.tensor([ids[-SEQ:]])
            p = torch.softmax(model(x)[0, -1].float(), dim=-1)
            tok = int(torch.multinomial(p, 1))
            if tok in (EOS, PAD):
                continue
            ch = bytes([tok - 3]).decode("utf-8", "replace")
            print(ch, end="", flush=True)
            ids.append(tok)
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if r:
                sys.stdin.readline()
                stop = True
        print("\n--- paused, input to resume ---")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="ce", choices=["ce", "reward"])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--ckpt", default="perpetual_gpt.pt")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()
    if args.demo:
        out = train(mode=args.mode, steps=args.steps, out=args.ckpt)
        print(eval_stream(out))
    elif args.interactive:
        interactive(args.ckpt)
    else:
        train(mode=args.mode, steps=args.steps, out=args.ckpt)
