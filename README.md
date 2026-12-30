# Mind Model — Perpetual-Drive Model (Open-Source Demo)

A minimal, self-contained demo of an **endogenous perpetual-drive module**: a tiny GPT trained to keep generating without repeating recent tokens, and to keep going until you toggle it off.

This is the **reference implementation for others to reproduce** the perpetual-motion behavior of the Mind Model working paper ("From Intelligence to Mind"). It uses a plain `nn.TransformerEncoder` GPT — **no proprietary architecture, weights, or training techniques**.

## What it demonstrates

1. **Autonomous continuation after a local perturbation** — give it any seed, it streams on its own. No scheduler, no timer, no prompt loop.
2. **Variation-seeking** — it avoids repeating tokens inside a trailing window (window size randomized during training, so the rule is learned, not the number).
3. **No stop symbol** — EOS and PAD are penalized during training, so the model suppresses stop tokens natively (no external rescue rule required).

## Quickstart

```bash
pip install -r requirements.txt   # only torch
python perpetual_transformer.py --demo --steps 6000
```

That trains a ~130k-parameter GPT for a minute and prints an evaluation sample (text head, EOS/PAD event counts, violation rate).

For the interactive perpetual loop:

```bash
python perpetual_transformer.py --interactive
# type any seed (e.g. "hello") -> it streams forever
# press enter -> pause; press enter again -> resume
```

## Evidence protocol (reproduce the paper's stress test)

```bash
python stress_test.py --hours 1
```

Prints total tokens, EOS/PAD events, and per-minute violation rate for one hour. On a laptop CPU it runs at ~2300 tokens/s with autograd disabled — perpetual motion is an architecture dividend, not a framework.

## Files

- `perpetual_transformer.py` — model, training, rollout, interactive loop (single file, stdlib + torch)
- `stress_test.py` — timed stress test with per-minute stats
- `requirements.txt` — `torch`
- `LICENSE` — MIT


## Ablation: random weights also never stop

We ran the same 20-minute protocol on an **untrained, randomly initialized model** of the same architecture: **292,515 tokens, zero EOS/PAD events** — identical outcome to the trained model.

| | trained | random weights |
|---|---|---|
| tokens (20 min) | ~300k | 292,515 |
| EOS/PAD events | 0 | 0 |
| violation rate (N=16) | ~6% | 71.25% |

**Perpetuation is a decoding default, not a training artifact. Training determines content diversity, not whether the loop can continue.** This is the cleanest control for the paper's central claim and is reproducible with `RANDOM_WEIGHTS=1 python stress_test.py --hours 0.3333 --ckpt perpetual_gpt.pt`.

## Why perpetual motion matters — and why it is not a free lunch

1. **Mind needs a perpetual mechanism.** Continuation is a primitive of mind (the default-mode process that keeps thought moving between tasks). A model that only answers is a function; a mind is a process that continues.
2. **The decoding structure is perpetual by default.** Autoregressive sampling has no built-in stop rule: any model on this loop will keep going unless a stop convention is imposed. That is a *structural* property, not a trained capability.
3. **But actual perpetual behavior depends on architecture + output distribution shape.** A random init may be peaked (one token dominates → EOS never sampled) or flat (near-uniform → frequent stops). So *theory* gives you the loop for free; *behavior* does not come free. You must shape the distribution so stop channels are rare — which is exactly what the double-ban training does (EOS/PAD penalty in the loss).

## How to judge a model's perpetual potential

- **Output shape**: is the distribution peaked (deterministic) or flat (near-uniform)? Peaked models look "perpetual" for free but only because EOS is squeezed out, not because they learned to continue.
- **Stop-channel mass**: measure P(EOS) and P(PAD) under random init. High flatness → stop events at uniform rate; low mass → rare stops. This is the baseline to beat.
- **Violation floor**: after anti-stop training, does violation rate at N=16 drop toward ~6% while stop events stay near zero? That is the working signature (our double-ban variant achieves it).

## Training protocol that actually realizes it

1. Penalize EOS and PAD in the loss (double-ban) to shrink the stop channel's probability mass.
2. Keep variation pressure (anti-repeat window, randomized N) so suppression does not collapse diversity.
3. Evaluate: stop events per million tokens + violation rate per 100k. A model that never stops *and* keeps violating below ~7% is a working perpetual drive — not a peaked-output illusion.

> **Note**: This engine is a “pure drive” module. As shown in the companion paper (§8), a drive module without a “clause-level ranking” interface will collapse into gibberish when coupled to a knowledge backbone. This repo focuses solely on the drive mechanics.

## What this is NOT

- Not the Safeware CIL-RWKV-UASN backbone or its training pipeline (proprietary and excluded by design).
- Not an agent framework: no planner, no scheduler, no tool loop. The drive lives in the weights.

## License

MIT — see `LICENSE`.
