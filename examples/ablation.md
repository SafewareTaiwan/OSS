# Ablation: Random Weights Control

This is the control experiment for the paper's central claim.

## Run

```bash
RANDOM_WEIGHTS=1 python stress_test.py --hours 0.3333 --ckpt perpetual_gpt.pt
```

(`RANDOM_WEIGHTS=1` skips loading the trained checkpoint and initializes a fresh random model with the same architecture and seed.)

## Expected result (from our runs)

| | trained | random weights |
|---|---|---|
| tokens (20 min) | ~300k | 292,515 |
| EOS/PAD events | 0 | 0 |
| violation rate (N=16) | ~6% | 71.25% |

## Why it matters

The random model also never stops. **Perpetuation is a decoding default, not a trained capability.** The trained model's advantage is purely in content diversity (6% vs 71% violation rate). Any claim of "perpetual by training" would be falsified by this control; our actual claim is that *training shapes content*, not continuation.

## Optional: inspect stop positions

The trained model hits its first EOS at token #206,247 (reproducible across identical seeds). Random-weight runs may stop at different positions (e.g. ~156k with dense events) because the output distribution is flatter. The stop position is a trajectory attractor, not a manifold boundary.
