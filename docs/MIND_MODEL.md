# Mind Model — Paper & Framework Links

## Companion paper

*From Intelligence to Mind: A Perpetual-Drive Module and Its Integration with a Knowledge Backbone.*
ResearchSquare: https://www.researchsquare.com/article/rs-12242003/v1

## Three minimal conditions of a mind

1. **Autonomous continuation after a local perturbation** — demonstrated (1-hour, 8.44M-token stress test).
2. **Autonomous foraging for valuable nutrient** — safety machinery exists (gated absorption, bridging); causal control is the open, decisive experiment.
3. **Seeking variation** — the drive and its interface constraint exist, with robustness gaps (scorer matches baseline, early-stop failure at some seeds).

## Three training axes (all trainable)

1. **Choice / direction** — the novelty scorer learns to rank candidates by novelty (supervised, MSE 0.08).
2. **Meaning** — interface-level: backbone supplies legal candidates, the drive selects; no free-form RL needed.
3. **Variation / innovation** — anti-repetition training (violation ~6%) and frame-level fusion (zero-overlap novel syntax).

## Interface constraint (paper §8)

A drive may **rank**, but it must not **steer individual tokens**. Token-level injection produces a computational stutter; clause-level ranking preserves fluency. This is the interface law of the whole architecture.

## Evidence index

- Perpetual stress test: `stress_test.py` + `docs/figures/perpetual_figure.png`
- Ablation: `examples/ablation.md`
- Interactive loop: `examples/interactive.md`
