# Interactive Playground

The interactive loop is the fastest way to feel the perpetual drive.

## Run

```bash
python perpetual_transformer.py --interactive
```

## Play

1. Type any seed (e.g. `hello`, `a`, `智能时代`) and hit Enter → the model starts streaming without stopping.
2. Press Enter again → it pauses.
3. Press Enter once more → it resumes the perpetual stream.
4. `Ctrl-C` to exit.

## What to watch

- The stream does not terminate on its own (no EOS/PAD event).
- Every ~80 tokens the loop prints stats: violation rate (repetition within a trailing window), EOS rescues (should stay zero).
- Different seeds give different streams, but the drive is the same: continuous, varied, unstopped.

## Note on content

The demo alphabet is full-byte (259 tokens), so the stream includes non-printable bytes. This is expected for a mechanism-isolation testbed — the point is the drive's behavior, not prose quality. For domain-meaningful streams, see the companion paper's knowledge-basin work.
