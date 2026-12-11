# bench/production — the pair protocol a consumer used

This is not the benchmark harness and it does not produce rows for `axes.csv`. It is the protocol
behind [`docs/MEASURED-IN-PRODUCTION.md`](../../docs/MEASURED-IN-PRODUCTION.md), kept so the numbers
can be reproduced by anyone with a Helm node in a production queue.

## Why a pair

A benchmark renders one arm and compares it to a reference image. A production line cannot: its
prompt, plan, seed and adapter stack are what they are, and "better" has to be measured against the
same take without Helm. So one brief is rendered twice — `off` and `on` — with everything else
identical, and the difference is the axis.

## The two rules that make it affordable

1. **Verify determinism once, then reuse the control.** At a fixed seed the renderer is
   deterministic: the control rendered four times came back bit-identical (SSIM 1.0000). So a control
   is rendered once per **seed** and shared by every strength/window measured at that seed. Repeat
   *seeds*, never the same seed: repetition only confirms the absence of noise, a new seed is what
   measures generalisation.
2. **One knob per pair.** Axis, strength, `start_percent`/`end_percent`, `block`, `dial`, `mode`:
   exactly one varies. A pair that varies two answers neither question.

## Protocol

1. Freeze the take: same still (or none, for t2v), same prompt, same plan, same frames, same quality,
   same LoRA stack, same seed.
2. Render `off`. Render `on` with the decision written explicitly (`enabled`, `axis`, `strength`,
   `dial`, `start_percent`, `end_percent`, `block`), not inherited from a profile default.
3. Measure both with [`helm-metrics.py`](helm-metrics.py) (CPU only, `cv2` + `numpy` + `skimage`):

   | metric | what it separates |
   |---|---|
   | mean Lab chroma | colour added |
   | colour spread (std of a\*/b\*) | colour vs a flat cast (a cast raises chroma, collapses spread) |
   | flat-region HF (blocks flat in the control) | real material vs invented texture; Laplacian variance rewards both |
   | 32×32 struct corr | same composition vs another scene; raw Sobel does not (an axis that adds material moves every edge) |
   | cut timing error | native cuts still landing where the prompt asked |
   | SSIM vs the anchor still | fidelity, where a still exists (i2v only) |

4. Write one JSONL row per render: `seed, arm, axis, strength, dial, startPercent, endPercent, block,
   recipe, plan, frames, stillHash, promptHash, seconds, metrics{...}`. Group by
   `(axis, strength, startPercent, recipe)`; a table is a `groupby`, not a spreadsheet.

## What not to do with this

- Do not merge these rows into the frozen benchmark table: different criteria, different host, one
  model, and a consumer's taste rule.
- Do not read a flat-region HF result as "detail" without the structure correlation next to it: an
  axis can add texture in a wall and still be the same building, or invent a wall.
- Do not compare arms with different seeds without repeats; the noise floor at a fixed seed is zero,
  across seeds it is not.
