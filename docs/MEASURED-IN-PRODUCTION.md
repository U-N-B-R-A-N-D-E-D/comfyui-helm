# Measured in production (reported by a production consumer)

> Status: **reported evidence**, not part of the frozen 53-axis benchmark. The numbers below come from
> one production line, not from the benchmark harness. They are recorded here because two of them
> change how `safe_max` and `start_percent` should be read. Attribution is at the bottom.

## What produced this

An unattended daily H3 pipeline (MiniMax H3, text-to-video and image-to-video, one style LoRA, 2-4
native cuts per take). The measurement is a **controlled pair**: the same still, prompt, plan and
seed rendered twice through the production queue, once with `HelmApply` absent and once with it
inserted between the UNET and the H3 director. No benchmark harness, no sampling; the production
code path.

- **Build v10** (release `fc7417ff`, ComfyUI before `v0.48.0`), block 20, axes `mood` and `density`
  as shipped.
- Pair protocol and metrics: [`bench/production/`](../bench/production/README.md).
- Rows: 84 renders, 40 pairs (JSONL kept by the consumer).

**The render is deterministic at a fixed seed.** The control arm was rendered four times, in four
separate jobs, and came back bit-identical (SSIM 1.0000, same chroma/spread/sharpness). A control can
therefore be reused across the arms of one seed; variation between *seeds* is what measures
generalisation. This is what made a 5-seed sweep affordable.

## Finding 1 — the verified strength is a pair (axis, window), not an axis property

Same axis (`mood`), same strength (−0.20), same 5 seeds. Only `start_percent` changes:

| start | median colour (Lab chroma) | flat-region HF (× control) | struct corr | SSIM vs still (drop) | read |
|---|---|---|---|---|---|
| 0.00 | +57.0% | **4.28×** | 0.882 | 0.085 | invents texture; geometry drifts |
| **0.40** | **+30.5%** | **1.01×** | **1.000** | **0.015** | clean |
| 0.60 | +21.8% | 0.98× | 1.000 | 0.011 | milder |
| 0.80 | +7.6% | 0.97× | 1.000 | 0.004 | too late to matter |

Early denoising steps settle structure and texture; late steps settle tone. A strength that "washes
the frame" at `start 0.00` is clean at `0.40` — so a scalar `safe_max` measured at one window is not
transferable to another. A consumer reading `safe_max: 0.30` and applying it from step 0 gets the top
row.

**Holdout**, 5 seeds never used to pick the point: effect 5/5 (min +9.3%), struct 1.000, SSIM drop
≤ 0.015. One seed reads flat-region HF 0.83 at both −0.15 and −0.20 — identical at two strengths, so
it is noise in that measurement, not a dose effect.

## Finding 2 — saturation is the wrong effect metric; it reports casts

`mood +0.30`:

| metric | control | +0.30 | read |
|---|---|---|---|
| HSV saturation | 24.98 | 30.11 (+20%) | looks "more saturated" |
| mean Lab chroma | 3.58 | 6.45 (+80%) | even more |
| **colour spread (std of a\*/b\*)** | **3.06** | **2.81 (−8.3%)** | **the colours collapsed** |

The frame is visibly washed. A flat cast raises mean chroma while collapsing the spread; HSV
saturation cannot tell the difference. Direction check on the other sign: `mood +0.10` lowers HSV
saturation 24.98 → 23.77 and flat-region HF to 0.86× — the axis does what its header says once the
metric is right.

## Finding 3 — in t2v the same axis re-decides the scene, unless it is applied late

No anchor still, 4-shot plan, 362 frames, standard (25 steps):

| arm | colour | flat-region HF | struct corr | cut error max |
|---|---|---|---|---|
| control | 5.12 | 1.00× | 1.000 | 0.062 s |
| `mood −0.10`, start 0.00 | 7.52 (+47%) | **4.48×** | **0.599** | 0.062 s |
| `mood −0.20`, start 0.40 | 7.61 (+49%) | 1.38× | **0.998** | 0.062 s |

The take changed building, vehicle and framing on the first arm — the axis picked the scene. At
`start 0.40` it did not, and the cuts still landed within 0.062 s of the plan. "The axis re-casts
t2v" is a property of early steering, not of t2v.

## Finding 4 — steps are part of the measurement (negative result included)

The same window, two recipes: `mood −0.20 @ 0.40` gives **+30.5%** colour at 8 steps and **+49%** at
25 steps (the t2v arm above). Window alone does not specify the effect.

And the negative result, published as such: `density @ 0.20`, policy **fixed**, i2v fast8 124f,
build v9, N=3 — sharpness −51%, SSIM-vs-still −0.02…−0.10. That is **not a cost of Helm**:
`density` removes content by construction (`from: "empty hall"`, `to: "packed hall"`), and the
consumer applied it under `policy: fixed` to briefs whose physical referent was dense. It was the
consumer's policy bug, found by this measurement and fixed the same day. It is recorded because it
was misread once, in public, as "Helm costs detail".

## What this suggests for Helm

1. **Warn when `start_percent` differs from the window the axis was calibrated at**, in the same tone
   as the existing "no `safe_max`" warning. The node's post-dial clamp cannot catch it: the node
   clamps to the recorded scalar, which is window-blind.
2. **`safe_max_at`**: the window and the step count the cap was measured at, travelling with the axis
   (`_save_tensor` already JSON-stringifies dicts into the header, so unknown keys survive). Then
   `safe_max` reads as "the cap measured at `safe_max_at`".
3. **`steps` is mandatory in that record, not optional.** Finding 4 above is the reason.
4. `dial` semantics confirmed from `nodes.py`: `strength = dial × safe_max`, then the node clamps to
   `±safe_max`. A consumer that also clamps after the dial (and reports `windowVerified`) is stricter
   than the node, and should stay that way while `safe_max_at` does not exist.

## Attribution and limits

- Model: MiniMax H3 only, one style LoRA, one prompt family, one subject per pair.
- Arms: 5 seeds for the i2v points, 1 seed for the t2v points and the window sweep (except the 5-seed
  `0.40` point).
- Cost: ~$1.1 per i2v render (100 s), ~$2.2 per t2v render (~1120 s), at $3.49/h.
- The consumer's criteria file (effect ≥ +8% in ≥ 4/5 seeds; SSIM drop ≤ 0.05; struct ≥ 0.90;
  flat-region HF 0.85-1.20×; cut error ≤ 0.10 s) was written **before** the sweep and is kept with
  its changelog. It is not proposed as a benchmark criterion; it is how a production line decides.
- Build v10 for the 5-seed sweeps and the numbers above.

## First rows on v11 (ComfyUI `v0.48.0`) — same brief, same plan, same seed

Build v11 landed after the sweep above. The same take, re-rendered on v11, shows that the recipe
transfers but the host is part of the measurement:

| host | control colour | `mood −0.20 @ 0.40` | flat-region HF | struct corr | cut error max |
|---|---|---|---|---|---|
| v10 | 5.12 | 7.61 (+48.6%) | 1.38× | 0.998 | 0.062 s |
| v11 | 5.27 | 6.86 (+30.2%) | 1.49× | 0.998 | 0.052 s |

Two things worth recording:

- **The control moved** (5.12 → 5.27): ComfyUI 0.48.0 renders the same brief slightly differently, so
  a cross-host comparison that reuses a v10 control would be wrong. Re-render the control per host.
- A short 3-shot fast8 smoke on v11 read **+90%**, three times the real-recipe effect. Same host,
  different scene (a rust-heavy wall), different step count. It is the single clearest example of why
  the step count and the seed belong in the same row as the strength: one arm of one seed is a
  picture, not a measurement.

Attribution for v11 rows: release `aad503dc` (`dep-2943b42f`), ComfyUI `v0.48.0`, Helm pin unchanged.
