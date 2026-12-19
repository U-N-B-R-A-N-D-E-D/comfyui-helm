# Study 02 — the step-window lead (corrected 2026-12-15)

**Status:** pre-registered 2026-12-15, ran 2026-12-18 (**17/40 hold**, see §6), after correcting the
baseline of Study 01's 2026-10-19 arms. Frozen plan in [`study/data/window-lead-plan.json`](data/window-lead-plan.json).
Corrected per-axis baseline stats: [`study/data/baselines-1024.json`](data/baselines-1024.json).

## 1. A correction to Study 01 (§F) first

Study 01's `push` table (10 holds / 43 washes) and the 2026-10-19 `norm` / `clamp` / `window`
observations were **not one comparable setting**:

- The **2026-10-18 dose sweep (`push`)** rendered at **704x704, seed 7**, with one fixed prompt
  for every axis ("a vast, almost empty server hall, sparse minimal machinery, ..."). Its
  baseline `{axis}_s0.png` is one image hardlinked for all axes (identical sha256).
- The **2026-10-19 evolution arms (`norm`, `clamp`, `window`)** rendered at **1024x1024, seed 11**,
  each with **the axis's own `pos` prompt** (saved graphs under
  `~/HAL-archive/measurements/evolution-window/20261019/graphs/`).
- `analyze_evolution.py` compared those 1024 renders against the **704 dose-sweep baseline**
  (`baseline_png` from the reused dose rows), so prompt, resolution and seed differed between
  render and reference for every `norm` / `clamp` / `window` comparison.

**Cost of the bug:** `norm` 1/53 and `clamp` 2/53 (published) are a comparison of unlike things.
`z_aisle_width` at window 0.6 illustrates it: against the 704 baseline edge 1.66 and |lum| 0.221
(fails); against the correct baseline (same prompt, 1024, seed 11) edge 1.18 and |lum| 0.051
(passes).

**Fix applied 2026-12-15.** Rendered one baseline per axis — 1024x1024, seed 11, 8 steps, the
axis's own `pos` prompt, `HelmApply` removed — via Comfy Cloud (Z-Image turbo bf16, build v11;
12 s per render, 55 axes). Derived stats (lum/sat/edge/clip) are in
`study/data/baselines-1024.json`; images live outside git.

Re-score with the same criterion (`study/src/window_rescore.py`):

| arm | published (wrong baseline) | corrected |
|---|---:|---:|
| `push` | **10/53 holds** | unchanged — the dose renders and their own baseline agree |
| `norm` | 1/53 | **4/53** |
| `clamp` | 2/53 | **7/53** |
| `window` (single point, mid strength, edge+lum only) | — | **40/43 washes and 10/10 holds pass** |

`norm` gains `z_bw_film_stock`, `z_overcast_vs_direct`, `z_volumetric_beams`; `clamp` gains those
plus `z_mixed_color_sources`, `z_motion_blur`, `z_specular_reflection_density`.

**Still not fixed, stated plainly:** `push` (10/53) was never re-rendered in the 1024 /
pos-prompt / seed-11 setting. So `push` and `norm`/`clamp` remain **two settings** and must not
be presented in one row until push is re-run in the same setting.

**Withdrawn:** the sentence in §F "the window does not rescue a bad direction" was based on the
mis-baselined data. It is no longer a finding.

## 2. The corrected lead

At `start_percent = 0.6`, middle strength, against a proper per-axis baseline:

- **40 of 43 washes pass** edge density ≥ 0.50× baseline and |luminance − baseline| ≤ 0.20;
- **10 of 10 holds pass** these two conditions too.

The only three washes that fail are all just under edge 0.50:
`z_atmospheric_haze_density` (0.47), `z_camera_motion_intensity` (0.44),
`z_refraction_focus` (0.48).

That is **one dose point per axis** (the middle strength from the 2026-10-19 window batch). The
monotone-CLIP clause of the criterion cannot be evaluated from one point. Study 02 is the
three-strength re-dose of those 40 axes at the window.

## 3. Study 02 — design (frozen)

- **Axes:** the 40 washes with a passing window point (list in
  `study/data/window-lead-plan.json`; e.g. `z_artificial_light_bursts` edge 0.60,
  `z_bw_film_stock` 1.06).
- **Strengths:** the same three `push` strengths 2026-10-18 used for that axis (frozen in
  the plan; e.g. `z_bw_film_stock`: 0.1241 / 0.2482 / 0.4963).
- **Graph:** identical to the 2026-10-19 evolution graphs — Z-Image Turbo `z_image_turbo_bf16` +
  `qwen_3_4b` + `ae`, 1024×1024, 8 steps, cfg 1.0, `res_multistep`/`simple`, seed 11, block from
  the axis header, `HelmApply` `start_percent = 0.6`, `end_percent = 1.0`, mode `push`, dial 0,
  `cond_only` false, prompt = the axis's `pos` prompt.
- **Baseline:** `study/data/baselines-1024.json` (same prompt / resolution / seed).
- **Volume:** 40 axes × 3 strengths = **120 renders** (Z-Image; Comfy Cloud ≈ 12 s each, ≈ $0.02
  each → ≈ $2.2 total; or local MPS which is ~20 min per render under current load).
- **Criterion (same as Study 01, frozen):**
  1. `CLIP(pos) − CLIP(neg)` monotone across the three strengths in one direction (ε = 1e-3),
  2. edge density ≥ 50% of the unsteered baseline at every point,
  3. |luminance − baseline| ≤ 0.20 at every point.

  CLIP: `openai/clip-vit-base-patch32`, softmax over `[pos, neg]`, score = `p(pos) − p(neg)`;
  stats as in `window_rescore.py` (luminance mean; edge mean |np.gradient|; saturation
  mean (max−min)/max).

## 4. Decision rule (pre-registered)

**Primary:** count of the 40 axes that `hold` at `start 0.6` under the full criterion, seed 11.

| result | read |
|---|---|
| **≥ 8 / 40 hold** | "washes" measured at the full schedule (704/fixed prompt) does not carry to the 1024/pos-prompt/late window; the axis label is a property of (axis, prompt, window) |
| 1–7 / 40 | partial: report survivors |
| 0 / 40 | the late window does not make the washed axes hold; the 40 passing edge/lum at mid strength still need an explanation |

**Secondary (reported, not a gate):** the same 40 axes at `start_percent = 0.0` in this same
1024 / pos-prompt / seed-11 setting (another 120 renders), so that the window effect is measured
within one setting rather than across the two Study 01 settings.

## 5. What this does not claim

- One seed (11), one window (0.6), one model (Z-Image), one prompt per axis (`pos`).
- Does not reinstate `push 10/53` as comparable with the corrected `norm`/`clamp` numbers.
- The corrected `baselines-1024.json` is a derived table over renders that live outside git; the
  graphs used are the archived evolution graphs with the `HelmApply` node removed.

## 6. Results — 2026-12-18

Ran on the live Cloud deployment (release `57de93bf`; `comfyui-helm` pinned at `3f0bad8` = contract v3
+ the 40 candidate axes in `example_axes`): 121 jobs = the 120 pre-registered renders + one duplicate of
the first graph.

- **Determinism:** same graph submitted twice → **pixel-identical** (max abs diff 0; PNG sha differs only
  by metadata). Z-Image is deterministic at a fixed seed on this host.
- **Score** (criterion frozen): **17 of 40 hold, 23 wash.** Decision rule (≥ 8/40) met → the `washes`
  label measured at the 2026-10-18 setting does not carry to the late window in this setting.
- Fail breakdown (an axis can fail more than one): clip monotonicity 12, edge 11, luminance 10.

Holds (17): `z_bw_film_stock`, `z_figure_ground_separation`, `z_film_grain`, `z_fog_density`,
`z_geometric_vs_organic`, `z_light_source_position`, `z_mixed_color_sources`, `z_motion_blur_intensity`,
`z_pro_mist_diffusion`, `z_sensor_noise_iso`, `z_shadow_depth`, `z_spatial_depth`, `z_subject_scale`,
`z_sun_raking_angle`, `z_vanishing_point_position`, `z_volumetric_scattering`, `z_wet_vs_dry_reflectance`.

Data: [`study/data/study02-2026-12-18.json`](data/study02-2026-12-18.json) (per-axis, per-strength
lum/sat/edge/clip + holds), [`study/data/study02-rows-2026-12-18.jsonl`](data/study02-rows-2026-12-18.jsonl)
(jobs, hashes); the 121 PNGs live outside git (`~/HAL-archive/measurements/study02-window-2026-12-18`).

What it does and does not say: see §5 — still a cross-setting label comparison (the `washes` came from
the 704 / seed-7 / fixed-prompt dose sweep). The within-setting control (same 40 at `start 0.0` in
1024 / seed-11 / pos-prompt) is the secondary test and has not been run. Next: multi-seed replication of
the 53 labels (seeds 23, 37).
