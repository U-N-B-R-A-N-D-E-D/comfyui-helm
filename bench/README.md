# M0 benchmark harness

M0 is the measurement layer for Helm 0.5. It exists so a visual claim can be falsified before it becomes a
feature, a template, a README sentence or a release.

**No GPU is required to run M0.** The `plan` and `synthetic` commands exercise the cases, the manifest, the
metrics, the criteria and the report on generated frames. The `execute` command is the only one that talks to
ComfyUI and needs a GPU. A synthetic run is labelled as synthetic and never passes a criterion.

## Why this exists

The 0.4.0 release is live and the 0.5 chain is implemented, but the 0.5 spec says it was never run on a GPU.
M0 turns that sentence into a protocol:

1. Name the case, the prompts, the seeds and the conditions.
2. Name the baseline and the competitor.
3. Name the metrics and the thresholds **before** seeing the renders.
4. Write a manifest with hashes, so the run can be reproduced.
5. Report failures as results.

## Quick start (no GPU)

```bash
python3 -m venv .venv-bench
. .venv-bench/bin/activate
pip install numpy pillow pytest

python -m bench.run plan --profile pilot
python -m bench.run synthetic --profile pilot
python -m pytest bench/tests -q --confcutdir=bench/tests
```

The synthetic run writes `bench/runs/synthetic-<timestamp>/` with:

- `manifest.json` — run identity, git SHA, case hash, criteria hash, workflow hashes, inputs and outputs.
- `metrics.json` — one row per clip, with the baseline comparison.
- `summary.json` — monotonicity, matched-effect identity, criteria pass/fail and the decision.
- `report.md` — the human-readable table and caveats.
- `contact_sheet.jpg` — a visual index, labelled synthetic.

`bench/runs/` is gitignored.

## The first case: H3 mood, Helm vs ComfyUI-Dials

`bench/cases/h3_mood_helm_vs_dials.json` compares the shipped H3 `mood` axis against
`ComfyUI-Dials`' `h3_evil_sinister` dial. Same H3 checkpoint, text encoder, VAE, prompts, seeds, resolution,
sampler and frame count. Only the steering node changes.

Why mood, not motion: Dials' motion dial is its strongest published example, and competing there would make
the comparison about a feature Dials already owns. Mood is a fair place to ask whether Helm's block-level
axis preserves the frame better at the same visible change.

Profiles:

- `pilot`: 1 prompt, 1 seed, 6 conditions. This is the first GPU window.
- `full`: 3 prompts, 2 seeds, 8 conditions. This is the evidence run.

The conditions are a dose ladder for each method, not a claim that amount 0.5 and strength +1.0 are the same
physical dose. The analysis compares each method's own dose-response and matches by measured effect.

## Metrics

All metrics are CPU-only and dependency-light:

| Metric | What it answers |
|---|---|
| `mean_abs_diff` | How much did the clip change vs its own baseline? |
| `ssim` | Did the frame stay structurally similar? |
| `center_ssim` | Did the subject area stay similar? Structural proxy, not face identity. |
| `background_ssim` | Did the border of the frame stay put? |
| `lowfreq_ssim` | Did the composition survive, ignoring fine texture? |
| `luminance`, `saturation`, `edge_density` | What kind of change was it? |
| `motion` | Mean frame-to-frame difference. |
| `flicker` | Second difference of luminance; a temporal-instability proxy. |
| `seam_ratio` | Largest frame-to-frame jump divided by the median jump. |
| `has_audio` | Did the output carry an audio stream? |

`center_ssim` is not identity recognition. It is the cheap structural proxy M0 can run without a face model.
If identity matters for the claim, a separate identity benchmark is required; M0 says so in the report.

## Criteria and the decision rule

`bench/criteria.json` is the pre-registration. It is deliberately `status: proposed` until the pilot is
reviewed. Freeze it before a real run:

```bash
python -m bench.run freeze
```

After freezing, `execute` refuses to run if the criteria changed, unless `--allow-proposed` is passed for a
pilot.

The first decision rule:

- Helm commits to H3 only if it beats Dials on `center_ssim` at matched effect by 0.03, or on monotonicity by
  0.05.
- If it does not, H3 is a Dials market. Helm focuses on block-level, cross-model and `safe_max` instead of
  spending another release on an H3 slider.

That is the point of M0: it gives permission to stop as well as permission to continue.

## Running the real case (GPU, later)

1. Install the same H3 models in both workflows.
2. Install `ComfyUI-Dials` and put `h3_evil_sinister.safetensors` in `ComfyUI/models/loras/dials/`.
3. Install Helm 0.4.0 or the 0.5 branch and put the shipped `mood` axis in `ComfyUI/user/steer/`.
4. Start ComfyUI.
5. Freeze the criteria.
6. Run the pilot:

```bash
python -m bench.run execute --profile pilot --comfy-url http://127.0.0.1:8188
```

The runner writes a manifest before it trusts a number. It does not edit the criteria, the case or the
workflows after the run.

## What M0 does not do

- It does not claim a visual result from a synthetic run.
- It does not use CLIP or a VLM judge. That is a later layer; if added, it is recorded separately.
- It does not measure face identity. `center_ssim` is a structure proxy.
- It does not replace the human A/B pass. It tells you which pairs deserve one.

## Files

```
bench/
  cases/                 one JSON file per experiment
  workflows/             API-format ComfyUI graphs, patched by node id
  criteria.json          pre-registered thresholds and decision rule
  metrics.py             image/video metrics, no torch
  manifest.py            hashes, run identity, manifest
  fixtures.py            synthetic frames for the no-GPU pipeline test
  report.py              scoring, criteria, report, contact sheet
  run.py                 CLI: plan, synthetic, execute, score, report, freeze
  tests/                 no-GPU tests for the harness
```
