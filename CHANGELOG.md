# Changelog

## 0.5.0-dev (unreleased)

- **Axis transfer (Lab)**: `HelmExportAxis` (axis -> base64 text, exact safetensors bytes) and `HelmImportAxis` (base64 -> validated `user/steer/<axis>.safetensors` + sidecar, refuses overwrite unless asked). Documented utility to move/share an axis between sessions or machines (see README 'Moving an axis between sessions'). `helm_version` in the header now parses as int.
- **Negative result (2026-12-21)**: `h3_light_angle @ start 0.40` does not hold on H3 i2v (in-band mean pixel change 0.9–1.4/255, left–right lighting <0.3 luma, structCorr ≥ 0.999; no blind A/B/C warranted). Not shipped; `safe_max` stays unset; next test is an early window (`0.0`/`0.20`). See `docs/MEASURED-IN-PRODUCTION.md`.

The core of the Helm 0.5 node family. Its first GPU smoke validation is in [`docs/GPU-VALIDATION-0.5.md`](docs/GPU-VALIDATION-0.5.md) (Z-Image, Krea 2, MiniMax H3, 2026-12-22); no quality benchmark has been run yet; see `docs/SPEC-0.5.md`.
- **GPU smoke validation (2026-12-22)**: the 0.5 chain runs on Build v15 (`comfyui-helm@f47c435`) — `HelmMakeAxis` + `HelmDial` on Z-Image, Krea 2, FLUX.2 Klein 9B and MiniMax H3; `HelmAxis` (2 fog pairs, debias on) + `HelmApplyNode` on Z-Image; `HelmAxis` library -> `HelmShape` (ramp curve, early stage) -> `HelmMix` -> `HelmApplyNode` on H3. Krea 2 has a `tested: false` calibration entry from the smoke + source read (28 blocks, dim 6144, default 14); Flux2 runs through the generic fallback. Results are functional smoke tests, not a dose or quality benchmark; see `docs/GPU-VALIDATION-0.5.md`.

- **Axis contract v3** (`docs/CONTRACT-V3.md`): `safe_max_at` (start/end window, steps, block, model, strength, n, measured) and `polarity` in the axis header; new axes save as `helm_version: 3`; `HelmApply` warns when applied at a `start_percent` other than the calibrated window (or when `dial` is used on a `safe_max` with no recorded window). `mood` records its production calibration (`-0.20 @ start 0.40, steps 8, n 5`) and polarity; `density` records polarity.
- **New custom type `HELM`** (`helm_core.py`): a small, immutable, strictly validated object (axis vectors, metadata,
  amount, curve, stage, weights) with a JSON round trip. No pickle.
- **New `Helm · Axis`** (`HelmAxis`): pick an idea from the library, or build one from several with/without prompt
  pairs. The per-pair differences are averaged so subject-specific detail cancels, then (optionally) the shared
  "look and colour" component is projected out using built-in nuisance pairs (other wording, other subject, other
  look). Optional `HELM` input chains ideas (Axis -> Axis -> Axis).
- **New `Helm · Shape`** (`HelmShape`, experimental): signed amount -1..+1 mapped to -safe_max..+safe_max, a time
  curve for video (constant, ramp with easing, or keyframes; MiniMax H3 only), and a render stage (early or late
  steps) gated on the sampler's sigma.
- **New `Helm · Mix`** (`HelmMix`, experimental): several `HELM` inputs with per-input and per-axis weights;
  Gram-Schmidt in the shared model/block space; warns about mismatched models or blocks.
- **New `Helm · Apply`** (`HelmApplyNode`): `MODEL` + `HELM` to `MODEL`, the only 0.5 node that patches the model.
  It reuses the existing hook through a shared `_add_axis_hook`; the wrapper now also hands hooks that ask for it
  the sampling progress and the packed latent shapes.
- **Lab nodes hidden from search** with ComfyUI's `DEPRECATED` flag (category stays `Helm/Lab`; classes and inputs
  unchanged, so old workflows load and run).
- `Helm · Dial` is unchanged and remains the one-node shortcut.

UX for the chain:

- **"What comes next" suggestions** (`web/helm_flow.js`): drag a link out of a Helm slot and release it on empty canvas.
  The node search is already filtered by the slot type (Helm nodes first); in the link-release menu the pack lists the
  Helm nodes that make sense after the node you dragged from (Axis: Shape, Mix, Apply, Axis; Shape: Apply, Mix; Mix:
  Apply; Apply: sampler or guider). A HELM input suggests Axis. Only links from or to a Helm node are touched.
- **Role colours**: Axis purple, Shape and Dial orange, Mix blue, Apply grey, Lab slate; the templates use the same.
- **Plain-words captions** on Axis, Shape ("-40% (less), late steps") and Mix (its report after a run).
- **Progressive disclosure**: Axis in library mode shows only source and idea, prompts mode shows the prompt settings;
  Shape shows split, ramp and keyframe controls only when they apply.
- **Node help** (`web/docs/`) for Axis, Shape, Mix and Apply.
- **Templates 4 to 6** (Axis -> Apply; Axis x 3 -> Mix -> Shape -> Apply; build an axis from prompt pairs).
- Mix also sends its report to the UI (a small `text` message), so the node can show it.

## 0.4.0 — 2026-10-31

The nodes and templates now deliver the product promise: one slider moves one idea, no prompt rewrite.

- **New `Helm · Dial` (`HelmDial`).** Pick an idea by its human name, move `amount` 0-1. Amount maps to
  `0 .. safe_max` read from the axis file, so there is no strength, norm or block to know. It reuses
  `HelmApply`'s hook. An axis made for another model is refused with a plain message. The menu lists
  *Essentials* (only axes this repo's own benchmark shows hold, from `axes_catalog.json`, and only when
  the axis file is on disk) and *Custom* (everything else). `web/helm_axes.js` refreshes the menu, and
  `/helm/axes` now also returns the `dial` entries.
- **New `Helm · Make Axis` (`HelmMakeAxis`).** Two prompts (with the idea / without the idea) + model, clip,
  latent, name, steps. Runs both contrast passes inside one execution with the same hook machinery as
  `HelmCollect`, subtracts the means exactly like `HelmVector`, and saves a self-describing axis. Its
  `safe_max` is a conservative *estimate* (0.5% of the activation norm), recorded as such, not verified.
- **Recategorized.** Collect, Vector, Apply, Probe and Probe Report moved to `Helm/Lab` with display names that
  say what they are for ("Helm Lab · Record activations", ...). Class names are unchanged: existing
  workflows, including every `HelmApply` graph, load and run as before.
- **Exactly three starter templates**, flat graphs with the Dial on the canvas and a Before | After built
  from core nodes only: "Helm 1. Start here (Z-Image)", "Helm 2. Video (MiniMax H3)",
  "Helm 3. Make your own axis". ComfyUI shows a custom node's template by its file name, so the file name is
  the title; the card thumbnail is `<file name>.jpg` (square, no metadata). Templates are generated by
  `tools/build_templates.py`, thumbnails by `tools/render_previews.py`.
- **Template and node polish (see `docs/UX-NOTES.md`).** `MarkdownNote` instead of `Note`, the three steps first
  (top-left); colours mean one thing (green you edit, orange Helm, grey leave alone, blue result), and Helm nodes
  take the same colours when added from search; large numbered group titles; the plumbing collapsed to one-line
  pills so a template, which ComfyUI always fits to the window, opens above the zoom where nodes become empty boxes.
  Tooltips on every input and a description on every node; search aliases; node help for Dial and Make Axis
  (`web/docs/`); a live caption under the Dial's slider ("Light angle (raking) at 60%") and the same line in the log.
- **Menu: Essentials by visible impact, new Subtle section.** Volumetric light beams, surface reflections and motion
  blur hold in the benchmark but show no visible effect in our renders, so they moved from Essentials to *Subtle*.
  New Dials start on *Light angle (raking)*.
- Older templates moved to `example_workflows/legacy/` (the duplicate `z_image_helm.json` was removed); their
  notes were rewritten in plain language.
- Removed a text-filter-bypass LoRA group and loader from the Krea 2 workflows (UI and API format).
- Ships seven more Z-Image axes that hold in the benchmark (tensors unchanged; header gained `safe_max` and `safe_max_source`), hashes in `docs/AXES.md`. Template 1 defaults to *Light angle (raking)*.
- Template thumbnails 1 and 2 and per-axis before/after thumbnails (`web/previews/`, exposed as `preview` by `/helm/axes`) are real Helm renders within each axis' safe range, labelled "Before" and "After (Amount 1.0)"; the technical numbers and provenance are in `docs/AXES.md`. Everything in the pack is English, enforced by `tests/test_language.py`.
- Tests: 84 -> 211 (210 run everywhere; 1 optional check needs `COMFYUI_DIR`). New: Dial mapping and mismatch errors, Make Axis equals Collect + Vector,
  template structure, core node types).

## 0.3.11 — 2026-10-30

- Krea2 and LTX templates no longer point at the shipped H3 `mood` axis; they
  use explicit `krea2_axis` / `ltx_axis` build-first placeholders.
- Added `tests/test_workflow_axes.py`: every `HelmApply` in a shipped workflow
  must use a calibrated axis with the right dimension, or a declared placeholder.
- `strength=0` is now a byte-exact passthrough in `push`, `norm` and `clamp`.
- `HelmApply` refuses an axis whose dimension does not match the calibrated model
  before sampling, with an actionable error.
- Added the ComfyUI `axis library` picker from `/helm/axes`; axes without
  `safe_max` now warn instead of running silently unclamped.
- H3 calibration max aligned with the shipped `safe_max: 0.3`; a per-axis
  `safe_max` is authoritative over the model-level band.
- Removed hard-coded private media paths from the study generator; use
  `HELM_MEDIA_ROOT` / `HELM_FONT_PATH` instead.
- 84 tests.

## 0.3.10 — 2026-10-27

- Publish hygiene: dev-only files (`tests/`, `docs/`, `study/`, `.github/`,
  demo images) are excluded from the Registry package via `.comfyignore`.
- Replaced a test-only dynamic-import call with a normal module reference.
  It triggered a false-positive `python_bytecode_manipulation` flag; no runtime
  code changed.
- Added a publish-hygiene regression test so dev-only paths and dynamic imports
  cannot silently return to the package.

## 0.3.9 — 2026-10-19

- `HelmApply` gains optional `mask_offset` for packed sequences (Z-Image: 32
  text/cond rows before 4096 spatial tokens; H3: rows before the video slice).
- Per-render provenance index for the 2026-10-19 window
  (`docs/data/evolution-20261019/`): 385 jobs, output and graph hashes.
- Disclosed the post-hoc quality ceiling: **10/53** primary push holds,
  **7/53** with saturation <= 0.5 and edge <= 2x baseline (`strict_push`).
- Z-Image room-density axis: `safe_max` corrected to **0.25** (wash at 0.5);
  the example workflow uses 0.25.
- `grid` tooltip matches the code (explicit, never inferred); public docs no
  longer reference private paths.
- Masks documented as injection-only: the delta is zero outside the mask, but
  attention propagates the visible change.

## 0.3.8 — 2026-10-19

- Restored the shipped mood axis, guarded `example_axes/`, truthful README,
  measured prompt-mix benchmark, Z-Image axis, 0.3.8 icon.
