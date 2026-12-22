# Helm 0.5 — first GPU smoke validation (2026-12-22)

Status: **functional smoke tests only**. Each job ran through ComfyUI's real sampler on the live Comfy Cloud
deployment and produced an output; no dose-response, multi-seed or quality benchmark was run.

- **Build:** v15 (`cf0764fa-5e59-4620-8d00-fecef4084252`), `comfyui-helm@f47c435`, deployment
  `dep-4e7a9f01-2ee7-4c76-a2e5-c51e1f01cbf6`.
- **Path:** API workflow submitted to the shared pod-manager (`127.0.0.1:8790/generate-async`), one job at a time;
  controls used the same model/prompt/seed without Helm. All jobs `status: done`, `helm applied` reached the target
  path, and every output differed from its control.
- **Graphs, metrics and outputs:** `~/HAL-archive/measurements/core-0.5-gpu-2026-12-22/` (local archive).
- **Cost:** 10 jobs, ~225 s total wall time (~$0.22 at $3.49/h). No new model weights; no build change.

## Runs

| Model | What ran | Job | Wall | Output vs control |
|:--|:--|:--|--:|:--|
| Z-Image Turbo (`z_image_turbo_bf16`, 512×512, 8 steps) | `HelmMakeAxis` (2 prompts, 4-step probes, 512 latent) → `HelmDial(axis_from)` → `KSampler` | `e0fddb41-f9bd-4b96-84b0-0ad9add514c6` | 42 s | meanAbsDiff **8.92** vs `z_control` (`58d9c29f…`) |
| Z-Image Turbo (512×512, 8 steps) | `HelmAxis` source=prompts (2 fog pairs, `debias=true` → 16 nuisance renders) → `HelmApplyNode` → `KSampler` | `a709edca-e303-4585-bf1a-7ef6a633434a` | 21 s | meanAbsDiff **18.59** vs control |
| Krea 2 (`krea2_turbo_fp8_scaled`, 512×512, 8 steps, euler/beta) | `HelmMakeAxis` → `HelmDial(axis_from)` → `KSampler` | `fdabe560-e0cd-4a83-91bb-85eda3acc3aa` | 42 s | meanAbsDiff **2.04** vs `krea_control` (`afa83b70…`) |
| FLUX.2 Klein 9B (`flux-2-klein-9b-fp8`, 512×512, 4 steps, euler; CLIPLoader `flux2` with `qwen_3_8b_fp8mixed`, `EmptyFlux2LatentImage`, `Flux2Scheduler`) | `HelmMakeAxis` → `HelmDial(axis_from)` → `CFGGuider` cfg 1 → `SamplerCustomAdvanced` | `1dfada5a-2280-4828-98a6-a0632dc13d1a` | 30 s | meanAbsDiff **1.54** vs `flux2_control` (`9207685e…`) |
| MiniMax H3 (`minimax_h3_fl2va_pruned_int8_convrot`, 480×256, 5 frames, 8 steps) | `HelmMakeAxis` (2 prompts, 4-step probes, H3 AV latent from `MiniMaxH3ImageToVideo`) → `HelmDial(axis_from)` → `SamplerCustomAdvanced` | `20a7e8b7-bf6b-479f-8653-e5f547d88ef4` | 12 s | meanAbsDiff **16.18** over 5 frames vs `h3_control` (`219b60c2…`) |
| MiniMax H3 (480×256, 5 frames, 8 steps) | `HelmAxis` library `mood` → `HelmShape` (amount 0→1 ramp, early steps) → `HelmMix` (one input) → `HelmApplyNode` → `BasicGuider` + `BasicScheduler` → `SamplerCustomAdvanced` | `f4dda051-fc13-46e4-a23c-9ebff98ef372` | 30 s | meanAbsDiff **20.89** over 5 frames vs control |

Controls: Z-Image `58d9c29f-6e5f-4250-8e85-2095d5c4945e` (12 s), Krea 2 `afa83b70-208c-4c5e-95a0-7865e75d86e1`
(12 s), H3 `219b60c2-a978-495b-a5c8-a6287e2a6d4f` (12 s), FLUX.2 Klein `9207685e-c7dc-4a32-b869-d998a63c4235` (12 s).

Notes:
- H3 `HelmMakeAxis` works with KSampler/common_ksampler for the two 4-step probes; no H3-specific branch was needed.
  Pass the H3 AV latent (`MiniMaxH3ImageToVideo` output 1, or `EmptyMiniMaxH3LatentAV`) to `latent`.
- `HelmAxis` from prompt pairs with `debias=true` ran on Z-Image (2 idea pairs + 8 nuisance pairs); H3 prompt-pair
  axis creation was not separately measured (H3 `HelmMakeAxis`, which uses the same driver, was).
- The H3 time-curve run proves the node path executes on real H3 activations. It does **not** prove per-frame
  fidelity of the ramp (attention mixes frames); that remains item 4 of
  [`SPEC-0.5.md`](SPEC-0.5.md#what-the-gpu-benchmark-must-measure-later).
- Krea 2's smoke test ran before the calibration entry (default middle block 14 matched the new entry). Its axis
  strength and block are unmeasured; do not treat it as calibrated. The `calibration.json` entry
  (module `blocks`, 28 blocks, dim 6144, default block 14, `tested: false`) comes from the ComfyUI source read.
- FLUX.2 Klein 9B needs the 8B text encoder (`qwen_3_8b_fp8mixed`, CLIPLoader type `flux2`); the 4B encoder gives
  a shape error (7680 vs 12288 features). It ran through the generic fallback (`double_blocks`, default middle
  block); no calibration entry or strength sweep yet.
- Ideogram 4.6 uses yet another text encoder/CLIP type (`qwen3vl_8b_int8_convrot`, CLIPLoader `ideogram4`) and
  `Ideogram4Scheduler`; no smoke test ran.

## Adapter audit (same build, ComfyUI source as of 2026-12-22)

| Family | Diffusion class | Block list | Block output | Helm status |
|:--|:--|:--|:--|:--|
| Z-Image | `NextDiT` | `layers` | tensor | calibrated; measured axes; smoke-tested |
| MiniMax H3 video | `MiniMaxH3Model` | `blocks` | tensor | calibrated; measured axes; smoke-tested |
| Krea 2 | `SingleStreamDiT` | `blocks` (28 × 6144 per source) | tensor | smoke-tested on generic fallback; `calibration.json` entry added (`tested: false`) |
| FLUX.2 Klein 9B | `Flux` (Flux2 base) | `double_blocks` / `single_blocks` | `DoubleStreamBlock` returns `(img, txt)` (slot 0 declared) | smoke-tested on generic fallback (9B text encoder `qwen_3_8b_fp8mixed`); **no calibration entry yet** |
| Qwen-Image / Edit | `QwenImageTransformer2DModel` | `transformer_blocks` | block returns `(txt, img)`; class not declared | **refused** until `QwenImageTransformerBlock: 1` is declared and measured |
| Ideogram 4 / 4.6 | `Ideogram4Transformer2DModel` | `layers` | tensor | uncalibrated, **not smoke-tested** (uses `Ideogram4Scheduler`) |
| LTX-2.3 | — | `transformer_blocks` | tensor | hook ready, `tested: false`; not smoke-tested |
| SD3 | — | `joint_blocks` | `(txt, img)` | refused until measured |

This table is an architecture read from the ComfyUI source and only the rows marked smoke-tested were executed.
Next adapter work: add/verify one new family at a time (Krea 2 calibration entry first; then Flux2/Qwen/Ideogram4
only after a workflow runs), and keep refusing undeclared tuple outputs.
