# Axis header — contract v3 (`safe_max_at`, `polarity`, window warning)

`helm_version: 3` adds two optional fields to an axis header (sidecar `.json` or the `.safetensors`
header) and one runtime warning. Old v2 axes still load; they just cannot claim a window.

## `safe_max_at`

A `safe_max` scalar is a band measured **at one point of the schedule**. The same axis at another
`start_percent` can behave differently — `mood −0.20` holds at `start_percent = 0.40` and invents
texture at `0.00` (see `docs/MEASURED-IN-PRODUCTION.md`). `safe_max_at` records where the band was
measured:

```json
"safe_max_at": {
  "strength": -0.2,
  "start_percent": 0.4,
  "end_percent": 1.0,
  "steps": 8,
  "block": 20,
  "model": "MiniMaxH3Model",
  "recipe": "i2v fast8 124f",
  "n": 5,
  "measured": "2026-12-09"
}
```

- `start_percent` (and `end_percent`) — the denoising-schedule window the calibration was done in.
- `steps` — the step count; a window is a fraction of the schedule, so the same fraction applies
  the axis for more steps at 25 steps than at 8.
- `strength` — the signed point measured clean there (`safe_max` remains the scalar cap for the
  dial/clamp).
- `n`, `recipe`, `measured` — provenance; `n` is the number of seeds, not runs.

## `polarity`

A consumer must not have to guess the sign:

```json
"polarity": {"positive": "muted/desaturated", "negative": "saturated"}
```

`mood`: positive desaturates, negative adds richness. `density`: positive empties the set.

## Runtime behaviour (`HelmApply`)

When `safe_max` is present and the node is actually steering (`dial` or `strength` non-zero):

- `safe_max_at.start_percent` differs from the node's `start_percent` → logs
  `[helm] warning: axis '…' was calibrated at start_percent=… (safe_max_at); applied at start_percent=…`.
  The band is not transferable between windows.
- `safe_max` present, no `safe_max_at`, and `dial` used → logs
  `[helm] warning: axis '…' records safe_max but no safe_max_at, so its calibration window is unknown; dial=… is not a window-verified band.`

No `safe_max` at all keeps the existing warning (`strength=… is unclamped`).

## New axes

Axes saved with `_save_tensor` / `_write_meta` default to `helm_version: 3`; the header round-trips
`safe_max_at` and `polarity` (dicts are JSON-encoded into the safetensors header and parsed back by
`_meta_from_header`).

## Shipped H3 axes (2026-12-16)

- `example_axes/mood.json` — `safe_max_at` above (`-0.20 @ start 0.40, steps 8, n 5`), polarity
  `positive: muted/desaturated — negative: saturated`.
- `example_axes/density.json` — polarity `positive: emptier (removes content) — negative: more
  packed`; no `safe_max_at` yet (its band predates a windowed measurement).

Z-Image shipped axes still carry the v2 header (no `safe_max_at`) until their dose conditions are
recorded.
