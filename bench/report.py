"""Score a run, apply the pre-registered criteria, and write a human-readable report."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import metrics
from .manifest import load_manifest, sha256_json


def score_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    manifest = load_manifest(run_dir)
    outputs = manifest.get("outputs") or []
    baselines = {}
    for o in outputs:
        if o.get("role") == "baseline":
            baselines[(o["variant"], o["prompt_id"], int(o["seed"]))] = o
    scored = []
    for o in outputs:
        key = (o["variant"], o["prompt_id"], int(o["seed"]))
        base = baselines.get(key)
        if base is None:
            continue
        base_values = metrics.score_path(base["path"])
        values = metrics.score_path(o["path"], base["path"])
        values.update({
            "condition_id": o["condition_id"],
            "label": o.get("label", o["condition_id"]),
            "variant": o["variant"],
            "prompt_id": o["prompt_id"],
            "seed": int(o["seed"]),
            "role": o.get("role"),
            "dose": o.get("dose"),
            "path": o["path"],
            "baseline_path": base["path"],
        })
        if o["path"] != base["path"]:
            values["flicker_ratio"] = values.get("flicker", 0.0) / max(base_values.get("flicker", 0.0), 1e-9)
        else:
            values["flicker_ratio"] = 1.0
        scored.append(values)
    result = {"run_id": manifest["run_id"], "synthetic": manifest.get("synthetic"), "scored": scored}
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def report_run(run_dir: str | Path) -> dict:
    run_dir = Path(run_dir)
    manifest = load_manifest(run_dir)
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.is_file():
        score_run(run_dir)
    scored = json.loads(metrics_path.read_text(encoding="utf-8"))["scored"]
    criteria = (manifest.get("criteria") or {}).get("metrics") or {}
    decision = (manifest.get("criteria") or {}).get("decision") or {}
    analysis = _analyse(scored, criteria, decision)
    summary = {
        "run_id": manifest["run_id"],
        "synthetic": manifest.get("synthetic"),
        "dry_run": manifest.get("dry_run"),
        "criteria_version": manifest.get("criteria_version"),
        "criteria_sha256": manifest.get("criteria_sha256"),
        "analysis": analysis,
        "criteria_pass": _criteria_pass(analysis, criteria, manifest.get("synthetic")),
        "decision": _decision(analysis, decision),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _write_markdown(run_dir, manifest, scored, summary)
    _write_contact_sheet(run_dir, scored)
    return summary


def _analyse(scored: list[dict], criteria: dict, decision: dict) -> dict:
    variants = sorted({s["variant"] for s in scored})
    out = {"variants": {}, "target_effect": criteria.get("effect_match_target", 0.10)}
    for variant in variants:
        rows = [s for s in scored if s["variant"] == variant]
        doses = sorted([s for s in rows if s.get("role") == "dose"], key=lambda r: float(r.get("dose") or 0.0))
        baseline = next((s for s in rows if s.get("role") == "baseline"), None)
        mono = _spearman([float(r.get("dose") or 0.0) for r in doses],
                         [float(r.get("mean_abs_diff") or 0.0) for r in doses]) if len(doses) >= 2 else None
        target = float(out["target_effect"])
        matched = min(doses, key=lambda r: abs(float(r.get("mean_abs_diff") or 0.0) - target)) if doses else None
        out["variants"][variant] = {
            "baseline": _pick(baseline),
            "doses": [_pick(r) for r in doses],
            "monotonicity_spearman": mono,
            "matched_effect": _pick(matched),
            "matched_effect_target": target,
            "identity_ssim_at_matched_effect": (matched or {}).get("center_ssim"),
            "background_ssim_at_matched_effect": (matched or {}).get("background_ssim"),
            "max_seam_ratio": max((float(r.get("seam_ratio") or 0.0) for r in rows), default=0.0),
            "max_flicker_ratio": max((float(r.get("flicker_ratio") or 1.0) for r in rows), default=1.0),
            "has_audio_all": all(bool(r.get("has_audio")) for r in rows) if rows else None,
        }
    return out


def _pick(row: dict | None) -> dict | None:
    if not row:
        return None
    keys = ("condition_id", "label", "dose", "mean_abs_diff", "ssim", "center_ssim", "background_ssim",
            "lowfreq_ssim", "luminance", "saturation", "edge_density", "motion", "flicker", "flicker_ratio",
            "seam_ratio", "has_audio", "duration")
    return {k: row.get(k) for k in keys}


def _criteria_pass(analysis: dict, criteria: dict, synthetic: bool | None) -> dict:
    if synthetic:
        return {"status": "not_applicable", "reason": "synthetic run: plumbing only, never evidence"}
    result = {}
    for variant, data in analysis["variants"].items():
        checks = {
            "monotonicity": _ge(data.get("monotonicity_spearman"), criteria.get("monotonicity_spearman_min")),
            "identity": _ge(data.get("identity_ssim_at_matched_effect"), criteria.get("identity_ssim_min_at_mid")),
            "background": _ge(data.get("background_ssim_at_matched_effect"), criteria.get("background_ssim_min_at_mid")),
            "seam": _le(data.get("max_seam_ratio"), criteria.get("seam_ratio_max")),
            "flicker": _le(data.get("max_flicker_ratio"), criteria.get("flicker_ratio_max")),
        }
        if criteria.get("audio_required"):
            checks["audio"] = bool(data.get("has_audio_all"))
        result[variant] = checks
    return result


def _decision(analysis: dict, decision: dict) -> dict:
    helm = analysis["variants"].get("helm") or {}
    dials = analysis["variants"].get("dials") or {}
    margin = float(decision.get("identity_margin", 0.03))
    mono_margin = float(decision.get("monotonicity_margin", 0.05))
    hi, di = helm.get("identity_ssim_at_matched_effect"), dials.get("identity_ssim_at_matched_effect")
    hm, dm = helm.get("monotonicity_spearman"), dials.get("monotonicity_spearman")
    identity_win = hi is not None and di is not None and (hi - di) >= margin
    mono_win = hm is not None and dm is not None and (hm - dm) >= mono_margin
    return {
        "helm_identity_minus_dials": None if hi is None or di is None else hi - di,
        "helm_monotonicity_minus_dials": None if hm is None or dm is None else hm - dm,
        "identity_win": identity_win,
        "monotonicity_win": mono_win,
        "helm_commits_to_h3": bool(identity_win or mono_win),
        "rule": decision.get("rule"),
    }


def _ge(value, threshold) -> bool | None:
    if value is None or threshold is None:
        return None
    return float(value) >= float(threshold)


def _le(value, threshold) -> bool | None:
    if value is None or threshold is None:
        return None
    return float(value) <= float(threshold)


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 2 or len(x) != len(y):
        return None
    rx, ry = _ranks(x), _ranks(y)
    mx, my = np.mean(rx), np.mean(ry)
    num = float(np.sum((rx - mx) * (ry - my)))
    den = float(np.sqrt(np.sum((rx - mx) ** 2) * np.sum((ry - my) ** 2)))
    return num / den if den > 1e-12 else None


def _ranks(values: list[float]) -> np.ndarray:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = np.zeros(len(values), dtype=np.float64)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def _write_markdown(run_dir: Path, manifest: dict, scored: list[dict], summary: dict) -> None:
    lines = [
        f"# M0 report: {manifest['run_id']}",
        "",
        f"- Case: `{manifest.get('case_id')}`",
        f"- Profile: `{manifest.get('profile')}`",
        f"- Synthetic: **{manifest.get('synthetic')}**",
        f"- Dry run: **{manifest.get('dry_run')}**",
        f"- Git: `{manifest.get('git_sha')}`",
        f"- Criteria: `{manifest.get('criteria_version')}` (`{manifest.get('criteria_sha256')}`)",
        f"- Manifest hash: `{sha256_json(manifest)}`",
        "",
    ]
    if manifest.get("synthetic"):
        lines += ["> **SYNTHETIC RUN.** These frames are generated by the harness. They test the plumbing, not Helm. "
                  "No number below is evidence about a model.", ""]
    lines += ["## Conditions", "", "| variant | condition | dose | mean abs diff | SSIM | center SSIM | background SSIM | seam | flicker x | audio |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in sorted(scored, key=lambda r: (r["variant"], float(r.get("dose") or 0.0))):
        lines.append(
            f"| {row['variant']} | {row['condition_id']} | {_fmt(row.get('dose'))} | {_fmt(row.get('mean_abs_diff'))} | "
            f"{_fmt(row.get('ssim'))} | {_fmt(row.get('center_ssim'))} | {_fmt(row.get('background_ssim'))} | "
            f"{_fmt(row.get('seam_ratio'))} | {_fmt(row.get('flicker_ratio'))} | {row.get('has_audio')} |"
        )
    lines += ["", "## Summary", "", "```json", json.dumps(summary, indent=2, sort_keys=True), "```", ""]
    lines += ["## Reading", "",
              "- `center_ssim` and `background_ssim` are structural proxies, not face identity.",
              "- `monotonicity_spearman` is the rank correlation between dose and mean absolute difference.",
              "- A synthetic run always says `not_applicable`; it never passes a criterion.",
              "- The decision rule is in `bench/criteria.json`. It is not rewritten after seeing the data.", ""]
    (run_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def _write_contact_sheet(run_dir: Path, scored: list[dict]) -> None:
    rows = []
    for variant in sorted({s["variant"] for s in scored}):
        candidates = [s for s in scored if s["variant"] == variant]
        baseline = next((s for s in candidates if s.get("role") == "baseline"), None)
        doses = sorted([s for s in candidates if s.get("role") == "dose"], key=lambda r: float(r.get("dose") or 0.0))
        picks = [baseline] + [doses[i] for i in _spread(len(doses), 3)]
        picks = [p for p in picks if p]
        if picks:
            rows.append((variant, picks))
    if not rows:
        return
    thumb_w, thumb_h, label_h, pad = 220, 140, 26, 8
    cols = max(len(picks) for _, picks in rows)
    sheet = Image.new("RGB", (cols * (thumb_w + pad) + pad, len(rows) * (thumb_h + label_h + pad) + pad), (22, 22, 24))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for r, (variant, picks) in enumerate(rows):
        y = pad + r * (thumb_h + label_h + pad)
        for c, row in enumerate(picks):
            x = pad + c * (thumb_w + pad)
            try:
                frames = metrics.load_frames(row["path"], max_side=thumb_w)
                frame = frames[len(frames) // 2]
                im = Image.fromarray((frame * 255).astype(np.uint8), "RGB").resize((thumb_w, thumb_h), Image.LANCZOS)
                sheet.paste(im, (x, y))
            except Exception:
                draw.rectangle((x, y, x + thumb_w, y + thumb_h), fill=(50, 50, 54))
            label = f"{variant} · {row['condition_id']} · dose {_fmt(row.get('dose'))}"
            draw.text((x + 4, y + thumb_h + 6), label[:44], fill=(230, 230, 235), font=font)
    sheet.save(run_dir / "contact_sheet.jpg", quality=88, optimize=True)


def _spread(n: int, count: int) -> list[int]:
    if n <= count:
        return list(range(n))
    return sorted({round(i * (n - 1) / (count - 1)) for i in range(count)})


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
