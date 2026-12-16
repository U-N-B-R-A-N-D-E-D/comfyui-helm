#!/usr/bin/env python3
"""Re-score the 2026-10-19 evolution arms against a per-axis baseline.

What was wrong
--------------
Study 01 (§F) compared the 2026-10-19 `norm`, `clamp` and `window` renders against the
baseline of the 2026-10-18 dose sweep — a single 704x704 render, seed 7, of a fixed prompt
("a vast, almost empty server hall, ..."). Those renders are 1024x1024, seed 11, each
rendered with the axis's own `pos` prompt (see the saved graphs in the evolution batch).
So the luminance / edge comparisons for norm, clamp and window were measured against a
different prompt, resolution and seed.

This script re-scores `norm` and `clamp` (3 strengths, same criterion as Study 01) and the
single-point `window` renders against one baseline per axis rendered with its own `pos`
prompt, 1024x1024, seed 11, 8 steps — the same graph the evolution window used, without
the HelmApply node.

Inputs:
  --labels     docs/data/axis-labels.json (already in repo)
  --baselines  directory of {axis}.png baselines (1024, pos prompt, seed 11, no Helm)
  --prompts    directory with candidates.*.json (the same pairs Study 01 used)
  --out        write the derived baselines table as JSON (stats + clip)

Requires: torch, transformers (openai/clip-vit-base-patch32), numpy, pillow.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import sys

import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
CLIP_MODEL = "openai/clip-vit-base-patch32"
EDGE_MIN_RATIO = 0.50
LUM_MAX_DELTA = 0.20


def stats(p):
    im = np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0
    g = im.mean(2)
    mx, mn = im.max(2), im.min(2)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0)
    gy, gx = np.gradient(g)
    return dict(lum=float(g.mean()), sat=float(sat.mean()),
                edge=float(np.sqrt(gx ** 2 + gy ** 2).mean()))


def load_prompts(prompts_dir):
    out = {}
    for p in sorted(glob.glob(os.path.join(prompts_dir, "candidates.*.json"))):
        d = json.load(open(p))
        items = d if isinstance(d, list) else d.get("candidates", [])
        for it in items:
            a = it.get("axis_name")
            if a and it.get("pos") and it.get("neg"):
                out["z_" + a] = (it["pos"], it["neg"])
    return out


def monotone(vals, eps=1e-3):
    d = np.diff(vals)
    return all(x >= -eps for x in d) or all(x <= eps for x in d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=str(ROOT / "docs/data/axis-labels.json"))
    ap.add_argument("--baselines", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", default=str(ROOT / "study/data/baselines-1024.json"))
    args = ap.parse_args()

    lab = json.load(open(args.labels))["axes"]
    prompts = load_prompts(args.prompts)

    from transformers import CLIPModel, CLIPProcessor
    model = CLIPModel.from_pretrained(CLIP_MODEL)
    proc = CLIPProcessor.from_pretrained(CLIP_MODEL)
    model.eval()
    import torch

    def clip(p, pos, neg):
        im = Image.open(p).convert("RGB")
        inp = proc(text=[pos, neg], images=im, return_tensors="pt", padding=True)
        with torch.no_grad():
            o = model(**inp)
        v = o.logits_per_image[0].softmax(0).tolist()
        return float(v[0] - v[1])

    base = {}
    missing = []
    for axis in lab:
        bp = os.path.join(args.baselines, axis + ".png")
        if not os.path.exists(bp) or axis not in prompts:
            missing.append(axis)
            continue
        st = stats(bp)
        pos, neg = prompts[axis]
        st["clip"] = clip(bp, pos, neg)
        base[axis] = st
    if missing:
        print("missing baselines/prompts for", len(missing), missing[:5], file=sys.stderr)

    pathlib.Path(args.out).write_text(json.dumps({"model": "z-image",
                                                  "size": 1024, "seed": 11, "baselines": base}, indent=1))

    def label(pts, b):
        if len(pts) < 3:
            return "unmeasured"
        ok = (monotone([x["clip"] for x in pts])
              and all(x["edge"] >= EDGE_MIN_RATIO * b["edge"] for x in pts)
              and all(abs(x["lum"] - b["lum"]) <= LUM_MAX_DELTA for x in pts))
        return "holds" if ok else "washes"

    out = {"push": {"old": 0, "new": 0}, "norm": {"old": 0, "new": 0},
           "clamp": {"old": 0, "new": 0}}
    detail = []
    for axis, a in sorted(lab.items()):
        if axis not in base:
            continue
        b = base[axis]
        row = {"axis": axis}
        for mode in ("norm", "clamp"):
            pts = a.get(mode) or []
            old = (a.get("labels") or {}).get(mode)
            new = label(pts, b)
            row[mode] = {"old": old, "new": new}
            if new == "holds":
                out[mode]["new"] += 1
            if old == "holds":
                out[mode]["old"] += 1
        w = (a.get("window") or [{}])[0]
        if w:
            e_ok = w.get("edge", 0) >= EDGE_MIN_RATIO * b["edge"]
            l_ok = abs(w.get("lum", 0) - b["lum"]) <= LUM_MAX_DELTA
            row["window"] = {"edge_ratio": round(w["edge"] / b["edge"], 2),
                             "lum_delta": round(abs(w["lum"] - b["lum"]), 3),
                             "pass": bool(e_ok and l_ok)}
        detail.append(row)
    print(json.dumps({"counts": out,
                      "windows_pass": sum(1 for r in detail if r.get("window", {}).get("pass")),
                      "axes": len(detail)}, indent=1))
    pathlib.Path(str(args.out).replace(".json", ".rescore.json")).write_text(
        json.dumps({"counts": out, "detail": detail}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
