#!/usr/bin/env python3
"""Study 02 lead — the step window, after the baseline correction (2026-12-15).

Background
----------
Study 01 scored the 2026-10-19 `norm`, `clamp` and `window` renders against the baseline of the
2026-10-18 dose sweep: a single 704x704 render, seed 7, fixed prompt. Those renders are 1024x1024,
seed 11, and each uses the axis's own `pos` prompt — so the old comparison mixed prompt,
resolution and seed (see `study/WINDOW-LEAD.md`).

`study/data/baselines-1024.json` is the corrected baseline: one render per axis, 1024x1024,
seed 11, pos prompt, no HelmApply (rendered 2026-12-15, Comfy Cloud, Z-Image turbo bf16).
`study/data/baselines-1024.rescore.json` holds the re-scored labels.

This script prints the corrected single-point window test and emits the Study 02 plan:
every `washes` axis whose window render passes edge >= 0.5x baseline and |lum - baseline| <= 0.20
gets its three Study 01 push strengths, to re-dose at `start_percent = 0.6` with the full criterion.

Run:  python study/src/window_lead.py [--json]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
EDGE_MIN = 0.50
LUM_MAX = 0.20


def load():
    labels = json.loads((ROOT / "docs/data/axis-labels.json").read_text())
    base = json.loads((ROOT / "study/data/baselines-1024.json").read_text())["baselines"]
    dose = json.loads((ROOT / "docs/data/zimage-dose-response.json").read_text())
    strengths = {}
    for r in dose:
        strengths.setdefault(r["axis"], set()).add(round(float(r["strength"]), 4))
    strengths = {k: sorted(v) for k, v in strengths.items()}
    return labels["axes"], base, strengths


def window_pass(win, base):
    e_ok = win.get("edge", 0) >= EDGE_MIN * base["edge"]
    l_ok = abs(win.get("lum", 0) - base["lum"]) <= LUM_MAX
    return bool(e_ok and l_ok), round(win.get("edge", 0) / base["edge"], 2), round(abs(win.get("lum", 0) - base["lum"]), 3)


def build():
    labels, base, strengths = load()
    rows = []
    for axis, a in sorted(labels.items()):
        if axis not in base:
            continue
        w = (a.get("window") or [None])[0]
        if not w:
            continue
        ok, er, ld = window_pass(w, base[axis])
        push_label = (a.get("labels") or {}).get("push") or ""
        rows.append({"axis": axis, "category": a.get("category"),
                     "label_push": push_label, "window_pass": ok,
                     "edge_ratio": er, "lum_delta": ld,
                     "strengths": strengths.get(axis, [])})
    washes = [r for r in rows if r["label_push"] == "washes"]
    holds = [r for r in rows if r["label_push"] == "holds"]
    candidates = [r for r in washes if r["window_pass"]]
    return rows, washes, holds, candidates


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    rows, washes, holds, candidates = build()
    plan = [{"axis": r["axis"], "strengths": r["strengths"], "mode": "push",
             "start_percent": 0.6, "seed": 11} for r in candidates]
    summary = {
        "axes": len(rows),
        "washes": len(washes),
        "holds": len(holds),
        "washes_passing_window_edge_lum": len(candidates),
        "holds_passing_window_edge_lum": sum(1 for r in holds if r["window_pass"]),
        "candidates": [r["axis"] for r in candidates],
        "plan": plan,
    }
    if args.json:
        print(json.dumps({**summary, "candidates_detail": candidates}, indent=1))
        return 0
    print(f"axes {len(rows)} | washes {len(washes)} | holds {len(holds)}")
    print(f"washes passing window edge+lum (corrected baseline): {len(candidates)}/{len(washes)}")
    print(f"holds  passing window edge+lum (corrected baseline): {summary['holds_passing_window_edge_lum']}/{len(holds)}")
    print("\ncandidates to re-dose at start 0.6 with the 3-strength criterion:")
    for r in candidates:
        print(f"  {r['axis']:32s} edge={r['edge_ratio']:.2f} lum_d={r['lum_delta']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
