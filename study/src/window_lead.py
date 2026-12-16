#!/usr/bin/env python3
"""Study 02 lead — the step window on the 43 washes.

`study/data/window.csv` is the 55 step-window renders from 2026-10-19: one per axis at
`start_percent = 0.6`, middle push strength, mode push. One point per axis cannot be scored
with the Study 01 criterion (which needs the CLIP score monotone over the three strengths),
but its two per-point conditions do not need monotonicity:

    edge density >= 50% of the unsteered baseline
    |luminance - baseline luminance| <= 0.20

Applying those two to the window renders shows how many of the 43 washes stop collapsing
at a late window. That is the lead this script quantifies; Study 02 (WINDOW-LEAD.md) re-doses
the candidates with the full three-strength criterion.

Run:  python study/src/window_lead.py [--json]

Reads only files committed under study/data/ and docs/data/.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
EDGE_MIN = 0.50
LUM_MAX = 0.20


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load():
    axes = {r["axis"]: r for r in csv.DictReader((ROOT / "study/data/axes.csv").open())}
    window = {r["axis"]: r for r in csv.DictReader((ROOT / "study/data/window.csv").open())}
    dose = json.loads((ROOT / "docs/data/zimage-dose-response.json").read_text())
    strengths = {}
    for r in dose:
        strengths.setdefault(r["axis"], set()).add(round(float(r["strength"]), 4))
    return axes, window, {k: sorted(v) for k, v in strengths.items()}


def classify():
    axes, window, strengths = load()
    passes, fails_hold, washes_other = [], [], []
    for a, r in sorted(axes.items()):
        if r["label_push"] not in ("holds", "washes") or a not in window:
            continue
        w = window[a]
        er = _f(w.get("edge_ratio"))
        lum = _f(w.get("lum"))
        base = _f(r.get("base_lum"))
        ok_edge = er is not None and er >= EDGE_MIN
        ok_lum = lum is not None and base is not None and abs(lum - base) <= LUM_MAX
        rec = {
            "axis": a,
            "category": r["category"],
            "label_push": r["label_push"],
            "edge_ratio_win": er,
            "lum_win": lum,
            "lum_base": base,
            "ok_edge": ok_edge,
            "ok_lum": ok_lum,
            "strengths": strengths.get(a, []),
        }
        if r["label_push"] == "washes":
            (passes if (ok_edge and ok_lum) else washes_other).append(rec)
        elif not (ok_edge and ok_lum):
            fails_hold.append(rec)
    return passes, fails_hold, washes_other


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true", help="print the plan as JSON")
    args = ap.parse_args(argv)
    axes, window, strengths = load()
    passes, fails_hold, washes_other = classify()
    holds = [r for a, r in axes.items() if r["label_push"] == "holds"]
    washes = [r for a, r in axes.items() if r["label_push"] == "washes"]
    summary = {
        "axes": len(axes),
        "labelled": len(holds) + len(washes),
        "labels": {"holds": len(holds), "washes": len(washes)},
        "window_rows": len(window),
        "window_start_percent": 0.6,
        "washes_passing_window_edge_lum": len(passes),
        "holds_failing_window_edge_lum": len(fails_hold),
        "candidates": [r["axis"] for r in passes],
        "plan": [
            {"axis": r["axis"], "strengths": r["strengths"], "mode": "push",
             "start_percent": 0.6, "seed": 11}
            for r in passes
        ],
    }
    if args.json:
        print(json.dumps({**summary, "candidates_detail": passes}, indent=1))
        return 0
    print(f"axes: {len(axes)}  labelled: {len(holds) + len(washes)}  holds {len(holds)}  washes {len(washes)}")
    print(f"window renders: {len(window)} at start_percent 0.6 (middle strength only)")
    print(f"washes that pass edge>=.5 and |lum-base|<=.20 at the window: {len(passes)} / {len(washes)}")
    print(f"holds that do NOT pass those two at the window: {len(fails_hold)} / {len(holds)}")
    print("\ncandidates to re-dose with the 3-strength criterion:")
    for r in passes:
        print(f"  {r['axis']:32s} edge={r['edge_ratio_win']:.2f}  "
              f"lum {r['lum_base']:.2f}->{r['lum_win']:.2f}  strengths={r['strengths']}")
    print("\nholds that fail the window conditions (not candidates):")
    for r in fails_hold:
        print(f"  {r['axis']:32s} edge={r['edge_ratio_win']:.2f}  "
              f"lum {r['lum_base']:.2f}->{r['lum_win']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
