#!/usr/bin/env python3
"""Helm bench: one JSONL row per render, metrics that separate material from invention.

The Laplacian variance rewards invented texture exactly like real detail (2026-12-09: mood -0.20
raised it 48% while SSIM against the still fell to 0.379). Two cheap metrics split the two:

  hfFlat    high-frequency energy inside the blocks that were flat in the reference (wall, sky).
            Real material keeps it flat; grain/invented texture raises it. Needs a reference.
  edgeCorr  Pearson correlation of the Sobel magnitude maps against the reference frame.
            It answers "did the structure survive while the texture changed?".

Plus the cut timing error: |detected cut - planned cut| per boundary, in seconds.

  python3 scripts/trend-loop/helm-metrics.py --pair ~/.hal/helm-pairs/mood-p010
  python3 scripts/trend-loop/helm-metrics.py --pair <dir> --cuts 5.579,9.834 --still <png> \
      --cost-per-hour 4.0 --jsonl ~/.hal/helm-bench/bench.jsonl

Runs on cdmx (cv2 + numpy + skimage). No model, no GPU.
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import cv2
import numpy as np

SAMPLES = 7          # frames per render
FLAT_BLOCK = 32      # px, block size for the flat-region gate
FLAT_PCT = 30        # keep the flattest 30% of blocks
CUT_THRESHOLD = 0.30 # mean abs diff (0-1) on a 192px gray frame


def frames_of(path, n=SAMPLES):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return {}, 0
    idx = sorted({int(round(i * (total - 1) / (n - 1))) for i in range(n)}) if n > 1 else [0]
    out = {}
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, img = cap.read()
        if ok:
            out[i] = img
    cap.release()
    return out, total


def sat(img):
    """Mean HSV saturation. Kept for continuity, but it is NOT the axis metric: a flat green cast
    scores high saturation, which is exactly the +0.30 confusion (2026-12-09)."""
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 1].mean())


def color_spread(img):
    """std of a* and b* (mean of the two). Richness without a cast: a flat green wash shifts a*/b*
    but does not spread them, while more distinct colours do (this is what killed the +0.30
    'saturation up' reading, 2026-12-09)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    return float((lab[:, :, 1].std() + lab[:, :, 2].std()) / 2.0)


def chroma(img):
    """Mean CIELAB chroma sqrt(a*^2 + b*^2). Colourfulness, not HSV saturation: a grey-green wash
    stays low here, which is what 'desaturated' means to the eye."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0
    return float(np.sqrt(a * a + b * b).mean())


def gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def luma_stats(img):
    g = gray(img)
    return float(g.mean()), float(g.std())


def lap_var(img):
    return float(cv2.Laplacian(gray(img).astype(np.float32), cv2.CV_32F).var())


def hf_energy(g):
    """|gray - gaussian(gray)|: the high-frequency band, per pixel."""
    return np.abs(g.astype(np.float32) - cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.5))


def flat_blocks(g):
    """Indices of the 32px blocks with the lowest luma std: wall, sky, still water."""
    h, w = g.shape
    bh, bw = h // FLAT_BLOCK, w // FLAT_BLOCK
    stds = np.empty((bh, bw), dtype=np.float32)
    for y in range(bh):
        for x in range(bw):
            blk = g[y * FLAT_BLOCK:(y + 1) * FLAT_BLOCK, x * FLAT_BLOCK:(x + 1) * FLAT_BLOCK]
            stds[y, x] = blk.std()
    flat = stds <= np.percentile(stds, FLAT_PCT)
    # a dead-flat black block carries no signal; require a little structure to exist
    flat &= stds > 1.0
    return flat, bh, bw


def hf_flat(img, mask, bh, bw):
    hf = hf_energy(gray(img))
    vals = [hf[y * FLAT_BLOCK:(y + 1) * FLAT_BLOCK, x * FLAT_BLOCK:(x + 1) * FLAT_BLOCK].mean()
            for y in range(bh) for x in range(bw) if mask[y, x]]
    return float(np.mean(vals)) if vals else float('nan')


def edge_mag(g, width=256):
    s = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    t = cv2.Sobel(g.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    m = cv2.magnitude(s, t)
    h = int(round(m.shape[0] * width / m.shape[1]))
    return cv2.resize(m, (width, h))


def struct_corr(a, b, size=32):
    """Coarse layout correlation (32x32 luma). High = same composition; low = another scene.

    The raw Sobel correlation cannot gate fidelity: an axis that legitimately adds material (rust,
    grain) changes every edge while the geometry stays identical (measured 2026-12-09: mood -0.10
    scored 0.57 on Sobel and the same building on screen). The coarse map separates the two."""
    ga = cv2.resize(gray(a), (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    gb = cv2.resize(gray(b), (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    if ga.std() < 1e-6 or gb.std() < 1e-6:
        return float('nan')
    return float(np.corrcoef(ga, gb)[0, 1])


def edge_corr(a, b):
    ea, eb = edge_mag(gray(a)).ravel(), edge_mag(gray(b)).ravel()
    if ea.std() < 1e-6 or eb.std() < 1e-6:
        return float('nan')
    return float(np.corrcoef(ea, eb)[0, 1])


def frame_diff_curve(path):
    cap = cv2.VideoCapture(path)
    prev, curve = None, []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        g = gray(cv2.resize(img, (192, 336))).astype(np.float32) / 255.0
        if prev is not None:
            curve.append(float(np.mean(np.abs(g - prev))))
        prev = g
    cap.release()
    return curve


def cut_errors(path, planned, fps=24.0, tol=1.5):
    """Detected cut times vs planned. Returns per-boundary errors and the max."""
    curve = frame_diff_curve(path)
    if not curve or not planned:
        return None
    cand = [(i + 1) / fps for i, d in enumerate(curve) if d >= CUT_THRESHOLD]
    # collapse a run of high-diff frames into one cut (the fade of a cut spans a few frames)
    cuts, last = [], -9
    for t in cand:
        if t - last > 0.25:
            cuts.append(t)
        last = t
    errs = []
    for p in planned:
        near = [c for c in cuts if abs(c - p) <= tol]
        errs.append(round(min((abs(c - p) for c in near), default=float('nan')), 3))
    ok = [e for e in errs if not (isinstance(e, float) and np.isnan(e))]
    return {"planned": planned, "detected": [round(c, 3) for c in cuts], "errors": errs,
            "maxError": max(ok) if ok else None, "missed": sum(1 for e in errs if isinstance(e, float) and np.isnan(e))}


def sha(path, n=12):
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()[:n]


def measure(path, ref_frames=None, still_img=None):
    frames, total = frames_of(path)
    if not frames:
        return None, 0
    out = {"sat": [], "chroma": [], "colorSpread": [], "luma": [], "contrast": [], "lapVar": [], "hfFlat": [], "edgeCorr": [],
           "edgeCorrStill": [], "structCorr": [], "ssimStill": []}
    for i, img in frames.items():
        out["sat"].append(sat(img))
        out["chroma"].append(chroma(img))
        out["colorSpread"].append(color_spread(img))
        l, c = luma_stats(img)
        out["luma"].append(l)
        out["contrast"].append(c)
        out["lapVar"].append(lap_var(img))
        if ref_frames and i in ref_frames:
            r = ref_frames[i]
            out["edgeCorr"].append(edge_corr(img, r))
            out["structCorr"].append(struct_corr(img, r))
            g_ref = gray(r)
            mask, bh, bw = flat_blocks(g_ref)
            out["hfFlat"].append(hf_flat(img, mask, bh, bw))
        if still_img is not None and i in ref_frames:
            out["edgeCorrStill"].append(edge_corr(img, still_img))
            h = int(round(img.shape[0] * 256 / img.shape[1]))
            a = cv2.resize(gray(img), (256, h)).astype(np.float32)
            b = cv2.resize(gray(still_img), (256, h)).astype(np.float32)
            from skimage.metrics import structural_similarity
            out["ssimStill"].append(float(structural_similarity(a, b, data_range=255.0)))
    mean = lambda xs: round(float(np.nanmean(xs)), 4) if len(xs) else None
    return {k: mean(v) for k, v in out.items()}, total


def rows_for_pair(pair_dir, still=None, cuts=None, cost_per_hour=None):
    meta_path = os.path.join(pair_dir, "pair.json")
    with open(meta_path) as f:
        meta = json.load(f)
    still = still or meta.get("still")
    cuts = cuts if cuts is not None else (meta.get("cuts") or [])
    prompt = None
    pf = os.path.join(pair_dir, "prompt.txt")
    if os.path.exists(pf):
        prompt = open(pf).read()
    off = next((a for a in meta["arms"] if a.get("arm") == "off"), None)
    # a failed arm has no file: a rejected submit must not crash the bench (2026-12-09)
    ons = [a for a in meta["arms"] if a.get("arm") == "on" and a.get("ok") and a.get("file")]
    if not off or not off.get("ok") or not off.get("file") or not ons:
        return []
    ref_frames, _ = frames_of(off["file"])
    still_img = cv2.imread(still) if still and os.path.exists(still) else None
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()[:12] if prompt else None

    def row(arm, arm_id, strength, ref=None, extra_metrics=None):
        m, total = measure(arm["file"], ref, still_img)
        dec = arm.get("helm") or {}
        return {
            "ts": meta.get("day"),
            "pair": os.path.basename(pair_dir.rstrip("/")),
            "seed": meta.get("seed"),
            "arm": "off" if arm_id == "off" else "on",
            "armId": arm_id,
            "axis": dec.get("axis") or meta.get("axis"),
            "strength": strength,
            "dial": meta.get("dial") or 0.0,
            "block": meta.get("block") or dec.get("block"),
            "startPercent": meta.get("startPercent", 0.0),
            "endPercent": meta.get("endPercent", 1.0),
            "recipe": meta.get("recipe", "i2v"),
            "plan": meta.get("plan"),
            "frames": meta.get("frames") or total,
            "applied": dec.get("applied"),
            "stillHash": sha(still) if still else None,
            "promptHash": prompt_hash,
            "secs": arm.get("seconds"),
            "costUsd": round(arm["seconds"] / 3600 * cost_per_hour, 3) if (cost_per_hour and arm.get("seconds")) else None,
            "metrics": {**(m or {}), **(extra_metrics or {})},
            "edgeCorrOff": 1.0 if arm_id == "off" else None,
            "cutTiming": cut_errors(arm["file"], cuts),
        }

    rows = [row(off, "off", 0.0, ref_frames)]
    ref_hf = rows[0]["metrics"].get("hfFlat")
    for arm in ons:
        sval = arm.get("strength", meta.get("strength", 0.0))
        rid = arm.get("armId") or ("on-%s" % str(sval).replace(".", "p"))
        r = row(arm, rid, float(sval), ref_frames)
        on_frames, _ = frames_of(arm["file"])
        idx = [i for i in ref_frames if i in on_frames]
        if idx:
            r["edgeCorrOff"] = round(float(np.mean([edge_corr(on_frames[i], ref_frames[i]) for i in idx])), 4)
        hf = r["metrics"].get("hfFlat")
        r["metrics"]["hfFlatRef"] = ref_hf
        r["metrics"]["hfFlatRatio"] = round(hf / ref_hf, 3) if (hf and ref_hf) else None
        rows.append(r)
    return rows


def summarize(jsonl, criteria_path):
    rows = [json.loads(l) for l in open(jsonl) if l.strip()]
    crit = json.load(open(criteria_path)) if criteria_path and os.path.exists(criteria_path) else {}
    rules = crit.get("rules", {})
    eff = rules.get("effect", {})
    fid = rules.get("fidelity", {})
    by_pair = {}
    for r in rows:
        by_pair.setdefault(r["pair"], {})[r.get("armId") or r["arm"]] = r
    groups = {}
    for pair, arms in by_pair.items():
        off = arms.get("off")
        if not off:
            continue
        for aid, on in arms.items():
            if aid == "off":
                continue
            key = (on.get("axis"), on.get("strength"), (on.get("recipe") or "i2v"), on.get("startPercent") or 0.0)
            groups.setdefault(key, []).append((pair, on, off))
    print("%-8s %6s %5s %-10s %3s %8s %8s %9s %9s %6s %6s %7s %7s  %s" % (
        "axis", "str", "start", "recipe", "n", "medColor", "medSpread", "ssimDrop", "structMin",
        "hfMin", "hfMax", "cutMax", "effect", "verdict"))
    for (axis, strength, recipe, start), items in sorted(groups.items(), key=lambda kv: (kv[0][2], str(kv[0][0]), kv[0][1] or 0, kv[0][3] or 0)):
        gains, spreads, drops, structs, hfs, cuts = [], [], [], [], [], []
        for pair, on, off in items:
            mo, mf = on["metrics"], off["metrics"]
            if mo.get("chroma") and mf.get("chroma"):
                gains.append(mo["chroma"] / mf["chroma"] - 1)
            if mo.get("colorSpread") and mf.get("colorSpread"):
                spreads.append(mo["colorSpread"] / mf["colorSpread"] - 1)
            if mo.get("ssimStill") and mf.get("ssimStill"):
                drops.append(mf["ssimStill"] - mo["ssimStill"])
            if mo.get("structCorr") is not None:
                structs.append(mo["structCorr"])
            if mo.get("hfFlatRatio") is not None:
                hfs.append(mo["hfFlatRatio"])
            ct = (on.get("cutTiming") or {}).get("maxError")
            if ct is not None:
                cuts.append(ct)
        # Effect: the axis raises mean colour (chroma). Guard: it must not be a flat cast — a cast
        # leaves mean chroma high but collapses the colour spread (mood +0.30: chroma +80%, spread
        # -8.3%, 2026-12-09). Both are needed; neither alone decides.
        effect_hits = sum(1 for g in gains if g >= eff.get("chroma_gain_median", 0.08))
        cast_ok = (not spreads) or (sorted(spreads)[len(spreads) // 2] >= eff.get("colorSpread_drop_max", -0.02))
        # each gate passes per pair; the arm needs the share of pairs the criterion asks for
        share = fid.get("pairs_passing_required", 0.8)
        def passes(values, ok):
            if not values:
                return True
            return sum(1 for v in values if ok(v)) / len(values) >= share
        fidelity_ok = (passes(drops, lambda v: v <= fid.get("ssimStill_drop_max", 0.05))
                       and passes(structs, lambda v: v >= fid.get("structCorr_min", 0.9))
                       and passes(hfs, lambda v: fid.get("hfFlat_ratio_min", 0.85) <= v <= fid.get("hfFlat_ratio_max", 1.2))
                       and (not cuts or max(cuts) <= fid.get("cutTiming_max_s", 0.1)))
        enough = len(spreads) >= eff.get("seeds_total", 5)
        effect_ok = effect_hits >= eff.get("seeds_meeting", 4) and cast_ok
        if not enough:
            verdict = "need %d more seed(s)" % (eff.get("seeds_total", 5) - len(spreads))
        else:
            verdict = ("keep" if effect_ok and fidelity_ok else
                       "lower strength" if effect_ok else "change axis")
        med = lambda xs: (sorted(xs)[len(xs) // 2] if xs else None)
        print("%-8s %+6.2f %5.2f %-10s %3d %+7.1f%% %+7.1f%% %9s %9s %6s %6s %7s %7s  %s" % (
            axis, strength or 0, start or 0, recipe, len(items),
            100 * (med(gains) or 0), 100 * (med(spreads) or 0),
            "%.3f" % max(drops) if drops else "-",
            "%.3f" % min(structs) if structs else "-",
            "%.2f" % min(hfs) if hfs else "-",
            "%.2f" % max(hfs) if hfs else "-",
            "%.3f" % max(cuts) if cuts else "-",
            "%d/%d" % (effect_hits, len(spreads)), verdict))


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", default=[], help="pair dir (repeatable) or a glob")
    ap.add_argument("--still", default=None)
    ap.add_argument("--cuts", default=None, help="comma separated seconds")
    ap.add_argument("--cost-per-hour", type=float, default=float(os.environ.get("HAL_GPU_HOURLY_USD", 0) or 0))
    ap.add_argument("--jsonl", default=os.path.expanduser("~/.hal/helm-bench/bench.jsonl"))
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--summary", action="store_true", help="groupby the jsonl and apply bench/criteria.json")
    ap.add_argument("--criteria", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "bench", "criteria.json"))
    args = ap.parse_args(argv)

    if args.summary:
        summarize(args.jsonl, args.criteria)
        return 0
    dirs = []
    for pattern in args.pair:
        hit = sorted(glob.glob(os.path.expanduser(pattern)))
        dirs.extend([h for h in hit if os.path.isdir(h)] or ([os.path.expanduser(pattern)]
                    if os.path.isdir(os.path.expanduser(pattern)) else []))
    if not dirs:
        print("no pair dirs", file=sys.stderr)
        return 2
    cuts = [float(x) for x in args.cuts.split(",")] if args.cuts else None

    rows = []
    for d in dirs:
        rows.extend(rows_for_pair(d, still=args.still, cuts=cuts, cost_per_hour=args.cost_per_hour))
    os.makedirs(os.path.dirname(args.jsonl), exist_ok=True)
    seen = set()
    if os.path.exists(args.jsonl):
        for line in open(args.jsonl):
            try:
                r = json.loads(line)
            except Exception:
                continue
            seen.add((r.get("pair"), r.get("armId")))
    added = 0
    with open(args.jsonl, "a") as f:
        for r in rows:
            if (r.get("pair"), r.get("armId")) in seen:
                continue
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            added += 1
    if args.print or True:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False))
    print(f"# {added} new rows -> {args.jsonl}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
