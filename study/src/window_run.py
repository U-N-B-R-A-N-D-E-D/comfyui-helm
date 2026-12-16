#!/usr/bin/env python3
"""Study 02 runner — render the step-window grid against a ComfyUI HTTP API.

Reads `study/data/window-lead-plan.json` (frozen: 14 candidate axes x 3 push strengths at
`start_percent = 0.6`, seed 11) and emits the same Z-Image Turbo graph Study 01 used, with only
`HelmApply.start_percent` changed. One row per render in `<out>/renders.jsonl`, plus the PNGs
under `<out>/images/`.

Usage:
  python study/src/window_run.py --comfy http://127.0.0.1:8189 --out study/runs/window-060
  python study/src/window_run.py --only z_bw_film_stock --limit 1 ...
  python study/src/window_run.py --baseline z_bw_film_stock ...   # determinism check
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import time
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_PLAN = ROOT / "study/data/window-lead-plan.json"
DEFAULT_PROMPTS = pathlib.Path.home() / "HAL/integrations/comfyui-steer-h3/axes"

UNET = "z_image_turbo_bf16.safetensors"
CLIP = "qwen_3_4b.safetensors"
VAE = "ae.safetensors"
SEED = 11
STEPS = 8


def _get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


def _post(url, payload, timeout=120):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def load_prompts(candidates_dir: pathlib.Path) -> dict:
    out = {}
    for p in sorted(candidates_dir.glob("candidates.*.json")):
        d = json.loads(p.read_text())
        items = d if isinstance(d, list) else d.get("candidates", [])
        for it in items:
            a = it.get("axis_name")
            if a and it.get("pos") and it.get("neg"):
                out["z_" + a] = (it["pos"], it["neg"])
    return out


def base_graph(prefix: str, pos: str) -> dict:
    """The Study 01 Z-Image Turbo graph (same node ids and inputs as build_evolution_batch.py)."""
    return {
        "30": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP, "type": "lumina2", "device": "default"}},
        "29": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "28": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
        "11": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["28", 0], "shift": 3.0}},
        "13": {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "27": {"class_type": "CLIPTextEncode", "inputs": {"text": pos, "clip": ["30", 0]}},
        "33": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["27", 0]}},
        "3": {"class_type": "KSampler", "inputs": {
            "seed": SEED, "steps": STEPS, "cfg": 1.0,
            "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1.0,
            "model": ["11", 0], "positive": ["27", 0], "negative": ["33", 0],
            "latent_image": ["13", 0]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["29", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": ["8", 0]}},
    }


def with_helm(g: dict, axis: str, strength: float, start_percent: float, mode: str = "push") -> dict:
    g = json.loads(json.dumps(g))
    g["1000"] = {"class_type": "HelmApply", "inputs": {
        "model": ["11", 0], "axis": axis, "block": -1, "strength": strength,
        "mode": mode, "dial": 0.0, "cond_only": False,
        "start_percent": start_percent, "end_percent": 1.0}}
    g["3"]["inputs"]["model"] = ["1000", 0]
    return g


def graph_sha256(g: dict) -> str:
    return hashlib.sha256(json.dumps(g, sort_keys=True).encode()).hexdigest()


def wait_for(comfy: str, prompt_id: str, timeout_s: float = 1800, poll_s: float = 2.0):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        raw = _get(f"{comfy}/history/{urllib.parse.quote(prompt_id)}", timeout=30)
        hist = json.loads(raw)
        if prompt_id in hist:
            h = hist[prompt_id]
            status = (h.get("status") or {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"prompt {prompt_id} failed: {json.dumps(status)[:400]}")
            outs = h.get("outputs") or {}
            imgs = []
            for node_out in outs.values():
                for im in node_out.get("images", []):
                    if im.get("type") == "output":
                        imgs.append(im)
            if imgs:
                return imgs, time.time() - t0
        time.sleep(poll_s)
    raise TimeoutError(f"prompt {prompt_id} did not finish in {timeout_s}s")


def fetch_image(comfy: str, im: dict, dest: pathlib.Path) -> str:
    q = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im.get("subfolder", ""), "type": im["type"]})
    data = _get(f"{comfy}/view?{q}", timeout=120)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def submit(comfy: str, graph: dict) -> str:
    r = _post(f"{comfy}/prompt", {"prompt": graph, "client_id": "helm-study-02"})
    if "prompt_id" not in r:
        raise RuntimeError(f"submit rejected: {json.dumps(r)[:500]}")
    return r["prompt_id"]


def run_one(comfy: str, graph: dict, out_dir: pathlib.Path, name: str, row: dict, fields: dict):
    prompt_id = submit(comfy, graph)
    imgs, seconds = wait_for(comfy, prompt_id)
    im = imgs[0]
    dest = out_dir / "images" / f"{name}.png"
    sha = fetch_image(comfy, im, dest)
    rec = {**row, **fields, "prompt_id": prompt_id, "seconds": round(seconds, 1),
           "sha256": sha, "png": str(dest), "graph_sha256": graph_sha256(graph)}
    with (out_dir / "renders.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"  ok {name}  {seconds:.0f}s  {sha[:12]}")
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--comfy", default="http://127.0.0.1:8189")
    ap.add_argument("--plan", default=str(DEFAULT_PLAN))
    ap.add_argument("--prompts", default=str(DEFAULT_PROMPTS))
    ap.add_argument("--out", default=str(ROOT / "study/runs/window-060"))
    ap.add_argument("--only", default=None, help="single axis to run (smoke)")
    ap.add_argument("--limit", type=int, default=None, help="limit number of renders (smoke)")
    ap.add_argument("--baseline", default=None, help="render the unsteered baseline for this axis")
    ap.add_argument("--start", type=float, default=None, help="override start_percent (default plan)")
    args = ap.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(pathlib.Path(args.prompts))
    plan = json.loads(pathlib.Path(args.plan).read_text())

    jobs = []
    if args.baseline:
        axis = args.baseline
        jobs.append({"kind": "baseline", "axis": axis})
    else:
        for row in plan["plan"]:
            if args.only and row["axis"] != args.only:
                continue
            for s in row["strengths"]:
                jobs.append({"kind": "helm", "axis": row["axis"], "strength": s,
                             "start_percent": row["start_percent"] if args.start is None else args.start,
                             "mode": row["mode"], "seed": row["seed"]})
        if args.limit:
            jobs = jobs[: args.limit]

    print(f"{len(jobs)} render(s) -> {out}")
    for j in jobs:
        axis = j["axis"]
        pos, neg = prompts[axis]
        if j["kind"] == "baseline":
            g = base_graph(f"helm02/{axis}_base", pos)
            name = f"{axis}_base"
            row = {"kind": "baseline", "axis": axis, "seed": SEED}
            run_one(args.comfy, g, out, name, row, {"strength": 0.0})
        else:
            g = base_graph(f"helm02/{axis}_{j['strength']}_win", pos)
            g = with_helm(g, axis, j["strength"], j["start_percent"], j.get("mode", "push"))
            tag = f"{axis}_push_{j['strength']}_win"
            row = {"kind": "helm", "axis": axis, "strength": j["strength"],
                   "start_percent": j["start_percent"], "mode": j.get("mode", "push"), "seed": j["seed"]}
            run_one(args.comfy, g, out, tag, row, {})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
