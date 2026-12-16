"""M0 benchmark CLI.

No GPU:
    python -m bench.run plan --profile pilot
    python -m bench.run synthetic --profile pilot
    python -m bench.run score bench/runs/<run>
    python -m bench.run report bench/runs/<run>
    python -m bench.run freeze

GPU, later:
    python -m bench.run execute --profile pilot --comfy-url http://127.0.0.1:8188

The synthetic command is a plumbing test. It never claims a visual result.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from .cases import (build_workflow, case_sha, criteria_sha, load_case, load_cases, load_criteria, plan,
                    resolve_profile, validate_case, workflow_hashes)
from .fixtures import write_synthetic_clip
from .manifest import Manifest, new_run_dir
from .report import report_run, score_run

ROOT = Path(__file__).resolve().parents[1]


class ComfyClient:
    def __init__(self, base_url: str, timeout: float = 1800.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.client_id = str(uuid.uuid4())

    def queue(self, workflow: dict) -> str:
        data = json.dumps({"prompt": workflow, "client_id": self.client_id}).encode("utf-8")
        req = urllib.request.Request(f"{self.base_url}/prompt", data=data,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        if "prompt_id" not in body:
            raise RuntimeError(f"ComfyUI did not return a prompt_id: {body}")
        return body["prompt_id"]

    def wait(self, prompt_id: str) -> dict:
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            with urllib.request.urlopen(f"{self.base_url}/history/{prompt_id}", timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            entry = body.get(prompt_id)
            if entry:
                status = entry.get("status") or {}
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI job failed: {status}")
                if status.get("completed") or status.get("status_str") == "success":
                    return entry
            time.sleep(2.0)
        raise TimeoutError(f"job {prompt_id} did not finish in {self.timeout}s")

    def download(self, item: dict, destination: Path) -> Path:
        query = urllib.parse.urlencode({
            "filename": item["filename"],
            "subfolder": item.get("subfolder", ""),
            "type": item.get("type", "output"),
        })
        with urllib.request.urlopen(f"{self.base_url}/view?{query}", timeout=300) as resp:
            data = resp.read()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        return destination


def _criteria_for_case(case: dict, criteria: dict) -> dict:
    return criteria["experiments"][case["criteria"]]


def _new_manifest(case: dict, profile: str, criteria: dict, *, status: str, dry_run: bool,
                  synthetic: bool) -> Manifest:
    experiment = _criteria_for_case(case, criteria)
    manifest = Manifest(
        run_id="",
        case_id=case["id"],
        profile=profile,
        status=status,
        dry_run=dry_run,
        synthetic=synthetic,
        criteria_version=criteria.get("version"),
        criteria_sha256=criteria_sha(criteria),
        case_sha256=case_sha(case),
        workflow_sha256=workflow_hashes(case),
        model=case.get("model"),
        criteria=experiment,
        notes=list(case.get("notes") or []),
    )
    return manifest


def cmd_plan(args) -> int:
    criteria = load_criteria()
    cases = _cases(args)
    for case in cases:
        errors = validate_case(case, criteria)
        if errors:
            print(f"{case.get('id')}: INVALID")
            for error in errors:
                print(f"  - {error}")
            return 1
        p = plan(case, args.profile)
        print(f"\n{case['id']} · {case['title']}")
        print(f"  profile: {p['profile']} · videos: {p['videos']}")
        print(f"  prompts: {', '.join(p['prompts'])}")
        print(f"  seeds: {p['seeds']}")
        print(f"  conditions: {', '.join(p['conditions'])}")
        print(f"  criteria: {p['criteria']} · status: {criteria.get('status')}")
        print(f"  workflows: {', '.join(f'{k}={v}' for k, v in manifest_workflows(case).items())}")
    return 0


def manifest_workflows(case: dict) -> dict:
    return {name: v["workflow"] for name, v in case["variants"].items()}


def cmd_synthetic(args) -> int:
    criteria = load_criteria()
    cases = _cases(args)
    for case in cases:
        errors = validate_case(case, criteria)
        if errors:
            print(f"{case['id']}: INVALID")
            for error in errors:
                print(f"  - {error}")
            return 1
        run_dir = new_run_dir("synthetic")
        manifest = _new_manifest(case, args.profile, criteria, status="synthetic", dry_run=False, synthetic=True)
        manifest.run_id = run_dir.name
        resolved = resolve_profile(case, args.profile)
        for prompt in resolved["prompts"]:
            for seed in resolved["seeds"]:
                for condition in resolved["conditions"]:
                    out_dir = run_dir / "outputs" / condition["id"] / f"{prompt['id']}_s{seed}"
                    amount = float(condition.get("amount", 0.0)) if condition["variant"] == "helm" \
                        else max(0.0, float(condition.get("dials_strength", 0.0)) / 2.0)
                    write_synthetic_clip(out_dir, amount=amount, seed=seed + _seed_offset(condition))
                    manifest.outputs.append({
                        "condition_id": condition["id"],
                        "label": condition["label"],
                        "variant": condition["variant"],
                        "role": condition["role"],
                        "dose": condition.get("amount") if condition["variant"] == "helm" else condition.get("dials_strength"),
                        "prompt_id": prompt["id"],
                        "seed": int(seed),
                        "path": str(out_dir),
                    })
        manifest.write(run_dir)
        score_run(run_dir)
        summary = report_run(run_dir)
        print(f"synthetic: {run_dir}")
        print(f"  report: {run_dir / 'report.md'}")
        print(f"  criteria: {summary['criteria_pass']}")
    return 0


def _seed_offset(condition: dict) -> int:
    return 1 if condition["variant"] == "dials" else 0


def cmd_execute(args) -> int:
    criteria = load_criteria()
    if criteria.get("status") != "frozen" and not args.allow_proposed:
        print("criteria are not frozen. Review them, then run `python -m bench.run freeze` "
              "or pass --allow-proposed for a pilot.")
        return 2
    if criteria.get("sha256") and criteria.get("sha256") != criteria_sha(criteria) and not args.allow_proposed:
        print("criteria changed after freeze; refusing to run. Re-freeze deliberately.")
        return 2
    cases = _cases(args)
    for case in cases:
        errors = validate_case(case, criteria)
        if errors:
            print(f"{case['id']}: INVALID")
            for error in errors:
                print(f"  - {error}")
            return 1
        run_dir = new_run_dir("run")
        manifest = _new_manifest(case, args.profile, criteria, status="running", dry_run=False, synthetic=False)
        manifest.run_id = run_dir.name
        resolved = resolve_profile(case, args.profile)
        client = ComfyClient(args.comfy_url, timeout=args.timeout)
        for prompt in resolved["prompts"]:
            for seed in resolved["seeds"]:
                for condition in resolved["conditions"]:
                    workflow, variant = build_workflow(case, condition, prompt, seed, run_dir.name)
                    prompt_id = client.queue(workflow)
                    entry = client.wait(prompt_id)
                    items = _output_items(entry)
                    if not items:
                        raise RuntimeError(f"no output items for {condition['id']} {prompt['id']} s{seed}")
                    out_dir = run_dir / "outputs" / condition["id"] / f"{prompt['id']}_s{seed}"
                    saved = [client.download(item, out_dir / item["filename"]) for item in items]
                    manifest.outputs.append({
                        "condition_id": condition["id"],
                        "label": condition["label"],
                        "variant": variant,
                        "role": condition["role"],
                        "dose": condition.get("amount") if variant == "helm" else condition.get("dials_strength"),
                        "prompt_id": prompt["id"],
                        "seed": int(seed),
                        "path": str(saved[0]),
                        "files": [str(p) for p in saved],
                        "prompt_id_comfy": prompt_id,
                    })
                    print(f"{case['id']} {condition['id']} {prompt['id']} s{seed}: {saved[0].name}")
        manifest.status = "completed"
        manifest.write(run_dir)
        score_run(run_dir)
        summary = report_run(run_dir)
        print(f"run: {run_dir}")
        print(f"report: {run_dir / 'report.md'}")
        print(f"decision: {summary['decision']}")
    return 0


def _output_items(entry: dict) -> list[dict]:
    items = []
    for node in (entry.get("outputs") or {}).values():
        for key in ("images", "gifs", "videos", "audio"):
            for item in node.get(key) or []:
                if isinstance(item, dict) and item.get("filename"):
                    items.append(item)
    return items


def cmd_score(args) -> int:
    result = score_run(args.run_dir)
    print(f"scored {len(result['scored'])} clips -> {Path(args.run_dir) / 'metrics.json'}")
    return 0


def cmd_report(args) -> int:
    summary = report_run(args.run_dir)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def cmd_freeze(args) -> int:
    from datetime import datetime, timezone

    criteria = load_criteria(args.criteria)
    criteria["status"] = "frozen"
    criteria["frozen_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    criteria["sha256"] = criteria_sha(criteria)
    Path(args.criteria).write_text(json.dumps(criteria, indent=2) + "\n", encoding="utf-8")
    (Path(args.criteria).parent / "criteria.lock.json").write_text(
        json.dumps({"version": criteria["version"], "frozen_at": criteria["frozen_at"],
                    "sha256": criteria["sha256"]}, indent=2) + "\n", encoding="utf-8")
    print(f"frozen {criteria['version']} at {criteria['frozen_at']} sha256={criteria['sha256']}")
    return 0


def _cases(args) -> list[dict]:
    return [load_case(args.case)] if args.case else load_cases()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_plan = sub.add_parser("plan", help="validate cases and print the dry-run plan")
    p_plan.add_argument("--case")
    p_plan.add_argument("--profile", default="pilot", choices=["pilot", "full"])
    p_plan.set_defaults(func=cmd_plan)

    p_syn = sub.add_parser("synthetic", help="run the whole pipeline on generated frames (no GPU)")
    p_syn.add_argument("--case")
    p_syn.add_argument("--profile", default="pilot", choices=["pilot", "full"])
    p_syn.set_defaults(func=cmd_synthetic)

    p_exec = sub.add_parser("execute", help="run the case against a ComfyUI API (GPU)")
    p_exec.add_argument("--case")
    p_exec.add_argument("--profile", default="pilot", choices=["pilot", "full"])
    p_exec.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    p_exec.add_argument("--timeout", type=float, default=1800.0)
    p_exec.add_argument("--allow-proposed", action="store_true")
    p_exec.set_defaults(func=cmd_execute)

    p_score = sub.add_parser("score", help="score an existing run directory")
    p_score.add_argument("run_dir")
    p_score.set_defaults(func=cmd_score)

    p_report = sub.add_parser("report", help="write report.md and summary.json for a run")
    p_report.add_argument("run_dir")
    p_report.set_defaults(func=cmd_report)

    p_freeze = sub.add_parser("freeze", help="freeze criteria before a real run")
    p_freeze.add_argument("--criteria", default=str(ROOT / "bench" / "criteria.json"))
    p_freeze.set_defaults(func=cmd_freeze)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
