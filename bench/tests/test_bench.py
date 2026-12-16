"""No-GPU tests for the M0 harness.

Run with:
    python -m pytest bench/tests -q --confcutdir=bench/tests

The repository's main test suite needs torch; this suite deliberately does not.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.cases import build_workflow, case_sha, criteria_sha, load_case, load_cases, load_criteria, plan, resolve_profile, validate_case
from bench.fixtures import write_synthetic_clip
from bench.manifest import Manifest
from bench.metrics import load_frames, summarize
from bench.report import report_run, score_run


def test_cases_are_valid():
    criteria = load_criteria()
    cases = load_cases()
    assert cases
    for case in cases:
        assert validate_case(case, criteria) == []


def test_pilot_profile_is_smaller_than_full():
    case = load_case("h3_mood_helm_vs_dials")
    pilot = plan(case, "pilot")
    full = plan(case, "full")
    assert pilot["videos"] < full["videos"]
    assert pilot["videos"] == 6
    assert "helm_0.5" in pilot["conditions"]
    assert "dials_2.0" in pilot["conditions"]


def test_workflow_patch_sets_prompt_seed_and_dose():
    case = load_case("h3_mood_helm_vs_dials")
    prompt = case["prompts"][0]
    helm = next(c for c in case["conditions"] if c["id"] == "helm_0.5")
    workflow, variant = build_workflow(case, helm, prompt, 23, "run-test")
    assert variant == "helm"
    assert workflow["5"]["inputs"]["prompt"] == prompt["text"]
    assert workflow["6"]["inputs"]["noise_seed"] == 23
    assert workflow["15"]["inputs"]["amount"] == 0.5
    assert workflow["15"]["inputs"]["axis"] == "mood"
    assert "run-test" in workflow["14"]["inputs"]["filename_prefix"]

    dials = next(c for c in case["conditions"] if c["id"] == "dials_1.0")
    workflow, variant = build_workflow(case, dials, prompt, 11, "run-test")
    assert variant == "dials"
    assert workflow["3"]["inputs"]["strength"] == 1.0
    assert workflow["2"]["inputs"]["dial_name"].startswith("dials/")


def test_dials_workflow_names_the_expected_nodes():
    case = load_case("h3_mood_helm_vs_dials")
    data = json.loads((ROOT / case["variants"]["dials"]["workflow"]).read_text())
    classes = {node["class_type"] for node in data.values()}
    assert {"DialsLoadDial", "DialsApplyDial"} <= classes


def test_synthetic_clip_scores_and_changes(tmp_path):
    base = write_synthetic_clip(tmp_path / "base", amount=0.0, seed=11)
    dose = write_synthetic_clip(tmp_path / "dose", amount=1.0, seed=11)
    base_frames = load_frames(base)
    dose_frames = load_frames(dose)
    same = summarize(base_frames, base_frames)
    changed = summarize(dose_frames, base_frames)
    assert same["ssim"] == pytest.approx(1.0, abs=1e-6)
    assert same["mean_abs_diff"] == pytest.approx(0.0, abs=1e-6)
    assert changed["mean_abs_diff"] > 0.005
    assert changed["motion"] >= 0.0
    assert 0.0 <= changed["ssim"] <= 1.0


def test_run_scores_and_reports_without_gpu(tmp_path):
    case = load_case("h3_mood_helm_vs_dials")
    criteria = load_criteria()
    experiment = criteria["experiments"][case["criteria"]]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    outputs = []
    for variant, baseline_id, doses in (
        ("helm", "helm_0", [("helm_0.5", 0.5), ("helm_1.0", 1.0)]),
        ("dials", "dials_0", [("dials_1.0", 1.0)]),
    ):
        for cid, dose in [(baseline_id, 0.0)] + doses:
            path = write_synthetic_clip(run_dir / "outputs" / cid, amount=dose, seed=11)
            outputs.append({
                "condition_id": cid,
                "label": cid,
                "variant": variant,
                "role": "baseline" if cid == baseline_id else "dose",
                "dose": dose,
                "prompt_id": "corridor",
                "seed": 11,
                "path": str(path),
            })
    manifest = Manifest(
        run_id="test-run", case_id=case["id"], profile="pilot", status="synthetic",
        dry_run=False, synthetic=True, criteria_version=criteria["version"],
        criteria_sha256=criteria_sha(criteria), case_sha256=case_sha(case),
        model=case["model"], criteria=experiment, outputs=outputs,
    )
    manifest.write(run_dir)
    scored = score_run(run_dir)
    assert len(scored["scored"]) == 5
    assert any(row.get("flicker_ratio", 0) > 1.0 for row in scored["scored"])
    summary = report_run(run_dir)
    assert summary["criteria_pass"]["status"] == "not_applicable"
    assert (run_dir / "report.md").is_file()
    assert (run_dir / "summary.json").is_file()
    assert (run_dir / "contact_sheet.jpg").is_file()


def test_criteria_freeze_is_stable(tmp_path):
    from bench.run import cmd_freeze

    criteria_path = tmp_path / "criteria.json"
    criteria = load_criteria()
    criteria_path.write_text(json.dumps(criteria), encoding="utf-8")
    assert cmd_freeze(type("Args", (), {"criteria": str(criteria_path)})()) == 0
    frozen = json.loads(criteria_path.read_text())
    assert frozen["status"] == "frozen"
    assert frozen["sha256"] == criteria_sha(frozen)
    assert (tmp_path / "criteria.lock.json").is_file()


def test_comfyignore_excludes_bench():
    ignore = (ROOT / ".comfyignore").read_text()
    assert "bench/" in ignore
