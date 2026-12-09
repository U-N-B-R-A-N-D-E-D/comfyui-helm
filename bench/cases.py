"""Case definitions and workflow patching.

A case is data, not code. It names the model, prompts, seeds, conditions and the two variants (Helm and a
baseline/competitor), and the exact node/input pairs to patch. The runner never guesses a node id.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .manifest import BENCH, sha256_file, sha256_json

CASE_DIR = BENCH / "cases"
WORKFLOW_DIR = BENCH / "workflows"
REQUIRED = ("id", "title", "model", "prompts", "seeds", "variants", "conditions", "metrics", "criteria")
PATCH_KEYS = ("prompt", "seed", "width", "height", "length", "filename_prefix")


def load_cases(directory: str | Path = CASE_DIR) -> list[dict]:
    paths = sorted(Path(directory).glob("*.json"))
    if not paths:
        raise ValueError(f"no cases in {directory}")
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def load_case(case_id: str, directory: str | Path = CASE_DIR) -> dict:
    for case in load_cases(directory):
        if case["id"] == case_id:
            return case
    raise KeyError(f"unknown case: {case_id}")


def load_criteria(path: str | Path = BENCH / "criteria.json") -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def criteria_sha(criteria: dict) -> str:
    """Hash the criteria without their own digest, so freezing is stable and edits are visible."""
    copy_criteria = copy.deepcopy(criteria)
    copy_criteria["sha256"] = None
    return sha256_json(copy_criteria)


def validate_case(case: dict, criteria: dict) -> list[str]:
    errors = []
    for key in REQUIRED:
        if key not in case:
            errors.append(f"missing key: {key}")
    if errors:
        return errors
    if case["criteria"] not in criteria.get("experiments", {}):
        errors.append(f"criteria experiment not found: {case['criteria']}")
    prompt_ids = [p.get("id") for p in case["prompts"]]
    if len(prompt_ids) != len(set(prompt_ids)):
        errors.append("prompt ids are not unique")
    if not case["seeds"]:
        errors.append("no seeds")
    variants = case["variants"]
    for name in ("helm", "dials"):
        if name not in variants:
            errors.append(f"missing variant: {name}")
            continue
        variant = variants[name]
        wf = Path(variant.get("workflow", ""))
        if not wf.is_file():
            errors.append(f"{name} workflow not found: {wf}")
        patch = variant.get("patch") or {}
        for key in PATCH_KEYS:
            if key not in patch:
                errors.append(f"{name} patch missing {key}")
        if name == "helm" and "amount" not in patch:
            errors.append("helm patch missing amount")
        if name == "dials" and "strength" not in patch:
            errors.append("dials patch missing strength")
    condition_ids = [c.get("id") for c in case["conditions"]]
    if len(condition_ids) != len(set(condition_ids)):
        errors.append("condition ids are not unique")
    for condition in case["conditions"]:
        if condition.get("variant") not in variants:
            errors.append(f"condition {condition.get('id')} has unknown variant")
        if condition.get("role") not in ("baseline", "dose"):
            errors.append(f"condition {condition.get('id')} needs role baseline|dose")
    profiles = case.get("profiles") or {}
    for name, profile in profiles.items():
        for cid in _condition_ids(profile):
            if cid not in condition_ids:
                errors.append(f"profile {name} references unknown condition {cid}")
    return errors


def _condition_ids(profile: dict) -> list[str]:
    value = profile.get("conditions", "all")
    return [] if value == "all" else list(value)


def resolve_profile(case: dict, profile_name: str = "pilot") -> dict:
    profiles = case.get("profiles") or {}
    if profile_name not in profiles:
        raise KeyError(f"case {case['id']} has no profile {profile_name}")
    profile = profiles[profile_name]
    prompts = [p for p in case["prompts"] if p["id"] in profile.get("prompts", [p["id"] for p in case["prompts"]])]
    seeds = [s for s in case["seeds"] if s in profile.get("seeds", case["seeds"])]
    conditions = case["conditions"]
    if profile.get("conditions") not in (None, "all"):
        wanted = set(profile["conditions"])
        conditions = [c for c in conditions if c["id"] in wanted]
    return {"prompts": prompts, "seeds": seeds, "conditions": conditions}


def case_sha(case: dict) -> str:
    return sha256_json(case)


def workflow_hashes(case: dict) -> dict[str, str | None]:
    return {name: sha256_file((BENCH.parent / v["workflow"]).resolve()) for name, v in case["variants"].items()}


def build_workflow(case: dict, condition: dict, prompt: dict, seed: int, run_id: str) -> tuple[dict, str]:
    variant_name = condition["variant"]
    variant = case["variants"][variant_name]
    path = (BENCH.parent / variant["workflow"]).resolve()
    workflow = json.loads(path.read_text(encoding="utf-8"))
    values = {
        "prompt": prompt["text"],
        "seed": int(seed),
        "width": int(case["resolution"][0]),
        "height": int(case["resolution"][1]),
        "length": int(case["frames"]),
        "filename_prefix": f"bench/{run_id}/{condition['id']}_{prompt['id']}_s{seed}",
    }
    if variant_name == "helm":
        values["amount"] = float(condition["amount"])
        values["axis"] = condition.get("axis", "mood")
    elif variant_name == "dials":
        values["strength"] = float(condition["dials_strength"])
        values["dial"] = condition.get("dial", "dials/h3_evil_sinister.safetensors")
    else:
        raise ValueError(f"unknown variant: {variant_name}")
    _patch(workflow, variant["patch"], values)
    return workflow, variant_name


def _patch(workflow: dict, patch: dict, values: dict) -> None:
    for key, target in patch.items():
        if key not in values:
            continue
        if not isinstance(target, list) or len(target) != 2:
            raise ValueError(f"patch {key} must be [node_id, input_name]")
        node_id, input_name = str(target[0]), str(target[1])
        if node_id not in workflow:
            raise KeyError(f"patch {key}: node {node_id} not in workflow")
        inputs = workflow[node_id].setdefault("inputs", {})
        if input_name not in inputs:
            raise KeyError(f"patch {key}: input {input_name} not in node {node_id}")
        inputs[input_name] = copy.deepcopy(values[key])


def plan(case: dict, profile_name: str) -> dict:
    resolved = resolve_profile(case, profile_name)
    return {
        "case": case["id"],
        "profile": profile_name,
        "prompts": [p["id"] for p in resolved["prompts"]],
        "seeds": resolved["seeds"],
        "conditions": [c["id"] for c in resolved["conditions"]],
        "videos": len(resolved["prompts"]) * len(resolved["seeds"]) * len(resolved["conditions"]),
        "variants": sorted(case["variants"]),
        "metrics": case["metrics"],
        "criteria": case["criteria"],
    }
