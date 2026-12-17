"""Contract v3: `safe_max` is a band measured at a window (`safe_max_at`), and the node says so.

`safe_max_at = {strength, start_percent, end_percent, steps, block, model, recipe, n, measured}` is
optional metadata on the axis header (sidecar JSON or the safetensors header). It answers the two
questions the 2026-12 production finding left open:

  - a scalar `safe_max` cannot be read without the window it was measured at (mood -0.20 holds at
    start 0.40 and invents texture at start 0.00), so applying outside that window warns;
  - a consumer must not have to guess the sign: `polarity.positive` / `polarity.negative` record
    what +strength / -strength mean for that axis.

These tests are CPU-only and use the same fake model as tests/test_nodes.py.
"""
import json
import os

import torch

import conftest


def _fake_model():
    return conftest.fake_model(conftest.make_dit(dim=8, n=6))


def _windowed_axis(helm, name="win", start=0.4):
    helm.nodes._save_axis(name, torch.ones(8), {
        "kind": "axis", "dim": 8, "block": 0, "safe_max": 0.3,
        "safe_max_at": {"strength": -0.2, "start_percent": start, "end_percent": 1.0,
                        "steps": 8, "block": 0, "model": "MiniMaxH3Model", "n": 5},
    })


def test_apply_warns_when_start_percent_differs_from_safe_max_at(helm, capsys):
    _windowed_axis(helm)
    helm.nodes.HelmApply().run(_fake_model(), "win", 0, -0.2, start_percent=0.0)
    out = capsys.readouterr().out
    assert "calibrated at start_percent=0.40" in out
    assert "not transferable" in out


def test_apply_does_not_warn_at_the_calibrated_window(helm, capsys):
    _windowed_axis(helm)
    helm.nodes.HelmApply().run(_fake_model(), "win", 0, -0.2, start_percent=0.4)
    out = capsys.readouterr().out
    assert "calibrated at start_percent" not in out


def test_dial_warns_when_safe_max_at_is_missing(helm, capsys):
    helm.nodes._save_axis("legacy", torch.ones(8), {"kind": "axis", "dim": 8, "block": 0, "safe_max": 0.3})
    helm.nodes.HelmApply().run(_fake_model(), "legacy", 0, 0.1, dial=0.5)
    out = capsys.readouterr().out
    assert "no safe_max_at" in out
    assert "not a window-verified band" in out


def test_safe_max_at_round_trips_through_the_safetensors_header(helm):
    _windowed_axis(helm)
    path = os.path.join(helm.steer, "win.safetensors")
    meta = helm.nodes._load_axis_meta(path)
    assert meta["safe_max_at"]["start_percent"] == 0.4
    assert meta["safe_max_at"]["steps"] == 8


def test_polarity_round_trips_through_the_safetensors_header(helm):
    helm.nodes._save_axis("pol", torch.ones(8), {
        "kind": "axis", "dim": 8, "block": 0,
        "polarity": {"positive": "muted/desaturated", "negative": "saturated"},
    })
    meta = helm.nodes._load_axis_meta(os.path.join(helm.steer, "pol.safetensors"))
    assert meta["polarity"] == {"positive": "muted/desaturated", "negative": "saturated"}


def test_saved_metadata_defaults_to_helm_version_3(helm):
    helm.nodes._save_axis("v3", torch.ones(8), {"kind": "axis", "dim": 8, "block": 0})
    meta = helm.nodes._load_axis_meta(os.path.join(helm.steer, "v3.safetensors"))
    assert str(meta["helm_version"]) == "3"


def test_shipped_mood_axis_records_its_calibration_window_and_polarity(helm):
    root = os.path.dirname(os.path.realpath(helm.nodes.__file__))
    meta = json.load(open(os.path.join(root, "example_axes", "mood.json"), encoding="utf-8"))
    assert meta["safe_max_at"]["start_percent"] == 0.4
    assert meta["safe_max_at"]["steps"] == 8
    assert meta["safe_max_at"]["n"] == 5
    assert meta["polarity"] == {"positive": "muted/desaturated", "negative": "saturated"}
    assert meta["helm_version"] == 3


def test_shipped_density_axis_records_its_polarity(helm):
    root = os.path.dirname(os.path.realpath(helm.nodes.__file__))
    meta = json.load(open(os.path.join(root, "example_axes", "density.json"), encoding="utf-8"))
    assert meta["polarity"]["positive"].startswith("emptier")
    assert meta["polarity"]["negative"] == "more packed"


def test_shipped_mood_safetensors_header_carries_safe_max_at(helm):
    """The sidecar and the binary header must say the same thing: a consumer that parses
    __metadata__ directly must also see safe_max_at/polarity, not just the .json reader."""
    root = os.path.dirname(os.path.realpath(helm.nodes.__file__))
    meta = helm.nodes._load_axis_meta(os.path.join(root, "example_axes", "mood.safetensors"))
    assert meta["safe_max_at"]["start_percent"] == 0.4
    assert meta["polarity"]["positive"] == "muted/desaturated"
    assert str(meta["helm_version"]) == "3"


def test_shipped_density_safetensors_header_carries_polarity(helm):
    root = os.path.dirname(os.path.realpath(helm.nodes.__file__))
    meta = helm.nodes._load_axis_meta(os.path.join(root, "example_axes", "density.safetensors"))
    assert meta["polarity"]["negative"] == "more packed"
    assert str(meta["helm_version"]) == "3"
