"""Helm/Lab axis export/import (base64) — the documented way to move an axis between sessions.

Export encodes the exact .safetensors bytes (validated) as base64 text you can save with any
text-output node; import decodes it back into user/steer/<axis>.safetensors after validating it.
"""
import base64
import os

import torch
import pytest

from safetensors.torch import save_file


def _saved_axis(helm, name="xfer_axis", dim=512, **extra):
    meta = {"kind": "axis", "dim": dim, "block": 20, "model": "MiniMaxH3Model",
            "module": "blocks", "norm": 3.5, "safe_max": 0.3, **extra}
    helm.nodes._save_axis(name, torch.ones(dim), meta)
    return os.path.join(helm.steer, name + ".safetensors")


def test_export_returns_exact_bytes_and_validates(helm):
    path = _saved_axis(helm)
    raw = open(path, "rb").read()
    b64, = helm.nodes.HelmExportAxis().run("xfer_axis")
    assert base64.b64decode(b64) == raw
    n, hdr, meta = helm.nodes._parse_axis_bytes(base64.b64decode(b64))
    assert hdr["axis"]["shape"] == [512]
    assert meta["kind"] == "axis" and meta["dim"] == 512 and meta["block"] == 20


def test_export_works_on_a_shipped_example_axis(helm):
    b64, = helm.nodes.HelmExportAxis().run("mood")
    raw = base64.b64decode(b64)
    _n, _hdr, meta = helm.nodes._parse_axis_bytes(raw)
    assert meta["kind"] == "axis" and meta["dim"] == 5376
    assert meta["safe_max_at"]["start_percent"] == 0.4
    assert meta["polarity"]["positive"] == "muted/desaturated"


def test_import_roundtrip_restores_tensor_meta_and_bytes(helm):
    path = _saved_axis(helm, "roundtrip_src", dim=256, safe_max_at={"start_percent": 0.4, "steps": 8})
    b64, = helm.nodes.HelmExportAxis().run("roundtrip_src")
    name, = helm.nodes.HelmImportAxis().run(b64, "roundtrip_dst")
    assert name == "roundtrip_dst"
    dst = os.path.join(helm.steer, "roundtrip_dst.safetensors")
    assert os.path.exists(dst)
    assert open(dst, "rb").read() == open(path, "rb").read()
    assert torch.equal(helm.nodes._load_axis(dst), helm.nodes._load_axis(path))
    meta = helm.nodes._read_meta("roundtrip_dst")
    assert meta["kind"] == "axis" and meta["dim"] == 256 and meta["block"] == 20
    assert meta["safe_max_at"]["start_percent"] == 0.4


def test_import_refuses_existing_axis_unless_overwrite(helm):
    _saved_axis(helm, "src_ow", dim=256)
    b64, = helm.nodes.HelmExportAxis().run("src_ow")
    _saved_axis(helm, "dst_ow", dim=256)
    with pytest.raises(ValueError, match="already exists"):
        helm.nodes.HelmImportAxis().run(b64, "dst_ow")
    assert helm.nodes.HelmImportAxis().run(b64, "dst_ow", overwrite=True) == ("dst_ow",)


def test_import_rejects_non_base64(helm):
    with pytest.raises(ValueError, match="not valid base64"):
        helm.nodes.HelmImportAxis().run("!!! not base64 !!!", "x")


def test_import_rejects_a_plain_safetensors_that_is_not_a_helm_axis(helm, tmp_path):
    p = str(tmp_path / "weights.safetensors")
    save_file({"w": torch.ones(300)}, p)
    b64 = base64.b64encode(open(p, "rb").read()).decode()
    with pytest.raises(ValueError, match="no 'axis' tensor"):
        helm.nodes.HelmImportAxis().run(b64, "x")


def test_import_rejects_a_unit_test_stub_dimension(helm):
    path = str(helm.steer) + "_stub.safetensors"
    save_file({"axis": torch.ones(6)}, path, metadata={"kind": "axis", "dim": "6"})
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    with pytest.raises(ValueError, match="test stub"):
        helm.nodes.HelmImportAxis().run(b64, "x")


def test_export_unknown_axis_raises(helm):
    with pytest.raises(FileNotFoundError):
        helm.nodes.HelmExportAxis().run("nope_does_not_exist")
