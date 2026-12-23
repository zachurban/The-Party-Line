"""Cellmate must never reach the network at runtime."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from cellmate.stt import local_whisper_dir

ROOT = Path(__file__).resolve().parent.parent


def _run(code: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "TRANSFORMERS_"))}
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True,
                          text=True, check=True).stdout.strip()


def test_importing_cellmate_turns_on_offline_mode_before_model_libraries():
    out = _run("import cellmate, os; e = os.environ; "
               "print(e['HF_HUB_OFFLINE'], e['TRANSFORMERS_OFFLINE'], e['ORT_DISABLE_TELEMETRY'])")
    assert out == "1 1 1"


def test_huggingface_hub_sees_offline_mode_when_imported_after_cellmate():
    pytest.importorskip("huggingface_hub")
    out = _run("import cellmate.stt; import huggingface_hub.constants as c; print(c.HF_HUB_OFFLINE)")
    assert out == "True"


def _fake_snapshot(cache: Path, repo: str, rev: str) -> Path:
    snap = cache / repo / "snapshots" / rev
    snap.mkdir(parents=True)
    (snap / "model.bin").write_bytes(b"")
    (cache / repo / "refs").mkdir()
    (cache / repo / "refs" / "main").write_text(rev)
    return snap


def test_size_name_resolves_to_local_snapshot(tmp_path):
    snap = _fake_snapshot(tmp_path, "models--Systran--faster-whisper-base.en", "abc123")
    assert local_whisper_dir("base.en", tmp_path) == snap


def test_distil_name_resolves(tmp_path):
    snap = _fake_snapshot(tmp_path, "models--Systran--faster-distil-whisper-small.en", "def456")
    assert local_whisper_dir("distil-small.en", tmp_path) == snap


def test_folder_path_is_used_as_is(tmp_path):
    (tmp_path / "model.bin").write_bytes(b"")
    assert local_whisper_dir(str(tmp_path), tmp_path / "unused") == tmp_path


def test_missing_model_is_an_error_not_a_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_models.sh"):
        local_whisper_dir("base.en", tmp_path)


def test_make_stt_loads_whisper_from_a_folder_offline(tmp_path, monkeypatch):
    import types

    from cellmate.config import Config
    from cellmate.stt import make_stt

    snap = _fake_snapshot(tmp_path / "models" / "whisper", "models--Systran--faster-whisper-base.en", "r1")
    seen = {}

    class FakeModel:
        def __init__(self, model, **kw):
            seen["model"], seen["kw"] = model, kw

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    cfg = Config()
    cfg.base_dir = tmp_path
    cfg.stt.model = "base.en"
    make_stt(cfg)
    assert Path(seen["model"]) == snap
    assert seen["kw"]["local_files_only"] is True
