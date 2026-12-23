import json
import os

import pytest

from cellmate.memory import DATA_FILE, KEY_FILE, MAX_TOLD_JOKES, Memory, MemoryState


def test_roundtrip_is_encrypted(tmp_path):
    m = Memory(tmp_path / "var")
    m.add_session_summary("They talked about their sister Ana and a job interview.")
    m.add_profile_note("Prefers to be called Sam.")
    blob = (tmp_path / "var" / DATA_FILE).read_bytes()
    # ciphertext, not plaintext. Whole phrases, not "Ana"/"Sam": the file is base64 text, where any
    # 3-letter string turns up by chance (~1 run in 750).
    for phrase in (b"sister Ana", b"job interview", b"called Sam", b"They talked"):
        assert phrase not in blob
    m2 = Memory(tmp_path / "var")
    assert m2.state.sessions[-1]["summary"].startswith("They talked")
    assert "Prefers to be called Sam." in m2.state.profile


def test_permissions_private(tmp_path):
    Memory(tmp_path / "var")
    assert (os.stat(tmp_path / "var").st_mode & 0o077) == 0
    assert (os.stat(tmp_path / "var" / KEY_FILE).st_mode & 0o077) == 0


def test_wipe_destroys_and_restarts_clean(tmp_path):
    d = tmp_path / "var"
    m = Memory(d)
    m.add_session_summary("secret")
    m.record_call()
    old_key = (d / KEY_FILE).read_bytes()
    m.wipe()
    assert m.state.sessions == [] and m.is_first_call
    assert (d / KEY_FILE).read_bytes() != old_key
    assert not (d / DATA_FILE).exists()
    assert Memory(d).state.sessions == []


def test_mismatched_key_starts_clean(tmp_path):
    d = tmp_path / "var"
    Memory(d).add_session_summary("x")
    (d / KEY_FILE).unlink()
    assert Memory(d).state.sessions == []


def test_off_mode_writes_nothing(tmp_path):
    d = tmp_path / "var"
    m = Memory(d, mode="off")
    m.add_session_summary("x")
    m.record_call()
    assert not d.exists()


# ---- recently told jokes (ids only) ----------------------------------------

def test_told_jokes_persist_encrypted(tmp_path):
    d = tmp_path / "var"
    m = Memory(d)
    assert m.recent_jokes == []
    for i in range(1, 4):
        m.add_told_joke(f"j{i:03d}")
    assert m.recent_jokes == ["j001", "j002", "j003"]
    assert b"j001" not in (d / DATA_FILE).read_bytes()
    assert Memory(d).recent_jokes == ["j001", "j002", "j003"]


def test_told_jokes_capped_at_fifty(tmp_path):
    d = tmp_path / "var"
    m = Memory(d)
    for i in range(1, 121):
        m.add_told_joke(f"j{i:03d}")
    assert len(m.recent_jokes) == MAX_TOLD_JOKES == 50
    assert m.recent_jokes[0] == "j071" and m.recent_jokes[-1] == "j120"
    assert Memory(d).recent_jokes == m.recent_jokes


def test_told_jokes_rejects_anything_but_an_id(tmp_path):
    m = Memory(tmp_path / "var")
    for bad in ("I used to be a banker, but I lost interest.", "", "x" * 40, None):
        with pytest.raises(ValueError):
            m.add_told_joke(bad)
    assert m.recent_jokes == []


def test_recent_jokes_is_a_copy(tmp_path):
    m = Memory(tmp_path / "var")
    m.add_told_joke("j001")
    m.recent_jokes.append("j999")
    assert m.recent_jokes == ["j001"]


def test_old_state_without_told_jokes_loads(tmp_path):
    d = tmp_path / "var"
    m = Memory(d)  # creates the key
    old = {"schema": 1, "profile": ["Prefers Sam."], "sessions": [{"date": "2024-01-01", "summary": "x"}], "calls": 3}
    (d / DATA_FILE).write_bytes(m._fernet.encrypt(json.dumps(old).encode()))
    m2 = Memory(d)
    assert m2.recent_jokes == [] and m2.state.calls == 3 and m2.state.profile == ["Prefers Sam."]
    m2.add_told_joke("j007")
    m3 = Memory(d)
    assert m3.recent_jokes == ["j007"] and m3.state.calls == 3


def test_stored_garbage_in_told_jokes_is_dropped():
    s = MemoryState.from_json({"told_jokes": ["j001", 5, "a joke with spaces", None, "j002"]})
    assert s.told_jokes == ["j001", "j002"]


def test_told_jokes_off_mode_ram_only(tmp_path):
    d = tmp_path / "var"
    m = Memory(d, mode="off")
    m.add_told_joke("j001")
    m.add_told_joke("j002")
    assert m.recent_jokes == ["j001", "j002"]
    assert not d.exists()
    assert Memory(d, mode="off").recent_jokes == []
    m.wipe()
    assert m.recent_jokes == [] and not d.exists()


def test_wipe_clears_told_jokes(tmp_path):
    d = tmp_path / "var"
    m = Memory(d)
    m.add_told_joke("j001")
    m.wipe()
    assert m.recent_jokes == []
    assert Memory(d).recent_jokes == []
