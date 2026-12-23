import errno
import socket
import subprocess
import types
from pathlib import Path

import pytest

from cellmate import netlock

ROOT = Path(__file__).resolve().parent.parent


class FakeSocket:
    def __init__(self, exc=None):
        self.exc, self.sent_to, self.closed = exc, None, False

    def __enter__(self):
        return self

    def sendto(self, data, addr):
        self.sent_to = addr
        if self.exc:
            raise self.exc

    def __exit__(self, *exc):
        self.closed = True


def _with_socket(monkeypatch, exc):
    s = FakeSocket(exc)
    monkeypatch.setattr(socket, "socket", lambda *a, **k: s)
    return s


def test_kernel_refusal_means_locked(monkeypatch):
    s = _with_socket(monkeypatch, PermissionError(errno.EPERM, "Operation not permitted"))
    assert netlock.outbound_blocked() is True
    assert s.sent_to == ("127.0.0.2", 9) and s.closed


@pytest.mark.parametrize("exc", [TimeoutError(), OSError(errno.ENETUNREACH, "unreachable"),
                                 ConnectionRefusedError(), None])
def test_anything_else_means_not_locked(monkeypatch, exc):
    _with_socket(monkeypatch, exc)
    assert netlock.outbound_blocked() is False


def _show(monkeypatch, text):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=text))


def test_unit_lock_detected_from_systemctl_show(monkeypatch):
    _show(monkeypatch, "IPAddressAllow=127.0.0.1/32\nIPAddressDeny=0.0.0.0/0 ::/0\n")
    assert netlock.unit_is_locked("cellmate") is True


@pytest.mark.parametrize("text", [
    "IPAddressAllow=\nIPAddressDeny=\n",
    "IPAddressAllow=127.0.0.0/8 ::1/128\nIPAddressDeny=0.0.0.0/0 ::/0\n",  # "localhost": includes 127.0.0.53
    "IPAddressAllow=127.0.0.1/32\nIPAddressDeny=0.0.0.0/0\n",  # IPv6 left open
])
def test_unit_not_locked(monkeypatch, text):
    _show(monkeypatch, text)
    assert netlock.unit_is_locked("cellmate") is False


@pytest.mark.parametrize("unit", ["cellmate-llm.service", "cellmate.service"])
def test_both_units_deny_everything_but_127_0_0_1(unit):
    lines = [ln.strip() for ln in (ROOT / "systemd" / unit).read_text().splitlines()]
    assert "IPAddressDeny=any" in lines
    allow = [ln for ln in lines if ln.startswith("IPAddressAllow=")]
    assert allow == ["IPAddressAllow=127.0.0.1"]
