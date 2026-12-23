"""Is this process locked off the network?

Both systemd units set IPAddressDeny=any / IPAddressAllow=127.0.0.1, so the
kernel refuses any packet to anywhere but 127.0.0.1, whatever a library tries.
``outbound_blocked`` checks the policy from inside the process by sending a UDP
datagram to an excluded loopback address. The probe stays on the host even
when the lock is off.
"""

from __future__ import annotations

import errno
import socket
import subprocess

PROBE = ("127.0.0.2", 9)  # excluded loopback address, discard port


def outbound_blocked() -> bool:
    """True when the kernel explicitly rejects the datagram."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    except OSError:
        return False
    with s:
        try:
            s.sendto(b"\0", PROBE)
        except OSError as e:
            return e.errno in {errno.EPERM, errno.EACCES}
    return False


def unit_is_locked(unit: str) -> bool | None:
    """True if an installed unit denies all IPs except 127.0.0.1; None if systemd isn't available."""
    try:
        out = subprocess.run(["systemctl", "show", "-p", "IPAddressDeny", "-p", "IPAddressAllow", unit],
                             capture_output=True, text=True, timeout=5, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    props = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    deny, allow = props.get("IPAddressDeny", "").split(), props.get("IPAddressAllow", "").split()
    return "0.0.0.0/0" in deny and "::/0" in deny and set(allow) <= {"127.0.0.1/32", "127.0.0.1"} and bool(allow)
