"""The default prometheus multiprocess directory for sglang servers.

Kept free of heavy imports (no torch / triton) so it can run before anything
else is configured, from the srt server and the diffusion runtime alike.

Why not the system temp dir: prometheus_client keeps every process's live
counters and gauges in mmapped ``*.db`` files in this directory, and on a tmpfs
``/tmp`` a write through the mapping never updates the file's times. An
age-based temp cleaner (systemd-tmpfiles' stock ``q /tmp 1777 root root 10d``)
therefore deletes them from under a server that has run that long: the
processes keep writing to the unlinked inodes, and ``/metrics``, which globs
the directory, silently loses every counter and gauge.

Why not ``$XDG_RUNTIME_DIR``: systemd-logind removes it when the user's last
login session ends (unless lingering is enabled), which deletes the same files
from under a server started from a login shell; it is also a size-capped tmpfs
shared with the user's other runtime files.

So the parent is a disk-backed cache dir that nothing ages
(``$XDG_CACHE_HOME/sglang/prometheus``, default ``~/.cache/sglang/prometheus``).
Because nothing ages it, nothing would clean up after a server that died
without running its cleanup (SIGKILL, OOM). Each directory therefore carries an
owner lock that its server holds for its whole life, and creating a new
directory first removes every sibling whose lock nobody holds.
"""

import logging
import os
import shutil
import tempfile
import time
from typing import Optional

try:
    import fcntl
except ImportError:  # non-POSIX: no owner locks, no sweep
    fcntl = None

logger = logging.getLogger(__name__)

OWNER_LOCK = ".sglang-owner.lock"
PREFIXES = ("sglang-prometheus-", "sglang-diffusion-metrics-")
# A directory with no lock file may be one another server is creating right now
# (between mkdir and taking its lock); only an older one is a leftover.
UNLOCKED_GRACE_S = 300


def prometheus_multiproc_parent() -> Optional[str]:
    """The parent of the default multiprocess dir, or None if none is usable
    (the caller then falls back to the system temp dir, the old behaviour)."""
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache"
    )
    parent = os.path.join(base, "sglang", "prometheus")
    try:
        os.makedirs(parent, exist_ok=True)
    except OSError:
        return None
    return parent if os.access(parent, os.W_OK | os.X_OK) else None


def _owner_gone(path: str, now: float) -> bool:
    lock = os.path.join(path, OWNER_LOCK)
    try:
        fd = os.open(lock, os.O_RDWR)
    except FileNotFoundError:
        try:
            return now - os.stat(path).st_mtime > UNLOCKED_GRACE_S
        except OSError:
            return False
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False  # held: a live server owns it
    finally:
        os.close(fd)  # closing drops a lock this call took
    return True


def sweep_stale(parent: str) -> int:
    """Remove the multiprocess dirs under ``parent`` whose server is gone.
    Returns how many were removed. Never raises."""
    if fcntl is None:
        return 0
    try:
        names = os.listdir(parent)
    except OSError:
        return 0
    now = time.time()
    removed = 0
    for name in names:
        if not name.startswith(PREFIXES):
            continue
        path = os.path.join(parent, name)
        if os.path.islink(path) or not os.path.isdir(path):
            continue
        if _owner_gone(path, now):
            shutil.rmtree(path, ignore_errors=True)
            removed += not os.path.exists(path)
    if removed:
        logger.info(
            "Removed %d stale prometheus multiprocess dir(s) in %s", removed, parent
        )
    return removed


def make_default_multiproc_dir(prefix: str) -> tempfile.TemporaryDirectory:
    """Create the server's multiprocess dir under the default parent and hold
    its owner lock for as long as the returned object lives."""
    parent = prometheus_multiproc_parent()
    if parent is not None:
        sweep_stale(parent)
    tmp = tempfile.TemporaryDirectory(prefix=prefix, dir=parent)
    if fcntl is not None:
        try:
            fd = os.open(
                os.path.join(tmp.name, OWNER_LOCK), os.O_RDWR | os.O_CREAT, 0o600
            )
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            tmp._sglang_owner_fd = fd  # the lock lives as long as this object
        except OSError as e:
            logger.debug("No owner lock on %s: %s", tmp.name, e)
    return tmp
