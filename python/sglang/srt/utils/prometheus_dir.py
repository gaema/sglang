"""The prometheus multiprocess directory of an sglang server, protected from
age-based temp cleaning for as long as the server lives.

prometheus_client keeps every process's live counters and gauges in mmapped
``*.db`` files in this directory, and on a tmpfs ``/tmp`` a write through the
mapping never updates the file's times. An age-based temp cleaner
(systemd-tmpfiles' stock ``q /tmp 1777 root root 10d``) therefore deletes them
from under a server that has run that long: the processes keep writing to the
unlinked inodes, and ``/metrics``, which globs the directory, silently loses
every counter and gauge.

systemd-tmpfiles skips any directory on which a BSD file lock (flock(2)) is
held, together with everything below it (tmpfiles.d(5), "the aging
algorithm"). So the directory stays where it always was, and the server holds
a shared flock on it until the directory is cleaned up. A directory left behind
by a server that died without cleanup holds no lock, so the cleaner still
removes it on schedule.
"""

import logging
import os
import tempfile
import weakref
from typing import Optional

try:
    import fcntl
except ImportError:  # non-POSIX: no BSD locks, nothing to protect against
    fcntl = None

logger = logging.getLogger(__name__)


def hold_dir_lock(path: str) -> Optional[int]:
    """Take a shared flock on directory ``path`` and return its fd (the lock
    lasts until the fd is closed; forked children share it). None if the lock
    could not be taken -- logged, never raised."""
    if fcntl is None:
        return None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    except OSError as e:
        logger.warning("Cannot open %s to protect it from temp cleaning: %s", path, e)
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
    except OSError as e:
        os.close(fd)
        logger.warning("Cannot lock %s against temp cleaning: %s", path, e)
        return None
    return fd


class LockedTemporaryDirectory(tempfile.TemporaryDirectory):
    """A TemporaryDirectory that holds a flock on itself until cleaned up, so
    an age-based temp cleaner never removes it while its owner runs."""

    def __init__(self, suffix=None, prefix=None, dir=None):
        super().__init__(suffix=suffix, prefix=prefix, dir=dir)
        fd = hold_dir_lock(self.name)
        self._lock_release = weakref.finalize(
            self, (lambda: None) if fd is None else (lambda: os.close(fd))
        )

    def cleanup(self):
        self._lock_release()
        super().cleanup()
