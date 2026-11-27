"""Unit tests for the prometheus multiprocess directory lock
(srt/utils/prometheus_dir.py, used by srt/utils/common.py and the diffusion
runtime).

A long-running server's live metric files sit in the system temp dir, where an
age-based cleaner would delete them and /metrics would silently lose every
counter and gauge. The server holds a BSD lock on the directory, which
systemd-tmpfiles' aging skips; a dead server's directory holds none and is
still cleaned. No server, no model loading.
"""

import fcntl
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest import mock

from sglang.srt.utils import common, prometheus_dir
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(1.0, "base-a-test-cpu")


def _locked_by_someone(path):
    """True if another open file description holds a flock on ``path``."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def _open_fds():
    return len(os.listdir("/proc/self/fd"))


class TestLockedTemporaryDirectory(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def test_locked_while_alive_released_on_cleanup(self):
        d = prometheus_dir.LockedTemporaryDirectory(dir=self.root)
        self.assertTrue(_locked_by_someone(d.name))
        d.cleanup()
        self.assertFalse(os.path.exists(d.name))

    def test_cleanup_closes_the_lock_fd(self):
        before = _open_fds()
        for _ in range(20):
            prometheus_dir.LockedTemporaryDirectory(dir=self.root).cleanup()
        self.assertEqual(_open_fds(), before)

    def test_garbage_collected_dir_releases_and_removes(self):
        before = _open_fds()
        d = prometheus_dir.LockedTemporaryDirectory(dir=self.root)
        name = d.name
        del d
        self.assertFalse(os.path.exists(name))
        self.assertEqual(_open_fds(), before)

    def test_lock_failure_never_raises(self):
        with mock.patch.object(
            prometheus_dir.fcntl, "flock", side_effect=OSError("no locks here")
        ):
            d = prometheus_dir.LockedTemporaryDirectory(dir=self.root)
        try:
            self.assertTrue(os.path.isdir(d.name))
        finally:
            d.cleanup()

    @unittest.skipUnless(shutil.which("systemd-tmpfiles"), "systemd-tmpfiles absent")
    def test_tmpfiles_aging_skips_locked_dir_and_cleans_unlocked(self):
        # Both dirs and their metric files look ten days old by mtime (the
        # aging below reads only mtime, since ctime cannot be set back).
        live = prometheus_dir.LockedTemporaryDirectory(dir=self.root)
        self.addCleanup(live.cleanup)
        dead = os.path.join(self.root, "dead")
        os.mkdir(dead)
        old = time.time() - 10 * 86400
        for d in (live.name, dead):
            f = os.path.join(d, "counter_1.db")
            open(f, "w").close()
            os.utime(f, (old, old))
            os.utime(d, (old, old))
        cfg = os.path.join(self.root, "aging.conf")
        with open(cfg, "w") as f:
            f.write(f"d {self.root} - - - mM:1h\n")
        out = subprocess.run(
            ["systemd-tmpfiles", "--clean", cfg], capture_output=True, text=True
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertFalse(os.path.exists(dead), "an unlocked aged dir must be cleaned")
        self.assertTrue(
            os.path.exists(os.path.join(live.name, "counter_1.db")),
            "a locked dir and its metric files must survive aging",
        )


class TestSetPrometheusMultiprocDir(CustomTestCase):
    def setUp(self):
        saved = getattr(common, "prometheus_multiproc_dir", None)
        self.addCleanup(setattr, common, "prometheus_multiproc_dir", saved)

    def _env(self, **kw):
        env = {k: v for k, v in os.environ.items() if k != "PROMETHEUS_MULTIPROC_DIR"}
        env.update(kw)
        return mock.patch.dict(os.environ, env, clear=True)

    def test_default_dir_is_in_temp_and_locked(self):
        with self._env():
            common.set_prometheus_multiproc_dir()
            d = os.environ["PROMETHEUS_MULTIPROC_DIR"]
        try:
            self.assertEqual(os.path.dirname(d), tempfile.gettempdir())
            self.assertEqual(d, common.prometheus_multiproc_dir.name)
            self.assertTrue(_locked_by_someone(d))
        finally:
            common.prometheus_multiproc_dir.cleanup()

    def test_user_dir_still_honoured(self):
        with tempfile.TemporaryDirectory() as user, self._env(
            PROMETHEUS_MULTIPROC_DIR=user
        ):
            common.set_prometheus_multiproc_dir()
            try:
                self.assertEqual(os.environ["PROMETHEUS_MULTIPROC_DIR"], user)
                self.assertEqual(
                    os.path.dirname(common.prometheus_multiproc_dir.name), user
                )
            finally:
                common.prometheus_multiproc_dir.cleanup()


if __name__ == "__main__":
    unittest.main()
