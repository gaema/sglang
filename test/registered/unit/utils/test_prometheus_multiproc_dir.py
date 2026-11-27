"""Unit tests for the default prometheus multiprocess directory
(srt/utils/prometheus_dir.py, used by srt/utils/common.py and the diffusion runtime).

A long-running server's live metric files must live where nothing deletes them
under it -- not the aged system temp dir, not the logout-removed
$XDG_RUNTIME_DIR -- and a server that died without cleanup must not leave its
directory behind forever. No server, no model loading.
"""

import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from sglang.srt.utils import common, prometheus_dir
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(1.0, "base-a-test-cpu")


class TestPrometheusMultiprocDir(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name
        saved = getattr(common, "prometheus_multiproc_dir", None)
        self.addCleanup(setattr, common, "prometheus_multiproc_dir", saved)

    def _env(self, **kw):
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("XDG_RUNTIME_DIR", "XDG_CACHE_HOME", "PROMETHEUS_MULTIPROC_DIR")
        }
        env.update(kw)
        return mock.patch.dict(os.environ, env, clear=True)

    def _parent(self):
        return os.path.join(self.root, ".cache", "sglang", "prometheus")

    # --- where the parent is

    def test_home_cache_is_the_parent(self):
        with self._env(HOME=self.root):
            got = prometheus_dir.prometheus_multiproc_parent()
        self.assertEqual(got, self._parent())
        self.assertTrue(os.path.isdir(got))

    def test_runtime_dir_is_not_used(self):
        # $XDG_RUNTIME_DIR is removed at the user's last logout.
        run = os.path.join(self.root, "run")
        os.mkdir(run)
        with self._env(XDG_RUNTIME_DIR=run, HOME=self.root):
            self.assertEqual(prometheus_dir.prometheus_multiproc_parent(), self._parent())

    def test_xdg_cache_home_honoured(self):
        cache = os.path.join(self.root, "xc")
        with self._env(XDG_CACHE_HOME=cache, HOME=self.root):
            self.assertEqual(
                prometheus_dir.prometheus_multiproc_parent(),
                os.path.join(cache, "sglang", "prometheus"),
            )

    def test_unwritable_falls_back_to_none(self):
        # HOME is a regular file, so the cache dir cannot be made: the caller then
        # gets the system temp dir (the old behaviour), never an exception.
        home = os.path.join(self.root, "file")
        open(home, "w").close()
        with self._env(HOME=home):
            self.assertIsNone(prometheus_dir.prometheus_multiproc_parent())

    def test_common_reexports_parent(self):
        self.assertIs(common.prometheus_multiproc_parent, prometheus_dir.prometheus_multiproc_parent)

    # --- set_prometheus_multiproc_dir

    def test_default_dir_is_under_cache_and_locked(self):
        with self._env(HOME=self.root):
            common.set_prometheus_multiproc_dir()
            d = os.environ["PROMETHEUS_MULTIPROC_DIR"]
        try:
            self.assertEqual(os.path.dirname(d), self._parent())
            self.assertTrue(os.path.basename(d).startswith("sglang-prometheus-"))
            self.assertTrue(os.path.isfile(os.path.join(d, prometheus_dir.OWNER_LOCK)))
            # its own live lock keeps a sweep from removing it
            self.assertEqual(prometheus_dir.sweep_stale(self._parent()), 0)
            self.assertTrue(os.path.isdir(d))
        finally:
            common.prometheus_multiproc_dir.cleanup()

    def test_user_dir_still_honoured(self):
        user = os.path.join(self.root, "user")
        os.mkdir(user)
        with self._env(PROMETHEUS_MULTIPROC_DIR=user, HOME=self.root):
            common.set_prometheus_multiproc_dir()
        try:
            self.assertEqual(os.path.dirname(common.prometheus_multiproc_dir.name), user)
        finally:
            common.prometheus_multiproc_dir.cleanup()

    # --- the stale-dir sweep

    def _dead_owner_dir(self, prefix="sglang-prometheus-"):
        """A dir made and locked by a process that then died without cleanup."""
        code = (
            "import os, sys; from sglang.srt.utils import prometheus_dir as p;"
            f"t = p.make_default_multiproc_dir({prefix!r});"
            "open(os.path.join(t.name, 'counter_1.db'), 'w').close();"
            "print(t.name, flush=True); os._exit(0)"  # no cleanup ran
        )
        with self._env(HOME=self.root):
            out = subprocess.run(
                [sys.executable, "-c", code], capture_output=True, text=True, check=True,
                env=dict(os.environ),
            ).stdout.strip()
        self.assertTrue(os.path.isdir(out), out)
        return out

    def test_dead_owner_dir_is_swept(self):
        dead = self._dead_owner_dir()
        # creating the next dir (either prefix) already sweeps the first
        dead2 = self._dead_owner_dir("sglang-diffusion-metrics-")
        self.assertFalse(os.path.exists(dead))
        self.assertEqual(prometheus_dir.sweep_stale(self._parent()), 1)
        self.assertFalse(os.path.exists(dead2))

    def test_new_server_sweeps_on_create(self):
        dead = self._dead_owner_dir()
        with self._env(HOME=self.root):
            live = prometheus_dir.make_default_multiproc_dir("sglang-prometheus-")
        try:
            self.assertFalse(os.path.exists(dead))
            self.assertTrue(os.path.isdir(live.name))
        finally:
            live.cleanup()

    def test_live_owner_in_other_process_is_kept(self):
        code = (
            "import sys; from sglang.srt.utils import prometheus_dir as p;"
            "t = p.make_default_multiproc_dir('sglang-prometheus-');"
            "print(t.name, flush=True); sys.stdin.read()"
        )
        with self._env(HOME=self.root):
            proc = subprocess.Popen(
                [sys.executable, "-c", code], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, text=True, env=dict(os.environ),
            )
        try:
            live = proc.stdout.readline().strip()
            self.assertEqual(prometheus_dir.sweep_stale(self._parent()), 0)
            self.assertTrue(os.path.isdir(live))
        finally:
            proc.stdin.close()
            proc.wait(timeout=30)

    def test_unlocked_young_dir_kept_old_removed(self):
        parent = self._parent()
        os.makedirs(parent)
        young = os.path.join(parent, "sglang-prometheus-young")
        old = os.path.join(parent, "sglang-prometheus-old")
        os.mkdir(young)
        os.mkdir(old)
        past = time.time() - prometheus_dir.UNLOCKED_GRACE_S - 60
        os.utime(old, (past, past))
        self.assertEqual(prometheus_dir.sweep_stale(parent), 1)
        self.assertTrue(os.path.isdir(young))
        self.assertFalse(os.path.exists(old))

    def test_sweep_ignores_foreign_names_and_symlinks(self):
        parent = self._parent()
        os.makedirs(parent)
        other = os.path.join(parent, "not-ours")
        os.mkdir(other)
        target = os.path.join(self.root, "target")
        os.mkdir(target)
        link = os.path.join(parent, "sglang-prometheus-link")
        os.symlink(target, link)
        past = time.time() - prometheus_dir.UNLOCKED_GRACE_S - 60
        os.utime(other, (past, past))
        self.assertEqual(prometheus_dir.sweep_stale(parent), 0)
        self.assertTrue(os.path.isdir(other))
        self.assertTrue(os.path.isdir(target))

    def test_sweep_missing_parent_never_raises(self):
        self.assertEqual(prometheus_dir.sweep_stale(os.path.join(self.root, "absent")), 0)


if __name__ == "__main__":
    unittest.main()
