"""Unit tests for the default prometheus multiprocess directory (srt/utils/common.py).

A long-running server's live metric files must not live in the system temp dir,
where an age-based cleaner deletes them and /metrics silently loses every
counter and gauge. No server, no model loading.
"""

import os
import tempfile
import unittest
from unittest import mock

from sglang.srt.utils import common
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(1.0, "base-a-test-cpu")


class TestPrometheusMultiprocParent(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = self._tmp.name

    def _env(self, **kw):
        env = {k: v for k, v in os.environ.items()
               if k not in ("XDG_RUNTIME_DIR", "PROMETHEUS_MULTIPROC_DIR")}
        env.update(kw)
        return mock.patch.dict(os.environ, env, clear=True)

    def test_runtime_dir_preferred(self):
        run = os.path.join(self.root, "run")
        os.mkdir(run)
        with self._env(XDG_RUNTIME_DIR=run, HOME=self.root):
            self.assertEqual(common.prometheus_multiproc_parent(), run)

    def test_no_runtime_dir_uses_home_cache(self):
        with self._env(HOME=self.root):
            got = common.prometheus_multiproc_parent()
        self.assertEqual(got, os.path.join(self.root, ".cache", "sglang", "prometheus"))
        self.assertTrue(os.path.isdir(got))

    def test_missing_runtime_dir_is_skipped(self):
        with self._env(XDG_RUNTIME_DIR=os.path.join(self.root, "absent"), HOME=self.root):
            got = common.prometheus_multiproc_parent()
        self.assertEqual(got, os.path.join(self.root, ".cache", "sglang", "prometheus"))

    def test_unwritable_everything_falls_back_to_none(self):
        # HOME is a regular file, so the cache dir cannot be made: the caller then
        # gets the system temp dir (the old behaviour), never an exception.
        home = os.path.join(self.root, "file")
        open(home, "w").close()
        with self._env(HOME=home):
            self.assertIsNone(common.prometheus_multiproc_parent())

    def test_default_dir_is_not_system_temp(self):
        run = os.path.join(self.root, "run")
        os.mkdir(run)
        with self._env(XDG_RUNTIME_DIR=run, HOME=self.root):
            common.set_prometheus_multiproc_dir()
            try:
                d = os.environ["PROMETHEUS_MULTIPROC_DIR"]
                self.assertEqual(os.path.dirname(d), run)
                self.assertTrue(os.path.basename(d).startswith("sglang-prometheus-"))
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


if __name__ == "__main__":
    unittest.main()
