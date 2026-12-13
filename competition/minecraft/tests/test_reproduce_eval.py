"""Offline regression tests for competition/minecraft/deploy/reproduce_eval.sh dry runs.

Verifies that --dry-run (for both --backend local and --backend modal):
  - Never invokes docker, df, or modal (even if a container named halo-mc-vllm exists)
  - Works on macOS (no GNU df -BG/--output failure)
  - Prints the expected local/Modal commands and rejects invalid CLI combinations
"""

from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "competition/minecraft/deploy/reproduce_eval.sh"


def _make_poison_bin(tmp_dir: Path, log_file: Path) -> Path:
    """Create stub docker, df, and modal binaries that record any call and fail."""
    bin_dir = tmp_dir / "poison_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name in ("docker", "df", "modal"):
        stub = bin_dir / name
        stub.write_text(
            f"#!/usr/bin/env bash\n"
            f"printf '%s %s\\n' {name!r} \"$*\" >> {str(log_file)!r}\n"
            f"echo 'ERROR: {name} must not be invoked during --dry-run' >&2\n"
            f"exit 99\n",
            encoding="utf-8",
        )
        stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    return bin_dir


class ReproduceEvalDryRunTests(unittest.TestCase):
    def _run_dry(self, args: list[str], extra_env: dict[str, str] | None = None) -> tuple[subprocess.CompletedProcess, str]:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log_file = tmp_path / "poison.log"
            poison_bin = _make_poison_bin(tmp_path, log_file)
            env = {**os.environ, "PATH": f"{poison_bin}:{os.environ.get('PATH', '')}"}
            if extra_env:
                env.update(extra_env)
            proc = subprocess.run(
                ["bash", str(SCRIPT), *args],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
            )
            calls = log_file.read_text(encoding="utf-8") if log_file.exists() else ""
            return proc, calls

    def test_local_portal_dry_run_never_touches_docker_or_df(self) -> None:
        proc, calls = self._run_dry(
            [
                "--backend", "local",
                "--suite", "portal",
                "--model", "unsloth/gpt-oss-20b-BF16",
                "--run-name", "test-base",
                "--out-dir", "/tmp/halo-dry-run-no-create",
                "--dry-run",
            ]
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
        self.assertEqual(calls, "", msg=f"Poisoned binaries were invoked:\n{calls}")
        self.assertIn("[dry-run] docker build", proc.stdout)
        self.assertIn("VLLM_CONTAINER_NAME=halo-mc-vllm", proc.stdout)
        self.assertIn("serve_single_gpu.sh", proc.stdout)
        self.assertIn("local_eval.py", proc.stdout)
        self.assertIn("portal_frame_drill:3000000:0", proc.stdout)
        self.assertIn("portal_frame_drill:3000005:1", proc.stdout)

    def test_local_gameplay_dry_run_never_touches_docker_or_df(self) -> None:
        proc, calls = self._run_dry(
            [
                "--backend", "local",
                "--suite", "gameplay",
                "--model", "unsloth/gpt-oss-20b-BF16",
                "--run-name", "test-base",
                "--out-dir", "/tmp/halo-dry-run-no-create",
                "--dry-run",
            ]
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
        self.assertEqual(calls, "", msg=f"Poisoned binaries were invoked:\n{calls}")
        self.assertIn("wood_age", proc.stdout)
        self.assertIn("iron_age", proc.stdout)
        self.assertIn("--shards 12", proc.stdout)

    def test_local_hosted_llm_dry_run_skips_vllm_and_never_touches_docker(self) -> None:
        proc, calls = self._run_dry(
            [
                "--backend", "local",
                "--suite", "portal",
                "--llm-url", "https://example.invalid/v1",
                "--api-key-env", "TEST_API_KEY",
                "--model", "openai/gpt-oss-20b",
                "--dry-run",
            ]
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr}")
        self.assertEqual(calls, "", msg=f"Poisoned binaries were invoked:\n{calls}")
        self.assertNotIn("serve_single_gpu.sh", proc.stdout)
        self.assertIn("--api-key-env TEST_API_KEY", proc.stdout)

    def test_modal_portal_gameplay_qa50_all_dry_runs_never_touch_modal_or_docker(self) -> None:
        for suite, expected in (
            ("portal", "modal_eval.py"),
            ("gameplay", "--seeds 6 --repeats 2 --shards 12"),
            ("qa50", "modal_eval_qa_100.py"),
            ("all", "modal_eval_qa_100.py"),
        ):
            with self.subTest(suite=suite):
                proc, calls = self._run_dry(
                    [
                        "--backend", "modal",
                        "--suite", suite,
                        "--model", "unsloth/gpt-oss-20b-BF16",
                        "--dry-run",
                    ]
                )
                self.assertEqual(proc.returncode, 0, msg=f"suite={suite} stderr={proc.stderr}")
                self.assertEqual(calls, "", msg=f"suite={suite} poisoned calls:\n{calls}")
                self.assertIn(expected, proc.stdout)

    def test_rejects_invalid_backend_and_local_qa50(self) -> None:
        proc_bad_backend, _ = self._run_dry(["--backend", "bogus", "--suite", "portal", "--dry-run"])
        self.assertEqual(proc_bad_backend.returncode, 2)
        proc_local_qa, _ = self._run_dry(["--backend", "local", "--suite", "qa50", "--dry-run"])
        self.assertEqual(proc_local_qa.returncode, 2)
        proc_missing_key, _ = self._run_dry(
            ["--backend", "local", "--suite", "portal", "--llm-url", "https://example.invalid/v1", "--dry-run"]
        )
        self.assertEqual(proc_missing_key.returncode, 2)


if __name__ == "__main__":
    unittest.main()
