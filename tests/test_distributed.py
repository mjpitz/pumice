"""DDP + preemption-handling smokes via subprocess.

Running torch.distributed inside the pytest process is awkward — easiest is to
spawn a real torchrun invocation and grep the output. The SIGTERM test spawns a
long-running tiny train, kills it mid-run, and verifies the preempt handler
saved a checkpoint and exited cleanly.
"""

import os
import signal
import subprocess
import sys
import time


def test_ddp_two_ranks_tiny_run(tmp_path):
    env = {
        **os.environ,
        # Force gloo over IPv4 loopback — macOS can't resolve IPv6 hostnames for
        # torch.distributed, which hangs init indefinitely.
        "MASTER_ADDR": "127.0.0.1",
        "MASTER_PORT": "29503",
        "GLOO_SOCKET_IFNAME": "lo0" if sys.platform == "darwin" else "lo",
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nproc_per_node=2",
            "--standalone",
            "-m",
            "pumice.train",
            "--size",
            "tiny",
            "--total-steps",
            "3",
            "--batch",
            "1",
            "--seq",
            "32",
            "--synthetic",
            "--log-every",
            "1",
            "--save-every",
            "2",
            "--checkpoint-dir",
            str(tmp_path / "ckpt"),
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    # Fail loudly with the subprocess output so CI shows what went wrong.
    assert result.returncode == 0, (
        f"torchrun exited {result.returncode}\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    # Rank 0 should log step lines; rank 1 should NOT (we gated logging on is_main).
    step_log_lines = [line for line in result.stdout.splitlines() if line.startswith("step=")]
    assert len(step_log_lines) == 3, (
        f"expected 3 step lines (one per step, rank 0 only), got {len(step_log_lines)}\n"
        f"full stdout:\n{result.stdout}"
    )
    # Rank 0 should have written a checkpoint.
    ckpt_dirs = sorted(p.name for p in (tmp_path / "ckpt").iterdir() if p.is_dir())
    assert any(d.startswith("step_") for d in ckpt_dirs)


def test_sigterm_saves_checkpoint_and_exits_cleanly(tmp_path):
    """Spawn a tiny training run, SIGTERM it after a few steps complete, and
    verify it saved a checkpoint before exiting with status 0."""
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "pumice.train",
            "--size",
            "tiny",
            "--total-steps",
            "10000",  # arbitrarily large — we'll kill it
            "--batch",
            "1",
            "--seq",
            "32",
            "--synthetic",
            "--log-every",
            "1",
            "--save-every",
            "0",  # disable periodic save so only preempt-save fires
            "--checkpoint-dir",
            str(tmp_path / "ckpt"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env={**os.environ},
    )

    # Wait for at least one step line so we know the loop is running.
    deadline = time.time() + 30
    saw_step = False
    try:
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            if line.startswith("step="):
                saw_step = True
                break
        assert saw_step, "training loop never started before deadline"

        # Give it a moment to progress past the step boundary, then SIGTERM.
        time.sleep(0.5)
        proc.send_signal(signal.SIGTERM)

        # Expect clean exit (0) within a few seconds.
        try:
            exit_code = proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    assert exit_code == 0, f"expected clean exit from preempt handler, got {exit_code}"
    # Preempt-save should have written a step directory.
    ckpt_dirs = sorted(p.name for p in (tmp_path / "ckpt").iterdir() if p.is_dir())
    assert any(d.startswith("step_") for d in ckpt_dirs), (
        f"no checkpoint written after SIGTERM; dir contents: {ckpt_dirs}"
    )
