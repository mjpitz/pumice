import json
import os
import random
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_model, save_model

_STEP_DIR_PREFIX = "step_"
_STEP_DIR_FMT = f"{_STEP_DIR_PREFIX}{{:010d}}"
_LATEST_FILE = "latest.txt"
_MODEL_FILE = "model.safetensors"
_TRAINING_STATE_FILE = "training_state.pt"
_DATA_STATE_FILE = "data_state.json"
_METADATA_FILE = "metadata.json"


def _collect_rng_state() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["torch_mps"] = torch.mps.get_rng_state()
    return state


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if "torch_mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["torch_mps"])


class CheckpointManager:
    """Atomic, resumable training checkpoints.

    Layout per saved step::

        checkpoints/
        ├── step_0000000500/
        │   ├── model.safetensors      — model weights
        │   ├── training_state.pt      — optimizer + scheduler + RNG (torch.save)
        │   ├── data_state.json        — IterableDataset.state_dict() output
        │   └── metadata.json          — step, loss, timestamp (human-readable)
        └── latest.txt                  — integer step of the most recent complete save

    Writes are atomic: a step directory is first materialised at `step_*.tmp/`
    and renamed into place; `latest.txt` is written via rename-from-tmp so a
    crashed save never corrupts the pointer.
    """

    def __init__(
        self,
        checkpoint_dir: str | os.PathLike,
        max_to_keep: int = 2,
        remote_sync: Callable[[Path, int], None] | None = None,
    ) -> None:
        self.dir = Path(checkpoint_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_to_keep = max_to_keep
        self.remote_sync = remote_sync

    def _step_dir(self, step: int) -> Path:
        return self.dir / _STEP_DIR_FMT.format(step)

    def _list_step_dirs(self) -> list[Path]:
        return sorted(
            p for p in self.dir.iterdir() if p.is_dir() and p.name.startswith(_STEP_DIR_PREFIX)
        )

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any = None,
        data_stream: Any = None,
        *,
        step: int,
        loss: float | None = None,
        extra: dict[str, Any] | None = None,
    ) -> Path:
        """Serialise a full training state atomically. Returns the final step dir."""
        final = self._step_dir(step)
        tmp = final.with_suffix(".tmp")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)

        # save_model (not save_file) handles tied weights correctly — Gemma 4 ties
        # lm_head.weight to embed_tokens.weight, which raw save_file refuses.
        save_model(model, str(tmp / _MODEL_FILE))

        training_state: dict[str, Any] = {
            "step": step,
            "rng": _collect_rng_state(),
        }
        if optimizer is not None:
            training_state["optimizer"] = optimizer.state_dict()
        if scheduler is not None:
            training_state["scheduler"] = scheduler.state_dict()
        torch.save(training_state, tmp / _TRAINING_STATE_FILE)

        if data_stream is not None and hasattr(data_stream, "state_dict"):
            (tmp / _DATA_STATE_FILE).write_text(json.dumps(data_stream.state_dict()))

        metadata = {
            "step": step,
            "loss": loss,
            "timestamp": time.time(),
            **(extra or {}),
        }
        (tmp / _METADATA_FILE).write_text(json.dumps(metadata, indent=2))

        if final.exists():
            shutil.rmtree(final)
        os.rename(tmp, final)

        latest_tmp = self.dir / f"{_LATEST_FILE}.tmp"
        latest_tmp.write_text(str(step))
        os.replace(latest_tmp, self.dir / _LATEST_FILE)

        if self.remote_sync is not None:
            self.remote_sync(final, step)

        self._prune()
        return final

    def latest_step(self) -> int | None:
        pointer = self.dir / _LATEST_FILE
        if not pointer.exists():
            return None
        try:
            return int(pointer.read_text().strip())
        except ValueError:
            return None

    def resume_latest(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any = None,
        data_stream: Any = None,
    ) -> int:
        """Load the most recent complete checkpoint in-place. Returns the step to
        resume *from* (one past the saved step), or 0 if no checkpoint exists."""
        step = self.latest_step()
        if step is None:
            return 0
        step_dir = self._step_dir(step)
        if not step_dir.is_dir():
            # Pointer is stale — treat as no checkpoint.
            return 0

        # strict=False tolerates the dropped tied-weight key; HF's `tie_weights()`
        # re-establishes the aliasing after load.
        load_model(model, str(step_dir / _MODEL_FILE), strict=False)
        if hasattr(model, "tie_weights"):
            model.tie_weights()

        training_state = torch.load(
            step_dir / _TRAINING_STATE_FILE, map_location="cpu", weights_only=False
        )
        if optimizer is not None and "optimizer" in training_state:
            optimizer.load_state_dict(training_state["optimizer"])
        if scheduler is not None and "scheduler" in training_state:
            scheduler.load_state_dict(training_state["scheduler"])
        _restore_rng_state(training_state["rng"])

        data_state_path = step_dir / _DATA_STATE_FILE
        if (
            data_stream is not None
            and data_state_path.exists()
            and hasattr(data_stream, "load_state_dict")
        ):
            data_stream.load_state_dict(json.loads(data_state_path.read_text()))

        return step + 1

    def _prune(self) -> None:
        dirs = self._list_step_dirs()
        for old in dirs[: -self.max_to_keep] if self.max_to_keep > 0 else []:
            shutil.rmtree(old, ignore_errors=True)


class LocalMirrorSync:
    """Remote-offload stand-in that copies a saved step directory to a second
    local path. Useful for testing the remote-offload contract, and as a drop-in
    pattern for real backends — a real S3/R2/HF backend only needs to implement
    the same (local_dir, step) → None signature.
    """

    def __init__(self, target_dir: str | os.PathLike) -> None:
        self.target_dir = Path(target_dir)
        self.target_dir.mkdir(parents=True, exist_ok=True)

    def __call__(self, local_step_dir: Path, step: int) -> None:
        dest = self.target_dir / local_step_dir.name
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(local_step_dir, dest)
