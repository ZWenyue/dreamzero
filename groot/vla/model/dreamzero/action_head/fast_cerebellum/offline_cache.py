"""Versioned offline cache for Fast-Slow WAM student training.

Each causal brain refresh block is stored once as a safetensors file. Rolling
windows are reconstructed lazily by episode, avoiding O(window_size) disk
duplication for every training sample.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file


CACHE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class CacheRecord:
    episode_index: int
    chunk_index: int
    step: int
    path: Path


def write_manifest(root: str | Path, metadata: dict[str, Any]) -> Path:
    """Create or validate the cache manifest."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / "manifest.json"
    manifest = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "format": "fast_slow_wam_offline_blocks",
        **metadata,
    }
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != manifest:
            raise ValueError(
                f"cache manifest mismatch at {path}; use a new output directory"
            )
        return path
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)
    return path


def sample_path(root: str | Path, episode_index: int, chunk_index: int) -> Path:
    return (
        Path(root)
        / "episodes"
        / f"episode_{episode_index:06d}"
        / f"chunk_{chunk_index:06d}.safetensors"
    )


def save_sample_atomic(
    root: str | Path,
    *,
    episode_index: int,
    chunk_index: int,
    step: int,
    vl_embs: torch.Tensor,
    state: torch.Tensor,
    teacher_actions: torch.Tensor,
    action_mask: torch.Tensor,
) -> tuple[Path, bool]:
    """Write one block atomically. Returns ``(path, created)`` for resume."""
    path = sample_path(root, episode_index, chunk_index)
    if path.exists():
        return path, False
    path.parent.mkdir(parents=True, exist_ok=True)

    tensors = {
        # Drop batch dimension on disk; reader restores it.
        "vl_embs": vl_embs.detach().to(device="cpu", dtype=torch.bfloat16)[0].contiguous(),
        "state": state.detach().to(device="cpu", dtype=torch.bfloat16)[0].contiguous(),
        "teacher_actions": teacher_actions.detach()
        .to(device="cpu", dtype=torch.bfloat16)[0]
        .contiguous(),
        "action_mask": action_mask.detach().to(device="cpu", dtype=torch.bool)[0].contiguous(),
        "step": torch.tensor(step, dtype=torch.int64),
    }
    expected = {
        "vl_embs": (1760, 5120),
        "state": (1, 64),
        "teacher_actions": (24, 32),
        "action_mask": (24, 32),
    }
    for key, shape in expected.items():
        if tuple(tensors[key].shape) != shape:
            raise ValueError(f"{key}: expected {shape}, got {tuple(tensors[key].shape)}")

    tmp = path.with_suffix(".safetensors.tmp")
    save_file(
        tensors,
        str(tmp),
        metadata={
            "schema_version": str(CACHE_SCHEMA_VERSION),
            "episode_index": str(episode_index),
            "chunk_index": str(chunk_index),
            "step": str(step),
        },
    )
    os.replace(tmp, path)
    return path, True


class FastSlowOfflineCache:
    """Read cached blocks and reconstruct per-episode rolling windows."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"missing cache manifest: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text())
        version = self.manifest.get("schema_version")
        if version != CACHE_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported cache schema {version}; expected {CACHE_SCHEMA_VERSION}"
            )

        records: list[CacheRecord] = []
        for path in sorted((self.root / "episodes").glob("episode_*/chunk_*.safetensors")):
            episode_index = int(path.parent.name.removeprefix("episode_"))
            chunk_index = int(path.stem.removeprefix("chunk_"))
            tensors = load_file(str(path), device="cpu")
            records.append(
                CacheRecord(
                    episode_index=episode_index,
                    chunk_index=chunk_index,
                    step=int(tensors["step"]),
                    path=path,
                )
            )
        self.records = sorted(records, key=lambda r: (r.episode_index, r.chunk_index))
        self._episode_records: dict[int, list[CacheRecord]] = {}
        for record in self.records:
            self._episode_records.setdefault(record.episode_index, []).append(record)

    def __len__(self) -> int:
        return len(self.records)

    def load_record(
        self,
        record: CacheRecord,
        *,
        device: torch.device | str = "cpu",
    ) -> dict[str, torch.Tensor]:
        tensors = load_file(str(record.path), device=str(device))
        return {
            "vl_embs": tensors["vl_embs"].unsqueeze(0),
            "state": tensors["state"].unsqueeze(0),
            "teacher_actions": tensors["teacher_actions"].unsqueeze(0),
            "action_mask": tensors["action_mask"].unsqueeze(0),
            "step": tensors["step"],
        }

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.load_record(self.records[index])

    def window_records(
        self,
        index: int,
        *,
        max_blocks: int = 9,
        keep_first_block: bool = True,
    ) -> list[CacheRecord]:
        """Return sink + recent records ending at ``index``."""
        target = self.records[index]
        episode = self._episode_records[target.episode_index]
        position = episode.index(target)
        history = episode[: position + 1]
        if len(history) <= max_blocks:
            return history
        if keep_first_block:
            return [history[0], *history[-(max_blocks - 1) :]]
        return history[-max_blocks:]

    def load_window(
        self,
        index: int,
        *,
        max_blocks: int = 9,
        keep_first_block: bool = True,
        device: torch.device | str = "cpu",
    ) -> tuple[list[torch.Tensor], dict[str, torch.Tensor]]:
        records = self.window_records(
            index, max_blocks=max_blocks, keep_first_block=keep_first_block
        )
        blocks = [
            load_file(str(record.path), device=str(device))["vl_embs"].unsqueeze(0)
            for record in records
        ]
        target = self.load_record(self.records[index], device=device)
        return blocks, target

    def summary(self) -> dict[str, Any]:
        return {
            "manifest": self.manifest,
            "num_samples": len(self.records),
            "num_episodes": len(self._episode_records),
            "episodes": {
                str(key): len(value) for key, value in self._episode_records.items()
            },
            "records": [asdict(record) | {"path": str(record.path)} for record in self.records],
        }
