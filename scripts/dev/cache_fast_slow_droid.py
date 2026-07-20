#!/usr/bin/env python3
"""Generate trajectory-ordered offline blocks for P3 student training.

The cache stores each 14B world-representation block once. Student training
reconstructs sink + recent rolling windows from the episode/chunk ordering.
"""

from __future__ import annotations

import torch._dynamo

torch._dynamo.config.disable = True

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from tianshou.data import Batch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from groot.vla.data.dataset.lerobot import LeRobotSingleDataset
from groot.vla.data.schema import EmbodimentTag
from groot.vla.model.dreamzero.action_head.fast_cerebellum import (
    FastSlowOfflineCache,
    find_dit,
    reset_brain_causal_state,
    save_sample_atomic,
    write_manifest,
)
from groot.vla.model.n1_5.sim_policy import GrootSimPolicy, unsqueeze_dict_values


class SelectedEpisodesDataset(LeRobotSingleDataset):
    """Avoid materializing ``all_steps`` for every episode in a mini cache run."""

    def __init__(self, *args, selected_episode_ids: list[int], **kwargs):
        self._selected_episode_ids = set(selected_episode_ids)
        super().__init__(*args, **kwargs)

    def _get_trajectories(self) -> tuple[np.ndarray, np.ndarray]:
        ids, lengths = super()._get_trajectories()
        mask = np.array([int(ep) in self._selected_episode_ids for ep in ids])
        selected_ids = ids[mask]
        selected_lengths = lengths[mask]
        if len(selected_ids) != len(self._selected_episode_ids):
            found = {int(x) for x in selected_ids}
            missing = sorted(self._selected_episode_ids - found)
            raise ValueError(f"selected episode IDs missing from metadata: {missing}")
        return selected_ids, selected_lengths


def _serve_like_indices(
    dataset: LeRobotSingleDataset,
    *,
    step: int,
    trajectory_length: int,
    first_chunk: bool,
    frames_per_refresh: int,
) -> dict[str, np.ndarray]:
    """Build raw-data indices matching the real serve observation cadence."""
    indices: dict[str, np.ndarray] = {}
    for key in dataset.delta_indices:
        if key.startswith("video."):
            offsets = (
                np.array([0], dtype=np.int64)
                if first_chunk
                else np.arange(-(frames_per_refresh - 1), 1, dtype=np.int64)
            )
        else:
            # State and language are current-tick inputs. Ground-truth actions
            # are not needed because this cache uses teacher action_pred.
            if key.startswith("action.") or key in ("lapa_action", "dream_actions"):
                continue
            offsets = np.array([0], dtype=np.int64)
        indices[key] = np.clip(step + offsets, 0, trajectory_length - 1)
    return indices


def _normalized_teacher_input(policy: GrootSimPolicy, obs: dict) -> dict:
    batch = Batch(obs=obs)
    if not policy._check_state_is_batched(batch.obs):
        batch.obs = unsqueeze_dict_values(batch.obs)
    batch = policy.apply(batch)
    normalized = batch.normalized_obs
    if isinstance(normalized, Batch):
        normalized = normalized.__getstate__()
    for key, value in normalized.items():
        if torch.is_tensor(value) and value.dtype == torch.float32 and policy.eval_bf16:
            normalized[key] = value.to(dtype=torch.bfloat16)
    return normalized


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="./checkpoints/DreamZero-DROID")
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--output-dir", default="./data/fast_slow_cache_v1")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--episode-start", type=int, default=0)
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--max-chunks-per-episode", type=int, default=2)
    parser.add_argument("--action-horizon", type=int, default=24)
    parser.add_argument("--frames-per-refresh", type=int, default=4)
    parser.add_argument("--target-seq-len", type=int, default=1760)
    parser.add_argument("--video-backend", default="torchvision_av")
    parser.add_argument(
        "--distill-all-32",
        action="store_true",
        help="include padded teacher outputs 8:32 in loss mask (default: real 8 dims only)",
    )
    args = parser.parse_args()

    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29504")
        dist.init_process_group(backend="gloo", world_size=1, rank=0)

    selected_ids = list(
        range(args.episode_start, args.episode_start + args.num_episodes)
    )
    output_dir = Path(args.output_dir).resolve()
    dataset_path = Path(args.dataset_path).resolve()
    model_path = Path(args.model_path).resolve()
    write_manifest(
        output_dir,
        {
            "source_model": str(model_path),
            "source_dataset": str(dataset_path),
            "episodes": selected_ids,
            "action_horizon": args.action_horizon,
            "frames_per_refresh": args.frames_per_refresh,
            "target_seq_len": args.target_seq_len,
            "world_dim": 5120,
            "action_dim": 32,
            "real_action_dim": 8,
            "state_dim": 64,
            "dtype": "bfloat16",
            "action_mask": "all_32" if args.distill_all_32 else "real_8_only",
            "window_storage": "one_block_per_chunk",
        },
    )

    print(f"Loading 14B teacher from {model_path} ...", flush=True)
    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag.OXE_DROID,
        model_path=str(model_path),
        device=args.device,
        # The full DreamZero checkpoint immediately overwrites DiT parameters.
        # Avoid downloading/loading the redundant base Wan DiT first.
        model_config_overrides=["action_head_cfg.config.skip_component_loading=true"],
    )
    policy.trained_model.requires_grad_(False)
    policy.trained_model.eval()

    print(f"Loading selected DROID episodes {selected_ids} from {dataset_path} ...")
    dataset = SelectedEpisodesDataset(
        dataset_path=dataset_path,
        modality_configs=policy.modality_configs,
        embodiment_tag=policy.embodiment_tag,
        video_backend=args.video_backend,
        video_backend_kwargs=None,
        transforms=None,
        use_global_metadata=False,
        discard_bad_trajectories=False,
        selected_episode_ids=selected_ids,
    )

    capture: dict[str, torch.Tensor | None] = {"vl": None}

    def _hook(_module, hook_args):
        x = hook_args[0] if hook_args else None
        if (
            isinstance(x, torch.Tensor)
            and x.ndim == 3
            and x.shape[1] == args.target_seq_len
        ):
            capture["vl"] = x.detach().clone()

    handle = find_dit(policy).head.register_forward_pre_hook(_hook)
    created = 0
    skipped = 0
    try:
        for episode_index in selected_ids:
            traj_pos = dataset.get_trajectory_index(episode_index)
            trajectory_length = int(dataset.trajectory_lengths[traj_pos])
            reset_brain_causal_state(policy)
            print(
                f"episode={episode_index} length={trajectory_length} "
                f"max_chunks={args.max_chunks_per_episode}",
                flush=True,
            )

            max_step = min(
                trajectory_length,
                args.max_chunks_per_episode * args.action_horizon,
            )
            for chunk_index, step in enumerate(
                range(0, max_step, args.action_horizon)
            ):
                indices = _serve_like_indices(
                    dataset,
                    step=step,
                    trajectory_length=trajectory_length,
                    first_chunk=chunk_index == 0,
                    frames_per_refresh=args.frames_per_refresh,
                )
                raw_obs = dataset.get_step_data(episode_index, indices)
                normalized = _normalized_teacher_input(policy, raw_obs)
                capture["vl"] = None

                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.inference_mode():
                    pred = policy.trained_model.lazy_joint_video_action_causal(
                        normalized
                    )
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start

                vl_embs = capture["vl"]
                if vl_embs is None:
                    raise RuntimeError(
                        f"episode={episode_index} chunk={chunk_index}: no "
                        f"seq_len={args.target_seq_len} vl_embs captured"
                    )
                actions = pred["action_pred"].detach().to(vl_embs.dtype)
                state = normalized["state"]
                if not torch.is_tensor(state):
                    state = torch.as_tensor(state)
                if state.ndim == 2:
                    state = state.unsqueeze(1)
                elif state.ndim == 3 and state.shape[1] != 1:
                    state = state[:, -1:, :]
                state = state.detach().to(device=vl_embs.device, dtype=vl_embs.dtype)
                action_mask = torch.ones_like(actions, dtype=torch.bool)
                if not args.distill_all_32:
                    action_mask[..., 8:] = False

                path, was_created = save_sample_atomic(
                    output_dir,
                    episode_index=episode_index,
                    chunk_index=chunk_index,
                    step=step,
                    vl_embs=vl_embs,
                    state=state,
                    teacher_actions=actions,
                    action_mask=action_mask,
                )
                created += int(was_created)
                skipped += int(not was_created)
                print(
                    f"  chunk={chunk_index} step={step} "
                    f"vl={tuple(vl_embs.shape)} action={tuple(actions.shape)} "
                    f"time={elapsed:.2f}s {'saved' if was_created else 'exists'} "
                    f"{path}",
                    flush=True,
                )
    finally:
        handle.remove()
        reset_brain_causal_state(policy)

    cache = FastSlowOfflineCache(output_dir)
    summary = cache.summary()
    print("\n================ offline cache ================")
    print(f"  created={created} skipped={skipped}")
    print(f"  samples={summary['num_samples']} episodes={summary['num_episodes']}")
    print(f"  per_episode={summary['episodes']}")
    if len(cache):
        blocks, target = cache.load_window(
            len(cache) - 1, max_blocks=9, keep_first_block=True
        )
        print(f"  last window blocks={len(blocks)} shapes={[tuple(x.shape) for x in blocks]}")
        print(
            f"  target state={tuple(target['state'].shape)} "
            f"action={tuple(target['teacher_actions'].shape)} "
            f"mask_true={int(target['action_mask'].sum())}"
        )
    print("PASS: offline cache generated and validated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
