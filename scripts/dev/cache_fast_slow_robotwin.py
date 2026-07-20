#!/usr/bin/env python3
"""Cache DROID-brain visual features with RoboTwin Aloha supervision.

This is a transfer-learning probe, not teacher-action distillation: the frozen
DreamZero-DROID brain provides ``vl_embs`` while the cache target is normalized
RoboTwin ground-truth state/action (14-D Aloha, padded to 64/32).
"""

from __future__ import annotations

import torch._dynamo

torch._dynamo.config.disable = True

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tianshou.data import Batch
from torchvision.io import read_video

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from groot.vla.data.schema import EmbodimentTag
from groot.vla.model.dreamzero.action_head.fast_cerebellum import (
    FastSlowOfflineCache,
    find_dit,
    reset_brain_causal_state,
    save_sample_atomic,
    write_manifest,
)
from groot.vla.model.n1_5.sim_policy import GrootSimPolicy, unsqueeze_dict_values


ROBOTWIN_VIDEO_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)
DROID_VIDEO_KEYS = (
    "video.exterior_image_1_left",
    "video.exterior_image_2_left",
    "video.wrist_image_left",
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _load_episode_text(task_root: Path, episode_index: int) -> str:
    for line in (task_root / "meta" / "episodes.jsonl").read_text().splitlines():
        record = json.loads(line)
        if int(record["episode_index"]) == episode_index:
            return str(record["tasks"][0])
    raise ValueError(f"episode {episode_index} missing from {task_root}/meta/episodes.jsonl")


def _load_episode(task_root: Path, episode_index: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    chunk_size = int(_load_json(task_root / "meta" / "info.json")["chunks_size"])
    chunk = episode_index // chunk_size
    episode_name = f"episode_{episode_index:06d}"
    parquet = task_root / "data" / f"chunk-{chunk:03d}" / f"{episode_name}.parquet"
    if not parquet.exists():
        raise FileNotFoundError(parquet)
    frame_table = pd.read_parquet(parquet)

    videos: dict[str, np.ndarray] = {}
    for key in ROBOTWIN_VIDEO_KEYS:
        path = (
            task_root
            / "videos"
            / f"chunk-{chunk:03d}"
            / key
            / f"{episode_name}.mp4"
        )
        frames, _, _ = read_video(str(path), pts_unit="sec", output_format="THWC")
        videos[key] = frames.numpy()
        if len(frames) != len(frame_table):
            raise ValueError(
                f"{key}: video frames={len(frames)} parquet rows={len(frame_table)}"
            )
    return frame_table, videos


def _q01_q99_normalize(values: np.ndarray, stats: dict) -> np.ndarray:
    q01 = np.asarray(stats["q01"], dtype=np.float32)
    q99 = np.asarray(stats["q99"], dtype=np.float32)
    scale = np.maximum(q99 - q01, 1e-6)
    return np.clip(2.0 * (values.astype(np.float32) - q01) / scale - 1.0, -1.0, 1.0)


def _build_brain_obs(
    videos: dict[str, np.ndarray],
    *,
    frame_indices: np.ndarray,
    prompt: str,
) -> dict:
    def resize_to_droid(frames: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
        _, _, height, width = tensor.shape
        target_aspect = 320 / 180
        source_aspect = width / height
        if source_aspect < target_aspect:
            crop_height = max(1, round(width / target_aspect))
            top = (height - crop_height) // 2
            tensor = tensor[:, :, top : top + crop_height, :]
        elif source_aspect > target_aspect:
            crop_width = max(1, round(height * target_aspect))
            left = (width - crop_width) // 2
            tensor = tensor[:, :, :, left : left + crop_width]
        tensor = F.interpolate(
            tensor, size=(180, 320), mode="bilinear", align_corners=False
        )
        return (
            tensor.round()
            .clamp_(0, 255)
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .numpy()
        )

    obs = {
        droid_key: resize_to_droid(videos[robotwin_key][frame_indices])
        for robotwin_key, droid_key in zip(ROBOTWIN_VIDEO_KEYS, DROID_VIDEO_KEYS)
    }
    # The checkpoint only has oxe_droid normalization metadata (8-D single-arm).
    # Use neutral pseudo-state for the brain action branch; the student target
    # below receives the real normalized 14-D Aloha state.
    obs["state.joint_position"] = np.zeros((1, 7), dtype=np.float64)
    obs["state.gripper_position"] = np.zeros((1, 1), dtype=np.float64)
    obs["annotation.language.action_text"] = prompt
    return obs


def _normalized_brain_input(policy: GrootSimPolicy, obs: dict) -> dict:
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


def _student_target(
    frame_table: pd.DataFrame,
    *,
    step: int,
    action_horizon: int,
    stats: dict,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    state_raw = np.asarray(frame_table.iloc[step]["observation.state"], dtype=np.float32)
    action_rows = [
        np.asarray(frame_table.iloc[min(step + offset, len(frame_table) - 1)]["action"])
        for offset in range(action_horizon)
    ]
    action_raw = np.stack(action_rows).astype(np.float32)
    state_norm = _q01_q99_normalize(state_raw, stats["observation.state"])
    action_norm = _q01_q99_normalize(action_raw, stats["action"])

    state = torch.zeros((1, 1, 64), device=device, dtype=torch.bfloat16)
    actions = torch.zeros((1, action_horizon, 32), device=device, dtype=torch.bfloat16)
    mask = torch.zeros_like(actions, dtype=torch.bool)
    state[..., :14] = torch.as_tensor(state_norm, device=device, dtype=torch.bfloat16)
    actions[..., :14] = torch.as_tensor(action_norm, device=device, dtype=torch.bfloat16)
    mask[..., :14] = True
    return state, actions, mask


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="./checkpoints/DreamZero-DROID")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--task", default="adjust_bottle")
    parser.add_argument("--episode-start", type=int, default=0)
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--max-chunks-per-episode", type=int, default=2)
    parser.add_argument("--action-horizon", type=int, default=24)
    parser.add_argument("--frames-per-refresh", type=int, default=4)
    parser.add_argument("--target-seq-len", type=int, default=1760)
    parser.add_argument("--output-dir", default="./data/fast_slow_robotwin_cache_smoke_v1")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "localhost")
        os.environ.setdefault("MASTER_PORT", "29505")
        dist.init_process_group(backend="gloo", world_size=1, rank=0)

    dataset_root = Path(args.dataset_root).resolve()
    task_root = dataset_root / args.task
    model_path = Path(args.model_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    episode_ids = list(
        range(args.episode_start, args.episode_start + args.num_episodes)
    )
    info = _load_json(task_root / "meta" / "info.json")
    stats = _load_json(task_root / "meta" / "stats_gr00t.json")
    if int(info["fps"]) != 15:
        raise ValueError(f"expected RoboTwin fps=15, got {info['fps']}")

    write_manifest(
        output_dir,
        {
            "source_model": str(model_path),
            "source_dataset": str(dataset_root),
            "tasks": [args.task],
            "episodes": episode_ids,
            "action_horizon": args.action_horizon,
            "frames_per_refresh": args.frames_per_refresh,
            "target_seq_len": args.target_seq_len,
            "world_dim": 5120,
            "action_dim": 32,
            "real_action_dim": 14,
            "state_dim": 64,
            "real_state_dim": 14,
            "dtype": "bfloat16",
            "action_mask": "robotwin_14_only",
            "action_source": "robotwin_ground_truth_absolute_q01_q99",
            "world_source": "dreamzero_droid_14b_zero_pseudo_state",
            "camera_mapping": dict(zip(ROBOTWIN_VIDEO_KEYS, DROID_VIDEO_KEYS)),
            "window_storage": "one_block_per_chunk",
        },
    )

    print(f"Loading frozen DROID 14B world encoder from {model_path} ...", flush=True)
    policy = GrootSimPolicy(
        embodiment_tag=EmbodimentTag.OXE_DROID,
        model_path=str(model_path),
        device=args.device,
        # The full DreamZero checkpoint immediately overwrites DiT parameters.
        # Avoid downloading/loading the redundant 61-GiB base Wan DiT first.
        model_config_overrides=["action_head_cfg.config.skip_component_loading=true"],
    )
    policy.trained_model.requires_grad_(False)
    policy.trained_model.eval()
    device = next(policy.trained_model.parameters()).device

    captured: dict[str, torch.Tensor | None] = {"vl": None}

    def _hook(_module, hook_args):
        x = hook_args[0] if hook_args else None
        if (
            isinstance(x, torch.Tensor)
            and x.ndim == 3
            and x.shape[1] == args.target_seq_len
        ):
            captured["vl"] = x.detach().clone()

    handle = find_dit(policy).head.register_forward_pre_hook(_hook)
    created = 0
    skipped = 0
    try:
        for episode_index in episode_ids:
            prompt = _load_episode_text(task_root, episode_index)
            frame_table, videos = _load_episode(task_root, episode_index)
            reset_brain_causal_state(policy)
            print(
                f"task={args.task} episode={episode_index} frames={len(frame_table)} "
                f"prompt={prompt!r}",
                flush=True,
            )
            max_step = min(
                len(frame_table),
                args.max_chunks_per_episode * args.action_horizon,
            )
            # Unique across task-local episode IDs while retaining readable ordering.
            cache_episode_index = episode_index
            for chunk_index, step in enumerate(
                range(0, max_step, args.action_horizon)
            ):
                if chunk_index == 0:
                    frame_indices = np.asarray([step])
                else:
                    frame_indices = np.arange(
                        max(0, step - args.frames_per_refresh + 1), step + 1
                    )
                    if len(frame_indices) < args.frames_per_refresh:
                        frame_indices = np.pad(
                            frame_indices,
                            (args.frames_per_refresh - len(frame_indices), 0),
                            mode="edge",
                        )
                obs = _build_brain_obs(
                    videos,
                    frame_indices=frame_indices,
                    prompt=prompt,
                )
                normalized = _normalized_brain_input(policy, obs)
                captured["vl"] = None

                torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.inference_mode():
                    policy.trained_model.lazy_joint_video_action_causal(normalized)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                vl_embs = captured["vl"]
                if vl_embs is None:
                    raise RuntimeError(
                        f"episode={episode_index} chunk={chunk_index}: no "
                        f"seq_len={args.target_seq_len} vl_embs captured"
                    )

                state, actions, action_mask = _student_target(
                    frame_table,
                    step=step,
                    action_horizon=args.action_horizon,
                    stats=stats,
                    device=device,
                )
                path, was_created = save_sample_atomic(
                    output_dir,
                    episode_index=cache_episode_index,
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
                    f"  chunk={chunk_index} step={step} frames={frame_indices.tolist()} "
                    f"vl={tuple(vl_embs.shape)} target={tuple(actions.shape)} "
                    f"mask_true={int(action_mask.sum())} time={elapsed:.2f}s "
                    f"{'saved' if was_created else 'exists'} {path}",
                    flush=True,
                )
    finally:
        handle.remove()
        reset_brain_causal_state(policy)

    cache = FastSlowOfflineCache(output_dir)
    blocks, target = cache.load_window(
        len(cache) - 1, max_blocks=9, keep_first_block=True
    )
    print("\n================ RoboTwin transfer cache ================")
    print(f"  created={created} skipped={skipped} samples={len(cache)}")
    print(f"  last_window_blocks={len(blocks)}")
    print(
        f"  state={tuple(target['state'].shape)} "
        f"action={tuple(target['teacher_actions'].shape)} "
        f"mask_true={int(target['action_mask'].sum())}"
    )
    print("PASS: RoboTwin frames/labels + frozen DROID world features cached.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
