"""测试 LeRobot v3 数据集元数据解析、特征映射与 episode 读取。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lerobot_replay.config import TargetConfig
from lerobot_replay.dataset import LeRobotV3Dataset, resample_trajectory


def make_synthetic_v3_dataset(root: Path, *, fps: float = 20.0) -> Path:
    meta_dir = root / "meta"
    ep_dir = meta_dir / "episodes" / "chunk-000"
    data_dir = root / "data" / "chunk-000"
    ep_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    info = {
        "codebase_version": "v3.0",
        "robot_type": "test_bot",
        "total_episodes": 2,
        "total_frames": 7,
        "fps": fps,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": {
            "custom_action": {
                "dtype": "float32",
                "shape": [3],
                "names": ["j0", "j1", "grip"],
            },
            "observation.state": {
                "dtype": "float32",
                "shape": [3],
                "names": ["s_j0", "s_j1", "s_grip"],
            },
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info), encoding="utf-8")

    ep_table = pa.table(
        {
            "episode_index": pa.array([0, 1], type=pa.int64()),
            "length": pa.array([3, 4], type=pa.int64()),
            "data/chunk_index": pa.array([0, 0], type=pa.int64()),
            "data/file_index": pa.array([0, 0], type=pa.int64()),
            "tasks": pa.array([["pick bottle"], ["place box"]]),
        }
    )
    pq.write_table(ep_table, ep_dir / "file-000.parquet")

    # 刻意打乱 episode 0 的 frame_index 顺序，确认加载器会按 frame_index 排序
    data_table = pa.table(
        {
            "episode_index": pa.array([0, 0, 0, 1, 1, 1, 1], type=pa.int64()),
            "frame_index": pa.array([2, 0, 1, 0, 1, 2, 3], type=pa.int64()),
            "custom_action": pa.array(
                [
                    [0.3, 0.4, 1.0],
                    [0.1, 0.2, 0.0],
                    [0.2, 0.3, 0.5],
                    [1.0, 2.0, 0.0],
                    [1.1, 2.1, 0.2],
                    [1.2, 2.2, 0.8],
                    [1.3, 2.3, 1.0],
                ],
                type=pa.list_(pa.float32()),
            ),
            "observation.state": pa.array(
                [
                    [9.3, 9.4, 1.0],
                    [9.1, 9.2, 0.0],
                    [9.2, 9.3, 0.5],
                    [8.0, 8.1, 0.0],
                    [8.2, 8.3, 0.2],
                    [8.4, 8.5, 0.8],
                    [8.6, 8.7, 1.0],
                ],
                type=pa.list_(pa.float32()),
            ),
        }
    )
    pq.write_table(data_table, data_dir / "file-000.parquet")
    return root


def test_load_episodes_and_resolve_by_names_and_indices(tmp_path: Path) -> None:
    ds_root = make_synthetic_v3_dataset(tmp_path / "ds", fps=20.0)
    ds = LeRobotV3Dataset(ds_root)
    assert len(ds.episodes) == 2
    assert ds.episodes[0].length == 3
    assert ds.episodes[0].duration_s == pytest.approx(0.15)
    assert ds.episodes[1].tasks == ("place box",)

    targets = (
        TargetConfig(
            name="arm",
            topic="/arm",
            feature="custom_action",
            names=("j1", "j0"),  # 反向顺序测试按名称映射
            home_position=(0.0, 0.0),
        ),
        TargetConfig(
            name="grip",
            topic="/grip",
            feature="custom_action",
            start_feature="observation.state",
            indices=(2,),
            scale=100.0,
            offset=1.0,
            home_position=(0.0,),
        ),
    )
    resolved = ds.resolve_targets(targets)
    assert resolved[0].indices == (1, 0)
    assert resolved[1].indices == (2,)
    assert resolved[1].start_indices == (2,)

    traj = ds.load_episode(0, resolved)
    assert traj.num_frames == 3
    np.testing.assert_allclose(traj.frames["arm"][0], [0.2, 0.1], atol=1e-6)
    np.testing.assert_allclose(traj.frames["arm"][1], [0.3, 0.2], atol=1e-6)
    np.testing.assert_allclose(traj.frames["arm"][2], [0.4, 0.3], atol=1e-6)
    np.testing.assert_allclose(traj.frames["grip"][:, 0], [1.0, 51.0, 101.0], atol=1e-5)
    np.testing.assert_allclose(traj.start_positions["grip"], [1.0], atol=1e-5)


def test_reject_non_v3_dataset(tmp_path: Path) -> None:
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir(parents=True)
    (meta_dir / "info.json").write_text(
        json.dumps({"codebase_version": "v2.1", "fps": 30, "features": {}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="仅支持 LeRobot v3"):
        LeRobotV3Dataset(tmp_path)


def test_reject_missing_feature_name(tmp_path: Path) -> None:
    ds_root = make_synthetic_v3_dataset(tmp_path / "ds")
    ds = LeRobotV3Dataset(ds_root)
    bad_target = (
        TargetConfig(
            name="arm",
            topic="/arm",
            feature="custom_action",
            names=("nonexistent",),
            home_position=(0.0,),
        ),
    )
    with pytest.raises(ValueError, match="找不到名称"):
        ds.resolve_targets(bad_target)


def test_resample_trajectory_slow_motion_linear_interpolation(tmp_path: Path) -> None:
    ds_root = make_synthetic_v3_dataset(tmp_path / "ds", fps=30.0)
    ds = LeRobotV3Dataset(ds_root)
    targets = (
        TargetConfig(
            name="arm",
            topic="/arm",
            feature="custom_action",
            indices=(0, 1),
            home_position=(0.0, 0.0),
        ),
        TargetConfig(
            name="grip",
            topic="/grip",
            feature="custom_action",
            indices=(2,),
            scale=100.0,
            home_position=(0.0,),
        ),
    )
    resolved = ds.resolve_targets(targets)
    traj = ds.load_episode(0, resolved)
    # 原始 3 帧: arm=[[0.1, 0.2], [0.2, 0.3], [0.3, 0.4]], grip=[[0], [50], [100]]
    # 0.5x 慢放且保持 30 Hz -> 5 帧，中间做线性插值
    slow = resample_trajectory(traj, source_fps=30.0, publish_hz=30.0, speed=0.5)
    assert slow.fps == 30.0
    assert slow.num_frames == 5
    np.testing.assert_allclose(
        slow.frames["arm"],
        [
            [0.10, 0.20],
            [0.15, 0.25],
            [0.20, 0.30],
            [0.25, 0.35],
            [0.30, 0.40],
        ],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        slow.frames["grip"][:, 0],
        [0.0, 25.0, 50.0, 75.0, 100.0],
        atol=1e-5,
    )

    # 1.0x 且 publish_hz == source_fps 原样返回
    same = resample_trajectory(traj, source_fps=30.0, publish_hz=30.0, speed=1.0)
    assert same.num_frames == 3
    np.testing.assert_array_equal(same.frames["arm"], traj.frames["arm"])

    # 2.0x 且 30 Hz -> 2 帧（首尾点）
    fast = resample_trajectory(traj, source_fps=30.0, publish_hz=30.0, speed=2.0)
    assert fast.num_frames == 2
    np.testing.assert_allclose(fast.frames["arm"][0], [0.1, 0.2], atol=1e-6)
    np.testing.assert_allclose(fast.frames["arm"][1], [0.3, 0.4], atol=1e-6)
