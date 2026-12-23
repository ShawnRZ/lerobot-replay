"""LeRobot v3 数据集元数据与 episode 轨迹读取。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .config import TargetConfig


@dataclass(frozen=True)
class EpisodeInfo:
    episode_index: int
    length: int
    duration_s: float
    data_chunk_index: int
    data_file_index: int
    tasks: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResolvedTarget:
    config: TargetConfig
    feature: str
    indices: tuple[int, ...]
    start_feature: str
    start_indices: tuple[int, ...]


@dataclass(frozen=True)
class EpisodeTrajectory:
    episode: EpisodeInfo
    fps: float
    start_positions: dict[str, np.ndarray]
    frames: dict[str, np.ndarray]

    @property
    def num_frames(self) -> int:
        if not self.frames:
            return 0
        first = next(iter(self.frames.values()))
        return int(first.shape[0])


def resample_trajectory(
    trajectory: EpisodeTrajectory,
    *,
    source_fps: float,
    publish_hz: float,
    speed: float = 1.0,
) -> EpisodeTrajectory:
    """按播放速度倍率与目标下发频率对轨迹做时间拉伸和线性插值重采样。

    - speed=0.5, publish_hz=source_fps: 半速慢放，通过帧间线性插值保持高频平滑下发。
    - speed=1.0, publish_hz==source_fps: 原样返回，不做插值改动。
    """
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("source_fps 必须为正有限数值")
    if not math.isfinite(publish_hz) or publish_hz <= 0:
        raise ValueError("publish_hz 必须为正有限数值")
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("speed 必须为正有限数值")

    num_frames = trajectory.num_frames
    if num_frames <= 1 or (
        math.isclose(speed, 1.0, rel_tol=0.0, abs_tol=1e-12)
        and math.isclose(publish_hz, source_fps, rel_tol=0.0, abs_tol=1e-12)
    ):
        return replace(trajectory, fps=publish_hz)

    out_intervals = max(1, round((num_frames - 1) * publish_hz / (source_fps * speed)))
    out_frames = out_intervals + 1
    u = np.linspace(0.0, float(num_frames - 1), out_frames, dtype=np.float64)
    idx0 = np.floor(u).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, num_frames - 1)
    alpha = (u - idx0)[:, None]

    resampled_frames: dict[str, np.ndarray] = {}
    for name, arr in trajectory.frames.items():
        interp = (1.0 - alpha) * arr[idx0] + alpha * arr[idx1]
        resampled_frames[name] = np.ascontiguousarray(interp, dtype=np.float64)

    return replace(trajectory, fps=publish_hz, frames=resampled_frames)


def _extract_feature_dim(feat_meta: dict[str, Any], feat_name: str) -> int:
    shape = feat_meta.get("shape")
    if not isinstance(shape, list) or len(shape) == 0:
        raise ValueError(f"特征 {feat_name!r} 缺少有效的 shape 定义: {shape!r}")
    if len(shape) != 1 or not isinstance(shape[0], int) or shape[0] <= 0:
        raise ValueError(f"特征 {feat_name!r} 仅支持 1 维向量，当前 shape={shape!r}")
    return shape[0]


def _extract_feature_names(feat_meta: dict[str, Any]) -> list[str] | None:
    raw_names = feat_meta.get("names")
    if raw_names is None:
        return None
    if isinstance(raw_names, list) and all(isinstance(x, str) for x in raw_names):
        return list(raw_names)
    if isinstance(raw_names, dict):
        # 某些 LeRobot 数据集将 names 写为 {"motors": [...]} 等单键字典
        list_values = [
            v
            for v in raw_names.values()
            if isinstance(v, list) and all(isinstance(x, str) for x in v)
        ]
        if len(list_values) == 1:
            return list(list_values[0])
    return None


def _resolve_indices_for_feature(
    features_meta: dict[str, Any],
    feature_name: str,
    target: TargetConfig,
) -> tuple[int, ...]:
    if feature_name not in features_meta:
        available = ", ".join(sorted(features_meta.keys()))
        raise ValueError(
            f"数据集缺少特征 {feature_name!r}（目标 {target.name!r}）。可用特征: {available}"
        )

    feat_meta = features_meta[feature_name]
    if not isinstance(feat_meta, dict):
        raise TypeError(f"特征 {feature_name!r} 元信息格式无效")

    dim = _extract_feature_dim(feat_meta, feature_name)

    if target.indices is not None:
        for idx in target.indices:
            if idx < 0 or idx >= dim:
                raise ValueError(
                    f"目标 {target.name!r} 的索引 {idx} 超出特征 {feature_name!r} 维度范围 [0, {dim})"
                )
        resolved = target.indices
    elif target.names is not None:
        available_names = _extract_feature_names(feat_meta)
        if available_names is None:
            raise ValueError(
                f"目标 {target.name!r} 使用了 names 匹配，但数据集特征 {feature_name!r} 未定义字符串列表 names"
            )
        name_to_idx = {name: i for i, name in enumerate(available_names)}
        missing = [n for n in target.names if n not in name_to_idx]
        if missing:
            raise ValueError(
                f"目标 {target.name!r} 在特征 {feature_name!r} 中找不到名称 {missing}。"
                f"可用名称: {available_names}"
            )
        resolved = tuple(name_to_idx[n] for n in target.names)
    else:
        resolved = tuple(range(dim))

    if len(resolved) != len(target.home_position):
        raise ValueError(
            f"目标 {target.name!r} 解析出的维度 ({len(resolved)}) "
            f"与 home_position 长度 ({len(target.home_position)}) 不一致"
        )
    return resolved


def _column_to_2d_array(raw_values: list[Any], feature_name: str) -> np.ndarray:
    if len(raw_values) == 0:
        return np.empty((0, 0), dtype=np.float64)
    first = raw_values[0]
    if isinstance(first, (list, tuple, np.ndarray)):
        arr = np.asarray(raw_values, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
    else:
        arr = np.asarray(raw_values, dtype=np.float64)[:, None]
    if arr.ndim != 2:
        raise ValueError(
            f"特征列 {feature_name!r} 解析后必须为 2 维数组，当前 shape={arr.shape}"
        )
    return arr


class LeRobotV3Dataset:
    """只读 LeRobot v3.0 数据集访问器。"""

    def __init__(self, root: Path) -> None:
        self.root = root.expanduser().resolve()
        info_path = self.root / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"未找到 LeRobot v3 元数据文件: {info_path}")

        with info_path.open("r", encoding="utf-8") as fh:
            info = json.load(fh)

        self.codebase_version: str = str(info.get("codebase_version", ""))
        if not self.codebase_version.startswith("v3"):
            raise ValueError(
                f"仅支持 LeRobot v3 格式数据集，当前 codebase_version={self.codebase_version!r}"
            )

        fps = info.get("fps")
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0:
            raise ValueError(f"meta/info.json 中的 fps 无效: {fps!r}")
        self.fps: float = float(fps)

        self.robot_type: str = str(info.get("robot_type", "unknown"))
        self.total_episodes: int = int(info.get("total_episodes", 0))
        self.total_frames: int = int(info.get("total_frames", 0))
        self.data_path_template: str = str(
            info.get(
                "data_path",
                "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            )
        )
        features = info.get("features")
        if not isinstance(features, dict):
            raise TypeError("meta/info.json 缺少有效的 features 字段")
        self.features: dict[str, Any] = features

        self.episodes: tuple[EpisodeInfo, ...] = self._load_episodes()
        self._episode_map: dict[int, EpisodeInfo] = {
            ep.episode_index: ep for ep in self.episodes
        }

    def _load_episodes(self) -> tuple[EpisodeInfo, ...]:
        episodes_dir = self.root / "meta" / "episodes"
        if not episodes_dir.is_dir():
            raise FileNotFoundError(
                f"未找到 LeRobot v3 episode 元数据目录: {episodes_dir}"
            )

        parquet_files = sorted(episodes_dir.rglob("*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"目录 {episodes_dir} 下未找到任何 .parquet 文件")

        episodes: list[EpisodeInfo] = []
        required_cols = (
            "episode_index",
            "length",
            "data/chunk_index",
            "data/file_index",
        )
        for pq_path in parquet_files:
            schema_names = set(pq.read_schema(pq_path).names)
            missing = [c for c in required_cols if c not in schema_names]
            if missing:
                raise ValueError(f"episode 元数据文件 {pq_path} 缺少必需列: {missing}")

            cols = list(required_cols)
            has_tasks = "tasks" in schema_names
            if has_tasks:
                cols.append("tasks")

            table = pq.read_table(pq_path, columns=cols)
            data = table.to_pydict()
            num_rows = table.num_rows
            for i in range(num_rows):
                ep_idx = int(data["episode_index"][i])
                length = int(data["length"][i])
                chunk_idx = int(data["data/chunk_index"][i])
                file_idx = int(data["data/file_index"][i])
                raw_tasks = data["tasks"][i] if has_tasks else None
                tasks = (
                    tuple(str(t) for t in raw_tasks)
                    if isinstance(raw_tasks, list)
                    else ()
                )
                episodes.append(
                    EpisodeInfo(
                        episode_index=ep_idx,
                        length=length,
                        duration_s=length / self.fps,
                        data_chunk_index=chunk_idx,
                        data_file_index=file_idx,
                        tasks=tasks,
                    )
                )

        episodes.sort(key=lambda ep: ep.episode_index)
        return tuple(episodes)

    def get_episode(self, episode_index: int) -> EpisodeInfo:
        if episode_index not in self._episode_map:
            raise KeyError(f"Episode {episode_index} 不存在")
        return self._episode_map[episode_index]

    def resolve_targets(
        self, targets: tuple[TargetConfig, ...]
    ) -> tuple[ResolvedTarget, ...]:
        resolved: list[ResolvedTarget] = []
        for target in targets:
            action_indices = _resolve_indices_for_feature(
                self.features, target.feature, target
            )
            start_feature = target.effective_start_feature
            if start_feature == target.feature:
                start_indices = action_indices
            else:
                start_indices = _resolve_indices_for_feature(
                    self.features, start_feature, target
                )
            resolved.append(
                ResolvedTarget(
                    config=target,
                    feature=target.feature,
                    indices=action_indices,
                    start_feature=start_feature,
                    start_indices=start_indices,
                )
            )
        return tuple(resolved)

    def load_episode(
        self,
        episode_index: int,
        resolved_targets: tuple[ResolvedTarget, ...],
        *,
        fps_override: float | None = None,
    ) -> EpisodeTrajectory:
        ep = self.get_episode(episode_index)
        data_file = self.root / self.data_path_template.format(
            chunk_index=ep.data_chunk_index,
            file_index=ep.data_file_index,
        )
        if not data_file.is_file():
            raise FileNotFoundError(
                f"Episode {episode_index} 对应的数据文件不存在: {data_file}"
            )

        feature_cols: list[str] = []
        for rt in resolved_targets:
            if rt.feature not in feature_cols:
                feature_cols.append(rt.feature)
            if rt.start_feature not in feature_cols:
                feature_cols.append(rt.start_feature)

        read_cols = ["episode_index", "frame_index", *feature_cols]
        table = pq.read_table(
            data_file,
            columns=read_cols,
            filters=[("episode_index", "==", episode_index)],
        )
        if table.num_rows == 0:
            raise ValueError(
                f"在 {data_file} 中未找到 episode_index={episode_index} 的帧数据"
            )

        frame_indices = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
        order = np.argsort(frame_indices, kind="stable")

        feature_arrays: dict[str, np.ndarray] = {}
        for col in feature_cols:
            arr = _column_to_2d_array(table[col].to_pylist(), col)
            feature_arrays[col] = arr[order]

        start_positions: dict[str, np.ndarray] = {}
        frames: dict[str, np.ndarray] = {}
        for rt in resolved_targets:
            cfg = rt.config
            act_arr = (
                feature_arrays[rt.feature][:, list(rt.indices)] * cfg.scale + cfg.offset
            )
            start_arr = (
                feature_arrays[rt.start_feature][0, list(rt.start_indices)] * cfg.scale
                + cfg.offset
            )
            frames[cfg.name] = np.ascontiguousarray(act_arr, dtype=np.float64)
            start_positions[cfg.name] = np.ascontiguousarray(
                start_arr, dtype=np.float64
            )

        effective_fps = fps_override if fps_override is not None else self.fps
        return EpisodeTrajectory(
            episode=ep,
            fps=effective_fps,
            start_positions=start_positions,
            frames=frames,
        )
