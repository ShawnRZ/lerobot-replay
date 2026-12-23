"""轨迹重放与实时观测 CSV 日志记录器。"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TextIO

import numpy as np

from .config import JOINT_STATE_MSG_TYPE, POSE_STAMPED_MSG_TYPE, RecordConfig
from .dataset import ResolvedTarget
from .rosbridge import POSE_FIELD_SUFFIXES, RecordSample


def record_field_names(rec: RecordConfig) -> tuple[str, ...]:
    """返回单条 record 对应的 CSV 数值列名（不含 age_ms）。"""
    if rec.msg_type == JOINT_STATE_MSG_TYPE:
        if rec.dim is None:
            raise ValueError(f"record {rec.name!r} 缺少 dim")
        return tuple(f"rec_{rec.name}_{i}" for i in range(rec.dim))
    if rec.msg_type == POSE_STAMPED_MSG_TYPE:
        return tuple(f"rec_{rec.name}_{suffix}" for suffix in POSE_FIELD_SUFFIXES)
    raise ValueError(f"不支持的 record 消息类型: {rec.msg_type!r}")


class EpisodeCsvLogger:
    """将单次 episode 重放的下发命令与所有 records 实时观测写入 CSV。"""

    def __init__(
        self,
        log_dir: Path,
        episode_index: int,
        targets: Sequence[ResolvedTarget],
        records: Sequence[RecordConfig] = (),
        *,
        timestamp: datetime | None = None,
    ) -> None:
        self.log_dir = log_dir.expanduser().resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = (timestamp or datetime.now()).strftime("%Y%m%d_%H%M%S")
        self.path = self.log_dir / f"replay_ep{episode_index:03d}_{ts}.csv"
        self._targets = tuple(targets)
        self._records = tuple(records)
        self._record_dims = tuple(len(record_field_names(rec)) for rec in self._records)
        self._file: TextIO = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self.row_count = 0

        header: list[str] = ["event", "step", "wall_time_ns", "elapsed_s"]
        for rt in self._targets:
            dim = len(rt.indices)
            name = rt.config.name
            header.extend(f"cmd_{name}_{i}" for i in range(dim))
        for rec in self._records:
            header.extend(record_field_names(rec))
            header.append(f"rec_{rec.name}_age_ms")
        self._writer.writerow(header)

    def write(
        self,
        *,
        event: str,
        step: int,
        wall_time_ns: int,
        elapsed_s: float,
        commands: Mapping[str, Sequence[float] | np.ndarray],
        records: Mapping[str, RecordSample | None],
    ) -> None:
        row: list[object] = [event, step, wall_time_ns, f"{elapsed_s:.6f}"]
        for rt in self._targets:
            name = rt.config.name
            cmd = commands[name]
            cmd_vals = cmd.tolist() if isinstance(cmd, np.ndarray) else list(cmd)
            row.extend(f"{float(v):.6f}" for v in cmd_vals)

        for rec, dim in zip(self._records, self._record_dims, strict=True):
            sample = records.get(rec.name)
            if sample is None:
                row.extend("" for _ in range(dim))
                row.append("")
            else:
                for i in range(dim):
                    if i < len(sample.values):
                        row.append(f"{sample.values[i]:.6f}")
                    else:
                        row.append("")
                age_ms = (wall_time_ns - sample.recv_time_ns) / 1_000_000.0
                row.append(f"{age_ms:.3f}")

        self._writer.writerow(row)
        self.row_count += 1

    def close(self) -> None:
        if not self._file.closed:
            self._file.flush()
            self._file.close()
