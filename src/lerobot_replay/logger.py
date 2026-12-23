"""轨迹重放与实时反馈 CSV 日志记录器。"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import TextIO

import numpy as np

from .dataset import ResolvedTarget
from .rosbridge import FeedbackSample


class EpisodeCsvLogger:
    """将单次 episode 重放的下发命令与实时反馈写入 CSV。"""

    def __init__(
        self,
        log_dir: Path,
        episode_index: int,
        targets: Sequence[ResolvedTarget],
        *,
        timestamp: datetime | None = None,
    ) -> None:
        self.log_dir = log_dir.expanduser().resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = (timestamp or datetime.now()).strftime("%Y%m%d_%H%M%S")
        self.path = self.log_dir / f"replay_ep{episode_index:03d}_{ts}.csv"
        self._targets = tuple(targets)
        self._file: TextIO = self.path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self.row_count = 0

        header: list[str] = ["event", "step", "wall_time_ns", "elapsed_s"]
        for rt in self._targets:
            dim = len(rt.indices)
            name = rt.config.name
            header.extend(f"cmd_{name}_{i}" for i in range(dim))
            if rt.config.feedback_topic is not None:
                header.extend(f"fb_{name}_{i}" for i in range(dim))
                header.append(f"fb_{name}_age_ms")
        self._writer.writerow(header)

    def write(
        self,
        *,
        event: str,
        step: int,
        wall_time_ns: int,
        elapsed_s: float,
        commands: Mapping[str, Sequence[float] | np.ndarray],
        feedbacks: Mapping[str, FeedbackSample | None],
    ) -> None:
        row: list[object] = [event, step, wall_time_ns, f"{elapsed_s:.6f}"]
        for rt in self._targets:
            dim = len(rt.indices)
            name = rt.config.name
            cmd = commands[name]
            cmd_vals = cmd.tolist() if isinstance(cmd, np.ndarray) else list(cmd)
            row.extend(f"{float(v):.6f}" for v in cmd_vals)

            if rt.config.feedback_topic is not None:
                sample = feedbacks.get(name)
                if sample is None:
                    row.extend("" for _ in range(dim))
                    row.append("")
                else:
                    for i in range(dim):
                        if i < len(sample.position):
                            row.append(f"{sample.position[i]:.6f}")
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
