"""测试重放与实时反馈 CSV 日志记录器。"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from lerobot_replay.config import TargetConfig
from lerobot_replay.dataset import ResolvedTarget
from lerobot_replay.logger import EpisodeCsvLogger
from lerobot_replay.rosbridge import FeedbackSample


def test_episode_csv_logger_writes_commands_and_feedback(tmp_path: Path) -> None:
    targets = (
        ResolvedTarget(
            config=TargetConfig(
                name="arm",
                topic="/motion_target/arm",
                feedback_topic="/hdas/feedback_arm",
                home_position=(0.0, 0.0),
            ),
            feature="action",
            indices=(0, 1),
            start_feature="action",
            start_indices=(0, 1),
        ),
        ResolvedTarget(
            config=TargetConfig(
                name="grip",
                topic="/motion_target/grip",
                feedback_topic=None,
                home_position=(100.0,),
            ),
            feature="action",
            indices=(2,),
            start_feature="action",
            start_indices=(2,),
        ),
    )
    ts = datetime(2026, 12, 23, 17, 40, 0)
    logger = EpisodeCsvLogger(tmp_path / "logs", 5, targets, timestamp=ts)
    try:
        logger.write(
            event="sync_start",
            step=-1,
            wall_time_ns=1_005_000_000,
            elapsed_s=0.0,
            commands={"arm": np.array([0.1, 0.2]), "grip": np.array([100.0])},
            feedbacks={
                "arm": FeedbackSample(
                    position=(0.09, 0.21),
                    recv_time_ns=1_000_000_000,
                )
            },
        )
        logger.write(
            event="step",
            step=0,
            wall_time_ns=1_033_333_333,
            elapsed_s=0.033333,
            commands={"arm": np.array([0.3, 0.4]), "grip": np.array([0.0])},
            feedbacks={"arm": None},
        )
    finally:
        logger.close()

    assert (
        logger.path
        == (tmp_path / "logs" / "replay_ep005_20261223_174000.csv").resolve()
    )
    assert logger.row_count == 2

    with logger.path.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))

    assert rows[0] == [
        "event",
        "step",
        "wall_time_ns",
        "elapsed_s",
        "cmd_arm_0",
        "cmd_arm_1",
        "fb_arm_0",
        "fb_arm_1",
        "fb_arm_age_ms",
        "cmd_grip_0",
    ]
    assert rows[1][0:2] == ["sync_start", "-1"]
    assert rows[1][4:9] == ["0.100000", "0.200000", "0.090000", "0.210000", "5.000"]
    assert rows[1][9] == "100.000000"
    # 第二行无反馈时为空字符串
    assert rows[2][6:9] == ["", "", ""]
