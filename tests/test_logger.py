"""测试重放与 records 实时观测 CSV 日志记录器。"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from lerobot_replay.config import (
    JOINT_STATE_MSG_TYPE,
    POSE_STAMPED_MSG_TYPE,
    RecordConfig,
    TargetConfig,
)
from lerobot_replay.dataset import ResolvedTarget
from lerobot_replay.logger import EpisodeCsvLogger
from lerobot_replay.rosbridge import RecordSample


def test_episode_csv_logger_writes_commands_joints_and_pose(tmp_path: Path) -> None:
    targets = (
        ResolvedTarget(
            config=TargetConfig(
                name="arm",
                topic="/motion_target/arm",
                home_position=(0.0, 0.0),
            ),
            feature="action",
            indices=(0, 1),
            start_feature="action",
            start_indices=(0, 1),
        ),
    )
    records = (
        RecordConfig(
            name="arm",
            topic="/hdas/feedback_arm",
            msg_type=JOINT_STATE_MSG_TYPE,
            dim=2,
        ),
        RecordConfig(
            name="ee_pose",
            topic="/motion_control/pose_ee_arm",
            msg_type=POSE_STAMPED_MSG_TYPE,
        ),
    )
    ts = datetime(2026, 12, 23, 18, 5, 0)
    logger = EpisodeCsvLogger(tmp_path / "logs", 5, targets, records, timestamp=ts)
    try:
        logger.write(
            event="sync_start",
            step=-1,
            wall_time_ns=1_005_000_000,
            elapsed_s=0.0,
            commands={"arm": np.array([0.1, 0.2])},
            records={
                "arm": RecordSample(values=(0.09, 0.21), recv_time_ns=1_000_000_000),
                "ee_pose": RecordSample(
                    values=(0.3, 0.4, 0.9, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
                    recv_time_ns=1_002_000_000,
                ),
            },
        )
        logger.write(
            event="step",
            step=0,
            wall_time_ns=1_033_333_333,
            elapsed_s=0.033333,
            commands={"arm": np.array([0.3, 0.4])},
            records={"arm": None, "ee_pose": None},
        )
    finally:
        logger.close()

    assert (
        logger.path
        == (tmp_path / "logs" / "replay_ep005_20261223_180500.csv").resolve()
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
        "rec_arm_0",
        "rec_arm_1",
        "rec_arm_age_ms",
        "rec_ee_pose_x",
        "rec_ee_pose_y",
        "rec_ee_pose_z",
        "rec_ee_pose_qx",
        "rec_ee_pose_qy",
        "rec_ee_pose_qz",
        "rec_ee_pose_qw",
        "rec_ee_pose_roll",
        "rec_ee_pose_pitch",
        "rec_ee_pose_yaw",
        "rec_ee_pose_age_ms",
    ]
    assert rows[1][0:2] == ["sync_start", "-1"]
    assert rows[1][4:9] == ["0.100000", "0.200000", "0.090000", "0.210000", "5.000"]
    assert rows[1][9:20] == [
        "0.300000",
        "0.400000",
        "0.900000",
        "0.000000",
        "0.000000",
        "0.000000",
        "1.000000",
        "0.000000",
        "0.000000",
        "0.000000",
        "3.000",
    ]
    assert rows[2][6:20] == [""] * 14
