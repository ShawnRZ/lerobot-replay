"""测试交互式 CLI 完整确认流程、倍速插值与日志录制提问。"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from lerobot_replay.cli import main
from tests.test_dataset import make_synthetic_v3_dataset


def _write_test_config(path: Path) -> Path:
    path.write_text(
        """
rosbridge:
  url: ws://127.0.0.1:9090
targets:
  - name: arm
    topic: /motion_target/arm
    feature: custom_action
    indices: [0, 1]
    home_position: [0.0, 0.0]
  - name: grip
    topic: /motion_target/grip
    feature: custom_action
    indices: [2]
    scale: 100.0
    home_position: [0.0]
records:
  - name: arm
    topic: /hdas/feedback_arm
    msg_type: sensor_msgs/msg/JointState
    dim: 2
  - name: ee_pose
    topic: /motion_control/pose_ee_arm
    msg_type: geometry_msgs/msg/PoseStamped
""",
        encoding="utf-8",
    )
    return path


def test_interactive_full_flow_default_logging_and_slow_interp_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds_root = make_synthetic_v3_dataset(tmp_path / "ds", fps=100.0)
    cfg_path = _write_test_config(tmp_path / "cfg.yaml")
    log_dir = tmp_path / "replay_logs"

    # 启动提问: 默认回车开启日志 -> 输入日志目录
    # 随后: 选 episode 0 -> 确认1(y) -> 下发频率回车(默认 100) -> 速度倍率 0.5(插值 3帧->5帧) -> 确认2(y) -> 确认3(y) -> 退出(q)
    inputs = iter(["", str(log_dir), "0", "y", "", "0.5", "y", "y", "q"])
    monkeypatch.setattr(
        "rich.console.Console.input", lambda self, prompt="": next(inputs)
    )

    rc = main([str(ds_root), "-c", str(cfg_path), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "日志录制已开启" in out
    assert "Episode 0 详情" in out
    assert "已发送 Episode 0 起始状态" in out
    assert "已线性插值重采样：原始 3 帧 (100 Hz) -> 5 帧" in out
    assert "轨迹执行完成" in out
    assert "已发送初始状态 (home_position)" in out
    assert "执行日志已保存" in out

    csv_files = list(log_dir.glob("replay_ep000_*.csv"))
    assert len(csv_files) == 1
    with csv_files[0].open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    # 1 header + 1 sync_start + 5 interpolated steps + 1 home = 8 行
    assert len(rows) == 8
    assert [r[0] for r in rows[1:]] == [
        "sync_start",
        "step",
        "step",
        "step",
        "step",
        "step",
        "home",
    ]
    # 校验插值后的中间帧 arm 值: (0.1+0.2)/2 = 0.15, (0.2+0.3)/2 = 0.25
    assert rows[3][4:6] == ["0.150000", "0.250000"]


def test_interactive_custom_fps_speed_retry_and_logging_disabled(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds_root = make_synthetic_v3_dataset(tmp_path / "ds", fps=30.0)
    cfg_path = _write_test_config(tmp_path / "cfg.yaml")

    # 关闭日志(n) -> 选 episode 0 -> 确认1(y) -> 无效频率(-5, abc) -> 120 Hz -> 无效倍率(0, bad) -> 回车(1.0x) -> 确认2(y) -> 确认3(n) -> 退出(q)
    inputs = iter(["n", "0", "y", "-5", "abc", "120", "0", "bad", "", "y", "n", "q"])
    monkeypatch.setattr(
        "rich.console.Console.input", lambda self, prompt="": next(inputs)
    )

    rc = main([str(ds_root), "-c", str(cfg_path), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "已关闭日志录制" in out
    assert "下发频率必须为正有限数值" in out
    assert "无效频率" in out
    assert "播放速度倍率必须为正有限数值" in out
    assert "无效倍率" in out
    assert "120 Hz，1x 速度" in out
    assert "轨迹执行完成" in out
    assert "执行日志已保存" not in out


def test_interactive_cancel_at_first_confirm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds_root = make_synthetic_v3_dataset(tmp_path / "ds", fps=100.0)
    cfg_path = _write_test_config(tmp_path / "cfg.yaml")

    # 关闭日志(n) -> 选 episode 1 -> 确认1(n) -> 退出(q)
    inputs = iter(["n", "1", "n", "q"])
    monkeypatch.setattr(
        "rich.console.Console.input", lambda self, prompt="": next(inputs)
    )

    rc = main([str(ds_root), "-c", str(cfg_path), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "已取消，返回 Episode 列表" in out
    assert "已发送 Episode 1 起始状态" not in out
