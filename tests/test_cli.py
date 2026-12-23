"""测试交互式 CLI 完整确认流程。"""

from __future__ import annotations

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
""",
        encoding="utf-8",
    )
    return path


def test_interactive_full_flow_default_fps_dry_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds_root = make_synthetic_v3_dataset(tmp_path / "ds", fps=100.0)
    cfg_path = _write_test_config(tmp_path / "cfg.yaml")

    # 选 episode 0 -> 确认1(y) -> 播放频率直接回车(默认 100) -> 确认2(y) -> 确认3(y) -> 退出(q)
    inputs = iter(["0", "y", "", "y", "y", "q"])
    monkeypatch.setattr(
        "rich.console.Console.input", lambda self, prompt="": next(inputs)
    )

    rc = main([str(ds_root), "-c", str(cfg_path), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Episode 0 详情" in out
    assert "已发送 Episode 0 起始状态" in out
    assert "播放频率已设为 100 Hz" in out
    assert "轨迹执行完成" in out
    assert "已发送初始状态 (home_position)" in out


def test_interactive_custom_fps_and_invalid_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds_root = make_synthetic_v3_dataset(tmp_path / "ds", fps=30.0)
    cfg_path = _write_test_config(tmp_path / "cfg.yaml")

    # 选 episode 0 -> 确认1(y) -> 无效频率(-5, abc) -> 自定义 120 -> 确认2(y) -> 确认3(n) -> 退出(q)
    inputs = iter(["0", "y", "-5", "abc", "120", "y", "n", "q"])
    monkeypatch.setattr(
        "rich.console.Console.input", lambda self, prompt="": next(inputs)
    )

    rc = main([str(ds_root), "-c", str(cfg_path), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "播放频率必须为正有限数值" in out
    assert "无效频率" in out
    assert "播放频率已设为 120 Hz" in out
    assert "轨迹执行完成" in out


def test_interactive_cancel_at_first_confirm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds_root = make_synthetic_v3_dataset(tmp_path / "ds", fps=100.0)
    cfg_path = _write_test_config(tmp_path / "cfg.yaml")

    # 选 episode 1 -> 确认1(n) -> 退出(q)
    inputs = iter(["1", "n", "q"])
    monkeypatch.setattr(
        "rich.console.Console.input", lambda self, prompt="": next(inputs)
    )

    rc = main([str(ds_root), "-c", str(cfg_path), "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "已取消，返回 Episode 列表" in out
    assert "已发送 Episode 1 起始状态" not in out
