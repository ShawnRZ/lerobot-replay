"""测试 YAML 配置文件加载与校验。"""

from __future__ import annotations

from pathlib import Path

import pytest

from lerobot_replay.config import default_config_path, load_config


def test_load_default_galaxea_config() -> None:
    cfg_path = default_config_path()
    assert cfg_path.is_file()
    assert cfg_path.parent.name == "configs"
    cfg = load_config(cfg_path)
    assert cfg.rosbridge.url.startswith("ws://")
    assert [t.name for t in cfg.targets] == [
        "arm_left",
        "gripper_left",
        "arm_right",
        "gripper_right",
    ]
    assert cfg.targets[0].indices == (0, 1, 2, 3, 4, 5)
    assert cfg.targets[0].home_position == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert cfg.targets[0].feedback_topic == "/hdas/feedback_arm_left"
    assert cfg.targets[1].feedback_topic == "/hdas/feedback_gripper_left"


def test_reject_both_indices_and_names(tmp_path: Path) -> None:
    p = tmp_path / "bad.yaml"
    p.write_text(
        """
targets:
  - name: arm
    topic: /arm
    indices: [0, 1]
    names: ["j0", "j1"]
    home_position: [0.0, 0.0]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="不能同时设置 indices 和 names"):
        load_config(p)


def test_reject_mismatched_home_position_length(tmp_path: Path) -> None:
    p = tmp_path / "bad_len.yaml"
    p.write_text(
        """
targets:
  - name: arm
    topic: /arm
    indices: [0, 1, 2]
    home_position: [0.0, 0.0]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="home_position 长度"):
        load_config(p)


def test_accept_names_and_scale_offset(tmp_path: Path) -> None:
    p = tmp_path / "names.yaml"
    p.write_text(
        """
rosbridge:
  url: ws://127.0.0.1:9090
  connect_timeout_s: 3.0
targets:
  - name: grip
    topic: /grip
    feature: act_custom
    start_feature: obs_custom
    names: ["g0"]
    scale: 100.0
    offset: -5.0
    home_position: [0.0]
""",
        encoding="utf-8",
    )
    cfg = load_config(p)
    assert cfg.rosbridge.url == "ws://127.0.0.1:9090"
    t = cfg.targets[0]
    assert t.feature == "act_custom"
    assert t.effective_start_feature == "obs_custom"
    assert t.names == ("g0",)
    assert t.scale == 100.0
    assert t.offset == -5.0
