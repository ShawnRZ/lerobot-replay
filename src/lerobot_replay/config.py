"""YAML 配置文件加载与校验。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_ROSBRIDGE_URL = "ws://10.20.70.203:9090"
DEFAULT_CONNECT_TIMEOUT_S = 5.0
DEFAULT_MSG_TYPE = "sensor_msgs/msg/JointState"


@dataclass(frozen=True)
class RosbridgeConfig:
    url: str = DEFAULT_ROSBRIDGE_URL
    connect_timeout_s: float = DEFAULT_CONNECT_TIMEOUT_S


@dataclass(frozen=True)
class TargetConfig:
    name: str
    topic: str
    home_position: tuple[float, ...]
    msg_type: str = DEFAULT_MSG_TYPE
    feedback_topic: str | None = None
    feedback_msg_type: str = DEFAULT_MSG_TYPE
    feature: str = "action"
    start_feature: str | None = None
    indices: tuple[int, ...] | None = None
    names: tuple[str, ...] | None = None
    scale: float = 1.0
    offset: float = 0.0
    joint_names: tuple[str, ...] = field(default_factory=tuple)

    @property
    def effective_start_feature(self) -> str:
        return self.start_feature if self.start_feature is not None else self.feature


@dataclass(frozen=True)
class ReplayConfig:
    rosbridge: RosbridgeConfig
    targets: tuple[TargetConfig, ...]


def default_config_path() -> Path:
    """定位内置的默认 Galaxea R1 Lite 映射配置文件。"""
    bundled = Path(__file__).resolve().parent / "configs" / "galaxea_r1lite.yaml"
    if bundled.is_file():
        return bundled
    return Path.cwd() / "configs" / "galaxea_r1lite.yaml"


def _require_str(raw: dict[str, Any], key: str, ctx: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{ctx}.{key} 必须为非空字符串")
    return value.strip()


def _parse_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field_name} 必须为数字")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} 必须为有限数值")
    return result


def _parse_float_list(value: Any, field_name: str) -> tuple[float, ...]:
    if not isinstance(value, list) or len(value) == 0:
        raise ValueError(f"{field_name} 必须为非空数字列表")
    return tuple(
        _parse_float(item, f"{field_name}[{idx}]") for idx, item in enumerate(value)
    )


def _parse_optional_indices(value: Any, field_name: str) -> tuple[int, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) == 0:
        raise ValueError(f"{field_name} 必须为非空整数列表")
    indices: list[int] = []
    for idx, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"{field_name}[{idx}] 必须为非负整数")
        indices.append(item)
    return tuple(indices)


def _parse_optional_str_list(value: Any, field_name: str) -> tuple[str, ...] | None:
    if value is None:
        return None
    if not isinstance(value, list) or len(value) == 0:
        raise ValueError(f"{field_name} 必须为非空字符串列表")
    items: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field_name}[{idx}] 必须为非空字符串")
        items.append(item)
    return tuple(items)


def load_config(path: Path) -> ReplayConfig:
    """从 YAML 文件加载并校验重放配置。"""
    if not path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise TypeError(f"配置文件顶层必须为 YAML 映射对象: {path}")

    rb_raw = raw.get("rosbridge") or {}
    if not isinstance(rb_raw, dict):
        raise TypeError("rosbridge 必须为映射对象")
    url = str(rb_raw.get("url", DEFAULT_ROSBRIDGE_URL)).strip()
    if not url:
        raise ValueError("rosbridge.url 不能为空")
    timeout_s = _parse_float(
        rb_raw.get("connect_timeout_s", DEFAULT_CONNECT_TIMEOUT_S),
        "rosbridge.connect_timeout_s",
    )
    if timeout_s <= 0:
        raise ValueError("rosbridge.connect_timeout_s 必须大于 0")
    rosbridge_cfg = RosbridgeConfig(url=url, connect_timeout_s=timeout_s)

    targets_raw = raw.get("targets")
    if not isinstance(targets_raw, list) or len(targets_raw) == 0:
        raise ValueError("targets 必须为非空列表")

    seen_names: set[str] = set()
    targets: list[TargetConfig] = []
    for idx, item in enumerate(targets_raw):
        ctx = f"targets[{idx}]"
        if not isinstance(item, dict):
            raise TypeError(f"{ctx} 必须为映射对象")
        name = _require_str(item, "name", ctx)
        if name in seen_names:
            raise ValueError(f"targets 中存在重复名称: {name}")
        seen_names.add(name)

        topic = _require_str(item, "topic", ctx)
        msg_type = str(item.get("msg_type", DEFAULT_MSG_TYPE)).strip()
        if not msg_type:
            raise ValueError(f"{ctx}.msg_type 不能为空")

        feedback_topic_raw = item.get("feedback_topic")
        feedback_topic: str | None = None
        if feedback_topic_raw is not None:
            if (
                not isinstance(feedback_topic_raw, str)
                or not feedback_topic_raw.strip()
            ):
                raise ValueError(f"{ctx}.feedback_topic 必须为非空字符串")
            feedback_topic = feedback_topic_raw.strip()

        feedback_msg_type = str(item.get("feedback_msg_type", DEFAULT_MSG_TYPE)).strip()
        if not feedback_msg_type:
            raise ValueError(f"{ctx}.feedback_msg_type 不能为空")

        feature = str(item.get("feature", "action")).strip()
        if not feature:
            raise ValueError(f"{ctx}.feature 不能为空")

        start_feature_raw = item.get("start_feature")
        start_feature: str | None = None
        if start_feature_raw is not None:
            if not isinstance(start_feature_raw, str) or not start_feature_raw.strip():
                raise ValueError(f"{ctx}.start_feature 必须为非空字符串")
            start_feature = start_feature_raw.strip()

        indices = _parse_optional_indices(item.get("indices"), f"{ctx}.indices")
        names = _parse_optional_str_list(item.get("names"), f"{ctx}.names")
        if indices is not None and names is not None:
            raise ValueError(f"{ctx} 不能同时设置 indices 和 names")

        home_position = _parse_float_list(
            item.get("home_position"), f"{ctx}.home_position"
        )
        if indices is not None and len(indices) != len(home_position):
            raise ValueError(
                f"{ctx}.home_position 长度 ({len(home_position)}) 与 indices 长度 ({len(indices)}) 不一致"
            )
        if names is not None and len(names) != len(home_position):
            raise ValueError(
                f"{ctx}.home_position 长度 ({len(home_position)}) 与 names 长度 ({len(names)}) 不一致"
            )

        scale = _parse_float(item.get("scale", 1.0), f"{ctx}.scale")
        offset = _parse_float(item.get("offset", 0.0), f"{ctx}.offset")
        joint_names = (
            _parse_optional_str_list(item.get("joint_names"), f"{ctx}.joint_names")
            or ()
        )

        targets.append(
            TargetConfig(
                name=name,
                topic=topic,
                home_position=home_position,
                msg_type=msg_type,
                feedback_topic=feedback_topic,
                feedback_msg_type=feedback_msg_type,
                feature=feature,
                start_feature=start_feature,
                indices=indices,
                names=names,
                scale=scale,
                offset=offset,
                joint_names=joint_names,
            )
        )

    return ReplayConfig(rosbridge=rosbridge_cfg, targets=tuple(targets))
