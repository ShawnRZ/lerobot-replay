"""Rosbridge v2 WebSocket 客户端与轨迹发布器。"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, WebSocketException

from .config import JOINT_STATE_MSG_TYPE, POSE_STAMPED_MSG_TYPE, RecordConfig
from .dataset import EpisodeTrajectory, ResolvedTarget

DEFAULT_RECORD_THROTTLE_MS = 10

POSE_FIELD_SUFFIXES = (
    "x",
    "y",
    "z",
    "qx",
    "qy",
    "qz",
    "qw",
    "roll",
    "pitch",
    "yaw",
)


@dataclass(frozen=True)
class RecordSample:
    values: tuple[float, ...]
    recv_time_ns: int
    msg_stamp_ns: int | None = None


class PublisherClient(Protocol):
    async def connect(self) -> None: ...
    async def advertise(self, topic: str, msg_type: str) -> None: ...
    async def subscribe(
        self,
        topic: str,
        msg_type: str,
        *,
        throttle_rate_ms: int = DEFAULT_RECORD_THROTTLE_MS,
    ) -> None: ...
    def get_latest_record(self, topic: str) -> RecordSample | None: ...
    async def publish_joint_state(
        self,
        topic: str,
        position: Sequence[float],
        *,
        joint_names: Sequence[str] = (),
        stamp_ns: int | None = None,
    ) -> None: ...
    async def close(self) -> None: ...


@dataclass(frozen=True)
class ReplayStats:
    sent_frames: int
    total_frames: int
    elapsed_s: float
    interrupted: bool = False

    @property
    def actual_hz(self) -> float:
        if self.elapsed_s <= 0 or self.sent_frames <= 1:
            return 0.0
        return (self.sent_frames - 1) / self.elapsed_s


def quaternion_to_euler_xyz(
    qx: float, qy: float, qz: float, qw: float
) -> tuple[float, float, float]:
    """将四元数 (x, y, z, w) 转为标准 ROS XYZ 外旋 / ZYX 内旋欧拉角 (roll, pitch, yaw)，单位 rad。"""
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm > 0.0:
        qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm

    sinp = 2.0 * (qw * qy - qz * qx)
    if sinp >= 1.0 - 1e-12:
        return 0.0, math.pi / 2, -2.0 * math.atan2(qx, qw)
    if sinp <= -1.0 + 1e-12:
        return 0.0, -math.pi / 2, 2.0 * math.atan2(qx, qw)

    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def build_joint_state_message(
    position: Sequence[float],
    *,
    joint_names: Sequence[str] = (),
    stamp_ns: int | None = None,
) -> dict[str, object]:
    ns = time.time_ns() if stamp_ns is None else stamp_ns
    sec, nanosec = divmod(ns, 1_000_000_000)
    return {
        "header": {
            "stamp": {"sec": int(sec), "nanosec": int(nanosec)},
            "frame_id": "",
        },
        "name": list(joint_names),
        "position": [float(v) for v in position],
        "velocity": [],
        "effort": [],
    }


def _extract_header_stamp_ns(msg: dict[str, object]) -> int | None:
    header = msg.get("header")
    if isinstance(header, dict):
        stamp = header.get("stamp")
        if isinstance(stamp, dict):
            sec = stamp.get("sec")
            nanosec = stamp.get("nanosec")
            if isinstance(sec, int) and isinstance(nanosec, int):
                return sec * 1_000_000_000 + nanosec
    return None


def parse_record_sample(
    msg_type: str,
    msg: object,
    recv_time_ns: int,
) -> RecordSample | None:
    if not isinstance(msg, dict):
        return None
    msg_stamp_ns = _extract_header_stamp_ns(msg)

    if msg_type == JOINT_STATE_MSG_TYPE:
        raw_pos = msg.get("position")
        if not isinstance(raw_pos, list):
            return None
        try:
            values = tuple(float(v) for v in raw_pos)
        except (TypeError, ValueError):
            return None
        return RecordSample(
            values=values,
            recv_time_ns=recv_time_ns,
            msg_stamp_ns=msg_stamp_ns,
        )

    if msg_type == POSE_STAMPED_MSG_TYPE:
        pose = msg.get("pose")
        if not isinstance(pose, dict):
            return None
        pos = pose.get("position")
        ori = pose.get("orientation")
        if not isinstance(pos, dict) or not isinstance(ori, dict):
            return None
        try:
            x = float(pos["x"])
            y = float(pos["y"])
            z = float(pos["z"])
            qx = float(ori["x"])
            qy = float(ori["y"])
            qz = float(ori["z"])
            qw = float(ori["w"])
        except (KeyError, TypeError, ValueError):
            return None
        roll, pitch, yaw = quaternion_to_euler_xyz(qx, qy, qz, qw)
        return RecordSample(
            values=(x, y, z, qx, qy, qz, qw, roll, pitch, yaw),
            recv_time_ns=recv_time_ns,
            msg_stamp_ns=msg_stamp_ns,
        )

    return None


class RosbridgeClient:
    """基于 websockets 的轻量 Rosbridge v2 JSON 客户端。"""

    def __init__(self, url: str, *, connect_timeout_s: float = 5.0) -> None:
        self.url = url
        self.connect_timeout_s = connect_timeout_s
        self._ws: ClientConnection | None = None
        self._advertised: list[str] = []
        self._subscribed: dict[str, str] = {}
        self._latest_records: dict[str, RecordSample] = {}
        self._recv_task: asyncio.Task[None] | None = None

    async def connect(self) -> None:
        self._ws = await connect(
            self.url,
            open_timeout=self.connect_timeout_s,
            ping_interval=20.0,
            ping_timeout=20.0,
            max_size=None,
        )

    def _require_ws(self) -> ClientConnection:
        if self._ws is None:
            raise RuntimeError("Rosbridge 尚未连接")
        return self._ws

    async def advertise(self, topic: str, msg_type: str) -> None:
        ws = self._require_ws()
        payload = {"op": "advertise", "topic": topic, "type": msg_type}
        await ws.send(json.dumps(payload))
        if topic not in self._advertised:
            self._advertised.append(topic)

    async def subscribe(
        self,
        topic: str,
        msg_type: str,
        *,
        throttle_rate_ms: int = DEFAULT_RECORD_THROTTLE_MS,
    ) -> None:
        ws = self._require_ws()
        if self._recv_task is None:
            self._recv_task = asyncio.create_task(self._recv_loop(ws))
        self._subscribed[topic] = msg_type
        payload: dict[str, object] = {
            "op": "subscribe",
            "topic": topic,
            "type": msg_type,
        }
        if throttle_rate_ms > 0:
            payload["throttle_rate"] = throttle_rate_ms
        await ws.send(json.dumps(payload))

    async def _recv_loop(self, ws: ClientConnection) -> None:
        try:
            async for raw in ws:
                if not isinstance(raw, (str, bytes)):
                    continue
                try:
                    data = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(data, dict) or data.get("op") != "publish":
                    continue
                topic = data.get("topic")
                if not isinstance(topic, str):
                    continue
                msg_type = self._subscribed.get(topic)
                if msg_type is None:
                    continue
                sample = parse_record_sample(msg_type, data.get("msg"), time.time_ns())
                if sample is not None:
                    self._latest_records[topic] = sample
        except (ConnectionClosed, asyncio.CancelledError):
            return

    def get_latest_record(self, topic: str) -> RecordSample | None:
        return self._latest_records.get(topic)

    async def publish_joint_state(
        self,
        topic: str,
        position: Sequence[float],
        *,
        joint_names: Sequence[str] = (),
        stamp_ns: int | None = None,
    ) -> None:
        ws = self._require_ws()
        payload = {
            "op": "publish",
            "topic": topic,
            "msg": build_joint_state_message(
                position,
                joint_names=joint_names,
                stamp_ns=stamp_ns,
            ),
        }
        await ws.send(json.dumps(payload))

    async def close(self) -> None:
        ws = self._ws
        self._ws = None
        recv_task = self._recv_task
        self._recv_task = None
        if ws is None:
            return
        try:
            for topic in list(self._subscribed):
                try:
                    await ws.send(json.dumps({"op": "unsubscribe", "topic": topic}))
                except (WebSocketException, OSError):
                    break
            for topic in list(self._advertised):
                try:
                    await ws.send(json.dumps({"op": "unadvertise", "topic": topic}))
                except (WebSocketException, OSError):
                    break
        finally:
            self._subscribed.clear()
            self._advertised.clear()
            await ws.close()
            if recv_task is not None:
                recv_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await recv_task


class DryRunClient:
    """不连网、不发送真机指令的模拟客户端。"""

    def __init__(
        self,
        record_override: Mapping[str, RecordSample] | None = None,
    ) -> None:
        self.advertised: list[tuple[str, str]] = []
        self.subscribed: list[tuple[str, str]] = []
        self.published: list[tuple[str, list[float]]] = []
        self._records: dict[str, RecordSample] = (
            dict(record_override) if record_override is not None else {}
        )

    async def connect(self) -> None:
        return None

    async def advertise(self, topic: str, msg_type: str) -> None:
        self.advertised.append((topic, msg_type))

    async def subscribe(
        self,
        topic: str,
        msg_type: str,
        *,
        throttle_rate_ms: int = DEFAULT_RECORD_THROTTLE_MS,
    ) -> None:
        del throttle_rate_ms
        self.subscribed.append((topic, msg_type))

    def get_latest_record(self, topic: str) -> RecordSample | None:
        return self._records.get(topic)

    async def publish_joint_state(
        self,
        topic: str,
        position: Sequence[float],
        *,
        joint_names: Sequence[str] = (),
        stamp_ns: int | None = None,
    ) -> None:
        del joint_names, stamp_ns
        self.published.append((topic, [float(v) for v in position]))

    async def close(self) -> None:
        return None


async def advertise_targets(
    client: PublisherClient,
    targets: Sequence[ResolvedTarget],
) -> None:
    for rt in targets:
        await client.advertise(rt.config.topic, rt.config.msg_type)


async def subscribe_records(
    client: PublisherClient,
    records: Sequence[RecordConfig],
) -> list[str]:
    subscribed_topics: list[str] = []
    for rec in records:
        if rec.topic not in subscribed_topics:
            await client.subscribe(rec.topic, rec.msg_type)
            subscribed_topics.append(rec.topic)
    return subscribed_topics


def collect_records(
    client: PublisherClient,
    records: Sequence[RecordConfig],
) -> dict[str, RecordSample | None]:
    return {rec.name: client.get_latest_record(rec.topic) for rec in records}


async def publish_positions(
    client: PublisherClient,
    targets: Sequence[ResolvedTarget],
    positions: Mapping[str, Sequence[float] | np.ndarray],
) -> int:
    stamp_ns = time.time_ns()
    for rt in targets:
        pos = positions[rt.config.name]
        values = pos.tolist() if isinstance(pos, np.ndarray) else list(pos)
        await client.publish_joint_state(
            rt.config.topic,
            values,
            joint_names=rt.config.joint_names,
            stamp_ns=stamp_ns,
        )
    return stamp_ns


async def replay_trajectory(
    client: PublisherClient,
    targets: Sequence[ResolvedTarget],
    trajectory: EpisodeTrajectory,
    *,
    on_progress: Callable[[int, int, float], None] | None = None,
    on_frame: Callable[[int, int, float, dict[str, np.ndarray]], None] | None = None,
) -> ReplayStats:
    """按单调时钟固定帧率发布整条轨迹。"""
    total = trajectory.num_frames
    if total == 0:
        return ReplayStats(sent_frames=0, total_frames=0, elapsed_s=0.0)

    period_s = 1.0 / trajectory.fps
    start_t = time.monotonic()
    sent = 0
    interrupted = False

    try:
        for step in range(total):
            target_t = start_t + step * period_s
            wait_s = target_t - time.monotonic()
            if wait_s > 0:
                await asyncio.sleep(wait_s)

            frame_positions = {
                rt.config.name: trajectory.frames[rt.config.name][step]
                for rt in targets
            }
            stamp_ns = await publish_positions(client, targets, frame_positions)
            elapsed_now = time.monotonic() - start_t
            if on_frame is not None:
                on_frame(step, stamp_ns, elapsed_now, frame_positions)
            sent = step + 1
            if on_progress is not None:
                on_progress(sent, total, elapsed_now)
    except (asyncio.CancelledError, KeyboardInterrupt):
        interrupted = True

    elapsed_s = time.monotonic() - start_t
    return ReplayStats(
        sent_frames=sent,
        total_frames=total,
        elapsed_s=elapsed_s,
        interrupted=interrupted,
    )
