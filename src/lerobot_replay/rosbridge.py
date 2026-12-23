"""Rosbridge v2 WebSocket 客户端与轨迹发布器。"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException

from .dataset import EpisodeTrajectory, ResolvedTarget


class PublisherClient(Protocol):
    async def connect(self) -> None: ...
    async def advertise(self, topic: str, msg_type: str) -> None: ...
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


class RosbridgeClient:
    """基于 websockets 的轻量 Rosbridge v2 JSON 客户端。"""

    def __init__(self, url: str, *, connect_timeout_s: float = 5.0) -> None:
        self.url = url
        self.connect_timeout_s = connect_timeout_s
        self._ws: ClientConnection | None = None
        self._advertised: list[str] = []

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
        if ws is None:
            return
        try:
            for topic in list(self._advertised):
                try:
                    await ws.send(json.dumps({"op": "unadvertise", "topic": topic}))
                except (WebSocketException, OSError):
                    break
        finally:
            self._advertised.clear()
            await ws.close()


class DryRunClient:
    """不连网、不发送真机指令的模拟客户端。"""

    def __init__(self) -> None:
        self.advertised: list[tuple[str, str]] = []
        self.published: list[tuple[str, list[float]]] = []

    async def connect(self) -> None:
        return None

    async def advertise(self, topic: str, msg_type: str) -> None:
        self.advertised.append((topic, msg_type))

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


async def publish_positions(
    client: PublisherClient,
    targets: Sequence[ResolvedTarget],
    positions: Mapping[str, Sequence[float] | np.ndarray],
) -> None:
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


async def replay_trajectory(
    client: PublisherClient,
    targets: Sequence[ResolvedTarget],
    trajectory: EpisodeTrajectory,
    *,
    on_progress: Callable[[int, int, float], None] | None = None,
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
            await publish_positions(client, targets, frame_positions)
            sent = step + 1
            if on_progress is not None:
                on_progress(sent, total, time.monotonic() - start_t)
    except (asyncio.CancelledError, KeyboardInterrupt):
        interrupted = True

    elapsed_s = time.monotonic() - start_t
    return ReplayStats(
        sent_frames=sent,
        total_frames=total,
        elapsed_s=elapsed_s,
        interrupted=interrupted,
    )
