"""测试 Rosbridge 客户端协议消息与轨迹发布节拍。"""

from __future__ import annotations

import asyncio
import json

import numpy as np
import websockets.asyncio.server as ws_server

from lerobot_replay.config import TargetConfig
from lerobot_replay.dataset import EpisodeInfo, EpisodeTrajectory, ResolvedTarget
from lerobot_replay.rosbridge import (
    DryRunClient,
    RosbridgeClient,
    advertise_targets,
    build_joint_state_message,
    publish_positions,
    replay_trajectory,
)


def _sample_targets_and_trajectory() -> tuple[
    tuple[ResolvedTarget, ...], EpisodeTrajectory
]:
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
        ResolvedTarget(
            config=TargetConfig(
                name="grip",
                topic="/motion_target/grip",
                home_position=(0.0,),
            ),
            feature="action",
            indices=(2,),
            start_feature="action",
            start_indices=(2,),
        ),
    )
    traj = EpisodeTrajectory(
        episode=EpisodeInfo(0, 3, 0.03, 0, 0),
        fps=100.0,
        start_positions={
            "arm": np.array([0.1, 0.2], dtype=np.float64),
            "grip": np.array([50.0], dtype=np.float64),
        },
        frames={
            "arm": np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float64),
            "grip": np.array([[50.0], [75.0], [100.0]], dtype=np.float64),
        },
    )
    return targets, traj


def test_build_joint_state_message() -> None:
    msg = build_joint_state_message([1.0, 2.5], stamp_ns=123_456_789_000)
    assert msg["header"] == {
        "stamp": {"sec": 123, "nanosec": 456_789_000},
        "frame_id": "",
    }
    assert msg["position"] == [1.0, 2.5]
    assert msg["name"] == []
    assert msg["velocity"] == []
    assert msg["effort"] == []


def test_rosbridge_client_protocol_with_local_mock_server() -> None:
    received: list[dict[str, object]] = []

    async def handler(ws: ws_server.ServerConnection) -> None:
        async for raw in ws:
            received.append(json.loads(raw))

    async def run() -> None:
        targets, traj = _sample_targets_and_trajectory()
        async with ws_server.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            client = RosbridgeClient(f"ws://127.0.0.1:{port}")
            await client.connect()
            await advertise_targets(client, targets)
            await publish_positions(client, targets, traj.start_positions)
            stats = await replay_trajectory(client, targets, traj)
            await client.close()
            assert stats.sent_frames == 3
            assert not stats.interrupted

    asyncio.run(run())

    ops = [m["op"] for m in received]
    # 2 advertise + 2 start publish + 6 trajectory publish + 2 unadvertise
    assert ops == [
        "advertise",
        "advertise",
        "publish",
        "publish",
        "publish",
        "publish",
        "publish",
        "publish",
        "publish",
        "publish",
        "unadvertise",
        "unadvertise",
    ]
    assert received[0]["topic"] == "/motion_target/arm"
    assert received[0]["type"] == "sensor_msgs/msg/JointState"
    assert received[9]["msg"]["position"] == [100.0]


def test_dry_run_client_records_published_frames() -> None:
    async def run() -> DryRunClient:
        targets, traj = _sample_targets_and_trajectory()
        client = DryRunClient()
        await client.connect()
        await advertise_targets(client, targets)
        stats = await replay_trajectory(client, targets, traj)
        await client.close()
        assert stats.sent_frames == 3
        return client

    client = asyncio.run(run())
    assert len(client.advertised) == 2
    assert len(client.published) == 6
    assert client.published[-1] == ("/motion_target/grip", [100.0])


def test_rosbridge_client_subscribes_and_receives_feedback() -> None:
    received_ops: list[str] = []

    async def handler(ws: ws_server.ServerConnection) -> None:
        async for raw in ws:
            msg = json.loads(raw)
            received_ops.append(msg["op"])
            if msg["op"] == "subscribe":
                await ws.send(
                    json.dumps(
                        {
                            "op": "publish",
                            "topic": msg["topic"],
                            "msg": {
                                "header": {"stamp": {"sec": 12, "nanosec": 34}},
                                "position": [0.11, -0.22],
                            },
                        }
                    )
                )

    async def run() -> None:
        async with ws_server.serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            client = RosbridgeClient(f"ws://127.0.0.1:{port}")
            await client.connect()
            await client.subscribe(
                "/hdas/feedback_arm_left", "sensor_msgs/msg/JointState"
            )
            for _ in range(50):
                sample = client.get_latest_feedback("/hdas/feedback_arm_left")
                if sample is not None:
                    break
                await asyncio.sleep(0.01)
            sample = client.get_latest_feedback("/hdas/feedback_arm_left")
            assert sample is not None
            assert sample.position == (0.11, -0.22)
            assert sample.msg_stamp_ns == 12_000_000_034
            await client.close()

    asyncio.run(run())
    assert received_ops == ["subscribe", "unsubscribe"]
