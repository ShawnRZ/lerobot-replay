"""交互式 LeRobot v3 轨迹重放命令行入口。"""

from __future__ import annotations

import argparse
import asyncio
import math
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

import numpy as np
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from websockets.exceptions import WebSocketException

from .config import (
    JOINT_STATE_MSG_TYPE,
    POSE_STAMPED_MSG_TYPE,
    RecordConfig,
    ReplayConfig,
    default_config_path,
    load_config,
)
from .dataset import (
    EpisodeInfo,
    EpisodeTrajectory,
    LeRobotV3Dataset,
    ResolvedTarget,
    resample_trajectory,
)
from .logger import EpisodeCsvLogger
from .rosbridge import (
    DryRunClient,
    PublisherClient,
    RosbridgeClient,
    advertise_targets,
    collect_records,
    publish_positions,
    replay_trajectory,
    subscribe_records,
)

PAGE_SIZE = 25


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lerobot-replay",
        description="从 LeRobot v3 数据集交互选择 episode，通过 Rosbridge 在真机上重放轨迹。",
    )
    parser.add_argument(
        "dataset",
        type=Path,
        help="LeRobot v3 数据集根目录（含 meta/info.json、meta/episodes/、data/）",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=None,
        help="YAML 特征映射配置文件路径（默认使用内置的 galaxea_r1lite.yaml）",
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="覆盖配置文件中的 rosbridge.url（如 ws://10.126.126.100:9090）",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="覆盖默认下发频率 Hz（默认取数据集 meta/info.json 的 fps）",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="默认播放速度倍率（默认 1.0，例如 0.5 表示半速慢放并做帧间插值）",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="空跑模式：不连接 rosbridge、不向真机发指令，仅走完整交互流程",
    )
    return parser


def _format_vector(values: Sequence[float] | np.ndarray) -> str:
    arr = values.tolist() if isinstance(values, np.ndarray) else list(values)
    return "[" + ", ".join(f"{float(v):.4f}" for v in arr) + "]"


def _confirm(console: Console, prompt: str, *, default: bool = False) -> bool:
    hint = "\\[Y/n]" if default else "\\[y/N]"
    while True:
        try:
            answer = (
                console.input(
                    f"[bold yellow]{prompt}[/bold yellow] [dim]{hint}[/dim]: "
                )
                .strip()
                .lower()
            )
        except EOFError:
            return False
        if answer == "":
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        console.print("[red]请输入 y 或 n[/red]")


def _prompt_log_settings(console: Console) -> Path | None:
    if not _confirm(
        console,
        "是否录制执行日志（下发目标 + 实时反馈）？",
        default=True,
    ):
        console.print("[dim]已关闭日志录制。[/dim]")
        return None
    try:
        raw_dir = console.input(
            "[bold yellow]请输入日志保存目录[/bold yellow] "
            "[dim]\\[默认 .，直接回车使用当前目录][/dim]: "
        ).strip()
    except EOFError:
        return Path(".")
    log_dir = Path(".") if raw_dir == "" else Path(raw_dir)
    console.print(
        f"[green]日志录制已开启，将保存至: {log_dir.expanduser().resolve()}[/green]"
    )
    return log_dir


def _prompt_fps(console: Console, default_fps: float) -> float | None:
    while True:
        try:
            raw = console.input(
                f"[bold yellow]请输入下发频率 (Hz)[/bold yellow] "
                f"[dim]\\[默认 {default_fps:g}，直接回车使用默认值][/dim]: "
            ).strip()
        except EOFError:
            return None
        if raw == "":
            return default_fps
        try:
            value = float(raw)
        except ValueError:
            console.print(f"[red]无效频率: {raw!r}，请输入正数。[/red]")
            continue
        if not math.isfinite(value) or value <= 0:
            console.print("[red]下发频率必须为正有限数值。[/red]")
            continue
        return value


def _prompt_speed(console: Console, default_speed: float) -> float | None:
    while True:
        try:
            raw = console.input(
                f"[bold yellow]请输入播放速度倍率[/bold yellow] "
                f"[dim]\\[默认 {default_speed:g}，例如 0.5 为半速慢放并插值，直接回车使用默认值][/dim]: "
            ).strip()
        except EOFError:
            return None
        if raw == "":
            return default_speed
        try:
            value = float(raw)
        except ValueError:
            console.print(f"[red]无效倍率: {raw!r}，请输入正数。[/red]")
            continue
        if not math.isfinite(value) or value <= 0:
            console.print("[red]播放速度倍率必须为正有限数值。[/red]")
            continue
        return value


def _render_overview(
    console: Console,
    dataset: LeRobotV3Dataset,
    config_path: Path,
    resolved_targets: tuple[ResolvedTarget, ...],
    records: tuple[RecordConfig, ...],
    rosbridge_url: str,
    effective_fps: float,
    dry_run: bool,
) -> None:
    mode_text = (
        "[bold magenta]DRY-RUN（不发送真机指令）[/bold magenta]"
        if dry_run
        else f"[green]{rosbridge_url}[/green]"
    )
    fps_text = (
        f"{effective_fps:g} Hz（覆盖数据集默认 {dataset.fps:g} Hz）"
        if effective_fps != dataset.fps
        else f"{dataset.fps:g} Hz"
    )
    lines = [
        f"[bold]数据集路径:[/bold] {dataset.root}",
        f"[bold]版本 / 机型:[/bold] {dataset.codebase_version} / {dataset.robot_type}",
        f"[bold]Episode 数量:[/bold] {len(dataset.episodes)}（总帧数 {dataset.total_frames}）",
        f"[bold]播放帧率:[/bold] {fps_text}",
        f"[bold]映射配置:[/bold] {config_path}",
        f"[bold]Rosbridge:[/bold] {mode_text}",
    ]
    console.print(
        Panel("\n".join(lines), title="LeRobot v3 轨迹重放", border_style="cyan")
    )

    map_table = Table(title="特征 -> ROS 控制话题映射 (targets)", show_lines=False)
    map_table.add_column("名称", style="bold")
    map_table.add_column("目标话题", style="cyan")
    map_table.add_column("特征列", style="green")
    map_table.add_column("维度索引")
    map_table.add_column("初始位置 (home_position)")
    for rt in resolved_targets:
        feat_desc = (
            rt.feature
            if rt.start_feature == rt.feature
            else f"{rt.feature} (起点: {rt.start_feature})"
        )
        map_table.add_row(
            rt.config.name,
            rt.config.topic,
            feat_desc,
            str(list(rt.indices)),
            _format_vector(rt.config.home_position),
        )
    console.print(map_table)

    if records:
        rec_table = Table(title="日志录制话题 (records)", show_lines=False)
        rec_table.add_column("名称", style="bold")
        rec_table.add_column("话题", style="blue")
        rec_table.add_column("消息类型", style="green")
        rec_table.add_column("记录字段")
        for rec in records:
            if rec.msg_type == JOINT_STATE_MSG_TYPE:
                fields_desc = f"position[0..{(rec.dim or 1) - 1}]"
            elif rec.msg_type == POSE_STAMPED_MSG_TYPE:
                fields_desc = "x, y, z, qx, qy, qz, qw, roll, pitch, yaw"
            else:
                fields_desc = "-"
            rec_table.add_row(rec.name, rec.topic, rec.msg_type, fields_desc)
        console.print(rec_table)


def _render_episodes_table(
    console: Console,
    episodes: tuple[EpisodeInfo, ...],
    *,
    effective_fps: float,
    page: int,
    show_all: bool,
) -> int:
    total = len(episodes)
    total_pages = max(1, math.ceil(total / PAGE_SIZE))
    page = max(0, min(page, total_pages - 1))

    if show_all:
        visible = episodes
        title = f"Episode 列表（全部 {total} 条）"
    else:
        start = page * PAGE_SIZE
        end = min(start + PAGE_SIZE, total)
        visible = episodes[start:end]
        title = f"Episode 列表（第 {page + 1}/{total_pages} 页，显示 {start + 1}-{end} / 共 {total} 条）"

    table = Table(title=title)
    table.add_column("Episode ID", justify="right", style="bold cyan")
    table.add_column("帧数 (Frames)", justify="right")
    table.add_column("时长 (s)", justify="right", style="green")
    for ep in visible:
        duration = ep.length / effective_fps
        table.add_row(str(ep.episode_index), str(ep.length), f"{duration:.2f}")
    console.print(table)
    return page


def _select_episode(
    console: Console,
    dataset: LeRobotV3Dataset,
    *,
    effective_fps: float,
) -> EpisodeInfo | None:
    page = 0
    show_all = len(dataset.episodes) <= PAGE_SIZE
    while True:
        page = _render_episodes_table(
            console,
            dataset.episodes,
            effective_fps=effective_fps,
            page=page,
            show_all=show_all,
        )
        nav_hint = (
            "输入 Episode ID 选择，或 \\[q] 退出"
            if show_all
            else "输入 Episode ID 选择，\\[n] 下一页 / \\[p] 上一页 / \\[a] 显示全部 / \\[q] 退出"
        )
        try:
            raw = console.input(f"[bold cyan]{nav_hint}[/bold cyan]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None

        if raw in ("q", "quit", "exit"):
            return None
        if raw == "n" and not show_all:
            page += 1
            continue
        if raw == "p" and not show_all:
            page = max(0, page - 1)
            continue
        if raw == "a":
            show_all = True
            continue
        if raw.isdigit():
            ep_id = int(raw)
            try:
                return dataset.get_episode(ep_id)
            except KeyError:
                console.print(f"[red]未找到 Episode {ep_id}，请重新输入。[/red]")
                continue
        console.print(f"[red]无效输入: {raw!r}[/red]")


def _render_episode_summary(
    console: Console,
    trajectory: EpisodeTrajectory,
    resolved_targets: tuple[ResolvedTarget, ...],
) -> None:
    ep = trajectory.episode
    duration = trajectory.num_frames / trajectory.fps
    lines = [
        f"[bold]Episode ID:[/bold] {ep.episode_index}",
        f"[bold]帧数 / 时长:[/bold] {trajectory.num_frames} 帧 / {duration:.2f} s（{trajectory.fps:g} Hz）",
    ]
    if ep.tasks:
        lines.append(f"[bold]任务描述:[/bold] {'; '.join(ep.tasks)}")
    lines.append("[bold]起始状态（第 0 帧）:[/bold]")
    for rt in resolved_targets:
        vec = _format_vector(trajectory.start_positions[rt.config.name])
        lines.append(f"  • {rt.config.name} -> {rt.config.topic}: {vec}")
    console.print(
        Panel(
            "\n".join(lines),
            title=f"Episode {ep.episode_index} 详情",
            border_style="yellow",
        )
    )


async def _run_interactive(
    console: Console,
    dataset: LeRobotV3Dataset,
    config: ReplayConfig,
    config_path: Path,
    resolved_targets: tuple[ResolvedTarget, ...],
    *,
    rosbridge_url: str,
    effective_fps: float,
    default_speed: float,
    dry_run: bool,
) -> int:
    _render_overview(
        console,
        dataset,
        config_path,
        resolved_targets,
        config.records,
        rosbridge_url,
        effective_fps,
        dry_run,
    )

    log_dir = _prompt_log_settings(console)

    client: PublisherClient = (
        DryRunClient()
        if dry_run
        else RosbridgeClient(
            rosbridge_url, connect_timeout_s=config.rosbridge.connect_timeout_s
        )
    )

    console.print(
        "[dim]空跑模式，跳过网络连接...[/dim]"
        if dry_run
        else f"[cyan]正在连接 Rosbridge: {rosbridge_url} ...[/cyan]"
    )
    await client.connect()
    await advertise_targets(client, resolved_targets)
    if log_dir is not None:
        rec_topics = await subscribe_records(client, config.records)
        if rec_topics:
            console.print(
                f"[green]连接成功，已注册所有目标话题并订阅 {len(rec_topics)} 个录制话题。[/green]\n"
            )
        else:
            console.print(
                "[green]连接成功，已注册所有目标话题（未配置 records，仅记录下发命令）。[/green]\n"
            )
    else:
        console.print("[green]连接成功，已注册所有目标话题。[/green]\n")

    home_positions = {
        rt.config.name: rt.config.home_position for rt in resolved_targets
    }

    try:
        while True:
            selected = _select_episode(console, dataset, effective_fps=effective_fps)
            if selected is None:
                console.print("[cyan]已退出。[/cyan]")
                return 0

            trajectory = dataset.load_episode(
                selected.episode_index,
                resolved_targets,
                fps_override=effective_fps,
            )
            _render_episode_summary(console, trajectory, resolved_targets)

            # 确认 1：二次确认所选 episode，再同步到起始状态
            if not _confirm(
                console,
                f"\\[确认 1/3] 确认选择 Episode {selected.episode_index} 并同步到起始状态？",
            ):
                console.print("[dim]已取消，返回 Episode 列表。[/dim]\n")
                continue

            episode_logger = (
                EpisodeCsvLogger(
                    log_dir,
                    selected.episode_index,
                    resolved_targets,
                    config.records,
                )
                if log_dir is not None
                else None
            )
            try:
                sync_stamp_ns = await publish_positions(
                    client, resolved_targets, trajectory.start_positions
                )
                if episode_logger is not None:
                    episode_logger.write(
                        event="sync_start",
                        step=-1,
                        wall_time_ns=sync_stamp_ns,
                        elapsed_s=0.0,
                        commands=trajectory.start_positions,
                        records=collect_records(client, config.records),
                    )
                console.print(
                    f"[green]已发送 Episode {selected.episode_index} 起始状态到所有目标话题。[/green]"
                )

                # 播放前确认下发频率与播放速度倍率（支持帧间线性插值慢放/重采样）
                publish_hz = _prompt_fps(console, effective_fps)
                speed = (
                    _prompt_speed(console, default_speed)
                    if publish_hz is not None
                    else None
                )
                if publish_hz is None or speed is None:
                    confirm_play = False
                else:
                    orig_frames = trajectory.num_frames
                    trajectory = resample_trajectory(
                        trajectory,
                        source_fps=dataset.fps,
                        publish_hz=publish_hz,
                        speed=speed,
                    )
                    est_duration = (
                        (trajectory.num_frames - 1) / publish_hz
                        if trajectory.num_frames > 1
                        else 0.0
                    )
                    if trajectory.num_frames != orig_frames or not math.isclose(
                        publish_hz, dataset.fps, abs_tol=1e-12
                    ):
                        console.print(
                            f"[cyan]已线性插值重采样：原始 {orig_frames} 帧 ({dataset.fps:g} Hz) -> "
                            f"{trajectory.num_frames} 帧（{publish_hz:g} Hz，{speed:g}x 速度，"
                            f"预计耗时 {est_duration:.2f} s）[/cyan]"
                        )
                    else:
                        console.print(
                            f"[cyan]播放参数：{publish_hz:g} Hz，{speed:g}x 原速"
                            f"（共 {trajectory.num_frames} 帧，预计耗时 {est_duration:.2f} s）[/cyan]"
                        )
                    # 确认 2：确认开始执行轨迹
                    confirm_play = _confirm(
                        console,
                        f"\\[确认 2/3] 已同步到起始状态，确认以 {publish_hz:g} Hz ({speed:g}x) "
                        f"开始执行 Episode {selected.episode_index} 轨迹？",
                    )

                if confirm_play:
                    console.print(
                        "[cyan]开始执行轨迹（按 Ctrl-C 可随时中止）...[/cyan]"
                    )
                    total_duration_str = str(timedelta(seconds=round(est_duration)))
                    with Progress(
                        TextColumn("[progress.description]{task.description}"),
                        BarColumn(),
                        MofNCompleteColumn(),
                        TimeElapsedColumn(),
                        TextColumn("/"),
                        TextColumn(f"[progress.remaining]{total_duration_str}"),
                        console=console,
                    ) as progress:
                        task_id = progress.add_task(
                            f"Episode {selected.episode_index}",
                            total=trajectory.num_frames,
                        )

                        def _on_progress(
                            step: int,
                            total: int,
                            elapsed_s: float,
                            *,
                            _task_id=task_id,
                        ) -> None:
                            del total, elapsed_s
                            progress.update(_task_id, completed=step)

                        def _on_frame(
                            step: int,
                            wall_time_ns: int,
                            elapsed_s: float,
                            frame_positions: dict[str, np.ndarray],
                            *,
                            _logger=episode_logger,
                        ) -> None:
                            if _logger is not None:
                                _logger.write(
                                    event="step",
                                    step=step,
                                    wall_time_ns=wall_time_ns,
                                    elapsed_s=elapsed_s,
                                    commands=frame_positions,
                                    records=collect_records(client, config.records),
                                )

                        stats = await replay_trajectory(
                            client,
                            resolved_targets,
                            trajectory,
                            on_progress=_on_progress,
                            on_frame=_on_frame if episode_logger is not None else None,
                        )

                    if stats.interrupted:
                        console.print(
                            f"[bold red]轨迹执行已中止：[/bold red]"
                            f"已发送 {stats.sent_frames}/{stats.total_frames} 帧，耗时 {stats.elapsed_s:.2f} s"
                        )
                    else:
                        console.print(
                            f"[bold green]轨迹执行完成：[/bold green]"
                            f"共 {stats.sent_frames}/{stats.total_frames} 帧，"
                            f"耗时 {stats.elapsed_s:.2f} s，平均 {stats.actual_hz:.2f} Hz"
                        )
                else:
                    console.print("[dim]已跳过轨迹执行。[/dim]")

                # 确认 3：确认回到初始状态 (home_position)
                if _confirm(console, "\\[确认 3/3] 确认回到初始状态 (home_position)？"):
                    home_stamp_ns = await publish_positions(
                        client, resolved_targets, home_positions
                    )
                    if episode_logger is not None:
                        episode_logger.write(
                            event="home",
                            step=-1,
                            wall_time_ns=home_stamp_ns,
                            elapsed_s=0.0,
                            commands=home_positions,
                            records=collect_records(client, config.records),
                        )
                    console.print("[green]已发送初始状态 (home_position)：[/green]")
                    for rt in resolved_targets:
                        console.print(
                            f"  • {rt.config.name} -> {rt.config.topic}: "
                            f"{_format_vector(rt.config.home_position)}"
                        )
                else:
                    console.print("[dim]已跳过回初始状态，保持当前位置。[/dim]")
            finally:
                if episode_logger is not None:
                    episode_logger.close()
                    console.print(
                        f"[cyan]执行日志已保存: {episode_logger.path}（共 {episode_logger.row_count} 行）[/cyan]"
                    )

            console.print()
    finally:
        await client.close()


def main(argv: Sequence[str] | None = None) -> int:
    console = Console()
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
        console.print("[red]错误: --fps 必须为正有限数值[/red]")
        return 2
    if not math.isfinite(args.speed) or args.speed <= 0:
        console.print("[red]错误: --speed 必须为正有限数值[/red]")
        return 2

    config_path = args.config if args.config is not None else default_config_path()
    try:
        config = load_config(config_path)
        dataset = LeRobotV3Dataset(args.dataset)
        resolved_targets = dataset.resolve_targets(config.targets)
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        console.print(f"[bold red]初始化失败:[/bold red] {exc}")
        return 1

    rosbridge_url = args.url if args.url is not None else config.rosbridge.url
    effective_fps = args.fps if args.fps is not None else dataset.fps

    try:
        return asyncio.run(
            _run_interactive(
                console,
                dataset,
                config,
                config_path,
                resolved_targets,
                rosbridge_url=rosbridge_url,
                effective_fps=effective_fps,
                default_speed=float(args.speed),
                dry_run=bool(args.dry_run),
            )
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]收到中断信号，已退出。[/yellow]")
        return 130
    except (
        OSError,
        WebSocketException,
        TimeoutError,
        ValueError,
        TypeError,
        RuntimeError,
    ) as exc:
        console.print(f"[bold red]运行出错:[/bold red] {exc}")
        return 1
