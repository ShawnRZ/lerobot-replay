# lerobot-replay

在开发机上通过 **Rosbridge (`ws://<host>:9090`)** 交互式重放 **LeRobot v3** 格式数据集的动作轨迹，无需改动机器人端代码或拷贝数据集。

## 安装

使用 `uv tool` 全局安装：

```bash
uv tool install git+https://github.com/ShawnRZ/lerobot-replay.git
```

升级与卸载：

```bash
uv tool upgrade lerobot-replay
uv tool uninstall lerobot-replay
```

## 快速开始

```bash
# 使用内置默认配置（galaxea_r1lite.yaml）
lerobot-replay /path/to/lerobot_v3_dataset

# 指定自定义映射配置，或临时覆盖 rosbridge 地址 / 下发频率 / 播放倍速
lerobot-replay /path/to/lerobot_v3_dataset \
  -c /path/to/my_robot.yaml \
  --url ws://10.126.126.100:9090 \
  --fps 30 \
  --speed 0.5

# 空跑模式（不连网、不发送真机指令，走完整交互流程校验配置）
lerobot-replay /path/to/lerobot_v3_dataset --dry-run
```

如果在源码目录开发调试，也可以用 `uv run lerobot-replay ...`。

## 交互流程

1. 启动后读取 `meta/info.json` 与 `meta/episodes/**/*.parquet`，依次询问：
   - **是否录制执行日志**（默认开启 `[Y/n]`，含下发目标与实时反馈）
   - **日志保存目录**（直接回车默认当前目录 `.`）
2. 列出所有 episode 的 **ID、帧数、时长**（支持翻页 `n`/`p`、显示全部 `a`、退出 `q`）。
3. 输入 Episode ID，展示该 episode 详情与第 0 帧起始状态预览。
4. **[确认 1/3]** 二次确认所选 episode → 单次发布第 0 帧同步到起始状态。
5. **确认下发频率与播放倍速**：依次输入下发频率（Hz，默认取数据集 `fps`）和播放速度倍率（默认 `1.0`；例如输入 `0.5` 会在保持 30 Hz 高频下发的同时做帧间线性插值实现半速慢放），并显示重采样后的帧数与预计时长。
6. **[确认 2/3]** 确认开始执行整条轨迹（按 `Ctrl-C` 可随时中止）。
7. **[确认 3/3]** 确认回到配置中指定的 `home_position` 初始状态；若开启录制则自动保存 `replay_ep<id>_<timestamp>.csv`，随后返回列表继续选择或退出。

## 配置文件说明

参考内置默认配置 [src/lerobot_replay/configs/galaxea_r1lite.yaml](src/lerobot_replay/configs/galaxea_r1lite.yaml)。配置分为控制目标 `targets` 和日志录制 `records` 两部分：

- **`targets`（控制下发）**：
  - `name` / `topic` / `msg_type`（默认 `sensor_msgs/msg/JointState`）
  - `feature`：parquet 中的特征列名（默认 `action`）
  - `start_feature`：可选，同步起点时使用的特征列名（默认同 `feature`，也可设为 `observation.state`）
  - `indices` 或 `names`（二选一；都不写则取整列）：按数组下标或按 `meta/info.json` 中的特征 `names` 匹配维度
  - `scale` / `offset`：发送前做线性变换 `raw * scale + offset`
  - `home_position`：执行完成后确认回位时发送的固定目标位置
- **`records`（日志录制，可选）**：
  - 支持 `sensor_msgs/msg/JointState`（需指定 `dim`，记录 `rec_<name>_0..`）与 `geometry_msgs/msg/PoseStamped`（记录 `x, y, z, qx, qy, qz, qw, roll, pitch, yaw`），同时每项附带 `rec_<name>_age_ms` 反馈新鲜度。
