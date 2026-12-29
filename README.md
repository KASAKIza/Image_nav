# Go2 3DGS Image-Goal Navigation

## 可视化布置场景与选择路线

Windows 已配置本项目的 Docker 镜像和缓存时，**双击 [Go2.cmd](Go2.cmd)**。浏览器会打开本机的仿真窗口。Linux 可用下方命令进入相同的双箱示例。

```bash
bash scripts/run_go2_sim.sh --layout config/layouts/corridor_slalom.json
```

1. 在左上方选「放机器狗 / 起点」，在实景或俯视图中按下鼠标并拖出朝向。
2. 选「放终点」点亮红旗，或点「选目标照片」匹配终点。「观察目标」可单独指定终点预览的朝向。
3. 用「加障碍物」点放或拖出箱子。选「选择 / 移动」可拖动对象、拉动箱角缩放。
4. 点「应用并重规划」，比较候选路线并选择编号，再点「开始 / 继续」。中途暂停后只改障碍物，可选「原位重规划」。

![在 3DGS 实景中摆放机器狗、终点、观察目标和障碍物](docs/navigation/layout-editor.png)

[操作与复跑指南](docs/layouts.md) · [示例布局](config/layouts) · [实验记录](EXPERIMENTS.md#布局与绕障验收)

布局模式使用已知起点和机身中心目标。点击「照片导航」或从命令行省略 `--layout` 可使用下方的图像目标导航流程。

## 课程进阶路线 B · 长距离图像目标导航

**机器狗能认出目标，为什么还会卡在门旁？** 在原走廊的西侧长程任务中，碰撞前已有 12 次视觉校正被拒绝。逐帧对照显示，这 12 次相机测量都比里程计预测更接近真值。修正定位后机器狗能过门，但过门后又花了约 34 秒原地转向。因此我们分别改了定位和动作选择，并用相同目标复测。

| 西侧长程，初始路线 13.21 m，种子 9101 | 任务结果 | 停止时真值末距 | 发生障碍接触的控制周期数 |
| --- | --- | ---: | ---: |
| 原版算法 | 90 s 超时 | 2.689 m | 854 |
| 增大 EKF 平移过程噪声 | 81.0 s 到达 | 0.170 m | 86 |
| 再开启对准后优先前进 | **41.2 s 到达** | **0.087 m** | **0** |

这是早期两项改进的单路线对照。原版复跑一次，两种改进各跑一次。接触周期数不等于独立碰撞次数。[失败时间线](DIAGNOSTICS.md#西侧失败时间线) · [轨迹对照图](docs/navigation/west-comparison.png) · [后续多场景结果](EXPERIMENTS.md#主要结果与适用范围)

### 先跑一次

代码在 [diagnostics/long-navigation 分支](https://github.com/KASAKIza/Image_nav/tree/diagnostics/long-navigation)。首次检出见[环境与运行](PROJECT_STATUS.md#环境与运行)。已有环境请在项目根目录的 Bash 终端运行。

```bash
# 固定西侧起点和目标，自动启动新版演示
bash scripts/run_go2_sim.sh --start --seed 9101 \
  --initial-pose -2.03043 0.36527 0.07290 --goal-xy -10 -3 \
  --efficient-nav --active-recovery
```

要手动换地图或打开照片，使用下面的命令。选择右上角地图，等加载完成，再点「选目标照片」或点击浅色可通行区域，最后点「开始 / 继续」。蓝线为实际轨迹，橙线为规划路线，绿点为子目标。遇到异常按 **F8**，详见[故障记录](DIAGNOSTICS.md#用-f8-定位一次停车)。

```bash
bash scripts/run_go2_sim.sh --efficient-nav --active-recovery
```

| 希望观察的版本 | 启动脚本后追加的参数 |
| --- | --- |
| 原版导航行为 | 不加改进开关 |
| 仅改定位 | `--robust-localization` |
| 定位加优先前进 | `--robust-localization --forward-when-aligned` |
| 综合导航 | `--efficient-nav` 已包含上述两项，还启用调速、深度保护、里程计标定、窄道及终点控制和基础恢复 |
| 综合导航加主动脱困 | `--efficient-nav --active-recovery`，允许受限后退和局部绕行 |

`--active-recovery` 单独使用只会连带开启卡滞监测和深度保护。最高前进指令 1.0 m/s 适用于综合导航，实际速度受路线、制动距离和步态影响。下方英文说明保留课程框架的默认流程。

### 地图与目标照片

| 界面地图 | 可直接打开的照片 | 测试重点 |
| --- | --- | --- |
| 原走廊 | [long_lower_hall](assets/examples/long_lower_hall/goal.png) · [long_far_end](assets/examples/long_far_end/goal.png) | 过门后继续走至下侧走廊或远端 |
| 曹西501 | [far_01](assets/examples/classroom/far_01.png) · [far_02](assets/examples/classroom/far_02.png) | 教室内较远目标，观察绕行与接近终点 |
| 中庭11 | [far_01](assets/examples/atrium/far_01.png) · [far_02](assets/examples/atrium/far_02.png) | 开阔空间巡航与减速 |
| 走廊11 | [far_01](assets/examples/corridor/far_01.png) · [far_02](assets/examples/corridor/far_02.png) | 长走廊中的持续定位和方向调整 |

每张照片旁的同名 `.camera.json` 保存相机内参，请成对保留。**原走廊和走廊11是两张地图。** 首次切换新地图会从课程压缩包提取场景并生成缓存。选图后仍需在地图里定位目标，准备时间不计入仿真秒数。以上照片供手动测试，批量实验另用固定起终点，结果不能直接套用。

### 自主工作与证据

课程提供 3DGS 场景、渲染与视觉定位框架、预训练时序策略和 Go2 步态模型。本分支沿用原权重，重点改进定位融合、局部动作选择、速度控制和失败恢复。导航使用相机和里程计估计，仿真真值用于传感器模拟与评估。

- [项目状态与分工](PROJECT_STATUS.md#版本与协作范围)列出 KASAKIza 的开发内容、队友的独立实验及版本关系。
- [诊断与代码索引](DIAGNOSTICS.md#新版控制流程)解释从视觉校正到主动脱困的每一步，附故障排查方法。
- [复现实验](EXPERIMENTS.md#复跑西侧对照)给出原版和各改进版的同条件命令、判据、日志及轨迹图。

## Overview

This project implements image-goal navigation for a Unitree Go2 quadruped using a prebuilt **3D Gaussian Splatting (3DGS) map**. Given a goal photo of a single-floor indoor scene, the robot estimates its pose from live RGB-D observations and odometry, then combines global route planning with a learned local policy to reach the vicinity of the photo's capture location.

The project includes 3DGS rendering, visual localization, path planning, MuJoCo quadruped simulation, data collection, and local policy training. A prepared scene, example goal images, and pretrained policy weights are included.

## Installation

### Requirements

- Linux
- Python 3.10
- An NVIDIA GPU and drivers compatible with CUDA 12.8
- Tk and EGL for desktop simulation

Run the following commands from the project root. Keep the directory name `go2_gs_image_nav` so the launch scripts can import the Python package.

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-repro.txt
bash scripts/setup.sh
```

Check the environment, map assets, and policy weights.

```bash
bash scripts/python.sh -m go2_gs_image_nav.gsnav.cli check
```

## Simulation

The `assets/` directory contains the 3DGS scene, localization reference data, Go2 simulation model, and pretrained policy weights. Launch the simulator from the bundled indoor starting pose.

```bash
bash scripts/run_go2_sim.sh
```

Open a goal image or click a traversable location on the map, then click **Start / Resume**. The window shows the goal photo, live RGB, current subgoal image, and navigation trajectory. You can pause or reset from the window or exit with Ctrl+C in the terminal.

The simulator loads the navigation policy from `assets/gsnav/policy.pt`. It renders RGB-D from the Go2 camera pose using the recorded D435i calibration. Its sensor model adds motion blur during turns, exposure variation, structured depth dropout, and accumulated odometry drift.

The window shows accepted visual updates, failed image matches, and rejected pose corrections. During tracking, the pose estimate continues to use odometry when a match fails or a correction is rejected. The window shows the remaining distance from both the tracker estimate and the MuJoCo pose. The navigation controller uses the tracker estimate.

- **`--goal`** loads a supplied photo such as `assets/examples/humanoid/goal.png`.
- **`--start`** starts navigation automatically with a supplied or sampled goal.
- **`--headless`** runs the same simulation loop in the terminal.

## Navigation Pipeline

The navigation stack combines visual localization, global route planning, and learned local control.

```mermaid
flowchart TD
    Photo["Goal photo"] --> Pose["Visual localization and pose fusion"]
    Map["Prebuilt 3DGS map"] --> Pose
    Map --> Grid["Traversability grid"]
    RGBD["Live RGB-D"] --> Pose
    Odom["Odometry"] --> Pose
    Pose --> Route["Global route planning"]
    Grid --> Route
    Route --> Subgoal["Local subgoal selection"]
    Subgoal --> Render["3DGS subgoal image rendering"]
    Map --> Render
    Render -->|"Subgoal RGB"| Policy["Local navigation policy"]
    RGBD -->|"Last four RGB-D frames"| Policy
    Policy -->|"Candidate action scores"| Action["Action selection"]
    Route --> Action
    Action -->|"Default"| Go2["Go2 motion control in MuJoCo"]
    Action -->|"Optional"| Motion["Speed control, depth checks and recovery"]
    RGBD --> Motion
    Route --> Motion
    Pose --> Motion
    Motion -->|"Checked command"| Go2
    Motion -.->|"Replan after recovery"| Route
    Go2 --> Sensors["Simulated sensors"]
    Map --> Sensors
    Sensors --> RGBD
    Sensors --> Odom
```

| Module | Implementation | Responsibility |
| --- | --- | --- |
| Map and rendering | [map.py](map.py), [rendering.py](rendering.py) | Load the 3DGS map and render RGB-D from a camera pose. |
| Visual localization | [localization.py](localization.py), [gsnav/atlas.py](gsnav/atlas.py), [navigator.py](navigator.py) | Match reference images, estimate camera poses, and fuse visual estimates with odometry. |
| Global planning | [navigation_map.py](navigation_map.py), [visual_route.py](visual_route.py) | Build the traversability grid and plan routes with clearance constraints. |
| Subgoal generation | [gsnav/guide.py](gsnav/guide.py) | Select and update a nearby subgoal along the route. |
| Local policy | [gsnav/model.py](gsnav/model.py) | Process RGB-D history and a subgoal image to predict candidate actions and a short path. |
| Action selection | [gsnav/navigator.py](gsnav/navigator.py) | Rank policy actions using route guidance and turn continuity. |
| Adaptive control | [gsnav/motion.py](gsnav/motion.py), [gsnav/local_motion.py](gsnav/local_motion.py), [gsnav/odometry_scale.py](gsnav/odometry_scale.py) | Calibrate forward odometry, adapt speed and check depth along the route. |
| Recovery | [gsnav/recovery.py](gsnav/recovery.py) | Check the retreat path and score local detours before replanning. |
| Map selection and diagnostics | [gsnav/map_selection.py](gsnav/map_selection.py), [gsnav/fault_snapshot.py](gsnav/fault_snapshot.py), [gsnav/diagnostic_report.py](gsnav/diagnostic_report.py) | Prepare course scans, save F8 snapshots and plot headless traces. |
| Simulated observations | [gsnav/sim_sensors.py](gsnav/sim_sensors.py) | Apply RGB-D disturbances and accumulate odometry error from simulated motion. |
| Simulation | [gsnav/live_sim.py](gsnav/live_sim.py), [gsnav/quadruped.py](gsnav/quadruped.py) | Run the navigation loop and execute velocity commands with the articulated Go2 model. |

The root-level `navigator.py` provides goal localization and pose fusion. `gsnav/navigator.py` connects those estimates to route planning, subgoal rendering, policy inference, and action selection.

### Local Navigation Policy

`TemporalPolicy` takes the four most recent RGB-D frames and the current subgoal RGB image. Images are resized to 96 × 72 before inference. The policy outputs candidate action probabilities, five short-horizon waypoints in the robot body frame, and a local distance prediction.

During simulation, the action selector combines the predicted probabilities with route progress and turn continuity. It returns forward velocity `vx` in m/s and yaw rate `wz` in rad/s. MuJoCo simulates physical contact with the scene. A leg can brush an obstacle and the control loop continues. A fall ends the run. The waypoint and distance predictions provide auxiliary training signals.

The simulation entry points are `Session.begin()`, which localizes the selected goal and the robot's starting pose and builds a route, and `Session.tick()`, which captures observations, updates the pose, runs the local policy, and advances the simulation. `Session.capture()` passes simulated RGB-D and odometry to the navigator. The desktop UI and headless mode share this loop. [Simulation loop](gsnav/live_sim.py) · [Desktop UI](gsnav/live_view.py)

## Configuration and Maps

The default configuration is [config/baseline.json](config/baseline.json).

| Configuration keys | Purpose |
| --- | --- |
| `map`, `prepared`, `camera` | 3DGS PLY path, map axes and metric scale, cache directory, and camera calibration. |
| `navigation_map` | Grid resolution, obstacle extraction, and body clearance. |
| `local_policy` | Subgoal lookahead and refresh distances, and stopping radius. |
| `rates`, `robot` | Control and observation rates and robot velocity limits. |
| `gsnav` | Localization, model, action selection, data collection, and training settings. |

```text
assets/
├── new_map.zip         # Three course scans (Git LFS), prepared under runs/new_maps/
├── scan/               # Source 3DGS PLY
├── test2_corridor/     # Traversability grid and localization data
├── go2_sim/            # Go2 simulation model and locomotion assets
├── examples/           # Example goal images and camera intrinsics
└── gsnav/              # Navigation weights and expert demonstrations
```

The prepared scene stores the 2D traversability grid in `navigation.npz`, localization reference views and features in `views/`, and candidate views for render comparison in `gaussian_atlas.npz`.

For the three additional course scans, use the desktop map selector or follow the [cache preparation steps](PROJECT_STATUS.md#新地图准备与坐标). To use a custom map, create a scene configuration with the `configure` subcommand and build the scene cache with `prepare --config <config-file>`. The scene axes, metric scale, and camera calibration must match the prepared cache. [Scene configuration](gsnav/configure.py) · [Map preparation](prepare.py) · [Gaussian view cache](gsnav/atlas.py)

## Training

The simulator uses the temporal policy produced by supervised imitation learning on the bundled Go2 MuJoCo demonstrations.

1. **Expert demonstrations.** Go2 moves in MuJoCo while the collector renders RGB-D at its camera poses. The expert produces action distributions and short path labels in the robot body frame. The bundled demonstrations include separate training and validation splits.
2. **Policy training.** Train the temporal network from scratch on four RGB-D frames and a subgoal image. The objective combines action imitation, waypoint and distance supervision, and consistency across subgoal views rendered from the 3DGS scene.
3. **Policy publishing.** Train for 500 steps and publish the checkpoint with the lowest validation loss to `assets/gsnav/policy.pt`.

| File | Responsibility |
| --- | --- |
| [gsnav/collect.py](gsnav/collect.py) | Collect RGB-D observations and trajectories and assemble training labels. |
| [gsnav/expert.py](gsnav/expert.py) | Generate expert action labels from the map and subgoal. |
| [gsnav/train.py](gsnav/train.py) | Assemble observation histories and train the local policy. |
| [gsnav/pipeline.py](gsnav/pipeline.py) | Run the course training recipe and publish the simulator's policy. |

Episodes are stored in `episode_*.npz` files. The dataset manifest, `manifest.json`, lists the episodes and records the camera calibration for the dataset. `goal_index` associates each frame with its subgoal image. `action_distribution` and `waypoints` provide the action and path targets.

### Run Training

Run the course recipe from the project root. It reads expert demonstrations from `assets/gsnav/training/`.

```bash
bash scripts/python.sh -m go2_gs_image_nav.gsnav.cli train
```

After training finishes, the command replaces `assets/gsnav/policy.pt`. Restart the simulator to load the trained policy.
