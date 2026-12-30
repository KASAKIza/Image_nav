# Go2 3DGS 图像目标导航

给一张室内目标照片，机器狗通过预建的 3DGS 地图确定目标位置，再用机载 RGB-D 估计自己的位置。默认按全局路线做几何跟踪。原有时序神经网络保留为可选对照。两种控制器都需要首帧视觉定位。

## 快速运行

Windows 已配好本项目 Docker 镜像时，双击 [Go2.cmd](Go2.cmd) 打开双箱示例。Linux 在仓库根目录运行下列命令。首次部署见[环境与运行](PROJECT_STATUS.md#环境与运行)。

```bash
bash scripts/run_go2_sim.sh --layout config/layouts/corridor_slalom.json
```

1. 选「放机器狗 / 起点」，在三维实景或俯视图中拖出朝向。让相机看见有纹理的墙面、门框或走廊。
2. 选「选目标照片」导入当前地图的照片。自定义布局还可以直接点「放终点」指定机身目标。
3. 选「加障碍物」画箱子，点「应用并重规划」，选路线编号后开始。途中暂停并且只改箱子时，可点「原位重规划」。
4. 首帧匹配失败时调整机器狗朝向。目标图只拍到相似墙面时，优先换成能看见门框或其他细节的照片。若终点不连通，移开障碍物后再规划。

![机载相机、全局候选路线和障碍物的实际界面](docs/navigation/default-window.png)

[摆放、切图和命令行示例](docs/layouts.md) · [本版复测和限制](EXPERIMENTS.md#current-validation) · [故障定位](DIAGNOSTICS.md)

### 复现中庭双箱

准备[中庭地图](PROJECT_STATUS.md#新地图准备与坐标)后，在「中庭11」的布局编辑器中打开[双箱布局](experiment_results/visual_navigation/atrium_boxes.json)。三条路线分别走下侧、箱间和上侧。也可用下列命令逐条实跑，每次都会重新匹配首帧。

```bash
bash scripts/python.sh -m go2_gs_image_nav.gsnav.cli layouts --course-map 中庭11 \
  --seed 9101 --all-routes --compare --snapshots --out runs/atrium-trials \
  experiment_results/visual_navigation/atrium_boxes.json
```

![同一对箱子下，三条规划路线与第一条路线的实际运动轨迹](experiment_results/visual_navigation/atrium_routes.png)

上图是从空地图缓存准备中庭后第一次执行的结果。选中的下侧路线长 5.78 m，实际行程 5.67 m，停稳后距目标 10.79 cm。再次运行时墙钟计量的规划耗时会随负载变化。

## 导航使用的信息

| 输入 | 用途 |
| --- | --- |
| 目标照片与相机内参 | 先匹配地图特征。纹理较少时，合并多个参考视角的特征，再用颜色和重渲染结果复核。若几何特征不足且渲染不符，会提示换图。合成照片走同一入口。 |
| 3DGS 地图、可通行栅格、用户声明的障碍 | 渲染参考视图，搜索最多三条候选，检查机身和转弯所需空间。 |
| 机器狗 RGB-D、相机内外参 | 首帧全局定位。跟踪时对齐实拍图和预测视点的地图渲染。缺少纹理时使用深度和光度残差验证匹配，按观测可信度校正位姿。 |
| 原始相对里程计 | 相邻观测之间预测位姿，并把延迟的视觉观测传播到当前时刻。 |

摆放坐标用于建场。仿真器单独生成传感器读数，导航器接收的配置剔除了扰动参数、任务采样和仿真设置。所有控制器都从估计位姿规划。仿真真值仅用于生成观测、可视化、安全终止和独立验收。照片目标若贴墙，规划器可在原到达范围内选机身能停下的点，验收仍按原目标计算，阈值为 0.22 m。

## 同一终点切换导航策略

| 用法 | 行为 |
| --- | --- |
| `--strategy geometric --planner multi` | 默认。按路线几何生成速度指令，不加载局部导航网络。 |
| `--strategy geometric --local-speed --speed-cap 0.8` | 路况允许时在直道加速。可将上限换成 `0.5`。 |
| `--planner single` | 采用单路线规划，可与两种控制器组合。 |
| `--strategy temporal --planner single` | 时序视觉对照。保留课程导航权重与步态模型。 |
| `--strategy robust`、`aligned`、`efficient`、`recovery` | 供已有实验复测，逐步加入定位、对准、速度控制和脱困。 |

```bash
# 课程外部照片，导航器只收到图像及内参
bash scripts/run_go2_sim.sh --headless --goal assets/examples/doorway/goal.png

# 在相同地图生成一张目标照片，再由图像定位
bash scripts/run_go2_sim.sh --headless --seed 9101 --initial-pose -2.03043 0.36527 0.07290 \
  --goal-xy -10 -3 --max-seconds 90 --diagnostics runs/west-visual.jsonl

# 行进中放箱并重新规划
bash scripts/run_go2_sim.sh --headless --layout config/layouts/corridor_clear.json \
  --change-at 4 config/layouts/corridor_box.json --diagnostics runs/add-box.jsonl
```

默认速度上限为 0.35 m/s。使用直道调速时请同时指定 `--strategy geometric`，单独添加 `--local-speed` 会沿用旧实验的时序策略。调速可以缩短仿真用时，也会改变机身倾角和停车余量。详见[同题对照](EXPERIMENTS.md#速度与稳定性)。另可查[未筛选的默认任务和目标照片](EXPERIMENTS.md#课程默认任务和目标照片)。

`--goal` 接受图片文件及可选的同名 `.camera.json`。`--goal-xy` 提供合成照片的拍摄位置。`--target-xy` 和布局里的 `goal` 是手工指定的坐标任务，单独统计。`--initial-pose` 只设置仿真摆放位姿。仿真速度由 Go2 关节步态控制器执行。

## Overview

The robot localizes a goal photo in a prebuilt 3D Gaussian Splatting (3DGS) map. It estimates its own pose from the onboard camera and raw relative odometry. A geometric path follower drives the Unitree Go2 by default.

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

Open an image or place a destination on the map, then apply the layout. The first RGB-D frame provides the start pose. Select a route and click **Start / Resume**. The viewer shows the destination, live RGB, trajectory and depth or policy subgoal.

Temporal strategies load the navigation policy from `assets/gsnav/policy.pt`. The simulator renders RGB-D from the Go2 camera pose using the recorded D435i calibration. Its sensor model adds motion blur during turns, exposure variation, structured depth dropout, and accumulated odometry drift.

The window shows accepted visual updates, failed image matches, and rejected pose corrections. During tracking, the pose estimate continues to use odometry when a match fails or a correction is rejected. The window shows the remaining distance from both the tracker estimate and the MuJoCo pose. The navigation controller uses the tracker estimate.

- **`--goal`** loads a supplied photo such as `assets/examples/humanoid/goal.png`.
- **`--target-xy X Y`** supplies an exact body destination. Either input can override the goal in **`--layout`** while preserving the start and obstacles.
- **`--strategy`** selects the follower. **`--planner`** selects multi-candidate or single-route planning.
- **`--start`** starts navigation automatically with a supplied or sampled goal.
- **`--headless`** runs the same simulation loop in the terminal.

## Navigation Pipeline

Every destination feeds the same planner and the selected local controller.

```mermaid
flowchart TD
    Photo["Goal photo + intrinsics"] --> Match["Match camera pose and project to map"]
    Map["Prebuilt 3DGS map"] --> Match
    Match --> Goal["Body destination XY"]
    Point["Map click or layout"] --> Goal
    Goal --> Route["Global route planning"]
    RGBD --> Start["First-frame visual localization"] --> Pose["Pose fusion"]
    Map --> Pose
    Map --> Grid["Traversability grid"]
    RGBD["Live RGB-D"] --> Pose
    Odom["Odometry"] --> Pose
    Pose --> Route
    Grid --> Route
    Route --> Select["Selected route"]
    Select -->|"Geometric"| Follower["Lookahead tracking"]
    Select -->|"Temporal"| Subgoal["Local subgoal selection"]
    Subgoal --> Render["3DGS subgoal image rendering"]
    Map --> Render
    Render -->|"Subgoal RGB"| Policy["Local navigation policy"]
    RGBD -->|"Last four RGB-D frames"| Policy
    Policy -->|"Candidate action scores"| Action["Action selection"]
    Select --> Action
    Follower --> Go2["Go2 motion control in MuJoCo"]
    Action --> Go2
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
| Navigation options | [gsnav/strategy.py](gsnav/strategy.py), [gsnav/live_sim.py](gsnav/live_sim.py) | Resolve the destination once, then apply independent navigation choices. |
| Global planning | [navigation_map.py](navigation_map.py), [visual_route.py](visual_route.py), [gsnav/candidates.py](gsnav/candidates.py) | Build the traversability grid and plan one route or several candidates. |
| Route execution | [gsnav/layout_navigation.py](gsnav/layout_navigation.py), [control.py](control.py) | Maintain the selected route, check footprints and compute geometric tracking commands. |
| Subgoal generation | [gsnav/guide.py](gsnav/guide.py) | Select and update a nearby subgoal along the route. |
| Local policy | [gsnav/model.py](gsnav/model.py) | Process RGB-D history and a subgoal image to predict candidate actions and a short path. |
| Action selection | [gsnav/navigator.py](gsnav/navigator.py) | Rank policy actions using route guidance and turn continuity. |
| Adaptive control | [gsnav/motion.py](gsnav/motion.py), [gsnav/local_motion.py](gsnav/local_motion.py) | Adapt speed and check depth along the route in optional control modes. |
| Recovery | [gsnav/recovery.py](gsnav/recovery.py) | Check the retreat path and score local detours before replanning. |
| Map selection and diagnostics | [gsnav/map_selection.py](gsnav/map_selection.py), [gsnav/fault_snapshot.py](gsnav/fault_snapshot.py), [gsnav/diagnostic_report.py](gsnav/diagnostic_report.py) | Prepare course scans, save F8 snapshots and plot headless traces. |
| Simulated observations | [gsnav/sim_sensors.py](gsnav/sim_sensors.py) | Apply RGB-D disturbances and accumulate odometry error from simulated motion. |
| Simulation | [gsnav/live_sim.py](gsnav/live_sim.py), [gsnav/quadruped.py](gsnav/quadruped.py) | Run the navigation loop and execute velocity commands with the articulated Go2 model. |

The root-level `navigator.py` provides goal localization and pose fusion. `gsnav/navigator.py` connects those estimates to route planning, subgoal rendering, policy inference, and action selection.

### Optional Temporal Policy

`TemporalPolicy` takes the four most recent RGB-D frames and the current subgoal RGB image. Images are resized to 96 × 72 before inference. The policy outputs candidate action probabilities, five short-horizon waypoints in the robot body frame, and a local distance prediction.

The selector scores progress and turn continuity. The controller limits acceleration and sends a forward velocity and yaw rate to the gait policy. Contact or a fall ends the simulation.

`Session.prepare_destination()` matches the initial robot image and builds a route from the measured pose. `Session.begin()` activates a selected path. `Session.tick()` updates observations and commands, then advances physics. The [desktop UI](gsnav/live_view.py) and [headless mode](gsnav/live_sim.py) share the same loop.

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
