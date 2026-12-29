# 在实景和地图中编辑 Go2 布局

Windows 已安装 [docker 分支](https://github.com/qwer10029/Image_nav/tree/docker) 的 `go2-gs-nav:local` 镜像并初始化缓存后，**双击仓库根目录的 [Go2.cmd](../Go2.cmd)**。启动器自动选择本机空闲端口并打开浏览器，再次双击会回到同一会话。关闭浏览器标签页可稍后重连，关闭虚拟桌面里的 Go2 仿真窗口才会退出容器。已有的 6080 端口会话不受影响。

Linux 请按[环境与运行](../PROJECT_STATUS.md#环境与运行)准备依赖与 Git LFS 资源，目录名为 `go2_gs_image_nav`。从仓库根目录运行以下命令可进入双箱示例。原走廊有预建地图，另外三张地图首次选择时会从课程的 `assets/new_map.zip` 生成缓存。

```bash
bash scripts/run_go2_sim.sh --layout config/layouts/corridor_slalom.json
```

## 拖放与预览

选择左上方的工具即可进入编辑。左侧三维实景与右侧俯视图都可直接操作，任一侧的更改会同步到另一侧。

要复现下图，可在「原走廊」点「布局示例」→「打开布局」，从 `runs/` 返回上级仓库目录，再选 [config/layouts/corridor_drawn.json](../config/layouts/corridor_drawn.json)。[三条路线分别执行的测量结果](../EXPERIMENTS.md#布局与绕障验收)可用于核对。

![左侧真实 Go2 网格模型和橙色箱体，右侧绿色起点、红色终点、紫色观察目标和箱体安全区](navigation/layout-editor.png)

| 工具 | 鼠标操作 | 效果 |
| --- | --- | --- |
| 放机器狗 / 起点 | 单击地面，或从起点按住拖出方向 | 放置机器狗并设定出发朝向。也可拖绿色箭头、点击左右转或输入角度 |
| 放终点 | 点击浅色可通行区域，或拖动红旗 | 设置机身中心的停车目标 |
| 观察目标 | 点击要观察的点，或拖动紫色标记 | 改变左下方的终点预览朝向，不改变停车点，不要求最终转身 |
| 加障碍物 | 单击放置 0.5 m 方箱，或拖出矩形 | 立即显示箱体与灰色安全区。新箱选中时拖动四角可改尺寸 |
| 选择 / 移动 | 拖机器狗、红旗、紫色标记或箱子 | 保持鼠标抓取位置移动。选中箱子或标记后可点「删除所选」或按 Delete |
| 选目标照片 | 点击当前地图的示例缩略图，或从文件打开 PNG、JPEG | 布局模式按照片匹配相机在地面的投影，核对红旗后应用。保留起点与箱子 |

- **切换视野**　滚轮缩放，右键拖动左侧实景可旋转，右键拖动右图可平移。「全图」用于选远处的点，「聚焦布局」「俯瞰布局」「近看机器狗」可找回视野。实景取点用当前相机和地面的交点，遇到墙面遮挡请改用俯视图。
- **修正与保存**　Ctrl+Z 撤销，Ctrl+Y 重做，Esc 取消草稿。按「保存布局」输出 JSON，用「打开布局」复跑。在 Docker 中可把照片和同名 `.camera.json` 放进仓库的 `runs/` 文件夹，布局也保存到这里。请在对应地图中打开布局。
- **切换任务**　「照片导航」返回原来的图像导航策略。此模式可选照片或点击地图生成目标图。布局模式使用匹配出的坐标规划，照片匹配成功后仍要检查可达性。两个模式都只使用照片和相机内参定位。
- **直线与绕行**　点「布局示例」，依次载入「直线」「单箱」「双箱」比较同一起终点。「应用并重规划」后按长度、中心间距和评分对比路线，点击编号可换线，再点「开始 / 继续」。粗线表示当前选择，蓝线表示实际轨迹。F8 可保存故障记录。
- **途中加箱**　运行时点「加障碍物」会自动暂停。只改障碍物时，点「原位重规划」可保留机身、关节、定位估计和已走轨迹，核对路线后继续。改起终点、朝向或观察目标时选「从起点重跑」。通道封死时会停车并提示原因。

![暂停后加箱，蓝线保留已经走过的路，三条新路线从当前位置开始](navigation/obstacle-layout.png)

## 界面回归测试

在有 CUDA、MuJoCo 和 Xvfb 的 Linux 环境中，可用真实窗口复测放置、转向、地面与箱顶拾取、冲突拦截、取消草稿、途中加箱和绕障停车。下面第二条命令是独立的界面测试。

```bash
bash scripts/python.sh -m unittest discover -s tests
MUJOCO_GL=osmesa xvfb-run -a -s "-screen 0 1440x900x24" bash scripts/python.sh -m go2_gs_image_nav.tests.gui_layout -v
```

## 脚本复现

所有下列命令均从仓库根目录执行。输出路径应为新文件或新目录，避免覆盖旧记录。以下示例先创建运行目录。

```bash
mkdir -p runs
# 手选双箱第 2 条，写逐帧记录
bash scripts/run_go2_sim.sh --headless --layout config/layouts/corridor_slalom.json \
  --route 2 --seed 9101 --diagnostics runs/slalom-2.jsonl

# 先走直线，第 4 秒在前方放箱，保留机器人状态并录像
bash scripts/run_go2_sim.sh --headless --layout config/layouts/corridor_clear.json \
  --change-at 4 config/layouts/corridor_box.json --seed 9101 \
  --diagnostics runs/add-box.jsonl --record runs/add-box.avi
bash scripts/python.sh -m go2_gs_image_nav.gsnav.diagnostic_report runs/add-box.jsonl

# 比较无箱、单箱、双箱，逐条执行，附原规划器对照
bash scripts/python.sh -m go2_gs_image_nav.gsnav.cli layouts --all-routes --compare \
  --out runs/corridor-9101 --seed 9101 config/layouts/corridor_{clear,box,slalom}.json

# 封路是有意设置的不可达测试。输出失败原因，退出码为 1
bash scripts/run_go2_sim.sh --headless --layout config/layouts/corridor_clear.json \
  --change-at 4 config/layouts/corridor_wall.json --diagnostics runs/add-wall.jsonl
```

PowerShell 用 `./scripts/run_go2_docker.ps1` 替换 `bash scripts/run_go2_sim.sh`，批量入口改为 `./scripts/run_go2_docker.ps1 layouts`。花括号展开是 Bash 语法，PowerShell 需要列出各文件。

```powershell
./scripts/run_go2_docker.ps1 --headless --layout config/layouts/corridor_clear.json --change-at 4 config/layouts/corridor_box.json --diagnostics runs/add-box.jsonl --record runs/add-box.avi
./scripts/run_go2_docker.ps1 layouts --all-routes --compare --out runs/slalom --seed 9101 config/layouts/corridor_slalom.json
./scripts/run_go2_docker.ps1 layouts --course-map 中庭11 --record --out runs/atrium config/layouts/atrium_box.json
```

### 课程地图与示例

| 地图 | 布局文件（相对 `config/layouts/`） | 批量参数 |
| --- | --- | --- |
| 原走廊 | `corridor_clear.json` · `corridor_box.json` · `corridor_slalom.json` · `corridor_wall.json` | 默认 |
| 曹西501 | `classroom_aisle.json` | `--course-map 曹西501` |
| 中庭11 | `atrium_box.json` | `--course-map 中庭11` |
| 走廊11 | `long_corridor.json` | `--course-map 走廊11` |

`layouts` 默认只做栅格规划。用 `--simulate` 运行推荐路线，`--all-routes` 从同一状态和种子分别执行每条，`--record` 同时保存第三人称 AVI。`--compare` 计时原规划器的建图和单次查询。使用已准备的配置也可传 `--config runs/new_maps/atrium.json`。新图缓存中的绝对路径与生成环境关联，切换环境时请重新选择相应地图。

### 结果文件

- `summary.csv` 每次执行一行。原地图和当前地图的 `original_line_clear`、`line_clear` 表示膨胀网格上原直线的通行性。`planning_ms` 计一次求解全部候选的时间，同一布局同一种子的三行共享该值。
- `routes.png` 叠加候选与实际轨迹。`result.json` 保存布局、对齐后的箱体边界、全部候选坐标、长度、间距、累计转角、评分、已选编号和运行结果。仿真时的 `actual_remaining_m` 为停车后机身中心到目标点的真实距离。
- `trace.jsonl` 或 `--diagnostics` 文件包含初始计划、视觉更新、控制周期、接触和结果。途中加箱时，查找 `layout_change` 的 `previous_path_clear` 和随后 `trigger=obstacle_change` 的新计划。`replans` 统计途中改图与安全重规划之和，`safety_replans` 只统计动作检查触发的次数。

## 布局坐标与约束

```json
{
  "start": [-7.725, -2.725, -0.116],
  "goal": [-1.725, -3.425],
  "obstacles": [[-4.8, -2.85, 0.5, 0.6]]
}
```

- 地图右为 +X，上为 +Y，长度单位为米。`start` 为机身中心 X、Y 和绕 +Z 逆时针的偏航角，**JSON 使用弧度，编辑器使用度**。0 指向 +X。`goal` 是机身中心目标，无终点朝向限制。可选字段 `look_at` 为观察目标的 X、Y，省略时终点预览沿起终点方向。
- 每个箱子为中心 X、中心 Y、沿 X 的宽度、沿 Y 的深度，高 0.8 m。边界向外对齐到相交的 5 cm 栅格。非法数值、非正尺寸、越界、起点机身重叠或终点受阻会被拒绝。地图坐标不能直接跨场景复用。
- 原始占据图来自课程 3DGS 地面和障碍提取。新增箱体只修改运行时副本。[布局与足迹](../gsnav/layout.py)、[物理模型](../gsnav/quadruped.py)、[图像与深度](../gsnav/box_render.py) 使用同一边界。箱体与已有扫描按相机光轴深度和覆盖率遮挡，不改动原 PLY、视图数据库或模型权重。

## 规划、选择与执行

[规划器](../gsnav/candidates.py)在八邻接栅格上按净空加权搜索，禁止斜穿角点。后续搜索提高已探索路径附近的代价，最多尝试七轮。简化折线、平滑转角后复核段间移动和原地转身。路径在双向最近点距离的最大值至少 0.32 m 且均值至少 0.08 m 时才算不同。最多保留三条，空间不足时按实际数量返回。

原走廊占据栅格采用 0.29 m 半径和 0.04 m 余量。再以机身半长 0.38 m、半宽 0.20 m、四周 0.06 m 余量做有向矩形与栅格的分离轴检查。直线采样间隔至多半格，旋转按最远角点弧长采样，额外保留半个采样步长。未知区域和地图外均按不可通行处理。

默认选最低分。评分为 **L + 0.12 × T + 0.30 / D**。L 为长度（m），T 为含初始转向的累计绝对转角（rad），D 为中心路径所在栅格到最近占据或未知栅格中心的最小距离（m）。D 与机身表面净距含义不同。实际碰撞另由 MuJoCo 检查。双箱示例中第 2 条中心间距多约 1 cm，但长度多约 13 cm、转角多 0.89 rad，因此推荐第 1 条。

[布局跟踪器](../gsnav/layout_navigation.py)使用已知起点、仿真里程计和稀疏视觉校正。水平运动按模拟传感器的前向增益 0.86 与每米 1° 偏差校准，再由 EKF 融合。几何跟踪器按所选路线生成指令，Go2 关节步态策略执行。连续三个不同传感器帧不安全时从估计位置重新规划，最多两次。途中换箱仅重建静态几何，保留 MuJoCo 积分状态。目标附近先制动 1 s，真实末距不超过 0.22 m 且没有障碍接触和跌倒才记为到达，默认时限 90 s。

本模式适用于已知地图、已知起点和显式给定的障碍更新。没有自动感知任意移动物体，也没有以仿真真值驱动路径跟踪。真值用于判分、显示和拒绝把新箱直接放到机身上。跨场景统计及失败分析见[实验记录](../EXPERIMENTS.md#布局与绕障验收)。
