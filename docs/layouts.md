# 自定义障碍与多候选路径规划

从[双箱示例](../config/layouts/corridor_slalom.json)开始。比较三条路线后，可以先选一条让 Go2 实际走完，再从同一位置放箱测试重规划。

![在原走廊暂停后加箱。蓝线保留已经走过的路，三条新路线从当前位置开始](navigation/obstacle-layout.png)

## 启动与操作

在仓库根目录运行。Linux 先按[环境与运行](../PROJECT_STATUS.md#环境与运行)准备依赖及 Git LFS 资源，目录名为 `go2_gs_image_nav`。原走廊有预建地图，另外三张地图由课程的 `assets/new_map.zip` 生成，首次选择需要等待缓存构建。

```bash
bash scripts/run_go2_sim.sh --layout config/layouts/corridor_slalom.json
```

Windows 上已有 [docker 分支](https://github.com/qwer10029/Image_nav/tree/docker) 的 `go2-gs-nav:local` 镜像及初始化缓存时，可以直接用 PowerShell 启动。保持终端运行，浏览器打开 [127.0.0.1:6080](http://127.0.0.1:6080/)。关闭仿真窗口后临时容器退出。脚本挂载代码为只读，布局另存到 `runs/` 下。命令行参数的路径使用仓库相对路径和正斜杠。

```powershell
./scripts/run_go2_docker.ps1
```

1. 在「编辑布局」中点「直线」，应用后查看无箱路线。再载入「单箱」或「双箱」，两次的起点和终点相同。橙色为新增障碍，灰色虚线标出被阻断的直线。
2. 自定义时先点起点和终点，再按住鼠标左键拖出矩形。起点朝向输入角度，绿色箭头随输入更新。「撤销障碍」移除最后一个箱子，「清空障碍」保留原场景。「保存 JSON」用于复跑。
3. 「应用并重规划」从设定起点开始。界面显示长度、中心间距和评分。粗线为执行路线，蓝线为实际轨迹。点击编号可手选，随后点「开始 / 继续」。运行时看底部 RGB 与深度，按 F8 可保留当前状态。
4. 途中可以点「暂停」再编辑。只改变障碍时选「原位重规划」，保留机身、关节、速度、定位估计和已走轨迹，确认新路线后继续。若改变了起点、方向或终点，选「从起点重跑」。通道封死时会停车并提示原因。
5. 用地图下拉框切换场景，再打开「编辑布局」加载对应示例。点击「退出布局」回到照片任务。照片导航的 `--efficient-nav` 等开关单独使用。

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

- 地图右为 +X，上为 +Y，长度单位为米。`start` 为机身中心 X、Y 和绕 +Z 逆时针的偏航角，**JSON 使用弧度，编辑器使用度**。0 指向 +X。`goal` 是机身中心目标，无终点朝向限制。
- 每个箱子为中心 X、中心 Y、沿 X 的宽度、沿 Y 的深度，高 0.8 m。边界向外对齐到相交的 5 cm 栅格。非法数值、非正尺寸、越界、起点机身重叠或终点受阻会被拒绝。地图坐标不能直接跨场景复用。
- 原始占据图来自课程 3DGS 地面和障碍提取。新增箱体只修改运行时副本。[布局与足迹](../gsnav/layout.py)、[物理模型](../gsnav/quadruped.py)、[图像与深度](../gsnav/box_render.py) 使用同一边界。箱体与已有扫描按相机光轴深度和覆盖率遮挡，不改动原 PLY、视图数据库或模型权重。

## 规划、选择与执行

[规划器](../gsnav/candidates.py)在八邻接栅格上按净空加权搜索，禁止斜穿角点。后续搜索提高已探索路径附近的代价，最多尝试七轮。简化折线、平滑转角后复核段间移动和原地转身。路径在双向最近点距离的最大值至少 0.32 m 且均值至少 0.08 m 时才算不同。最多保留三条，空间不足时按实际数量返回。

原走廊占据栅格采用 0.29 m 半径和 0.04 m 余量。再以机身半长 0.38 m、半宽 0.20 m、四周 0.06 m 余量做有向矩形与栅格的分离轴检查。直线采样间隔至多半格，旋转按最远角点弧长采样，额外保留半个采样步长。未知区域和地图外均按不可通行处理。

默认选最低分。评分为 **L + 0.12 × T + 0.30 / D**。L 为长度（m），T 为含初始转向的累计绝对转角（rad），D 为中心路径所在栅格到最近占据或未知栅格中心的最小距离（m）。D 与机身表面净距含义不同。实际碰撞另由 MuJoCo 检查。双箱示例中第 2 条中心间距多约 1 cm，但长度多约 13 cm、转角多 0.89 rad，因此推荐第 1 条。

[布局跟踪器](../gsnav/layout_navigation.py)使用已知起点、仿真里程计和稀疏视觉校正。水平运动按模拟传感器的前向增益 0.86 与每米 1° 偏差校准，再由 EKF 融合。几何跟踪器按所选路线生成指令，Go2 关节步态策略执行。连续三个不同传感器帧不安全时从估计位置重新规划，最多两次。途中换箱仅重建静态几何，保留 MuJoCo 积分状态。目标附近先制动 1 s，真实末距不超过 0.22 m 且没有障碍接触和跌倒才记为到达，默认时限 90 s。

本模式适用于已知地图、已知起点和显式给定的障碍更新。没有自动感知任意移动物体，也没有以仿真真值驱动路径跟踪。真值用于判分、显示和拒绝把新箱直接放到机身上。跨场景统计及失败分析见[实验记录](../EXPERIMENTS.md#布局与绕障验收)。
