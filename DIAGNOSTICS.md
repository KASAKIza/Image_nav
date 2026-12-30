# Go2 长距离导航基线诊断

诊断分支 `diagnostics/long-navigation` 从 `9779ec1` 创建。实验使用原始配置和权重，真实位姿用于离线参考及采集。模拟传感器维持基线设计，由 MuJoCo 真实机身运动生成带误差的里程计。

## 新版控制流程

默认几何跟踪与可选时序视觉共用首帧定位。下表涉及速度和脱困的策略可在[导航策略](README.md#同一终点切换导航策略)中单独选择。早期时序实验保留在后文。

| 观察到的问题 | 新增或调整的逻辑 | 关键代码 |
| --- | --- | --- |
| 位姿随运动漂移 | 直接用相邻里程计增量预测，以核验过的视觉观测修正。匹配点越多、重投影误差越小的跟踪结果权重越高。匹配失败时保留预测，首帧失败则停止 | [融合](navigator.py) · [图像定位](gsnav/atlas.py) |
| 已朝向路线仍反复转身 | 对准后优先采用通过带安全边距足迹检查的前进动作。找不到合格动作时保留原策略 | [动作选择](gsnav/navigator.py) · [足迹检查](gsnav/safety.py) |
| 宽直路慢，转弯或接近目标时难以收速 | 按局部路线、净空、制动距离分档调速。另处理窄道对准和终点转向。前向深度有障碍时减速、停车或检查能否原地转向 | [局部几何与限速](gsnav/local_motion.py) · [运动控制](gsnav/motion.py) |
| 走廊地面触发停车 | 利用里程计姿态校平深度点。局部高度集中、左右两侧都有足够纵向跨度、且估计位置投到可通行网格时，才额外过滤低点。原有高度检查仍在，更新随深度保护生效 | [floor_returns](gsnav/local_motion.py) · [复测记录](EXPERIMENTS.md#地面误停复测) |
| 持续受阻或发出前进指令却没有进展 | 基础恢复用里程计判断低进度。主动恢复在满足条件后停步、沿近期轨迹受限后退、检查左右绕行路线并重规划。最多尝试三次，身后没有实时深度观测 | [恢复状态机](gsnav/recovery.py) · [仿真入口](gsnav/live_sim.py) |

主动恢复比较局部临时绕行方案。`--planner multi` 单独负责完整起终点路径的生成、检查和评分，见[规划、选择与执行](docs/layouts.md#规划选择与执行)。在线恢复依据估计运动，下面基线分析用的 2 秒真值卡滞标记只做离线评价。

## 用 F8 定位一次停车

窗口中按 **F8** 或点「保存故障 (F8)」，也可先暂停再按。加载目标时请等任务完成。记录保存在项目下的 `runs/faults/<时间戳>/`，无需上传。按键保存最近已有的相机帧，`frame_time_s` 与当前控制时刻可能不同。

1. 先看 `metadata.json` 的 `history`。它保留最近最多 5 秒的指令、机身速度、真值、估计位姿、地图接触和运动状态。暂停会把当前指令清零，排查时看暂停前的历史。
2. 再看 `map.png`。图宽 5 m，蓝色为真值轨迹，紫色为估计位姿，橙色为路线，灰色为附近物理盒，红色为最近控制周期接触的盒子。历史接触以 `obstacle_contacts` 为准。
3. 对照 `rgb.png`、`depth.png` 和 `sensor.npz`。深度预览近亮远暗，无效点为黑色，米制深度、有效掩码、内外参和里程计变换保存在 NPZ。若已生成，还会保存 `goal.png` 与 `subgoal.png`。

例如原走廊两次快照相隔 10.8 仿真秒，两个历史窗口内均无接触，当前前进指令为零，`motion.depth_state` 为 `stop`，读数分别为 0.54、0.53 m。这说明控制器主动停车。再结合地面区域的深度点和地图，才定位到低点误判。若前进指令持续为正、机身几乎不动且发生接触，则优先检查碰撞位置和绕行空间。要检查视觉校正拒绝原因，请另用无界面 JSONL 的 `visual` 事件。

## 实时算法与代码证据

1. `Session.resolve_photo` 只把照片与内参交给图像定位。`Session.prepare_destination` 对机器狗首帧单独定位，失败就保留目标并拒绝执行。真实拍摄点仅进入显示与验收。
2. `navigation_inputs` 只交付静态地图、相机标定、机器狗与导航配置。`PoseTracker.predict` 用两帧里程计的刚体相对变换推进平面估计。延迟视觉按拍照到当前的同一相对运动传播。
3. `HybridDatabase.localize_frame` 启动时先匹配地图特征。遮挡时汇总多视图地标，候选必须经过新渲染图验证。跟踪时在预测视点渲染，用双向光流、实测深度和 PnP 检验位姿，质量差时回退到稀疏匹配。两种匹配都失败时，默认几何模式在预测视点附近做 RGB-D 渲染对齐。只有光度、相对深度残差和滤波创新量都过关，才用它校正位姿。贴墙时纹理可能消失，仍可借助相机测得的深度。
4. `LayoutNavigator` 负责几何前视、转向、机身扫掠检查和重规划。`TemporalNavigator` 提供可选的时序控制。两者都按估计位姿执行，停止后由 `Session.summary` 独立检查实际末距。
5. 读日志时，`capture` 是采样，`visual` 记录视觉校正或拒绝，`plan` 保存用于执行的路径，`layout_change` 记录改箱，`tick` 给出实际指令及两条轨迹，`result` 保存整次验收。分析失败先检查首帧匹配、规划拒绝和最终制动，区分无路、定位失败和超距。

## 复现与数据定义

下列时序诊断记录来自历史版本。重跑时显式选择控制器，历史数字不用于本次验收。

在项目根目录通过已有 WSL CUDA 环境运行。每次使用新 JSONL 路径以保留原始记录。

```bash
mkdir -p runs/phase1
bash scripts/python.sh -m go2_gs_image_nav.gsnav.cli check
bash scripts/run_go2_sim.sh --strategy temporal --planner single --headless --case 0 --max-seconds 60 --diagnostics runs/phase1/case0.jsonl
bash scripts/run_go2_sim.sh --strategy temporal --planner single --headless --case 1 --max-seconds 60 --diagnostics runs/phase1/case1.jsonl

start=(--strategy temporal --planner single --headless --case 0 --seed 9101 --initial-pose -2.03043 0.36527 0.07290)
bash scripts/run_go2_sim.sh "${start[@]}" --goal-xy -0.3 0.1 --max-seconds 75 --diagnostics runs/phase1/short.jsonl
bash scripts/run_go2_sim.sh "${start[@]}" --goal-xy -7.25 3.8 --max-seconds 75 --diagnostics runs/phase1/north.jsonl
bash scripts/run_go2_sim.sh "${start[@]}" --goal-xy -10 -3 --max-seconds 90 --diagnostics runs/phase1/west.jsonl
bash scripts/run_go2_sim.sh "${start[@]}" --goal-xy -10 -3 --max-seconds 90 --diagnostics runs/phase1/west-repeat.jsonl

for trace in runs/phase1/*.jsonl; do
    bash scripts/python.sh -m go2_gs_image_nav.gsnav.diagnostic_report "$trace"
done
```

这些历史实验的 `--goal-xy` 仍校验自由网格、吸附到网格中心并渲染带扰动的目标图。目标评估沿用基线的真实目标相机 XY 与机器人基座 XY 的距离，阈值 0.22 m。当前 GUI 点击与 `--target-xy` 直接设置机身目标 XY，`--goal` 匹配外部照片后也得到机身目标 XY，两者均以该坐标评估。可在 [导航选项](README.md#同一终点切换导航策略) 中选择控制策略和规划方式。首帧必须由视觉定位。

`capture` 保存采集时刻的真实位姿、预测及里程计，`visual` 关联帧 ID、采集时间和应用时间，保存原始世界系视觉基座位姿、延迟传播测量、创新协方差、NIS、匹配质量及决策。匹配失败没有测量。每个 `subgoal` 记录刷新原因、实际重算路径和渲染朝向。`tick` 保存刚执行的指令、更新后的真值和机身速度，以及在内部物理子步中接触过的障碍。接触组以控制刻度计时，不能解释为连续接触力。卡滞标记只用于分析，定义为过去 2 s 的前向指令积分至少 0.30 m 且实际平移位移低于 0.10 m。它可能标记原地打转或绕回，需结合轨迹和接触判读。

设备为 RTX 5070 Laptop GPU。CUDA 驱动 615.65.06，PyTorch 2.7.1+cu128，Python 3.10.12，MuJoCo 3.3.7，gsplat 1.4.0，OpenCV 4.11.0。权重 SHA-256 为 `9fa499b0805227af95247a54d8138a0272d6393ec54b57b526e364b771829612`。任务种子为 9101，传感器种子为任务种子加 case 索引，策略种子为传感器种子加 101，基线动作选择为 argmax。稀疏定位每次查询固定 OpenCV RNG 为 19。

## 实测结果

默认 `case 0/1` 是同一种子按索引抽取的两个任务，并未按距离排序。采样阶段的栅格路径长分别为 3.85 m 和 3.12 m。显式短程和两个显式长程使用相同 GUI 起点。下表的路径长取初始视觉定位和目标投影后真正生成的全局路线，时间为仿真时间。

| 用例 | 初始路径 | 结果和时间 | 真实剩余 | 视觉接受 / 未匹配 / 拒绝 | 障碍接触 / 跌倒 |
| --- | ---: | --- | ---: | ---: | --- |
| 默认 case 0 | 4.10 m | 到达，12.50 s | 0.161 m | 11 / 0 / 0 | 无 / 无 |
| 默认 case 1 | 2.79 m | 到达，9.40 s | 0.201 m | 8 / 0 / 0 | 无 / 无 |
| GUI 起点，短程 | 2.17 m | 到达，7.97 s | 0.138 m | 7 / 0 / 0 | 无 / 无 |
| GUI 起点，北侧长程 | 8.33 m | 到达，34.00 s | 0.139 m | 24 / 6 / 0 | 有 / 无 |
| GUI 起点，西侧长程 | 13.21 m | 超时，90.00 s | 2.689 m | 16 / 52 / 12 | 有 / 无 |

西侧长程同参数复跑一次。排除定位器记录的实际运行耗时字段后，两份 JSONL 的 3300 条事件逐条一致。其它用例各运行一次。

西侧复现以窄通道入口的碰撞和反复低进度为判据。选用目标 `(-10, -3)`，与用户手动截图的目标坐标无法核对。两次观察在 28.2 s 的指令 `0.35 m/s / -0.90 rad/s` 与视觉计数 `16 / 1 / 8` 一致，西侧复现实测剩余距离为估计 3.76 m、实际 3.86 m，截图中为 3.21 m、3.11 m。

### 西侧失败时间线

| 仿真时刻 | 事件 | 同步数据 |
| ---: | --- | --- |
| 19.43 s | 首次创新门限拒绝 | 19.20 s 采集帧，视觉位置误差 0.021 m，EKF 预测位置误差 0.192 m，55 个内点，重投影误差中位数 0.53 px，NIS 12.74 |
| 22.83 s | 第 4 次连续拒绝 | 视觉位置误差 0.002 m，预测位置误差 0.368 m，160 个内点，NIS 28.73 |
| 28.20 s | 转弯，尚未接触 | 当前目标在真值坐标系下需逆时针转约 1.25 rad，在估计坐标系下需顺时针转约 0.49 rad。指令为 0.35 m/s 和 −0.90 rad/s |
| 31.90 s | 第 12 次连续拒绝 | 视觉位置误差 0.009 m，预测位置误差 0.674 m，NIS 58.21。之后视觉查询均未匹配 |
| 34.57 s | 首次障碍接触 | 右前脚接触 `map_obstacle_138`。真实基座位置 `(-11.146, -0.366)`，估计位置 `(-10.376, -0.325)`，平面差约 0.77 m |
| 35.00 s | 接触后实际前向速度骤降 | 指令 0.35 m/s，实际机身前向 0.014 m/s |
| 36.53 s | 首次触发离线卡滞标记 | 近 2 s 前向指令积分 0.63 m，实际平移 0.097 m。当刻前向指令 0.35 m/s，实际机身前向 −0.052 m/s |
| 90.00 s | 超时 | 16 段触发低进度。2700 个控制刻度中 854 个发生障碍接触，465 个标记低进度 |

- **C 的直接证据。** 西侧连续 12 次拒绝的视觉测量在采集时刻均比 EKF 预测更接近真值，视觉位置误差最高约 0.049 m，预测误差由 0.192 m 增至 0.674 m。连续无更新与该段误差扩大同步，且发生在首次物理接触之前。固定前向缩放会产生系统性位移偏差，当前过程噪声只随位移和偏航增量扩大。进入窄道后的未匹配由几何验证失败返回，当前数据不能区分视角、模糊、纹理与先验候选排序各自的影响。
- **A 的直接证据。** 28.2 s 时估计位姿与真值对应的转向方向相反，且动作重排在代码中使用估计位姿。子目标 34 在 34.4 s 按估计位置位移刷新，渲染偏航 −2.13 rad。取该子目标附近路径点之后 0.4 m 的路段方向作比较，方向约 −1.57 rad，相差约 0.56 rad。该子目标保持至 42.6 s，覆盖首次接触和随后多段低进度。数据确证定位偏差改变了实时导引几何，固定朝向和刷新条件使碰撞后仍可能保持旧图。改变某一项能否单独避免首次接触，须用对照实验检验。
- **B 的直接证据。** 首次接触后仍反复前进或转向。90 s 到期时仍在入口附近，无跌倒。原代码缺少进度触发的恢复路径，与长期无法脱离吻合。北侧对照在 26.47 s 首次接触，期间出现六次未匹配、零次创新拒绝，也未触发本报告的低进度标记，并最终到达。接触可以在无创新拒绝时发生，单看接触或未匹配计数不足以判定任务失败。

<a id="下一阶段优先级"></a>

## 初次诊断时的改进计划

以下保留初次诊断时的计划。定位和恢复已有后续对照，路径切线朝向与自适应子目标仍是候选方案。

1. **先验证 C。** 用西侧两组原始日志验证有系统偏差时的滤波一致性。只改定位模块，先对照里程计运动相关不确定性和基于几何质量、多帧一致性的连续拒绝恢复。保留对显著离群测量的门限。比较首次拒绝、拒绝连续长度、真值位姿误差、首次接触和到达率。真值仅用于离线计算指标。
2. **再验证 B。** 用估计运动、指令历史和可用的观测信号检测持续低进度，让停步、受限后退及重规划有明确触发、退出和超时条件。单独对照动作安全检查对窄通道通过率的影响。重点看首次接触之后的低进度总时长、重复接触、恢复成功率，以及短程误触发。
3. **最后隔离 A。** 在固定定位与恢复设置下单独对照路径切线朝向和转弯前刷新，再评估自适应前瞻和关键点子目标。按同一起点、照片和随机种子做配对比较，同时记录到达率、用时、真实横向偏差、首次接触和子目标更新。现有结果来自一个地图和一个任务种子，只支持用例内判断。

轨迹 PNG 和事件时间轴 PNG 由 `diagnostic_report` 从原始 JSONL 生成。西侧文件位于 `runs/phase1/west.jsonl`、`runs/phase1/west.summary.json`、`runs/phase1/west.png` 和 `runs/phase1/west.timeline.png`。其它用例用对应文件名前缀。

## 定位改进对照

`--robust-localization` 将 EKF 的平移过程噪声系数从 0.03 提到 0.15 m/√m。累计里程增加时，滤波器给位置预测分配更大的不确定性。对通过同一创新检验的相机测量，滤波器也会给更大的校正权重。0.15 是本轮验证参数。偏航过程噪声、视觉匹配、11.345 门限、控制策略、目标图和传感器模拟都沿用基线。开关在 GUI 与无界面入口均可用，默认运行基线。真值只参与评估。

```bash
mkdir -p runs/localization
args=(--headless --case 0 --seed 9101 --initial-pose -2.03043 0.36527 0.07290 --robust-localization)
bash scripts/run_go2_sim.sh "${args[@]}" --goal-xy -10 -3 --max-seconds 90 --diagnostics runs/localization/west.jsonl
bash scripts/run_go2_sim.sh "${args[@]}" --goal-xy -0.3 0.1 --max-seconds 75 --diagnostics runs/localization/short.jsonl
bash scripts/run_go2_sim.sh "${args[@]}" --goal-xy -7.25 3.8 --max-seconds 75 --diagnostics runs/localization/north.jsonl

for trace in runs/localization/*.jsonl; do
    bash scripts/python.sh -m go2_gs_image_nav.gsnav.diagnostic_report "$trace"
done
```

西侧相同任务从 90.00 s 超时变为 81.00 s 到达，真实剩余从 2.689 m 降至 0.170 m。首次接触时刻从 34.57 s 变为 34.63 s，改进后在 39.80 s 越过入口之后的 `Y = -1.5 m` 检查线。接触刻度从 854 降至 86，离线卡滞刻度从 465 降至 45，视觉接受 / 未匹配 / 拒绝从 16 / 52 / 12 变为 28 / 43 / 0。接触和卡滞计数覆盖各自的完整运行，运行时长分别为 90 s 和 81 s。该实验支持定位误差对持续卡滞有影响。首次接触仍发生，长程后段仍有较长的未匹配区间。

显式短程同样到达，耗时由 7.97 s 增至 8.60 s，增加了 10 个接触刻度。两个版本均有 7 次视觉接受，零拒绝和零低进度标记。短程的接触回归支持暂时将改进保留为可选开关。

北侧长程由 34.00 s 到达变为 33.20 s 到达，均发生接触，视觉未匹配由 6 次减少至 3 次。

18 项现有单元测试通过。独立的滤波检查使用人工构造的里程计和视觉位姿，确认改进分支接受累计位置偏差后的合理纠正，并继续拒绝大幅偏离的视觉测量。三条路线采用相同任务种子 9101，改进各运行一次。

GUI 观看西侧改进结果：

```bash
bash scripts/run_go2_sim.sh --start --case 0 --seed 9101 \
  --initial-pose -2.03043 0.36527 0.07290 --goal-xy -10 -3 --robust-localization
```

## 对准后优先前进对照

两组均启用 `--robust-localization`。改进组额外启用 `--forward-when-aligned`。以最近一次局部路线中最接近估计位置的路径点为起点，向前取 0.45 m，比较估计朝向与该前视点的方向。误差低于约 15° 后进入优先前进状态，超过 35° 回到原策略。优先候选须有正前向速度、角速度绝对值不超过 0.5 rad/s，且通过原有带边距的 `ActionShield.feasible` 足迹预测。没有合格候选时由原策略选择动作。动作预测使用已有速度指令近似机身速度，位置来自 EKF，真实位姿仅供评估。

```bash
mkdir -p runs/aligned
args=(--headless --seed 9101 --initial-pose -2.03043 0.36527 0.07290 --robust-localization --forward-when-aligned)
bash scripts/run_go2_sim.sh "${args[@]}" --goal-xy -10 -3 --max-seconds 90 --diagnostics runs/aligned/west.jsonl
bash scripts/run_go2_sim.sh "${args[@]}" --goal-xy -0.3 0.1 --max-seconds 75 --diagnostics runs/aligned/short.jsonl
bash scripts/run_go2_sim.sh "${args[@]}" --goal-xy -7.25 3.8 --max-seconds 75 --diagnostics runs/aligned/north.jsonl
```

西侧过门时间定义为真实基座首次越过 `Y = -1.5 m`。过门后的原地转向时间按控制指令 `|v| < 0.05 m/s` 且 `|ω| > 0.2 rad/s` 的刻度累计。接触刻度按 MuJoCo 障碍接触计算。

| 路线 | 仅改定位 | 定位 + 优先前进 | 障碍接触刻度 |
| --- | ---: | ---: | ---: |
| 西侧长程 | 81.00 s | 41.20 s | 86 → 0 |
| 北侧长程 | 33.20 s | 25.80 s | 83 → 0 |
| 显式短程 | 8.60 s | 6.83 s | 10 → 0 |

三条路线均到达。西侧过门时刻 39.80 → 34.47 s，过门后的原地转向 33.87 → 0.80 s，视觉接受 / 未匹配 / 拒绝 28 / 43 / 0 → 28 / 8 / 0。最终真实剩余距离 0.170 → 0.087 m。各路线按同一任务种子运行一次。西侧改进后首次进入真实到达半径为 39.53 s，最终在 41.20 s 结束，因而这轮仅验证了优先前进，近目标重定位仍可作为独立后续实验。

GUI 观看：

```bash
bash scripts/run_go2_sim.sh --start --seed 9101 \
  --initial-pose -2.03043 0.36527 0.07290 --goal-xy -10 -3 \
  --robust-localization --forward-when-aligned
```

![上图仅改定位，下图再加对准后优先前进。红点为障碍接触，蓝线为真值轨迹。](docs/navigation/west-comparison.png)

西侧的两版轨迹对比位于 `runs/aligned/west-comparison.png`，详细数据在 `runs/aligned/`。

## 新增长距离目标图

### 原走廊的两张过门目标

| 用例 ID | 目标图 | 早期版本规划距离 | 测试目的 |
| --- | --- | ---: | --- |
| `long_lower_hall` | `assets/examples/long_lower_hall/goal.png` | 15.6 m | 过门后进入下侧长走廊 |
| `long_far_end` | `assets/examples/long_far_end/goal.png` | 22.7 m | 过门后持续走到走廊远端 |

同目录的 `goal.camera.json` 提供相机内参。两张图都已完成从首帧定位到停车的仿真。表中长度属于早期版本，当前结果见[照片实测](EXPERIMENTS.md#course-photos)。在桌面界面点「选目标照片」，选择同场景照片后开始。

```bash
bash scripts/run_go2_sim.sh --robust-localization --forward-when-aligned
```

### 三张新增地图的六张远程目标

切换地图后再打开同一行中的照片。每张图配套同名 `.camera.json`，已检查文件和内参尺寸。六张照片均已在默认视觉起步与几何跟踪配置下完成 MuJoCo 仿真。`goal.body_goal_xy` 是图像定位得到的机身目标，外部照片缺少独立真值。对照结果和失败诊断见[外部照片实测](EXPERIMENTS.md#course-photos)。

| 地图 | 目标图目录 | 两个用例 | 检查重点 |
| --- | --- | --- | --- |
| 曹西501 | [classroom](assets/examples/classroom/) | `far_01.png`、`far_02.png` | 绕行、近目标停车 |
| 中庭11 | [atrium](assets/examples/atrium/) | `far_01.png`、`far_02.png` | 开阔路段加速和制动 |
| 走廊11 | [corridor](assets/examples/corridor/) | `far_01.png`、`far_02.png` | 长距离跟踪和转向 |

上面的双开关命令用于复查早期版本。测试完整组合请运行 `bash scripts/run_go2_sim.sh --efficient-nav --active-recovery`。首次换图见[地图准备](PROJECT_STATUS.md#新地图准备与坐标)。另有一张[原走廊误停复测照片](EXPERIMENTS.md#floor-retest)，起点与上述过门任务不同。
