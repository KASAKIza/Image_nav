# Go2 长距离导航基线诊断

诊断分支 `diagnostics/long-navigation` 从 `9779ec1` 创建。实验使用原始配置和权重，真实位姿用于离线参考及采集。模拟传感器维持基线设计，由 MuJoCo 真实机身运动生成带误差的里程计。

## 实时算法与代码证据

1. `Session.begin` 从目标照片定位相机位置，投影到可通行地板。第一帧视觉关联初始化 EKF，之后 `TemporalNavigator.plan` 建立用于显示的初始全局路线。外部规划器在通行栅格上运行带净空惩罚的 Dijkstra。实际控制用的路径随子目标刷新重算，由最新估计位置规划到投影目标。
2. `VisualGuide.update` 沿路径前瞻 0.9 m。若起点到候选点的栅格直线和沿连线朝向放置的矩形足迹都无法通过，则尝试前瞻范围内最后一个栅格直线可达的路径点。子目标渲染朝向为估计机器人位置指向目标点的连线方向。每个新 RGB-D 帧有机会刷新，条件为首次生成、距上次生成点至少 0.25 m，或距子目标不超过 0.25 m。单独的转向角变化和连续低进度都不会触发刷新。机器人停住时，里程计或视觉更正引起的估计位置变化仍可能触发刷新。
3. 当前 RGB-D 与渲染子目标图进入时序策略。候选速度按估计位姿相对子目标的预计进度重排，并对转向符号翻转施加惩罚。经过速度控制器的限幅和加速度约束，预训练步态控制器驱动 Go2 关节。实时链路未接入 `ActionShield`，即使配置中 `safety.enabled=true`。路径净空和子目标直线检查属于静态几何约束。障碍接触在 MuJoCo 内记录，跌倒会终止任务。此入口没有基于前进进度的卡滞检测、接触停步或恢复状态机。
4. `FieldSensors.observe` 在 5 Hz 采集相邻物理机身位姿差，将局部前向增量乘 0.86，并注入平移和偏航噪声以及每米 1° 的偏航偏置，再从仿真机身姿态保留基座高度、横滚和俯仰。编码根据机身旋转速度施加图像模糊。EKF 使用这条模拟里程计预测平面位姿。定位使用 SIFT 几何匹配、PnP RANSAC 和重投影筛选。跟踪时优先检查先验附近、朝向相近的参考视图，默认最多 20 个候选。启动与目标关联可用 Gaussian atlas 渲染比对，跟踪默认关闭渲染精修。
5. 视觉约每 1.133 s 查询一次，跟踪结果按配置延迟 0.15 s 后在控制刻度应用。EKF 先去除相机外参，再通过相对里程计把测量推进至最新里程计时刻。首次关联直接初始化。后续计算三维创新 `[dx,dy,wrap(dyaw)]` 和 NIS `eᵀ(P+R)⁻¹e`，超过 11.345 拒绝。稀疏 PnP 默认测量标准差为 0.05 m 和 0.04 rad，未按每帧内点数动态调整。拒绝后没有扩大搜索或重置跟踪的恢复分支。估计误差能同时影响视觉检索候选、路径起点、子目标和动作重排，因此需要逐帧区分测量错误与预测漂移。

## 复现与数据定义

在项目根目录通过已有 WSL CUDA 环境运行。每次使用新 JSONL 路径以保留原始记录。

```bash
mkdir -p runs/phase1
bash scripts/python.sh -m go2_gs_image_nav.gsnav.cli check
bash scripts/run_go2_sim.sh --headless --case 0 --max-seconds 60 --diagnostics runs/phase1/case0.jsonl
bash scripts/run_go2_sim.sh --headless --case 1 --max-seconds 60 --diagnostics runs/phase1/case1.jsonl

start=(--headless --case 0 --seed 9101 --initial-pose -2.03043 0.36527 0.07290)
bash scripts/run_go2_sim.sh "${start[@]}" --goal-xy -0.3 0.1 --max-seconds 75 --diagnostics runs/phase1/short.jsonl
bash scripts/run_go2_sim.sh "${start[@]}" --goal-xy -7.25 3.8 --max-seconds 75 --diagnostics runs/phase1/north.jsonl
bash scripts/run_go2_sim.sh "${start[@]}" --goal-xy -10 -3 --max-seconds 90 --diagnostics runs/phase1/west.jsonl
bash scripts/run_go2_sim.sh "${start[@]}" --goal-xy -10 -3 --max-seconds 90 --diagnostics runs/phase1/west-repeat.jsonl

for trace in runs/phase1/*.jsonl; do
    bash scripts/python.sh -m go2_gs_image_nav.gsnav.diagnostic_report "$trace"
done
```

`--goal-xy` 与 GUI 点击同样校验自由网格、吸附到网格中心并渲染带扰动的目标图。目标评估沿用基线的真实目标相机 XY 与机器人基座 XY 的距离，阈值 0.22 m。日志的相机与基座字段需按其坐标含义比较。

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

## 下一阶段优先级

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

西侧的两版轨迹对比位于 `runs/aligned/west-comparison.png`，详细数据在 `runs/aligned/`。

## 可选的连续拒绝重锚定

`--reanchor` 默认关闭，独立于 `--robust-localization`。试验时保持同一起点、目标、任务种子和滤波参数，只切换 `--reanchor`。

重锚定要求连续三次创新门限拒绝。每次至少 25 个内点，位置和偏航创新分别在 1 m 和 45° 内；后续创新相对第一次候选的变化需在 0.25 m 和 15° 内。未匹配、低内点、超限测量、里程计 epoch 不符或普通接受会清除候选。满足条件时用当前时刻的视觉测量位姿与测量协方差更新 EKF，保持里程计状态。JSONL 中该视觉事件记录为 `decision=accepted`、`reason=reanchored`。

这些阈值用于走廊仿真的探索性验证。重复的高置信度误匹配仍可能触发重锚定。

```bash
mkdir -p runs/reanchor
west=(--headless --case 0 --seed 9101 --initial-pose -2.03043 0.36527 0.07290 --goal-xy -10 -3 --max-seconds 90)
bash scripts/run_go2_sim.sh "${west[@]}" --diagnostics runs/reanchor/west-off.jsonl
bash scripts/run_go2_sim.sh "${west[@]}" --reanchor --diagnostics runs/reanchor/west-on.jsonl
```

本地 Docker 复测中，关闭和启用重锚定的西侧用例均在 90 s 超时，并发生过接触。启用后记录一次重锚定，接受／未匹配／拒绝由 16／52／12 变为 28／45／7，真实剩余距离从 2.689 m 降到 0.158 m；结束时估计仍相距 0.455 m。实际距离改善，控制器仍报告超时。

## 新增长距离目标图

| 用例 ID | 目标图 | 默认起点规划距离 | 测试目的 |
| --- | --- | ---: | --- |
| `long_lower_hall` | `assets/examples/long_lower_hall/goal.png` | 15.6 m | 过门后进入下侧长走廊 |
| `long_far_end` | `assets/examples/long_far_end/goal.png` | 22.7 m | 过门后持续走到走廊远端 |

同目录的 `goal.camera.json` 提供相机内参。两张图均已验证加载、目标定位和路线初始化，完整导航配对实验待验证。在桌面界面用「打开目标图」选择其中一张，再点「开始」。

```bash
bash scripts/run_go2_sim.sh --robust-localization --forward-when-aligned
```
