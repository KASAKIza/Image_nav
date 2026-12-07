# 实验记录

每次运行记录基线提交、实际参数与失败信息。对照实验使用相同场景、用例及随机种子，并标明单次结果或多次统计。

| 日期 | 提交 / 版本 | 假设与改动 | 场景 / 用例 / 种子 | 指标与结果 | 命令 / 日志 |
| --- | --- | --- | --- | --- | --- |
| 2026-11-26 | 教师初始基线 `de36403` | 复现原版导航 | 默认走廊，`case 0`，配置默认验证种子 9101 | 到达，12.5 秒，真实剩余 0.161 米，视觉接受 11 次，无碰撞或跌倒 | `bash scripts/run_go2_sim.sh --headless --case 0` |

## 2026-12-05 批量导航对照

完整评测代码、配置、任务和仿真复现命令见 [实验分支的运行记录](https://github.com/qwer10029/Image_nav/blob/2608a3b01af82f1eb5d557a343b20731ea4e1d3a/EXPERIMENTS.md)。本页结果使用该提交归档的逐回合数据。实验均在同一走廊地图内完成。

| 实验 | 任务 | 结果 |
| --- | --- | --- |
| 后端与定位 2×2 | 36 条路线 × 3 个种子 | 固定原版定位时，直线后端 73/108，时序后端 48/108。[矩阵结果](experiment_results/analysis/matrix_summary/summary.csv) |
| EKF 组件消融 | 24 条路线 × 2 个种子 | 固定原版 EKF 与 1 Hz 后，开启重锚定从 29/48 提升到 42/48，其中改善 15 对、退化 2 对。[组件结果](experiment_results/analysis/components_summary/summary.csv) |
| 推荐配置验证 | 36 条路线 × 3 个种子 | `v2_eo_r1` 在 0.35 m 内到达 93/108，在 0.22 m 内到达 39/108。小样本候选 `L08_V3` 在筛选中为 30/30，在较大任务集上为 82/108。[验证结果](experiment_results/analysis/final_validation/summary.csv) |

成功要求仿真报告到达并满足距离阈值。重复种子属于同一路线，候选验证复用了 seed21 路线集。[实验分析和局限](experiment_results/analysis/README.md)

使用 Python 3 从归档复算主矩阵。

```bash
python3 scripts/summarize_navigation.py experiment_results/matrix_raw/{A,B,C,D}.json --out /tmp/go2-navigation-matrix
```

## 新记录模板

- 日期与提交
- 假设、对照组和改动
- GPU、驱动、Python、CUDA 与依赖版本
- 地图、目标、用例、种子与配置差异
- 完整复现命令、重复次数与日志位置
- 到达状态、仿真用时、真实及估计剩余距离、视觉更新、碰撞及跌倒
- 观察、失败原因与后续验证
