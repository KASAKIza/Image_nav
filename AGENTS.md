# Go2 3DGS 图像目标导航

这是计算机图形学课程的四人小组项目。给定室内目标照片，系统使用预构建的 3D Gaussian Splatting 地图，从 RGB-D 与里程计估计位姿，由全局规划和预训练局部策略驱动 MuJoCo 中的 Unitree Go2。

## 课程目标

- 说明 3DGS 地图如何用于视图渲染、视觉定位和导航。
- 复现原始基线，在相同场景和输入下报告可比较的结果。
- 记录实验条件、评价指标、失败用例和复现命令。

## 开发与协作

- 小组仓库为 `KASAKIza/Image_nav`，教师仓库为 `jmxaaa/Image_nav`。推送前检查目标远端和提交差异，使用普通推送保留已有历史。
- 保持提交范围清晰。共享变更通过 Pull Request 审阅。基线状态写入 [PROJECT_STATUS.md](PROJECT_STATUS.md)，实验记录写入 [EXPERIMENTS.md](EXPERIMENTS.md)。
- 验证入口为 `scripts/python.sh -m go2_gs_image_nav.gsnav.cli check` 与 `scripts/run_go2_sim.sh --headless --case 0`，均用 Bash 在项目根目录运行。
- 保留 Git LFS 管理的 PLY 与 Gaussian atlas。Go2 仿真资产按来源清单核对原始字节。提交前检查暂存列表，排除虚拟环境、CUDA 工具链、编译缓存、运行日志及凭证。
- 建立协作基线期间使用原有算法、默认配置和随项目分发的预训练权重。
