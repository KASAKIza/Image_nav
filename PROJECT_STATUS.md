# 项目状态

## 共享基线

- 教师上游初始提交为 `de36403babfbd822054317cc9193effebe21e821`。协作基线使用原版导航代码、`config/baseline.json` 及原始预训练权重。
- 小组仓库为 `https://github.com/KASAKIza/Image_nav.git`，教师仓库为 `https://github.com/jmxaaa/Image_nav.git`。
- Git 属性固定 Bash 文件为 LF，并保护 Go2 资产的原始字节以便逐项校验。PLY 和 Gaussian atlas 沿用两条原始 Git LFS 规则。

## 环境与运行

已验证环境为 WSL2 Ubuntu 22.04、Python 3.10.12、RTX 5070 Laptop GPU（8 GB）、驱动 591.86、CUDA 12.8、PyTorch 2.7.1+cu128、gsplat 1.4.0、MuJoCo 3.3.7。桌面模式依赖 Tk、EGL 与可用的桌面会话。

在已经配置的环境中，从仓库根目录执行以下命令。若本机以项目内方式配置 Tk 和 Python 头文件，先加载本机环境脚本，例如 `source .venv/go2-env.sh`。

```bash
bash scripts/python.sh -m go2_gs_image_nav.gsnav.cli check
bash scripts/run_go2_sim.sh --headless --case 0
bash scripts/run_go2_sim.sh
```

首次加入项目时，在 Git LFS 已可用的 Linux 或 WSL 终端执行以下命令。显式指定目录名是因为启动脚本从其父目录导入 `go2_gs_image_nav` 包。安装依赖见 [README](README.md#installation)。

```bash
git clone https://github.com/KASAKIza/Image_nav.git go2_gs_image_nav
cd go2_gs_image_nav
git lfs pull
git remote add upstream https://github.com/jmxaaa/Image_nav.git
```

仓库所有者可在 GitHub 仓库设置中邀请其他成员为协作者。成员接受邀请后即可按实际权限推送或发起 Pull Request。

## 进度与验证结果

- 已核对源点云和 Gaussian atlas 的 Git LFS 对象、1,356 个定位参考视角、两套预训练权重及 25 个 Go2 来源资产。
- 原版环境检查通过，MuJoCo 模型的 12 个执行器和初始站立检查通过。
- 无界面 `case 0` 到达目标，仿真耗时 12.5 秒，真实剩余距离 0.161 米，11 次视觉更新被接受，未碰撞、未跌倒。
- WSLg 桌面窗口已验证场景、目标、实时 RGB 和子目标四个画面，并确认自动导航可执行控制周期。

## 遗留事项

- 当前结果覆盖上述单一预设用例。其他机器、目标图片、地图和真实机器人尚待验证。
- 各成员先复现同一基线，再把提交、环境和测量结果写入 [EXPERIMENTS.md](EXPERIMENTS.md)。
