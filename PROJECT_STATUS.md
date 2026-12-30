# 项目状态

## 当前导航入口

默认运行几何跟踪和多候选规划。所有路线从首帧视觉估计出发。前向、侧向和转角都使用测得的相对里程计增量，位姿由相机观测校正。选时序视觉仍可运行组员的控制策略。

- Windows 运行 [Go2.cmd](Go2.cmd)，按[操作指南](docs/layouts.md)摆放机器人、终点与箱子。Linux 可用 `bash scripts/run_go2_sim.sh --layout config/layouts/corridor_slalom.json`。
- 执行 `bash scripts/python.sh -m go2_gs_image_nav.gsnav.cli check` 核对依赖和资产，执行 `bash scripts/run_go2_sim.sh --headless --case 0` 运行默认任务。
- [本轮验证](EXPERIMENTS.md#current-validation)单独统计照片任务、坐标布局和安全拒绝。以前的布局成绩、策略矩阵与同速对照属于历史版本，请勿用于本版验收。

## 版本与协作范围

当前交付源码包含 `b50bc8a` 之后的工作树改动。下面的贡献表记录到 [47c8775](https://github.com/KASAKIza/Image_nav/commit/47c8775) 和早期独立实验。复跑当前版本请保留同一份源码和资产。

| 版本 | 贡献与边界 | 查阅位置 |
| --- | --- | --- |
| 教师代码与小组基线 `9779ec1` | 课程预建 3DGS 地图、定位和规划框架、时序策略、MuJoCo 仿真及步态权重。小组核对依赖、资产和默认用例 | [基线诊断](DIAGNOSTICS.md#实时算法与代码证据) |
| KASAKIza · `c2ea245`、`0a16ad7` | 逐帧诊断定位拒绝和门旁卡滞，调整 EKF 平移不确定性，加入对准后优先前进，补两张过门长程目标 | [西侧对照](DIAGNOSTICS.md#对准后优先前进对照) |
| KASAKIza · `b89579b`、`47c8775` | 引入教师新地图包，开发切图与六张示例、早期里程计实验、局部调速、深度防撞、主动脱困、F8 和批量对照。地图来自课程，未重训网络 | [新版流程](DIAGNOSTICS.md#新版控制流程) · [实验结论](EXPERIMENTS.md#主要结果与适用范围) |
| qwer10029 · 独立实验 | 对比时序与几何跟踪后端，测试 EKF 组件和重锚定。固定原版 EKF、1 Hz 的消融中，到达从 29/48 提升到 42/48。此分支的综合开关没有启用队友的重锚定 | [组会记录](https://github.com/KASAKIza/Image_nav/blob/34859dcc871d5c56542243f9cce01a59646ce512/docs/Go2-navigation-meeting.md) · [批量数据和判据](https://github.com/KASAKIza/Image_nav/blob/34859dcc871d5c56542243f9cce01a59646ce512/EXPERIMENTS.md) |

队友的结果来自独立任务集，距离阈值有 0.35 m 和 0.22 m 两种。引用时保留各表的判据，不能与本分支的 10 次调速对照合算成功率。以上只列出可从仓库核实的贡献。

## 共享基线

- 教师上游初始提交为 `de36403babfbd822054317cc9193effebe21e821`。协作基线使用原版导航代码、`config/baseline.json` 及原始预训练权重。
- 小组仓库为 `https://github.com/KASAKIza/Image_nav.git`，教师仓库为 `https://github.com/jmxaaa/Image_nav.git`。
- Git 属性固定 Bash 文件为 LF，并保护 Go2 资产的原始字节以便逐项校验。PLY、Gaussian atlas 和课程地图压缩包都由 Git LFS 管理。

## 环境与运行

本次验收基于 `b50bc8a` 和本地工作树。解压交付包后进入 `go2_gs_image_nav`。用 `gsnav/passages.py`、`scripts/verify_navigation.py` 和 `config/layouts/corridor_west.json` 确认版本。旧诊断分支只用于对照早期实验。

### Windows 与 Docker Desktop

使用 Linux 容器、WSL2 和可供容器访问的 NVIDIA GPU。已有 `go2-gs-nav:local` 和已初始化缓存的机器可直接从检查步骤开始。新机器先在项目根目录运行前两行。镜像构建和首次安装依赖需要网络，镜像构建上下文只包含运行环境所需文件。显卡驱动需要支持 CUDA 12.8。

```powershell
docker build -t go2-gs-nav:local .
./scripts/run_go2_docker.ps1 setup
./scripts/run_go2_docker.ps1 check --output runs/environment.json
./scripts/run_go2_docker.ps1 --headless --case 0
./Go2.cmd
```

Windows 启动器先在解压目录创建 `runs/`、`.deps/`、`.torch_extensions/` 挂载点，防止 Docker 在只读源码目录内创建挂载点失败。可视化服务使用本机回环端口。仿真读取挂载的源码与资产，运行记录位于 `runs/`。首次配置会初始化依赖卷与扩展缓存卷。日常无窗口运行关闭容器联网。命令中的文件路径使用相对项目根目录的正斜杠路径。若要重算同一批次，请指定新的输出目录。

### Linux 与 WSL

本次复测使用 Windows Docker Desktop 的 Linux 容器、RTX 4060 Laptop GPU、Python 3.10.12、CUDA 12.8、PyTorch 2.7.1+cu128、gsplat 1.4.0、MuJoCo 3.3.7。早期 WSL2 Ubuntu 22.04 验证使用 RTX 5070 Laptop GPU（8 GB）与驱动 591.86。原生桌面模式依赖 Tk、EGL 与可用的桌面会话，容器内采用 Xvfb 和 OSMesa。

在已经配置的环境中，从仓库根目录执行以下命令。若本机以项目内方式配置 Tk 和 Python 头文件，先加载本机环境脚本，例如 `source .venv/go2-env.sh`。

```bash
bash scripts/python.sh -m go2_gs_image_nav.gsnav.cli check
bash scripts/run_go2_sim.sh --headless --case 0
bash scripts/run_go2_sim.sh
```

安装依赖见 [README](README.md#installation)。启动脚本从父目录导入 `go2_gs_image_nav` 包，请保留目录名。使用 Git 工作树时先执行 `git lfs pull`，确认 PLY、图集和新地图压缩包已下载。完整离线素材包已经包含这些资产，解压后可跳过 Git 操作。

仓库所有者可在 GitHub 仓库设置中邀请其他成员为协作者。成员接受邀请后即可按实际权限推送或发起 Pull Request。

## 新地图准备与坐标

使用完整素材包可直接进入选图步骤。使用 Git 获取同一版本时，如果只缺新地图，在当前分支执行下面一行。

```bash
git lfs pull --include="assets/new_map.zip"
```

新地图压缩包约 1.69 GB。只跑原走廊时，首次克隆可在 `git clone` 前加 `GIT_LFS_SKIP_SMUDGE=1`，再将完整的 `git lfs pull` 换成 `git lfs pull --include="assets/scan/test2_yup.ply,assets/test2_corridor/gaussian_atlas.npz"`。若打开新地图时提示 ZIP 无效，先检查文件是否仍是 LFS 指针。

[地图加载器](gsnav/map_selection.py) 将曹西501、中庭11、走廊11 分别映射为 `classroom`、`atrium`、`corridor`。首次在界面选择会解压 PLY 并生成通行网格、定位参考和渲染图集。等待加载结束后重新选目标。批量运行前也可以在项目根目录按需准备，例如只准备教室和中庭。

```bash
bash scripts/python.sh -c 'from go2_gs_image_nav.gsnav.map_selection import prepare_course_map as prepare; print(prepare("曹西501")); print(prepare("中庭11"))'
```

每台机器在 `runs/new_maps/` 下自行生成配置及同名缓存目录，例如 `atrium.json` 和 `atrium/`，配置内含本机绝对路径。换机器请重新生成。首次准备耗时独立于导航仿真计时。

原走廊源场景的上轴为 `-y`，三张新扫描为 `z`，按米转换到导航坐标系。平面位姿采用 `(x, y, yaw)`，位置单位米，偏航单位弧度，界面 +X 向右、+Y 向上。栅格根据同一原点和分辨率转换，MuJoCo 将障碍栅格合并成碰撞盒。图像匹配得到相机位姿，结合相机外参换算到机身。目标照片和内参不含目标真值。参见 [地图坐标](navigation_map.py)、[物理模型](gsnav/quadruped.py) 和 [位姿估计](navigator.py)。

## 进度与验证结果

以下四项为首次建库时的检查结果。

- 已核对源点云和 Gaussian atlas 的 Git LFS 对象、1,356 个定位参考视角、两套预训练权重及 25 个 Go2 来源资产。
- 原版环境检查通过，MuJoCo 模型的 12 个执行器和初始站立检查通过。
- 无界面 `case 0` 到达目标，仿真耗时 12.5 秒，真实剩余距离 0.161 米，11 次视觉更新被接受，未碰撞、未跌倒。
- WSLg 桌面窗口已验证场景、目标、实时 RGB 和子目标四个画面，并确认自动导航可执行控制周期。

### 后续验证

| 阶段 | 已验证内容 | 仍需区分 |
| --- | --- | --- |
| 12 月 6 日 | [西侧门洞](DIAGNOSTICS.md#对准后优先前进对照)从 90 s 超时改善到 41.2 s 到达 | 只开启定位与优先前进 |
| 12 月 24 日 | [中庭双向提速](EXPERIMENTS.md#early-maps)，六条路线均到达 | 后续局部调速与深度检查一度导致[两条路线失败](EXPERIMENTS.md#depth-guard) |
| 12 月 25 日 | [综合调速](EXPERIMENTS.md#efficient-pairs)在六路线对照中平均用时减少 13.3%，[主动脱困](EXPERIMENTS.md#escape-trials)通过三次可见箱子试验 | 十组配对的到达率持平。绕箱为隔离试验 |
| 代码版本 `47c8775` | [F8 误停复测](EXPERIMENTS.md#floor-retest)通过，59 项单元测试通过 | 修复后只复测了该走廊目标和隔离墙，未重跑全部路线 |

在项目根目录执行 `bash scripts/python.sh -m unittest discover -s tests` 检查单元测试。完整实验按[时间顺序](EXPERIMENTS.md)查阅。

## 遗留事项

- 外部照片需要匹配的地图和相机内参。目标缺少纹理、首帧严重遮挡或起点安全间距不足时，可能无法可靠定位或出发。物理仿真不代表实机验证。
- 显式更新箱体能触发重规划。尚未测试未知行人跟踪或实机动态避障。课程图的背面和边缘可能缺失，4 个方向的覆盖率仅能说明各地图抽测视角。
