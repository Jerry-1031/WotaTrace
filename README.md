# WotaTrace

**把暗场表演视频里的光棒轨迹提取出来，重新画成连续的光弧。** 同一份轨迹可用于长曝光视频、静帧、浏览器叠加和 Blender 曲线。识别、预览和导出在本地完成。

![WotaTrace 桌面工作台，内置合成示例](docs/studio.png)

## 开始用

已安装依赖的 Windows 电脑可直接双击 **start.cmd**。也可以把一个视频文件拖到启动器上。启动器优先使用项目内的 `.venv`，否则调用 `py -3.11`。

初次安装时，在解压后的项目目录打开 PowerShell。建议使用 64 位 Python 3.11，桌面版需要 Tk。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe -m wotatrace doctor
.\start.cmd
```

在 macOS 或 Linux 上，可以用带 Tk 的 Python 3.11+ 创建虚拟环境，安装后用 `python -m wotatrace studio` 启动。这里只验证了 Windows。编解码使用 PyAV 和 libx264，无需单独调用 FFmpeg 命令。普通 CPU 即可工作。可选加速需要在同一环境中安装支持本机 CUDA 的 PyTorch，`doctor` 会显示实际选用的后端。

### 在剪辑软件里单独调光轨

勾选「黑底纯光轨」和「静音导出」，导出只有光轨的 MP4。把它放在原片上方，对齐首帧，选择「滤色 / Screen」并调整不透明度。这样能单独给光轨做变速、蒙版或淡入淡出。黑底视频没有透明通道。导出时若只勾选「黑底纯光轨」，仍会保留原音。

| 现象 | 建议先试 |
| --- | --- |
| 只想看光圈 | 关掉自动，选 0.40–0.55 秒，线宽 1.00 |
| 齐舞挡脸 | 保持自动，或设 0.20–0.25 秒，光晕约 0.6 |
| 暗棒漏掉 | 在默认阈值 190 基础上每次降 10，查看背景是否混入 |
| 地板或屏幕多出亮线 | 缩小选区，必要时提高阈值。选区需要覆盖整段动作 |
| 轨迹有长缺口 | 先确认原片能看到光源。长遮挡或同色交叉可能需要人工分段 |
| 导出速度较慢 | 用 `doctor` 确认后端，先存图定参数。CUDA 只加速光学合成，追踪和 x264 编码在 CPU |

自动模式使用平滑后的局部活动轨迹数，稀疏段约 0.45 秒，密集段约 0.225 秒，同时收细、减弱光轨。手动模式固定时长，其余强度与线宽仍会随密度微调。

## 命令行

以下示例在装好依赖的 Python 环境中运行。`wotatrace` 也可写成 `python -m wotatrace`。在本地源码目录使用当前电脑的 Windows Python 时可写成 `py -3.11 -m wotatrace`。

```shell
wotatrace demo -o example.mp4
wotatrace track example.mp4
wotatrace preview example.mp4 --tracks example.wota.json --at 1.15 -o frame.png
wotatrace render example.mp4 --tracks example.wota.json --seconds 0.42 -o trails.mp4
```

可以直接渲染新视频，也可以先缓存识别结果。

```shell
wotatrace render show.MOV -o show.trails.mp4
wotatrace track show.MOV --threshold 185 --roi 0.02 0.1 0.98 0.86 -o stage.wota.json
wotatrace preview show.MOV --tracks stage.wota.json --at 10.25 --seconds 0.5 -o look.png
wotatrace render show.MOV --tracks stage.wota.json --gain 0.85 --glow 0.65 --width 0.9 -o stage.mp4
wotatrace render show.MOV --tracks stage.wota.json --trails-only --mute -o light.mp4
```

- `--at` 以首个视频帧为零点，单位秒。`--roi` 按左、上、右、下传入 0–1 的比例。`--min-motion` 表示相对画面长边的移动幅度，默认 0.006。
- `--tracks` 只接受同一原文件生成的 JSON。检测参数只在分析时生效。直接 `preview` 或 `render` 不带轨迹时会分析全片但不会自动写 JSON。
- `--seconds 0` 为自动，手动上限 2 秒。`--device auto|cpu|cuda` 切换后端。`--crf` 默认 15。`--mute` 明确丢弃声音。
- 输出默认另存。CLI 已有文件需明确指定 `--force`，也不能指定原视频或所载轨迹作为输出。渲染先写临时文件，取消或失败时不替换结果。

## 二次开发

- [轨迹格式、Python 接口与工程结构](docs/format.md)
- [Blender 导入器](blender/wotatrace_import.py) 支持指定某一时刻及拖尾时长，生成带发光材质的曲线。安装和操作见[接入示例](docs/integration.md)。
- [TypeScript 叠加示例](examples/overlay.ts) 可将原视频时间对应的轨迹画到已标定的 Canvas 2D 上。

```shell
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check wotatrace tests blender
ruff format --check wotatrace tests blender
```

## 参考项目

| 项目 | 值得关注的地方 | 在 WotaTrace 中的取舍 |
| --- | --- | --- |
| [jollyxenon / Wotagei-Compare](https://github.com/jollyxenon/Wotagei-Compare) | 双视频空间标定、卡拍和分屏对比 | 保存显示方向上的坐标和逐帧时间戳，提供 [Canvas 叠加示例](docs/integration.md)。节拍与视口交给对比工具处理 |
| [ZhSM27 / wotagei-cover](https://github.com/ZhSM27/wotagei-cover/blob/main/scripts/wotagei_cover.py) | 历史帧亮度、颜色和运动掩码能快速做出封面 | 手机快门短时，单纯叠帧容易留下一串亮点。先跟踪再插值，可以补足部分帧间运动 |
| [himetuki / WotaGeiCam](https://github.com/himetuki/WotaGeiCam) | WOTA 艺现场录制、GPU 预览、光晕和残影 | 本项目处理已有视频，在 CPU 和可选 CUDA 后端之间共享轨迹与曝光算法 |
| [cconstantine / poi_trails](https://github.com/cconstantine/poi_trails) | 浏览器里的 Poi 练习镜和光轨反馈 | 浏览器可直接用观测点做轻量对比，精细合成放到本地渲染器 |
| [Lumi Trails](https://apps.apple.com/us/app/lumi-trails/id6838573977) | 按颜色区分光源、连接亮点、补短缺口、黑底图层 | 将颜色纳入匹配代价，限制补帧跨度，给剪辑流程增加黑底纯光轨输出 |

以上项目提供了功能和设计参考，其中 Lumi Trails 仅参考公开产品说明。仓库不包含这些项目的源码、应用、权重或示例素材。更多细节见[设计取舍](docs/design.md)和[依赖列表](pyproject.toml)。
