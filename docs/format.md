# WotaTrace / 轨迹格式 v1

UTF-8 JSON。根字段 `schema` 固定为 `wotatrace/1`。同一份文件可以离线导入 Blender，也可和原始视频一起渲染。

| 字段 | 含义 |
| --- | --- |
| `source.width`、`height` | 应用旋转后的显示尺寸，像素 |
| `source.rotation` | 源文件旋转元数据转换成的逆时针角度，0 / 90 / 180 / 270 |
| `source.time_base` | 两个整数 [分子, 分母]，每个时间戳单位占用的秒数 |
| `source.pts` | 解码显示顺序的原始整数时间戳，可能不从 0 开始 |
| `source.sha256` | 用于确认原视频完全一致的文件摘要。没有保存文件名或绝对路径 |
| `source.hdr` | 识别到 HLG/PQ 时为 true |
| `detection` | threshold、roi、min_motion、max_gap、capacity 等检测参数 |
| `fields` | 样本列名，顺序固定 |
| `tracks` | 局部运动段的数组。每段有 id、rgb 与 samples |

每一行 `samples` 格式如下。

```text
[frame, x, y, axis_x, axis_y, width, area, peak]
```

- `frame` 为从 0 开始的帧索引。用 `(pts[frame] - pts[0]) * time_base[0] / time_base[1]` 转换成相对首帧的秒数。可变帧率视频不能直接用帧号除以平均帧率。
- 原点为旋转后画面左上角，像素中心从 (0,0) 开始，X 向右，Y 向下。`axis_x`、`axis_y` 是由加权协方差估计的长轴向量，长度单位为像素，方向正负等价。`width` 为短轴宽度。`area` 是加权像素面积，`peak` 是该亮斑在检测平面上的峰值 0–255。
- `rgb` 是这一段的显示色，三个整数 0–255、红绿蓝顺序。`id` 只在当前文件中标识轨迹片段。遮挡或换色后同一支棒可能得到新 ID。这个值不能跨视频当作人物或手的标识。
- 只保存实际观测行。相邻行可能跳帧，默认允许中间缺失两帧。短缺口由渲染器插值。交换 JSON 前注意，它虽然不包含原始视频或音频，仍然包含动作、颜色和时间信息。

## Python

```python
from wotatrace.tracking import Detection, track
from wotatrace.data import Trace
from wotatrace.light import Look
from wotatrace.render import Renderer
from wotatrace.export import export, write_still

src = "show.MOV"
result = track(src, Detection(threshold=190, roi=(0, 0, 1, .9)))
result.save("show.wota.json")
loaded = Trace.load("show.wota.json")
loaded.check_video(src)
style = Look(seconds=.45, gain=1, width=1, glow=.8)
renderer = Renderer(loaded, "auto")
frame_id, original, processed = renderer.preview(src, at=1.2, look=style)
write_still(processed, "sample.png")
export(src, loaded, "finished.mp4", style, renderer=renderer)
```

返回数组为 OpenCV BGR uint8。`track` 与 `export` 的 `progress(stage, done, total)` 回调可以抛出 `wotatrace.data.Cancelled` 取消。帧数未知时 total 可为 0。Renderer 保存少量最近的曝光数据，同一实例请串行使用。

## 模块

1. `video.py` 处理像素格式与旋转。`tracking.py` 识别紧凑亮斑，估计几何形状和邻域色相。各色相区间分别估计局部峰值，减少一种亮棒对另一种暗棒的干扰。
2. 活动轨迹用速度外推。对位置、长轴、面积和环形色相差计算代价，经线性分配后剔除过短和基本静止的段。
3. `light.py` 对光棒朝向消除符号翻转，在实际时间轴做三次样条插值，按移动距离增密子帧，模拟棒状发光体。通过稀疏像素索引把最近一段时间的光量累积到半分辨率平面。
4. `render.py` 通过多尺度模糊产生光芯和光晕，按屏幕混合方式叠加到当前画面。CPU 和 CUDA 在边缘采样等处会有小幅差异。
5. `export.py` 以源画面时间戳重新编码并封装首条音轨。`studio.py` 和 `cli.py` 共用上述实现。
