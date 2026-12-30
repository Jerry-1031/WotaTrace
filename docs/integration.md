# 从同一份轨迹开始

桌面版分析一次后，`.wota.json` 中的观测点就可以单独使用。以下操作也可以全程用项目自带的虚拟光棒测试。

```shell
wotatrace demo -o example.mp4
wotatrace track example.mp4
```

## Blender 光雕

1. 在 Blender 的偏好设置中打开插件列表，从菜单选择「从磁盘安装」，选择 [wotatrace_import.py](../blender/wotatrace_import.py) 并启用。也可以用文本编辑器打开脚本并执行一次，仅在当前会话注册。插件只依赖 Blender 自带的 Python 模块。
2. 用「文件 → 导入 → WotaTrace (.wota.json)」打开 `example.wota.json`，将 End time 设为 `1.15`，Trail 设为 `0.45`。在文件选择器右侧调整参数。
3. 导入后选中新集合内的曲线，按小键盘 `1` 切到前视图，按小键盘句点将选中项居中。用材质预览或渲染预览查看颜色。可以从侧面观察动作的先后顺序，也可以进入编辑模式改曲线。
4. 对实拍素材，先在工作台找到喜欢的瞬间。将显示的分、秒换成总秒数填到 End time，Trail 设置成相应的曝光时长。

| 参数 | 作用 |
| --- | --- |
| End time (s) | 以首帧为 0 的结束时刻 |
| Trail (s) | 从该时刻向过去取的时间窗口 |
| Time depth | 时间窗口在 Blender Y 轴上所占的长度。设为 0 得到平面图案 |
| Tube radius | 曲线的倒角半径，画面宽度为 12 个场景单位 |

导入器为至少有两次观测的轨迹段创建可编辑曲线及发光材质，按时间逐渐加粗。每次导入使用独立集合，可撤销。X、Z 还原画幅比例，Y 编码时间，不能据此测量舞台纵深。导入的是这一刻的静态造型。插件不会改动相机、灯光和世界环境。光晕需要在合成器中自行设置 Glare。已在 Blender 5.2 验证导入和保留原场景对象。

## 浏览器里的双视频对比

[overlay.ts](../examples/overlay.ts) 可以复制到有 DOM 类型的 TypeScript 项目中。每次更换轨迹文件时构建一次绘制函数，之后每帧只传入上下文、源片时间和窗口长度。

```ts
import { makeOverlay, type TraceV1 } from './overlay'

const doc = JSON.parse(await file.text()) as TraceV1
const draw = makeOverlay(doc)

// 在每次重绘视频后调用，坐标原点在显示画面的左上角。
ctx.save()
ctx.translate(destX, destY)
ctx.scale(destWidth / doc.source.width, destHeight / doc.source.height)
draw(ctx, sourceTimeSeconds, 0.45)
ctx.restore()
```

这个示例用折线画所选时间窗口内的原始观测点。它不做哈希核对，接入方应限制文件大小、检查字段，并确认每份 JSON 与相应视频匹配。若需要桌面版的插值、亮芯和光晕，可以先生成黑底素材，再用 `screen` 混合。

### 接到 Wotagei-Compare 的思路

1. 给两个视频槽分别选择对应的 JSON，保留各自的 `draw`。换片时清空对应轨迹。
2. 依照 [timeline.ts](https://github.com/jollyxenon/Wotagei-Compare/blob/main/src/core/timeline.ts#L89-L102)，调用 `mapTauToSourceTime(tau, anchorTime, rate)`，分别取得两个源片的时间。若统一时间窗为 0.45 秒，正向播放时每一路应传入 `0.45 * rate` 秒。要比较相同原片曝光长度，则两路都传 0.45 秒。若视频首帧有非零媒体时间偏移，还需要减去首帧的媒体时间。
3. 在 [renderer.ts 的 renderOverlay](https://github.com/jollyxenon/Wotagei-Compare/blob/main/src/core/renderer.ts#L226-L296) 中，把绘制放在各路主画面 `drawImage` 之后、对应的 `restore` 之前。这时已经包含该路镜像、对齐、缩放和透明度。若源片尺寸一致就直接 `draw(ctx, sourceTime, windowSeconds)`，避免二次镜像。左右分屏模式则按实际目标矩形变换，背景铺底那次绘制无需叠加。
4. 用明显的挥棒转折点核对两路时间，再测试单路镜像、不同 BPM、缩放与越界空白。导出路径如另有渲染实现，也要接入相同逻辑。

这里只提供独立的 Web 绘制示例和接入位置建议，没有改动上游工程或验证其浏览器、原生端及导出链路。上游主分支可能变化，请以函数名核对。
