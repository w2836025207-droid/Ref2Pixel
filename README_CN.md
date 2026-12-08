# Ref2Pixel

Ref2Pixel 1.2.0 从角色三视图、四视图或五视图生成像素精灵和分层手办，也能从单张场景图生成 2D 像素场景和 3D 像素浮雕。核心功能使用 Pillow 与 NumPy，在本机 CPU 上运行。[English](README.md)

![Ref2Pixel 效果总览](docs/showcase.png)

<p align="center">
  <img src="docs/walk_demo.gif" alt="2D 行走循环" height="180">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/turntable_360.gif" alt="3D 像素手办 360 度旋转" height="180">
</p>

## 开始使用

在仓库中使用 Python 3.10 或更高版本。

```sh
python -m pip install -e .
ref2pixel run docs/example_sheet.png -o build/demo --mode all --quality fine --json
ref2pixel serve
```

打开 **http://127.0.0.1:8765**，切换 **Character（角色）** 或 **Scene（场景）** 后拖入图片。调整控件即可更新预览，停止服务前可下载 ZIP。命令也可通过 `python -m ref2pixel` 调用。建议每次使用独立输出目录。

## 单图场景

场景模式支持 PNG、JPEG 和 WebP，并保留输入宽高比。16:9 原图使用默认宽度时输出 320 × 180。2D 像素图使用 OKLab 感知调色板及可调的 4 × 4 Bayer 有序抖动。

```sh
ref2pixel scene landscape.webp -o build/landscape --depth-engine heuristic --json
ref2pixel scene interior.png -o build/interior --mode 2d --width 480 --colors 96
ref2pixel scene landscape.webp -o build/custom --depth-map inverse-depth.png --depth 1.4
```

| 参数 | 范围或选项 | 默认 |
| --- | --- | --- |
| `--mode` | `all`、`2d`、`3d` | `all` |
| `--width` | 128–640 原生像素 | 320 |
| `--colors` | 8–256 色 | 64 |
| `--sharpness` | −1.0（柔化）至 +2.0（锐化），0 为中性 | 0.5 |
| `--dither` | 0–1，有序抖动强度 | 0.25 |
| `--depth` | 0.2–2.5，立体挤出强度 | 1.0 |
| `--depth-engine` | `auto`、`ai`、`heuristic` | `auto` |
| `--depth-map` | 自带的灰度深度图，白色为最近 | — |
| `--json` | 输出版本、尺寸、实际深度引擎及耗时等信息 | 关闭 |

**深度引擎。** 用 `python -m pip install -e ".[ai]"` 安装可选的 ONNX Runtime。`auto` 优先使用 CPU 推理，AI 不可用时按地平线、对比度、饱和度估算深度。`ai` 要求模型推理成功，`heuristic` 可全程离线运行。指定 `--depth-map` 时优先使用该图并缩放到输出尺寸。首次推理自动下载约 27 MB 的 Depth Anything V2 Small 量化模型，校验后缓存到 `~/.cache/ref2pixel/models/`。下载支持 `HTTPS_PROXY`，依次尝试 Hugging Face 及 `https://hf-mirror.com`。设置 `HF_ENDPOINT=https://hf-mirror.com` 可优先使用镜像。[模型与许可证](https://huggingface.co/onnx-community/depth-anything-v2-small)

**2D 成品。** `scene_2d.png` 为原生像素图，`scene_2d_preview.png` 为最近邻整数倍放大预览。`--mode 2d` 只生成这两张图并跳过深度估计。目标像素网格最多为 400 万像素。

**3D 成品。** `depth_map.png` 保存归一化的相对深度，黑色最远、白色最近。每根像素柱从共用底板填充到对应高度。`scene_3d_preview.png` 展示四个视角，`scene_3d_orbit.gif` 包含 24 帧环视摆动。双击 `scene_viewer.html` 即可离线拖动环视、调节纵深和缩放，并切换 2.5D 视差预览。`3d` 模式导出深度图、3D 预览、视差层和展台，`all` 同时导出两张 2D PNG。

**视差贴图。** 将 `parallax_layers/layer_0.png` 至 `layer_3.png` 按同一原点导入 Godot 或 Unity，最后绘制第 3 层。透明贴图会向前景遮挡处扩边，小幅错动时边沿会露出延伸后的背景色。

## 画质档位

| 档位 | 精灵身高 | 切片层数 | 调色板上限 |
| --- | ---: | ---: | ---: |
| retro | 48 | 96 | 36 |
| fine（默认） | 64 | 144 | 64 |
| master | 80 | 168 | 64 |
| hd | 120 | 192 | 80 |
| ultra | 160 | 240 | 96 |

CLI 用 `--quality` 选择，网页可直接切换。显式指定身高、层数或色数会覆盖对应默认值。两种导出均使用 OKLab 感知调色板。识别到成对眼区时生成眨眼。走路时裙摆整体摆动，鞋尖交替抬起。

## 输入与参数

将视图横向排成一行，各图之间留出背景间隙。支持透明 PNG、纯白或浅灰背景 JPG。角色白衣有轮廓时可保留内部白色区域。与图稿分离的短文字标注会自动移除。

| 视图数量 | `--order auto` 的从左到右顺序 |
| --- | --- |
| 3 | 正面、侧面、背面（front,side,back） |
| 4 | 正面、左侧、右侧、背面（front,left,right,back） |
| 5 | 正面、左侧、右侧、俯视、背面（front,left,right,top,back） |

侧面和左侧采用朝左的图稿，右侧采用朝右的图稿。俯视图的角色正面朝原图下方。排列顺序不同时，可在 CLI 或网页填写实际顺序。

```sh
ref2pixel run reference.jpg -o build/figure --order front,left,right,top,back --quality ultra
```

| 参数 | 用途 | 默认 |
| --- | --- | --- |
| --order | auto 或逗号分隔的视图顺序 | auto |
| --mode | all、2d、3d | all |
| --sprite-height | 主体像素高度，32–160，另加描边与留白 | 64 |
| --colors | 基础调色板色数，4–256，含描边 | 64 |
| --slices | 手办层数，8–240 | 144 |
| --round | 截面圆度，0–1 | 1 |
| --bevel | 边缘明暗强度，0–1 | 0.65 |
| --sharpness | 锐化/模糊调节，-1.0（柔化）~ 0.0（自然）~ +2.0（锐化） | 0.5 |

## 成品

- **2D** 包括 frames 下的 16 张分帧、spritesheet.png、带动作分组的 spritesheet.json、四倍棋盘预览和 walk_demo.gif。走路、眨眼和坐姿根据原图变形。四视图和五视图分别使用左右侧稿，三视图用镜像生成另一侧。JSON 使用左上角像素坐标。Phaser 可读取图集，Godot 可按矩形建 AtlasTexture，Unity 脚本导入时须将纵坐标换为图高减 y 再减帧高。
- **3D** 包括从下到上排列的横截面 slices.png、重建的顶视图 top_view.png、八向检视图 turnaround_8dir.png、24 帧 turntable_360.gif，以及内嵌图片的 viewer.html。打开展台即可拖动旋转，并控制缩放、层距与俯仰。分开的腿和手臂各有自己的圆润截面。高挑角色的长裙和头发由侧视轮廓和深度估计支撑。提供俯视图时，其轮廓参与塑形，颜色投射到向上可见的区域。同材质跨视角校色并羽化，面部细节保留在所属视图。光照会在基础调色板之上增加明暗层次。

运行 `python -m unittest discover -s tests -v` 可执行合成图测试。代码采用 MIT 许可证，请使用有权处理的参考图。



### Studio 预览和导出

换参数后点 **Render character** 或 **Render scene** 更新。可选 2D only / 3D only 仅生成所需素材。直接下载单项或 ZIP。

场景 3D 另附四个透明角度 PNG：正面、左斜、右斜、高角度。离线展台可选预设角度，**Save PNG** 保存当前带背景的预览。

场景的 3D 展台支持正交和透视镜头切换。手办展台可以用方向键旋转，**Front** 暂停到正面，**Save PNG** 保存当前角度的透明图。

**Orbit GIF** 可选 12 / 24 / 48 帧，或选 None 跳过 GIF，保留透明定帧与互动预览（CLI：`--orbit-frames 0`）。
