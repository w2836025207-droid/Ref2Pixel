# Ref2Pixel

一张角色三视图，同时生成透明像素精灵、分层像素手办和可离线打开的旋转展台。仅依赖 Pillow 与 NumPy，全程在本机 CPU 上运行。[English](README.md)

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

打开 **http://127.0.0.1:8765**，拖入图片，调整身高与层数即可重新生成。停止服务前可将本次结果下载为 ZIP。命令也可通过 `python -m ref2pixel` 调用。建议每次使用独立输出目录。

## 画质档位

| 档位 | 精灵身高 | 切片层数 | 调色板上限 |
| --- | ---: | ---: | ---: |
| retro | 48 | 96 | 36 |
| fine（默认） | 64 | 144 | 64 |
| master | 80 | 168 | 64 |

CLI 用 `--quality` 选择，网页可直接切换。显式指定身高、层数或色数会覆盖对应默认值。精灵采用超采样锐化、共享 OKLab 感知调色板和成对眼区定位；识别置信度不足时保留原表情。走路时裙摆整体移动，鞋尖交替抬起。手办按法线方向和到轮廓的距离为每个体素选择单一视图。侧面沿深度方向校准鬓发与前脸的交界，然后根据顶光和上层遮挡调整明暗。

## 输入与参数

默认从左到右排列正面、向左侧面、背面。三个角色之间需要留出背景间隙，间距可不同。支持透明 PNG、纯白或浅灰背景 JPG。角色白衣有轮廓时可保留内部白色区域。无边线的白衣连着同色背景、角色互相遮挡或夹带大型标注时，请先整理原图。

| 参数 | 用途 | 默认 |
| --- | --- | --- |
| --order | 输入顺序，例如 back,front,side | front,side,back |
| --mode | all、2d、3d | all |
| --sprite-height | 主体像素高度，32–96，另加描边与留白 | 64 |
| --colors | 精灵色数，4–256 | 64 |
| --slices | 手办层数，8–176 | 144 |
| --round | 截面圆度，0–1 | 1 |
| --bevel | 边缘明暗强度，0–1 | 0.65 |
| --sharpness | 锐化/模糊调节，-1.0（柔化）~ 0.0（自然）~ +2.0（锐化） | 0.5 |

## 成品

- **2D** 包括 frames 下的 16 张分帧、spritesheet.png、带动作分组的 spritesheet.json、四倍棋盘预览和 walk_demo.gif。走路、眨眼和坐姿根据原图变形，另一侧面按镜像推导。JSON 使用左上角像素坐标；Phaser 可读取图集，Godot 可按矩形建 AtlasTexture，Unity 脚本导入时须将纵坐标换为图高减 y 再减帧高。
- **3D** 包括从下到上排列的横截面 slices.png、推算的顶视图 top_view.png、八向检视图 turnaround_8dir.png、24 帧 turntable_360.gif，以及内嵌图片的 viewer.html。双击展台可拖动旋转，控制缩放、层距与俯仰。头顶与侧后方颜色由三视图推算，细发饰、遮挡和不对称衣服可能需要人工修整。

运行 `python -m unittest discover -s tests -v` 可执行合成图测试。代码采用 MIT 许可证，请使用有权处理的参考图。

