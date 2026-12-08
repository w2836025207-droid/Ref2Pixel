# Ref2Pixel

Ref2Pixel 1.2.0 turns character sheets into animated sprites and rotatable pixel figurines, and turns single scene images into pixel art and 3D reliefs. The core runs locally on the CPU with Pillow and NumPy. [中文](README_CN.md)

![Ref2Pixel Showcase](docs/showcase.png)

<p align="center">
  <img src="docs/walk_demo.gif" alt="2D Walk Cycle" height="180">&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="docs/turntable_360.gif" alt="3D Pixel Figurine Turntable" height="180">
</p>

## Try it

Use Python 3.10 or later. From the repository directory:

```sh
python -m pip install -e .
ref2pixel run docs/example_sheet.png -o build/demo --mode all --quality fine --json
ref2pixel serve
```

Open **http://127.0.0.1:8765**, choose **Character** or **Scene**, and drop in an image. After changing settings, select **Render character** or **Render scene** to update the preview. Choose **2D only** or **3D only** to skip work you do not need. Download individual assets or the ZIP before stopping the server. The command line also works as `python -m ref2pixel`. Use a separate output directory per run.

## Single-image scenes

Scene mode accepts PNG, JPEG and WebP images. It preserves the aspect ratio, so a 16:9 input renders at 320 × 180 with the default width. The native image uses an OKLab palette and optional 4 × 4 Bayer dithering.

```sh
ref2pixel scene landscape.webp -o build/landscape --depth-engine heuristic --json
ref2pixel scene interior.png -o build/interior --mode 2d --width 480 --colors 96
ref2pixel scene landscape.webp -o build/custom --depth-map inverse-depth.png --depth 1.4
```

| Option | Range or choices | Default |
| --- | --- | --- |
| `--mode` | `all`, `2d`, `3d` | `all` |
| `--width` | 128–640 native pixels | 320 |
| `--colors` | 8–256 palette entries | 64 |
| `--sharpness` | −1.0 (blur) to +2.0 (sharpen), 0 neutral | 0.5 |
| `--dither` | 0–1 ordered dither strength | 0.25 |
| `--depth` | 0.2–2.5 relief extrusion strength | 1.0 |
| `--depth-engine` | `auto`, `ai`, `heuristic` | `auto` |
| `--depth-map` | An external grayscale image, with white closest | — |
| `--json` | Emit a report including version, dimensions, depth engine and render time | off |

**Depth engines.** Install the optional ONNX Runtime backend with `python -m pip install -e ".[ai]"`. `auto` uses CPU inference when available and falls back to a Pillow and NumPy estimate based on the horizon, contrast and saturation. `ai` requires successful inference. `heuristic` runs offline. An external depth map takes precedence and is resampled to the output size. The quantized Depth Anything V2 Small model is about 27 MB. It is downloaded on first use and verified before caching under `~/.cache/ref2pixel/models/`. Downloads honor `HTTPS_PROXY` and try Hugging Face followed by `https://hf-mirror.com`. Set `HF_ENDPOINT=https://hf-mirror.com` to try the mirror first. [Model and license](https://huggingface.co/onnx-community/depth-anything-v2-small)

**2D exports.** `scene_2d.png` is the native asset. `scene_2d_preview.png` uses integer nearest-neighbor enlargement. `--mode 2d` produces these files and skips depth estimation. The target pixel grid may contain up to four million pixels.

**3D exports.** `depth_map.png` encodes normalized relative depth, with black farthest and white closest. Each pixel becomes a solid column from a common base to its estimated height. `scene_3d_preview.png` shows four views and `scene_3d_orbit.gif` loops through 24 frames by default. Use `--orbit-frames 12` for a draft, `--orbit-frames 48` for smoother motion, or `--orbit-frames 0` to skip the GIF without skipping the viewer or stills. Open `scene_viewer.html` directly to orbit with WebGL, adjust depth and zoom, or preview 2.5D parallax. Use the angle menu to jump to a preset, select an orthographic or perspective 3D lens, and use **Save PNG** to capture the current preview, including its background. The four named exports (front, left, right and high) are separate transparent PNGs for compositing. Its assets are embedded for offline use. The `3d` mode exports the depth map, views, layers and viewer. The `all` mode also exports the 2D PNGs.

**Parallax textures.** Import `parallax_layers/layer_0.png` through `layer_3.png` at the same origin, with layer 3 drawn last. The transparent layers overlap under nearer silhouettes so small offsets in Godot or Unity reveal more background at the edges.

## Prepare a sheet

Arrange the views in one row with visible gutters. Transparent PNG and uniform near-white or gray backgrounds work best. Outlines help distinguish white clothing from a matching background. Short captions detached from the drawings are removed automatically.

| Views | Left-to-right order with `--order auto` |
| --- | --- |
| 3 | front, side, back |
| 4 | front, left, right, back |
| 5 | front, left, right, top, back |

Use a left-facing profile for `side` or `left`, and a right-facing profile for `right`. Draw the overhead view with the character's front toward the bottom of the image. The three-view layout mirrors the supplied profile for the opposite walking direction. For a different arrangement, give the actual order on the command line or in the web form.

```sh
ref2pixel run reference.jpg -o build/figure --order front,left,right,top,back --quality ultra
```

## Quality presets

| Preset | Sprite body height | Stack layers | Palette budget |
| --- | ---: | ---: | ---: |
| retro | 48 | 96 | 36 |
| fine (default) | 64 | 144 | 64 |
| master | 80 | 168 | 64 |
| hd | 120 | 192 | 80 |
| ultra | 160 | 240 | 96 |

Select a preset with `--quality` or the web selector. Explicit height, layer count and palette size override individual defaults. The renderers share OKLab palette quantisation. Sharpness controls the source texture and pixel edges. The paired-eye detector creates a blink when it can locate both eyes. Walking uses a continuous skirt deformation and separate toe lifts.

## Export controls

| Option | Range or choices | Default |
| --- | --- | --- |
| --mode | all, 2d, 3d | all |
| --order | auto or a comma-separated view order | auto |
| --sprite-height | 32–160 px before outline and padding | 64 |
| --colors | 4–256 base palette entries incl. outline | 64 |
| --slices | 8–240 | 144 |
| --round | 0 (boxier) to 1 (elliptical) | 1 |
| --bevel | 0–1 edge shading strength | 0.65 |
| --sharpness | -1.0 (soft/blur) to +2.0 (crisp/sharp), 0.0 neutral | 0.5 |

**Sprites.** The frames directory contains 16 transparent PNGs. The sheet and JSON atlas include top-left pixel coordinates and named action groups. Use the frame table with Phaser's atlas loader. In Godot use each rectangle as an AtlasTexture region. In Unity convert top-left Y to bottom-left with `sheetHeight - y - h` when scripting sprite import. The preview is enlarged 4× and the walk GIF loops. Walk, blink and sit are procedural deformations. Eye placement and foot motion depend on the drawing.

**Figure.** Each square tile in slices.png is one horizontal layer, ordered bottom to top. Separate silhouette spans give legs and arms their own rounded cross-sections. A depth estimate supports wide skirts and hair on tall figures. An overhead drawing, when supplied, shapes broad layers and paints surfaces visible from above. Profile registration keeps facial detail with its source view, while compatible materials blend across view boundaries after local colour correction. Lighting adds shades to the selected base palette. The reconstructed overhead projection is saved to top_view.png. The eight-view contact sheet and 24-frame turntable show the result. Open viewer.html directly and drag or use arrow keys to rotate. Front pauses at the front view; Save PNG captures the current figure on transparency. Its embedded PNG works offline.

## Development

```sh
python -m unittest discover -s tests -v
```

The fixtures are generated with geometric shapes. Source code is MIT licensed. Supply reference art you have permission to use.

