# Ref2Pixel

Turn a three-view character sheet into animated game sprites and a rotatable pixel figurine. Everything runs on the CPU with Pillow and NumPy. [中文](README_CN.md)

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

Open **http://127.0.0.1:8765** to drop a sheet, change sprite height and layer count, preview the results and download a ZIP. Download your work before stopping the server. The command line also works as `python -m ref2pixel`. Use a separate output directory per run.

## Prepare a sheet

Arrange three standing figures side by side with visible gutters. Transparent PNG and uniform near-white or gray backgrounds work best. The default is front, left-facing profile, back. Pass e.g. `--order back,front,side` for another arrangement. Outlines help distinguish white clothing from a matching background. Captions, touching views and unoutlined white-on-white boundaries can require cleanup. The side-facing sprite is mirrored for the opposite direction.

## Quality presets

| Preset | Sprite body height | Stack layers | Palette budget |
| --- | ---: | ---: | ---: |
| retro | 48 | 96 | 36 |
| fine (default) | 64 | 144 | 64 |
| master | 80 | 168 | 64 |

Select a preset with `--quality` or the web selector. Explicit height, layer count and palette size override individual defaults. Fine preserves small features with supersampled sharpening and a shared OKLab palette. The paired-eye detector skips faces where it cannot locate two eyes. Walking uses a continuous skirt deformation and separate toe lifts. Each voxel samples one view according to the surface normal and depth to the silhouette. Profile registration reduces repeated facial features at the temples. Light and ambient occlusion shade the selected color.

## Export controls

| Option | Range or choices | Default |
| --- | --- | --- |
| --mode | all, 2d, 3d | all |
| --sprite-height | 32–96 px before outline and padding | 64 |
| --colors | 4–256 incl. outline | 64 |
| --slices | 8–176 | 144 |
| --round | 0 (boxier) to 1 (elliptical) | 1 |
| --bevel | 0–1 edge shading strength | 0.65 |
| --sharpness | -1.0 (soft/blur) to +2.0 (crisp/sharp), 0.0 neutral | 0.5 |

**Sprites.** The frames directory contains 16 transparent PNGs. The sheet and JSON atlas include top-left pixel coordinates and named action groups. Use the frame table with Phaser's atlas loader. In Godot use each rectangle as an AtlasTexture region. In Unity convert top-left Y to bottom-left with `sheetHeight - y - h` when scripting sprite import. The preview is enlarged 4× and the walk GIF loops. Walk, blink and sit are procedural deformations. Eye placement and foot motion depend on the drawing.

**Figure.** Each square tile in slices.png is one horizontal layer, ordered bottom to top. Height-aligned silhouettes constrain the footprint. Front, profile and back supply color, with an inferred crown and beveled shading. The inferred top view is saved to top_view.png. The eight-view contact sheet and 24-frame turntable show the approximation. Open viewer.html directly and drag to rotate. Its embedded PNG works offline.

## Development

```sh
python -m unittest discover -s tests -v
```

The fixtures are generated with geometric shapes. Source code is MIT licensed. Supply reference art you have permission to use.

