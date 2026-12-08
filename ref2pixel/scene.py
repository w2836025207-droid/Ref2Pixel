"""Convert one image to pixel art, a solid relief, and parallax layers."""

import base64
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from . import __version__, scene_depth, sprite2d


BAYER = (np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) + .5) / 16
LEVELS = 40
BASE_RATIO = .042
RELIEF_RATIO = .36
PLINTH = (55, 65, 81)
STAGE = (26, 34, 47)
MAX_SCENE_PIXELS = 4_000_000
MAX_INPUT_PIXELS = 48_000_000
ORBIT_FRAMES = (0, 12, 24, 48)
VIEW_NAMES = ('front', 'left', 'right', 'high')
VIEW_EXPORTS = tuple(f'scene_view_{name}.png' for name in VIEW_NAMES)
# Exterior faces use restrained texture toward the base rather than stretching
# one saturated edge texel across the entire exposed wall.
WALL_PIGMENT = (.24, .63)
CONTACT_SHADE = .09


def pixel_scene(image, colors, sharpness, dither):
    pixels = np.asarray(sprite2d.tone(image, sharpness).convert('RGB')).reshape(-1, 3)
    sample = pixels
    if len(pixels) > 16_384:
        # Sample every stratum without locking onto a repeating pattern in the image.
        edges = np.linspace(0, len(pixels), 16_385, dtype=int)
        sample = pixels[np.random.default_rng(0).integers(edges[:-1], edges[1:])]
    palette, _ = sprite2d.palette_for(sample, colors)
    palette = np.unique(palette, axis=0)
    swatches = sprite2d.oklab(palette)
    result = np.empty_like(pixels)
    for start in range(0, len(pixels), 4096):
        stop = min(len(pixels), start + 4096)
        lab = sprite2d.oklab(pixels[start:stop])
        distances = ((lab[:, None] - swatches) ** 2).sum(axis=2)
        row = np.arange(len(lab))
        nearest = distances.argmin(axis=1)
        if dither and len(palette) > 1:
            distances[row, nearest] = np.inf
            runner_up = distances.argmin(axis=1)
            pair = swatches[runner_up] - swatches[nearest]
            separation = (pair ** 2).sum(axis=1)
            mix = ((lab - swatches[nearest]) * pair).sum(axis=1) / separation
            # Prefer a little ordered coverage between perceptually close colors.
            # Wide hue/contrast gaps keep the original nearest color.
            gate = np.clip((.15 - np.sqrt(separation)) / .08, 0, 1)
            pos = np.arange(start, stop)
            threshold = BAYER[pos // image.width % 4, pos % image.width % 4]
            nearest = np.where(threshold < dither * np.clip(mix, 0, .5) * gate, runner_up, nearest)
        result[start:stop] = palette[nearest]
    return Image.fromarray(result.reshape(image.height, image.width, 3))


def _scene_image(source):
    with Image.open(source) as opened:
        if opened.width * opened.height > MAX_INPUT_PIXELS:
            raise ValueError('scene input exceeds 48 megapixels; resize the source image first')
        image = ImageOps.exif_transpose(opened)
        if 'A' in image.getbands() or 'transparency' in image.info:
            rgba = image.convert('RGBA')
            background = Image.new('RGB', image.size, STAGE)
            background.paste(rgba, mask=rgba.getchannel('A'))
            return background
        return image.convert('RGB')


def _depth_map(original, small, engine, supplied_map):
    used = engine
    fallback = None
    if supplied_map is not None:
        depth = scene_depth.external_depth(supplied_map, small.size)
        used = 'external'
    elif engine == 'heuristic':
        depth = scene_depth.heuristic_depth(small)
    else:
        try:
            depth = scene_depth.ai_depth(original, small.size)
            used = 'ai'
        except scene_depth.DepthUnavailable as error:
            if engine == 'ai':
                raise ValueError(str(error)) from error
            fallback = str(error)
            depth = scene_depth.heuristic_depth(small)
            used = 'heuristic'
    # Open the darker midtones of the monocular model's relative depth range.
    gamma = .86 if used == 'ai' else 1.
    return scene_depth.smooth_depth(depth, small, gamma), used, fallback


def _depth_bands(depth):
    # Cluster the 256 possible depth values. Sorted centers keep far-to-near order.
    weights = np.bincount(depth.ravel(), minlength=256)
    present = np.flatnonzero(weights)
    if len(present) < 4:
        return np.searchsorted(present, depth).astype(np.uint8)
    levels = np.arange(256)
    centers = np.linspace(present[0], present[-1], 4)
    for _ in range(12):
        labels = np.abs(levels[:, None] - centers).argmin(axis=1)
        for i in range(4):
            band = labels == i
            if weights[band].sum():
                centers[i] = np.average(levels[band], weights=weights[band])
    return np.abs(levels[:, None] - centers).argmin(axis=1)[depth]


def parallax_layers(pixels, depth):
    labels = _depth_bands(depth)
    height, width = labels.shape
    flat = np.asarray(pixels).reshape(-1, 3)
    indices = np.arange(labels.size, dtype=np.int32).reshape(labels.shape)
    padding = max(2, min(24, round(min(width, height) * .07)))
    for band in range(4):
        known = labels == band
        owners = np.where(known, indices, -1)
        if band < 3 and known.any():
            for _ in range(padding):
                grown = owners.copy()
                # Grow by one texel along shared edges and retain the source color.
                for dest, donor in ((grown[1:], owners[:-1]), (grown[:-1], owners[1:]),
                                    (grown[:, 1:], owners[:, :-1]), (grown[:, :-1], owners[:, 1:])):
                    np.copyto(dest, donor, where=(dest < 0) & (donor >= 0))
                owners = grown
        visible = (labels >= band) & (owners >= 0)
        layer = np.zeros((height, width, 4), dtype=np.uint8)
        layer[visible, :3] = flat[owners[visible]]
        layer[visible, 3] = 255
        yield Image.fromarray(layer)


def _camera(yaw, pitch):
    sy, cy = np.sin(yaw), np.cos(yaw)
    sp, cp = np.sin(pitch), np.cos(pitch)
    return np.array(((cy, 0, -sy), (-sy * sp, cp, -cy * sp), (sy * cp, sp, cy * cp)), dtype=np.float32)


class Relief:
    """A rectangular field of solid columns reaching from a shared base to each depth."""

    def __init__(self, pixels, depth, strength):
        self.width, self.height = pixels.size
        self.pixels = np.asarray(pixels)[::-1]
        short_side = min(pixels.size)
        self.base = max(1, short_side * BASE_RATIO)
        self.step = short_side * RELIEF_RATIO * strength / LEVELS
        levels = np.rint(depth.astype(np.float32) * (LEVELS / 255))
        self.heights = self.base + levels[::-1] * self.step
        self.extent = np.array((self.width, self.height, self.heights.max()), dtype=np.float32)

    def frame(self, size, angles):
        bounds = np.max([np.abs(_camera(yaw, pitch)[:2]) @ self.extent for yaw, pitch in angles], axis=0)
        return .90 * min(size / bounds)

    def render(self, yaw, pitch, size, scale):
        """Raycast the first solid hit for each output pixel, including vertical faces."""
        right, up, camera = _camera(yaw, pitch)
        if camera[2] <= 0:
            raise ValueError('static relief views must face the front of the scene')
        maximum = self.extent[2]
        yy, xx = np.indices(size[::-1], dtype=np.float32).reshape(2, -1)
        xx = (xx + .5 - size[0] / 2) / scale
        yy = (size[1] / 2 - yy - .5) / scale
        at_z_max = (maximum / 2 - right[2] * xx - up[2] * yy) / camera[2]
        near_x = self.width / 2 + right[0] * xx + up[0] * yy + camera[0] * at_z_max
        near_y = self.height / 2 + up[1] * yy + camera[1] * at_z_max
        dx, dy = np.where(np.abs(camera[:2]) < 1e-6, 0, -camera[:2] / camera[2])
        enter = np.zeros_like(near_x)
        leave = np.full_like(enter, maximum)
        allowed = np.ones_like(enter, dtype=bool)
        x_face = np.zeros_like(allowed)
        for axis, (origin, slope, length) in enumerate(((near_x, dx, self.width), (near_y, dy, self.height))):
            if slope == 0:
                allowed &= (origin >= 0) & (origin < length)
            else:
                first, last = -origin / slope, (length - origin) / slope
                boundary = np.minimum(first, last)
                x_face[boundary > enter] = axis == 0
                enter = np.maximum(enter, boundary)
                leave = np.minimum(leave, np.maximum(first, last))

        # Traverse pixel-grid crossings in order. A ray can hit either a cap
        # between crossings or the exposed vertical face at the cell entrance.
        tolerance = 1e-4
        active = np.flatnonzero(allowed & (enter < leave))
        output = np.zeros((len(near_x), 4), dtype=np.uint8)
        ox, oy = near_x[active], near_y[active]
        t, end, x_face = enter[active], leave[active], x_face[active]
        previous_height = np.zeros_like(t)
        cx = np.floor(ox + (t + tolerance) * dx).astype(np.int32).clip(0, self.width - 1)
        cy = np.floor(oy + (t + tolerance) * dy).astype(np.int32).clip(0, self.height - 1)
        step_x, step_y = int(np.sign(dx)), int(np.sign(dy))
        while active.size:
            next_x = (cx + (dx > 0) - ox) / dx if step_x else np.inf
            next_y = (cy + (dy > 0) - oy) / dy if step_y else np.inf
            crossing = np.minimum(next_x, next_y)
            height = self.heights[cy, cx]
            cap = maximum - height
            hit_time = np.maximum(t, cap)
            hit = hit_time <= np.minimum(end, crossing) + tolerance
            side = (cap < t - tolerance)[hit]
            z = maximum - hit_time[hit]
            outside = previous_height[hit] == 0
            exposed_steps = (height[hit] - previous_height[hit]) / self.step
            # Single-step terraces stay close to their top color. Steep walls
            # carry stronger shading to show depth without drawing contour lines.
            wall = np.where(outside, 1, np.clip((exposed_steps - 1) / 5, .07, 1))
            z_ratio = np.clip(z / maximum, 0, 1)
            darkness = wall * (np.where(x_face[hit], .16, .10) * (1.15 + .45 * (1 - z_ratio))
                               + CONTACT_SHADE * (1 - z_ratio) ** 2)
            color = self.pixels[cy[hit], cx[hit]] * np.where(side, 1 - darkness, 1)[:, None]
            edge = side & outside
            elevation = np.clip((z[edge] - self.base) / max(tolerance, maximum - self.base), 0, 1)
            pigment = (WALL_PIGMENT[0] + WALL_PIGMENT[1] * np.sqrt(elevation))[:, None]
            color[edge] = color[edge] * pigment + np.array(PLINTH) * (1 - pigment)
            slab = side & (z < self.base - tolerance)
            color[slab] = np.array(PLINTH) * (.80 + .20 * z[slab, None] / self.base)
            output[active[hit], :3] = color.round().astype(np.uint8)
            output[active[hit], 3] = 255

            advance = ~hit & (crossing < end - tolerance)
            if not advance.any():
                break
            cx = cx[advance] + step_x * (next_x <= next_y + tolerance)[advance]
            cy = cy[advance] + step_y * (next_y <= next_x + tolerance)[advance]
            t, end = crossing[advance], end[advance]
            x_face = (next_x <= next_y + tolerance)[advance]
            previous_height = height[advance]
            active, ox, oy = active[advance], ox[advance], oy[advance]
        return Image.fromarray(output.reshape(*size[::-1], 4))


def _save_views(relief, out, orbit_frames=24):
    labels = ('Front', 'Left', 'Right', 'High angle')
    views = np.deg2rad([(0, 0), (-33, 12), (33, 12), (-29, 37)])
    long_side = min(480, max(208, round(max(relief.width, relief.height) * 1.45)))
    ratio = long_side / max(relief.width, relief.height)
    size = (max(long_side // 2, round(relief.width * ratio)),
            max(long_side * 3 // 5, round(relief.height * ratio)))

    def on_stage(angle, scale):
        layer = relief.render(*angle, size, scale)
        frame = Image.new('RGB', size, STAGE)
        frame.paste(layer, mask=layer.getchannel('A'))
        return frame

    w, h = size
    gap, caption = 6, 23
    sheet = Image.new('RGB', (2 * w + gap, 2 * (h + caption) + gap), (19, 25, 35))
    pen = ImageDraw.Draw(sheet)
    for i, (label, angle, filename) in enumerate(zip(labels, views, VIEW_EXPORTS)):
        x, y = i % 2 * (w + gap), i // 2 * (h + caption + gap)
        layer = relief.render(*angle, size, relief.frame(size, [angle]))
        layer.save(out / filename)
        sheet.paste(STAGE, (x, y, x + w, y + h))
        sheet.paste(layer, (x, y), layer.getchannel('A'))
        pen.text((x + 9, y + h + 4), label, fill=(210, 222, 232))
    sheet.save(out / 'scene_3d_preview.png')

    if not orbit_frames:
        return
    phase = np.linspace(0, 2 * np.pi, orbit_frames, endpoint=False)
    orbit = np.deg2rad(np.column_stack((34 * np.sin(phase), 15 + 7 * np.cos(phase))))
    scale = relief.frame(size, orbit)
    frames = [on_stage(angle, scale) for angle in orbit]
    # One GIF palette keeps colors stable from frame to frame.
    samples = Image.new('RGB', (w // 2, h // 2 * 8))
    for i, index in enumerate(np.linspace(0, len(frames), 8, endpoint=False, dtype=int)):
        frame = frames[index]
        samples.paste(frame.resize((w // 2, h // 2), Image.Resampling.NEAREST), (0, i * (h // 2)))
    palette = samples.quantize(colors=256)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(out / 'scene_3d_orbit.gif', save_all=True, append_images=indexed[1:],
                    duration=1920 // orbit_frames, loop=0, optimize=False)


def _viewer(out, pixels, depth_png, layers, strength):
    def data_url(png):
        return 'data:image/png;base64,' + base64.b64encode(png).decode('ascii')

    buffer = io.BytesIO()
    pixels.save(buffer, format='PNG')
    data = dict(pixels=data_url(buffer.getvalue()), depth=data_url(depth_png.read_bytes()),
                layers=[data_url(layer.read_bytes()) for layer in layers], strength=strength, levels=LEVELS,
                baseRatio=BASE_RATIO, reliefRatio=RELIEF_RATIO, plinth=PLINTH, stage=STAGE,
                wallPigment=WALL_PIGMENT, contactShade=CONTACT_SHADE)
    template = Path(__file__).with_name('scene_viewer.html').read_text(encoding='utf8')
    (out / 'scene_viewer.html').write_text(template.replace('__SCENE_DATA__', json.dumps(data)), encoding='utf8')


def generate(source, out, mode='all', width=320, colors=64, sharpness=.5, dither=.25,
             depth=1., depth_engine='auto', depth_map=None, orbit_frames=24):
    start = time.perf_counter()
    if mode not in ('all', '2d', '3d'):
        raise ValueError('mode must be all, 2d, or 3d')
    if depth_engine not in ('auto', 'ai', 'heuristic'):
        raise ValueError('depth engine must be auto, ai, or heuristic')
    if not (isinstance(width, int) and 128 <= width <= 640 and isinstance(colors, int) and 8 <= colors <= 256):
        raise ValueError('width 128..640 and colors 8..256 required')
    if not (-1 <= sharpness <= 2 and 0 <= dither <= 1 and .2 <= depth <= 2.5):
        raise ValueError('sharpness -1..2, dither 0..1, and depth 0.2..2.5 required')
    if not isinstance(orbit_frames, int) or orbit_frames not in ORBIT_FRAMES:
        raise ValueError('orbit frames must be 0, 12, 24, or 48')
    original = _scene_image(source)
    height = max(1, round(original.height * width / original.width))
    if width * height > MAX_SCENE_PIXELS:
        raise ValueError('the target scene exceeds 4 million pixels; choose a smaller width')
    small = original.resize((width, height), Image.Resampling.LANCZOS)
    pixels = pixel_scene(small, colors, sharpness, dither)
    used, fallback = None, None
    if mode != '2d':
        depth_values, used, fallback = _depth_map(original, small, depth_engine, depth_map)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if mode != '3d':
        pixels.save(out / 'scene_2d.png')
        factor = max(2, min(4, 1280 // max(pixels.size)))
        pixels.resize((width * factor, height * factor), sprite2d.NEAR).save(out / 'scene_2d_preview.png')
    if mode != '2d':
        depth_png = out / 'depth_map.png'
        Image.fromarray(depth_values).save(depth_png)
        layer_dir = out / 'parallax_layers'
        layer_dir.mkdir(exist_ok=True)
        paths = []
        for i, layer in enumerate(parallax_layers(pixels, depth_values)):
            path = layer_dir / f'layer_{i}.png'
            layer.save(path)
            paths.append(path)
        _save_views(Relief(pixels, depth_values, depth), out, orbit_frames)
        _viewer(out, pixels, depth_png, paths, depth)
    report = dict(version=__version__, output=str(out), mode=mode, width=width, height=height, colors=colors,
                  sharpness=sharpness, dither=dither, depth=depth, depth_engine_used=used,
                  seconds=round(time.perf_counter() - start, 3))
    report['orbit_frames'] = orbit_frames if mode != '2d' else 0
    report['exports'] = []
    if mode != '3d':
        report['exports'].extend(('scene_2d.png', 'scene_2d_preview.png'))
    if mode != '2d':
        report['exports'].extend(('depth_map.png', 'scene_3d_preview.png', 'scene_viewer.html', *VIEW_EXPORTS,
                                  *(f'parallax_layers/layer_{i}.png' for i in range(4))))
        if orbit_frames:
            report['exports'].append('scene_3d_orbit.gif')
    if fallback:
        report['depth_engine_message'] = fallback
    return report
