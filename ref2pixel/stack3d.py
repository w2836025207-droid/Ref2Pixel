"""Reconstruct rounded, textured horizontal slices from orthographic references."""
import base64
import math
import numpy as np
from pathlib import Path
from PIL import Image, ImageFilter
from .segment import aligned, neighbors
from .sprite2d import nearest_palette, oklab, palette_for, tone

NEAR = Image.Resampling.NEAREST

VERSION = "1.1.0"


def _quantise(views, colors=64, sharpness=0.5):
    """Shared Oklab palette from sprite2d's weighted clustering.

    Eye glints and hair highlights survive because palette_for weights
    recurring colours sublinearly instead of by raw area.
    """
    arrays = {k: np.array(tone(v, sharpness)) for k, v in views.items()}
    pixels = np.concatenate([a[a[:, :, 3] >= 128, :3] for a in arrays.values()])
    budget = colors - 1
    packed = (pixels[:, 0].astype(np.uint32) << 16) | (pixels[:, 1].astype(np.uint32) << 8) | pixels[:, 2]
    if np.unique(packed).size <= budget:
        return {k: Image.fromarray(a, "RGBA") for k, a in arrays.items()}
    palette, centers = palette_for(pixels, budget)
    out = {}
    for k, a in arrays.items():
        body = a[:, :, 3] >= 128
        a[body, :3] = palette[nearest_palette(a[body, :3], centers)]
        a[:, :, 3] = body * 255
        out[k] = Image.fromarray(a, "RGBA")
    return out


def _close_volume(vol):
    """1-layer vertical closing along the stack axis (v1.4).

    A transparent cell wedged between two opaque cells of the same column can
    only come from a layer shrinking by one row; filling it from its neighbours
    removes the single-row black cracks at hair tips and collars.
    """
    for i in range(1, vol.shape[0] - 1):
        lo, cur, hi = vol[i - 1], vol[i], vol[i + 1]
        hole = (cur[:, :, 3] == 0) & (lo[:, :, 3] > 0) & (hi[:, :, 3] > 0)
        if hole.any():
            cur[hole, :3] = ((lo[hole, :3].astype(np.uint16) + hi[hole, :3]) // 2).astype(np.uint8)
            cur[hole, 3] = 255
    return vol


def _ease(lo, hi, values):
    t = np.clip((values - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _top_bounds(top, box):
    """Return a soft column envelope of the visible overhead silhouette."""
    x, z, width, depth = box
    mask = np.asarray(top)[z:z + depth, x:x + width, 3] >= 128
    cols = np.flatnonzero(mask.any(axis=0))
    if not len(cols):
        return None
    low = np.interp(np.arange(width), cols, mask[:, cols].argmax(axis=0))
    high = np.interp(np.arange(width), cols, depth - mask[::-1, cols].argmax(axis=0))
    bounds = np.stack((low, high)) * (2 / depth) - 1
    if width >= 3:
        bounds[:, 1:-1] = .25 * bounds[:, :-2] + .5 * bounds[:, 1:-1] + .25 * bounds[:, 2:]
    return bounds


def _references(views, height, colors, sharpness):
    standing = aligned({name: image for name, image in views.items() if name != 'top'}, height)
    width = standing['front'].width
    front_width = max(1, round(views['front'].width * height / views['front'].height))
    top_bounds = None
    top_ratio = None
    top_depth = 0
    if 'top' in views:
        top = views['top']
        top_depth = max(1, min(height * 2, round(front_width * top.height / top.width)))
    size = max(2, width, top_depth)
    if size > width:
        for name, image in standing.items():
            frame = Image.new('RGBA', (size, height))
            frame.paste(image, ((size - width) // 2, 0))
            standing[name] = frame
        width = size
    if top_depth:
        plane = Image.new('RGBA', (width, width))
        x, z = (width - front_width) // 2, (width - top_depth) // 2
        plane.paste(top.resize((front_width, top_depth), Image.Resampling.LANCZOS), (x, z))
        standing['top'] = plane
        top_bounds = _top_bounds(plane, (x, z, front_width, top_depth))
        top_ratio = top_depth / front_width
    palette = _quantise(standing, colors=colors, sharpness=sharpness)
    return standing, palette, top_bounds, top_ratio, front_width


def _reference_rows(original, painted, reverse=False):
    arr = np.asarray(painted)
    if reverse:
        arr = arr[:, ::-1]
    solid = arr[..., 3] >= 128
    valid = np.flatnonzero(solid.any(axis=1))
    if not len(valid):
        raise ValueError("each standing view needs a visible figure")
    nearest = np.searchsorted(valid, np.arange(len(arr)))
    low = valid[(nearest - 1).clip(0, len(valid) - 1)]
    high = valid[nearest.clip(0, len(valid) - 1)]
    rows = np.arange(len(arr))
    nearest = np.where(rows - low <= high - rows, low, high)
    # Estimate illumination from unquantised pixels so palette steps don't become bands.
    raw = np.asarray(original)
    base = np.array([np.median(raw[i, raw[i, :, 3] >= 128, :3], axis=0) for i in valid])
    base = base[np.searchsorted(valid, nearest)]
    pad = np.pad(base, ((2, 2), (0, 0)), mode='edge')
    base = (pad[:-4] + 2 * pad[1:-3] + 3 * pad[2:-2] + 2 * pad[3:-1] + pad[4:]) / 9
    return arr[nearest], base.astype(np.float32)


def _profile_paint(image, solid, u):
    # Move the profile's eye toward the end of its arc, away from the temple.
    registered = np.interp(u, [0, .35, .88, 1], [0, .27, .63, .96])
    wanted = solid[0] + registered * (solid[-1] - solid[0])
    at = np.searchsorted(solid, wanted)
    low = solid[(at - 1).clip(0, len(solid) - 1)]
    high = solid[at.clip(0, len(solid) - 1)]
    return image[np.where(wanted - low <= high - wanted, low, high), :3]


def _detail(lab, base):
    delta = lab - base
    dark = _ease(.09, .17, -delta[..., 0])
    accent = _ease(.055, .105, np.linalg.norm(delta[..., 1:], axis=-1))
    # Bright highlights on a smooth material can cross the feather band.
    return np.maximum(dark, accent * (1 - _ease(.05, .15, delta[..., 0])))


def _seam(paint, side, side_base, face, face_base, owner, facing, depth, valid):
    """Match low-frequency colour at the boundary and feather compatible materials."""
    face_lab = oklab(face_base)
    side_lab = oklab(side_base)
    delta = (face_lab - side_lab) * np.array([.46, 1, 1], dtype=np.float32)
    match = 1 - _ease(.055, .115, np.linalg.norm(delta, axis=-1))
    if not match.any():
        return
    # Profile and face keep ownership of distinct ink and facial marks even where
    # the underlying material crossfades. No eye colour is sampled outside its cap.
    near = valid & (facing > 0) & (depth > .36)
    if not near.any():
        return
    weight = _ease(.38, .95, depth) * _ease(.18, .69, facing)
    side = side[near].astype(np.float32)
    face = np.broadcast_to(face, paint.shape)[near].astype(np.float32)
    side_base = side_base[near]
    face_detail = _detail(oklab(face), face_lab)[:, None]
    side_detail = _detail(oklab(side), side_lab[near])[:, None]
    owned = owner[near, None]
    face = np.where(owned, face, face + face_detail * (face_base - face))
    side = np.where(owned, side + side_detail * (side_base - side), side)
    weight = weight[near, None]
    # Both projections converge on the mean row colour through the transition.
    shift = np.clip(face_base - side_base, -64, 64) * (2 * weight * (1 - weight))
    mixed = (1 - weight) * (side + shift) + weight * (face - shift)
    protection = np.where(owned, face_detail, side_detail)
    confidence = match[near, None] * (1 - protection)
    paint[near] += confidence * (mixed - paint[near])


def _section(run, front_extent, largest_run, profiles, taper, curve, tall,
             front_width, top_bounds, top_ratio):
    """Build one component using the profiles at its position across the figure."""
    x = run[None, :]
    width = len(run)
    rx = max(1, width * taper / 2)
    dx = (x - (run[0] + run[-1]) / 2) / rx
    across = (x - front_extent[0]) / max(1, front_extent[-1] - front_extent[0])
    mix = _ease(.1, .9, across)
    left, right = profiles
    start = (1 - mix) * left[0] + mix * right[0]
    end = (1 - mix) * left[-1] + mix * right[-1]
    center = (start + end) / 2
    depth = (end - start + 1) * (.46 + .54 * (width / largest_run) ** .65)
    breadth = _ease(.28, .85, width / (front_extent[-1] - front_extent[0] + 1))
    # A broad garment can hide its depth in a single profile. Keep a soft depth
    # floor for narrow standing portraits, leaving thin limbs on profile evidence.
    depth += tall * breadth * np.maximum(0, .86 * width - depth)
    top_support = 0
    if top_bounds is not None:
        top_support = breadth * _ease(.30, .85, width / front_width)
        depth += .82 * top_support * (top_ratio * width - depth)
    rz = np.maximum(1, depth * taper / 2)
    bottom = max(0, math.floor((center - rz).min()))
    top = math.ceil((center + rz).max()) + 1
    z = np.arange(bottom, top)[:, None]
    dz = (z - center) / rz
    arc = np.clip(1 - abs(dx) ** curve, 0, 1) ** (1 / curve)
    lo, hi = -arc, arc
    if top_bounds is not None:
        coords = (dx[0] + 1) * (top_bounds.shape[1] - 1) / 2
        samples = np.arange(top_bounds.shape[1])
        trace_lo, trace_hi = [np.interp(coords, samples, bound) for bound in top_bounds]
        shape_weight = (.17 * breadth + .61 * top_support) * _ease(3, 10, width)
        lo = (1 - shape_weight) * lo + shape_weight * trace_lo
        hi = (1 - shape_weight) * hi + shape_weight * trace_hi
    mask = (abs(dx) <= 1) & (dz >= lo) & (dz <= hi)
    nx = np.sign(dx) * abs(dx) ** (curve - 1) / rx
    local_z = dz - (lo + hi) / 2
    nz = np.sign(local_z) * abs(local_z) ** (curve - 1) / rz
    length = np.maximum(np.hypot(nx, nz), 1e-6)
    return bottom, mask, nx / length, nz / length, dz, (z - center) / depth + .5


def _paint_section(mask, nx, nz, dz, u, f, b, profiles, bases, bevel):
    z, x = np.indices(mask.shape)
    length = mask.shape[0]
    front_depth = length - 1 - mask[::-1].argmax(axis=0) - z
    back_depth = z - mask.argmax(axis=0)
    right_depth = mask.shape[1] - 1 - mask[:, ::-1].argmax(axis=1)[:, None] - x
    left_depth = x - mask.argmax(axis=1)[:, None]
    side_depth = np.where(nx >= 0, right_depth, left_depth)
    shell = max(1, round(length * .055))
    facing = nz / np.maximum(abs(nx) + abs(nz), 1e-6)
    front = (facing > 1.22 / 2.22) & (dz > .77) & (front_depth <= shell)
    front &= front_depth <= side_depth
    back = (-facing > 1.22 / 2.22) & (dz < -.77) & (back_depth <= shell)
    back &= back_depth <= side_depth
    left, right = [_profile_paint(line, solid, u) for line, solid in profiles]
    side = np.where((nx >= 0)[..., None], right, left)
    f_base, b_base, l_base, r_base = bases
    side_base = np.where((nx >= 0)[..., None], r_base, l_base)
    back &= b[:, 3] >= 128
    paint = np.where(front[..., None], f[:, :3], np.where(back[..., None], b[:, :3], side)).astype(np.float32)
    _seam(paint, side, side_base, f[:, :3], f_base, front, facing, dz, mask)
    _seam(paint, side, side_base, b[:, :3], b_base, back, -facing, -dz, mask & (b[:, 3] >= 128))
    # A projected profile pixel can reach a few voxels into the surface. Fade
    # saturated frontal ink there without switching to the profile's edge ink.
    rim = mask & front & (side_depth < 3)
    if rim.any():
        rim_lab = oklab(paint[rim])
        chroma = np.linalg.norm(rim_lab[:, 1:] - oklab(f_base)[1:], axis=1)
        fade = .9 * _ease(.075, .16, chroma) * (1 - _ease(1.5, 3, side_depth[rim]))
        paint[rim] += fade[:, None] * (f_base - paint[rim])
    shade = .966 + bevel * (.048 - .092 * nx + .042 * nz)
    return np.clip(paint * shade[..., None], 0, 255).astype(np.uint8)


def _crown_material(bases):
    lab = oklab(bases)
    if np.linalg.norm(lab[:, None] - lab, axis=-1).max() < .10:
        return np.median(bases, axis=0)
    return None


def _crown_paint(volume, heights, top, material):
    """Recover the upward-facing material where standing-view ink was extruded."""
    z, x = np.indices(heights.shape)
    surface = volume[np.maximum(heights - 1, 0), z, x, :3]
    value = surface.max(axis=-1).astype(np.float32)
    altitude = heights / len(volume)
    # Grow a colour estimate from nearby crown pixels that carry material.
    # Normalise by support so ink and transparent pixels cannot tint the fill.
    support = (_ease(54, 88, value) * (altitude >= .84) * 255).astype(np.uint8)
    rgba = np.dstack((surface, support))
    samples = Image.fromarray(rgba).convert('RGBa')
    fill = np.zeros_like(surface, dtype=np.float32)
    confidence = np.zeros(heights.shape, dtype=np.float32)
    for radius in (max(1, heights.shape[1] * .07), max(1, heights.shape[1] * .025)):
        blur = np.asarray(samples.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)
        density = blur[..., 3]
        estimate = blur[..., :3] * (255 / np.maximum(density, 1))[..., None]
        weight = _ease(3, 24, density)
        fill += weight[..., None] * (estimate - fill)
        confidence += weight * (1 - confidence)

    # Completely inked first rows have no local donor on a flat cap. Use
    # the standing interior only when its views agree on the material.
    if material is not None:
        fill += (1 - confidence)[..., None] * material
        confidence.fill(1)
    fill /= np.maximum(confidence, 1e-6)[..., None]
    weight = _ease(.85, .90, altitude) * (1 - _ease(42, 77, value)) * confidence
    weight *= _ease(25, 60, fill.max(axis=-1) - value)
    paint = surface + weight[..., None] * (fill - surface)

    if top is not None:
        # A visible overhead sample supplies real artwork, including dark hair
        # and lines. Transparent pixels leave the recovered standing paint.
        smooth = np.asarray(Image.fromarray(heights.astype(np.uint8)).filter(ImageFilter.BoxBlur(1)),
                            dtype=np.float32)
        slope = np.hypot(*np.gradient(smooth))
        weight = (.84 / (1 + .42 * slope)) * (top[..., 3] >= 128)
        paint += weight[..., None] * (top[..., :3] - paint)
    return paint


def _shade(volume, top, bases):
    count = len(volume)
    reach = max(2, count // 30)
    occupancy = volume[..., 3]
    upper = count - occupancy[::-1].argmax(axis=0)
    heights = np.where(occupancy.any(axis=0), upper, 0)
    material = _crown_material(bases)
    paint = _crown_paint(volume, heights, top, material)
    # A dark silhouette line running across the first reference row can
    # colour the whole first slice and produce a bright ring just below it.
    # Replace those tip slices together when they share one crown material.
    rim = volume[-1, ..., :3][occupancy[-1] > 0]
    inked_tip = (material is not None and len(rim) and material.max() > 90
                 and np.mean(rim.max(axis=-1) < 55) > .35)
    standing = True if top is None else top[..., 3] < 128
    # Smooth the lighting field vertically before applying it to the slice paints.
    def light(i):
        above = min(count - 1, i + reach)
        if above == i:
            return np.float32(1.034)
        cover = Image.fromarray(occupancy[above]).filter(ImageFilter.BoxBlur(1))
        return 1.034 - (.058 / 255) * np.asarray(cover, dtype=np.float32)

    previous, current = light(0), light(1)
    for i, layer in enumerate(volume):
        if i == 0:
            lighting = previous
        elif i == count - 1:
            lighting = current
        else:
            following = light(i + 1)
            lighting = .25 * previous + .5 * current + .25 * following
            previous, current = current, following
        rgb = layer[..., :3].astype(np.float32)
        exposed = heights == i + 1
        rgb[exposed] = paint[exposed]
        if inked_tip and (i + 1) / count > .973:
            tip = (occupancy[i] > 0) & standing
            weight = _ease(.973, .990, (i + 1) / count)
            rgb[tip] += weight * (material - rgb[tip])
        layer[..., :3] = np.clip(np.rint(rgb * lighting[..., None]), 0, 255).astype(np.uint8)
    return volume


def layers(views, count, roundness, bevel, sharpness=0.5, colors=64):
    resolution = max(96, count)
    original, palette, top_bounds, top_ratio, front_width = _references(views, resolution, colors, sharpness)
    left, right = ('side', 'side') if 'side' in views else ('left', 'right')
    keys = ('front', 'back', left, right)
    references = {name: _reference_rows(original[name], palette[name], name in ('back', 'side', 'left'))
                  for name in dict.fromkeys(keys)}
    sources = [references[name] for name in keys]
    width = palette['front'].width
    volume = np.zeros((count, width, width, 4), dtype=np.uint8)
    tall = 1 - _ease(.43, .70, front_width / resolution)
    curve = 2 + (1 - roundness) * 6
    for level, layer in enumerate(volume):
        row = round((1 - level / (count - 1)) * (resolution - 1))
        f, b, l, r = [lines[row] for lines, _ in sources]
        bases = [base[row] for _, base in sources]
        fx, bx, lx, rx = [np.flatnonzero(line[:, 3] >= 128) for line in (f, b, l, r)]
        runs = np.split(fx, np.flatnonzero(np.diff(fx) > 1) + 1)
        back_runs = np.split(bx, np.flatnonzero(np.diff(bx) > 1) + 1)
        largest = max(map(len, runs))
        end_distance = min(level, count - 1 - level) / max(1, count * .035)
        taper = 1 - .18 * bevel * max(0, 1 - end_distance) ** 2
        for i, run in enumerate(runs):
            bottom, mask, nx, nz, dz, u = _section(run, fx, largest, (lx, rx), taper, curve,
                                                 tall, front_width, top_bounds, top_ratio)
            stop = min(mask.shape[0], width - bottom)
            mask = mask[:stop]
            mask &= neighbors(mask) > 0
            if not mask.any():
                center = int(np.abs(dz[:stop, len(run) // 2]).argmin())
                center = max(0, min(center, stop - 2))
                mask[center:center + 2, len(run) // 2] = True
            fi, bi = (run, back_runs[i]) if len(runs) == len(back_runs) else (fx, bx)
            back_x = np.rint(np.interp(run, [fi[0] - .5, fi[-1] + .5], [bi[0] - .5, bi[-1] + .5]))
            paint = _paint_section(mask, nx[:stop], nz[:stop], dz[:stop], u[:stop],
                                   f[run], b[back_x.astype(int)], ((l, lx), (r, rx)), bases, bevel)
            section = layer[bottom:bottom + stop, run[0]:run[-1] + 1]
            section[mask, :3] = paint[mask]
            section[mask, 3] = 255
    top = np.asarray(palette['top']) if 'top' in palette else None
    bases = np.array([base[round(.04 * resolution)] for _, base in sources])
    return _shade(_close_volume(volume), top, bases)


def _close_rows(canvas):
    """Vertical 1px closing: plug hairline alpha gaps between stacked layers.

    A gap is a transparent row wedged between two opaque rows in the same
    column; it can only come from layer spacing, never from the artwork, so it
    is safe to fill from the row above.
    """
    arr = np.array(canvas)
    a = arr[:, :, 3]
    if a.size == 0:
        return canvas
    up = np.vstack([a[:1], a[:-1]])
    down = np.vstack([a[1:], a[-1:]])
    hole = (a == 0) & (up > 0) & (down > 0)
    if not hole.any():
        return canvas
    prev = np.vstack([arr[:1], arr[:-1]])
    arr[hole] = prev[hole]
    return Image.fromarray(arr, "RGBA")


def _deband(canvas):
    """Vertical 3-tap median on interior pixels only (v1.4).

    Extruding one silhouette per layer makes every level stamp a 1px-high
    slice, so a slightly different shade lands on alternating rows and reads as
    a horizontal streak. A median keeps the art's own edges but drops single-row
    outliers; the rim is excluded so the silhouette and outline stay crisp.
    """
    arr = np.array(canvas)
    a = arr[:, :, 3]
    solid = a > 0
    pad = np.pad(solid, 1, constant_values=False)
    interior = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    if not interior.any():
        return canvas
    # Interior excludes the first and last rows. Work on RGB views and use
    # the exact median of three bytes without a stacked array or float sort.
    selected = interior[1:-1]
    above = arr[:-2, :, :3][selected]
    center = arr[1:-1, :, :3][selected]
    below = arr[2:, :, :3][selected]
    arr[1:-1, :, :3][selected] = np.maximum(np.minimum(above, center),
                                           np.minimum(np.maximum(above, center), below))
    return Image.fromarray(arr, "RGBA")


def _outline(canvas, colour=(26, 28, 40), strength=.72):
    """1px contour derived from the alpha channel only (v1.4).

    Colour-distance guessing used to mistake dark hair for background and
    paint black bars inside the silhouette; alpha cannot make that error.
    """
    arr = np.array(canvas)
    solid = arr[:, :, 3] > 0
    if not solid.any():
        return canvas
    pad = np.pad(solid, 1, constant_values=False)
    near = (pad[1:-1, :-2] | pad[1:-1, 2:] | pad[:-2, 1:-1] | pad[2:, 1:-1])
    edge = (~solid) & near
    if not edge.any():
        return canvas
    ink = np.array(colour, dtype=np.float32)
    arr[edge, :3] = np.clip(ink * strength + arr[edge, :3].astype(np.float32) * (1 - strength), 0, 255)
    arr[edge, 3] = 255
    return Image.fromarray(arr, "RGBA")


def render(vol, angle, sharpness=0.5):
    n, w, _w, _ = vol.shape
    tilt = .31
    span = math.ceil(w * 1.42)
    depth = math.ceil(span * tilt)
    # v1.4: exactly one output row per layer. Stretching 128 layers over 143
    # rows left a dark band where every .12 of rounding skipped a row.
    h = n
    c, s = math.cos(angle), math.sin(angle)
    matrix = (c, s / tilt, (w - c * span - s * depth / tilt) / 2,
              -s, c / tilt, (w + s * span - c * depth / tilt) / 2)
    canvas = Image.new('RGBA', (span + 6, h + depth + 6), (0, 0, 0, 0))
    for i, layer in enumerate(vol):
        # Nearest sampling preserves material ownership at the projected seam.
        tile = Image.fromarray(layer).transform((span, depth), Image.Transform.AFFINE,
                                               matrix, Image.Resampling.NEAREST)
        top = 3 + (n - 1 - i)
        canvas.alpha_composite(tile, (3, top))
    canvas = _deband(_close_rows(canvas))
    if sharpness < -1e-4:
        canvas = tone(canvas, sharpness * 0.75, blur_scale=1.4)
    elif sharpness > 0.55:
        canvas = tone(canvas, min(2.0, (sharpness - 0.5) * 0.75))
    outline_strength = max(0.30, min(0.88, 0.72 + (sharpness - 0.5) * 0.25))
    canvas = _outline(canvas, strength=outline_strength)
    flat = Image.new('RGB', canvas.size, (32, 35, 49))
    flat.paste(canvas, (0, 0), canvas)
    return flat


def export(views, out, count, roundness, bevel, sharpness=0.5, colors=64):
    vol = layers(views, count, roundness, bevel, sharpness=sharpness, colors=colors)
    w = vol.shape[1]
    strip = Image.fromarray(vol.reshape(count * w, w, 4))
    strip.save(out / 'slices.png')
    top = Image.new('RGBA', (w, w))
    for layer in vol:
        top.alpha_composite(Image.fromarray(layer))
    top.save(out / 'top_view.png')
    poses = [render(vol, math.tau * i / 24, sharpness=sharpness) for i in range(24)]
    w0, h0 = poses[0].size
    contact = Image.new('RGB', (4 * w0, 2 * h0))
    for i, img in enumerate(poses[::3]):
        contact.paste(img, ((i % 4) * w0, (i // 4) * h0))
    contact.resize((contact.width * 2, contact.height * 2), NEAR).save(out / 'turnaround_8dir.png')
    poses[0].save(out / 'turntable_360.gif', save_all=True, append_images=poses[1:], duration=80, loop=0)
    html = Path(__file__).with_name('viewer.html').read_text(encoding='utf8')
    data = base64.b64encode((out / 'slices.png').read_bytes()).decode()
    (out / 'viewer.html').write_text(html.replace('@DATA@', data).replace('@COUNT@', str(count)), encoding='utf8')
    return dict(layers=count, empty_layers=sum(not a[:, :, 3].any() for a in vol),
                isolated_pixels=sum(int(((a[:, :, 3] > 0) & (neighbors(a[:, :, 3] > 0) == 0)).sum()) for a in vol),
                version=VERSION)
