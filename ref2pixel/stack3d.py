"""Stacked-sprite 3D renderer.

v1.3 (2026-12-06): sharpness pass.
  1. source sharpening (unsharp mask on RGB, alpha untouched) + Oklab palette
     quantisation so material colours stay crisp after stacking;
  2. higher working resolution and a lighter occlusion blur (the old
     BoxBlur(2) was smearing fine detail);
  3. a 1px crisp outline around the rendered silhouette.
The v1.2 side-seam registration (zero ghosting on profiles) is untouched:
ownership still comes from the same `front_owner` / `back_owner` masks and
the same monotone `registered` warp.
"""
import base64
import math
import numpy as np
from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
from .segment import aligned, neighbors
from .sprite2d import oklab, palette_for, tone

NEAR = Image.Resampling.NEAREST

VERSION = "1.0.0"


def _quantise(views, colors=64, sharpness=0.5):
    """Shared Oklab palette from sprite2d's weighted clustering.

    Eye glints and hair highlights survive because palette_for weights
    recurring colours sublinearly instead of by raw area.
    """
    arrays = {k: np.array(tone(v, sharpness)) for k, v in views.items()}
    pixels = np.concatenate([a[a[:, :, 3] >= 128, :3] for a in arrays.values()])
    if pixels.shape[0] < 8 or len(np.unique(pixels, axis=0)) <= 8:
        return {k: Image.fromarray(a, "RGBA") for k, a in arrays.items()}
    palette, centers = palette_for(pixels, max(8, colors - 1))
    out = {}
    for k, a in arrays.items():
        body = a[:, :, 3] >= 128
        lab = oklab(a[body, :3])
        a[body, :3] = palette[((lab[:, None] - centers) ** 2).sum(2).argmin(1)]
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


def layers(views, count, roundness, bevel, sharpness=0.5):
    # Independent horizontal resolution keeps tall stacks affordable.
    # v1.3: raised from .92 to 1.12 (floor 72 -> 96) so fine detail survives.
    # v1.4: one source row per layer, so resolution must equal count exactly.
    resolution = max(96, count)
    v = _quantise(aligned(views, resolution), colors=52, sharpness=sharpness)
    front, side, back = [np.array(v[k]) for k in ('front', 'side', 'back')]
    w = front.shape[1]
    z, x = np.indices((w, w))
    volume = []
    for level in range(count):
        row = round((1 - level / (count - 1)) * (resolution - 1))
        lines = [im[row] for im in (front, side, back)]
        for i, im in enumerate((front, side, back)):
            if not (lines[i][:, 3] > 100).any():
                candidates = np.where((im[:, :, 3] > 100).any(1))[0]
                lines[i] = im[candidates[np.argmin(abs(candidates - row))]]
        f, s, b = lines
        s = s[::-1]  # A left-facing profile has its nose toward positive depth.
        fx = np.where(f[:, 3] > 100)[0]
        sz = np.where(s[:, 3] > 100)[0]
        dx = (x - (fx[0] + fx[-1]) / 2) / max(1, (fx[-1] - fx[0] + 1) / 2)
        dz = (z - (sz[0] + sz[-1]) / 2) / max(1, (sz[-1] - sz[0] + 1) / 2)
        # Ease the first and last three layers inward to chamfer the caps.
        end_distance = min(level, count - 1 - level) / max(1, count * .035)
        taper = 1 - .18 * bevel * max(0, 1 - end_distance) ** 2
        dx /= taper
        dz /= taper
        curve = 2 + (1 - roundness) * 6
        shape = abs(dx) ** curve + abs(dz) ** curve
        mask = (shape <= 1) & (f[x, 3] > 100) & (s[z, 3] > 100)
        mask &= neighbors(mask) > 0
        if not mask.any():
            cx, cz = round(fx.mean()), round(sz.mean())
            mask[cz:cz + 1, max(0, min(w - 2, cx)):max(0, min(w - 2, cx)) + 2] = True
        # Face and back paint stay registered to the corresponding silhouette.
        bi = np.where(b[:, 3] > 100)[0]
        bx = np.clip(np.rint(bi[-1] - (x - fx[0]) * (bi[-1] - bi[0]) / max(1, fx[-1] - fx[0])), 0, w - 1).astype(int)

        # The gradient of the superellipse gives the local outward normal.
        nx = np.sign(dx) * abs(dx) ** (curve - 1) / max(1, fx[-1] - fx[0])
        nz = np.sign(dz) * abs(dz) ** (curve - 1) / max(1, sz[-1] - sz[0])
        length = np.maximum(np.hypot(nx, nz), 1e-6)
        nx /= length
        nz /= length
        # Directional distances to the actual occupied silhouette, in voxels.
        front_surface = w - 1 - mask[::-1].argmax(axis=0)
        back_surface = mask.argmax(axis=0)
        right_surface = w - 1 - mask[:, ::-1].argmax(axis=1)
        left_surface = mask.argmax(axis=1)
        side_depth = np.where(nx >= 0, right_surface[:, None] - x, x - left_surface[:, None])
        front_depth = front_surface - z
        back_depth = z - back_surface
        shell = max(1, round((sz[-1] - sz[0] + 1) * .055))
        # Side owns the temples and recessed surfaces. Reserve a thin, forward
        # facing cap for each frontal projection, including the mirrored back.
        front_owner = ((nz > 1.22 * abs(nx)) & (dz > .77) &
                       (front_depth <= shell) & (front_depth <= side_depth))
        back_owner = ((-nz > 1.22 * abs(nx)) & (dz < -.77) &
                      (back_depth <= shell) & (back_depth <= side_depth))
        # Both drawings include an eye. Register the profile along its depth arc
        # so that its temple, rather than another iris, meets the frontal cap.
        # Apply the same monotone map to each row to keep hair strands aligned.
        width = max(1, sz[-1] - sz[0])
        u = np.clip((np.arange(w) - sz[0]) / width, 0, 1)
        registered = np.interp(u, [0, .35, .88, 1], [0, .27, .63, .96])
        side_u = np.rint(sz[0] + registered * width).astype(int).clip(0, w - 1)
        # The profile may contain gaps between locks. Prefer the nearest painted texel.
        insertion = np.searchsorted(sz, side_u)
        low = sz[(insertion - 1).clip(0, len(sz) - 1)]
        high = sz[insertion.clip(0, len(sz) - 1)]
        side_u = np.where(side_u - low <= high - side_u, low, high)
        paint = s[side_u[z], :3].copy()
        front_owner &= f[x, 3] > 100
        paint[front_owner] = f[x[front_owner], :3]
        back_owner &= b[bx, 3] > 100
        paint[back_owner] = b[bx[back_owner], :3]
        # v1.3: slightly stronger bevel contrast so edges read sharper.
        shade = .966 + bevel * (.048 - .092 * nx + .042 * nz)
        layer = np.zeros((w, w, 4), 'uint8')
        layer[mask, :3] = np.clip((paint * shade[:, :, None])[mask], 0, 255)
        layer[mask, 3] = 255
        volume.append(layer)
    volume = _close_volume(np.stack(volume))
    # Nearby overhead voxels darken overhangs; uncovered shelves catch the top light.
    occupancy=[Image.fromarray(layer[:,:,3]) for layer in volume]
    reach=max(2,count//30)
    lights=[]
    for i in range(count):
        above=min(count-1,i+reach)
        cover=np.asarray(occupancy[above].filter(ImageFilter.BoxBlur(1)),dtype=float)/255
        if above==i:
            cover.fill(0)
        lights.append(1.034-.058*cover)
    lights=np.stack(lights)
    # v1.4: at 1:1 vertical sampling every per-layer AO step becomes a 1px
    # stripe, so smooth the light field along the stack axis only.
    if count>=3:
        lights[1:-1]=(lights[:-2]*.25+lights[1:-1]*.5+lights[2:]*.25)
    for i,layer in enumerate(volume):
        light=lights[i][:,:,None]
        shaded=np.clip(np.rint(layer[:,:,:3].astype(np.float32)*light),0,255)
        layer[:,:,:3]=shaded.astype(np.uint8)
    stack = np.stack(volume)
    rgb = np.clip(np.rint(stack[:, :, :, :3]), 0, 255)
    alpha = np.clip(np.rint(stack[:, :, :, 3]), 0, 255)
    stack = np.concatenate([rgb, alpha[:, :, :, None]], axis=-1)
    return stack.astype(np.uint8)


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
    up = np.vstack([arr[:1], arr[:-1]])
    down = np.vstack([arr[1:], arr[-1:]])
    mid = np.median(np.stack([up[:, :, :3], arr[:, :, :3], down[:, :, :3]]), axis=0)
    out = arr.copy()
    out[:, :, :3] = np.where(interior[:, :, None], mid, arr[:, :, :3])
    return Image.fromarray(out.astype(np.uint8), "RGBA")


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
    arr2 = arr.astype(np.float32)
    arr2[edge, :3] = ink * strength + arr2[edge, :3] * (1 - strength)
    arr2[edge, 3] = 255
    return Image.fromarray(np.clip(arr2, 0, 255).astype(np.uint8), "RGBA")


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


def export(views, out, count, roundness, bevel, sharpness=0.5):
    vol = layers(views, count, roundness, bevel, sharpness=sharpness)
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
