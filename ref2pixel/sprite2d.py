import json
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from .segment import aligned, neighbors

NEAR = Image.Resampling.NEAREST


def oklab(rgb):
    srgb = rgb.astype(np.float32) / 255
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    cones = linear @ np.array([[.41222,.21190,.08830],[.53633,.68070,.28172],
                               [.05145,.10740,.62998]], dtype=np.float32)
    return np.cbrt(cones) @ np.array([[.21045,1.978,-.0259],[.79362,-2.429,.7828],
                                      [-.00407,.451,-.7569]], dtype=np.float32)


def palette_for(pixels, count):
    # Weight recurring colors sublinearly so a large hair mass cannot swallow eye glints.
    # RGB bins have 52 values per component. A compact integer histogram
    # preserves the same lexicographic order and weights without sorting pixels.
    bins = (pixels // 5).astype(np.int32)
    keys = (bins[:, 0] * 52 + bins[:, 1]) * 52 + bins[:, 2]
    counts = np.bincount(keys, minlength=52 ** 3)
    present = np.flatnonzero(counts)
    freq = counts[present]
    bins = np.stack((present // (52 * 52), present // 52 % 52, present % 52), axis=-1)
    rgb = np.minimum(bins * 5 + 2, 255).astype(np.uint8)
    points = oklab(rgb)
    weight = freq ** .72
    centers = [points[weight.argmax()]]
    distance = np.full(len(points),np.inf)
    for _ in range(1,min(count,len(points))):
        distance = np.minimum(distance, ((points-centers[-1])**2).sum(1))
        centers.append(points[(weight*distance).argmax()])
    centers = np.array(centers)
    for _ in range(5):
        labels = ((points[:,None]-centers)**2).sum(2).argmin(1)
        for i in range(len(centers)):
            group=labels==i
            if group.any():
                centers[i]=np.average(points[group],axis=0,weights=weight[group])
    indices=((centers[:,None]-points)**2).sum(2).argmin(1)
    return rgb[indices],centers


def nearest_palette(rgb, centers):
    """Map RGB to the nearest Lab center with bounded temporary memory."""
    indices = np.empty(len(rgb), dtype=np.intp)
    for start in range(0, len(rgb), 4096):
        lab = oklab(rgb[start:start + 4096])
        indices[start:start + len(lab)] = ((lab[:, None] - centers) ** 2).sum(2).argmin(1)
    return indices


def tone(img, sharpness=0.5, blur_scale=1.5):
    """User-facing sharpen / soften control, applied to RGB only.

    -1.0 = soft clay (alpha-safe Gaussian blur), 0.0 = untouched source,
    +0.5 = the tuned default, +2.0 = the hardest pass we allow. Alpha is
    preserved verbatim so silhouettes never pick up halos.
    """
    if not -1.0 <= sharpness <= 2.0:
        raise ValueError('sharpness must be in [-1,2]')
    img = img.convert('RGBA')
    if abs(sharpness) < 1e-4:
        return img.copy()
    arr = np.array(img)
    alpha = arr[:, :, 3]
    if sharpness < 0:
        # Alpha-normalized Gaussian blur keeps transparent background out of edges.
        radius = min(3.0, blur_scale * abs(sharpness))
        mask_f = (alpha > 0).astype(np.float32)
        premul = arr[:, :, :3].astype(np.float32) * mask_f[:, :, None]
        blur = ImageFilter.GaussianBlur(radius=radius)
        denom = np.asarray(
            Image.fromarray((mask_f * 255).astype(np.uint8)).filter(blur),
            dtype=np.float32,
        ) / 255.0
        out_rgb = np.empty_like(arr[:, :, :3])
        for c in range(3):
            ch = np.asarray(
                Image.fromarray(np.clip(premul[:, :, c], 0, 255).astype(np.uint8)).filter(blur),
                dtype=np.float32,
            )
            out_rgb[:, :, c] = np.where(
                denom > 1e-3,
                np.clip(ch / np.maximum(denom, 1e-3), 0, 255),
                arr[:, :, c],
            ).astype(np.uint8)
        out = arr.copy()
        out[:, :, :3] = np.where(alpha[:, :, None] > 0, out_rgb, arr[:, :, :3])
        return Image.fromarray(out, 'RGBA')
    rgb = ImageEnhance.Color(img.convert('RGB')).enhance(1.0 + 0.04 * min(1.0, sharpness))
    percent = min(260, round(136 * sharpness))
    if percent:
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=0.8 + 0.2 * max(0.0, sharpness - 0.5),
                                                 percent=percent, threshold=2))
    out = arr.copy()
    out[:, :, :3] = np.array(rgb)
    return Image.fromarray(out, 'RGBA')


def pixel_views(views, height, colors, sharpness=0.5):
    samples={}
    original=aligned({name: img for name, img in views.items() if name != 'top'},height*2)
    for name,large in original.items():
        large=tone(large, sharpness)
        # Downsample premultiplied by the original alpha to keep white lace clean.
        samples[name]=large
    width=max(1,round(next(iter(original.values())).width/2))
    for name,large in samples.items():
        large.putalpha(original[name].getchannel('A'))
        samples[name]=np.array(large.resize((width,height),Image.Resampling.LANCZOS))
    pixels=np.concatenate([a[a[:,:,3]>=128,:3] for a in samples.values()])
    palette,centers=palette_for(pixels,colors-1)
    ink=tuple((np.median(pixels,axis=0)*.28).astype(int))
    result={}
    for name,a in samples.items():
        body=a[:,:,3]>=128
        body &= neighbors(body)>0
        a[body,:3]=palette[nearest_palette(a[body,:3],centers)]
        a[:,:,3]=body*255
        sprite=Image.new('RGBA',(width+8,height+8))
        border=np.pad(body,1)
        rim=border.copy()
        for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
            rim |= np.roll(border,(dy,dx),(0,1))
        sprite.paste(ink+(255,),(3,2,width+5,height+4),Image.fromarray(rim))
        sprite.alpha_composite(Image.fromarray(a),(4,3))
        result[name]=sprite
    return result


def eye_pair(a):
    """Choose one shared eye row and reflected centers using skin below both irises."""
    h,w=a.shape[:2]
    rgb=a[:,:,:3].astype(float)
    brightness=rgb.mean(2)
    skin=(brightness>180)&(rgb[:,:,0]>=rgb[:,:,2]-12)&(a[:,:,3]>0)
    dark=(brightness<145)&(a[:,:,3]>0)
    radius=max(2,round(h*.042))
    ry=max(1,round(h*.032))
    best=None
    for y in range(max(ry+1,int(h*.29)),int(h*.53)):
        # The continuous cheek below both eyes locates the face even under uneven hair.
        cheek_row=skin[y+ry+2]
        indexes=np.flatnonzero(cheek_row)
        if not len(indexes):
            continue
        for band in np.split(indexes,np.flatnonzero(np.diff(indexes)>1)+1):
            axis=round((int(band[0])+int(band[-1]))/2)
            if len(band)<h*.11 or abs(axis-w/2)>w*.16:
                continue
            for sep in range(max(3,round(h*.058)),max(4,round(h*.104))+1):
                centers=(axis-sep,axis+sep)
                if centers[0]-radius<0 or centers[1]+radius>=w:
                    continue
                scores=[]
                for x in centers:
                    sl=slice(x-radius+1,x+radius)
                    iris=dark[y-1:y+2,sl].mean()
                    brow=skin[y-ry-2:y-ry,sl].mean()
                    cheek=skin[y+ry+1:y+ry+4,sl].mean()
                    scores.append(iris*(.50*cheek+.50*brow))
                score=min(scores)+.25*max(scores)
                if best is None or score>best[0]:
                    best=(score,y,centers,radius,ry)
    return best[1:] if best and best[0]>.12 else None


def blink(image):
    a=np.array(image)
    pair=eye_pair(a)
    if pair is None:
        return image.copy()
    y,centers,rx,ry=pair
    pal=np.unique(a[a[:,:,3]>0,:3],axis=0).astype(float)
    lash=pal[((pal-[74,52,60])**2).sum(1).argmin()]
    # Sample one shared cheek color below the eyes. Individual columns can hit
    # hair, ribbons or line art and would leave vertical streaks in the eyelids.
    cheeks=a[y+ry+1:y+ry+4,centers[0]:centers[1]+1,:3].reshape(-1,3)
    light=cheeks[cheeks.mean(1)>180]
    target=np.median(light,axis=0) if len(light) else [248,211,185]
    cheek=pal[((pal-target)**2).sum(1).argmin()]
    for x in centers:
        for dx in range(-rx,rx+1):
            depth=max(1,round((ry+1)*(1-(dx/(rx+1))**2)**.5))
            col=x+dx
            section=a[y-depth:y+depth+1,col]
            section[section[:,3]>0,:3]=cheek
            arc=y+round(min(2,ry)*(1-abs(dx)/rx))
            if a[arc,col,3]:
                a[arc,col,:3]=lash
    return Image.fromarray(a)


def _cross(mask):
    padded = np.pad(mask, 1)
    return np.stack((padded[:-2, 1:-1], padded[2:, 1:-1],
                     padded[1:-1, :-2], padded[1:-1, 2:]))


def _sample(art, x, y):
    h, w = art.shape[:2]
    x = np.rint(x).astype(int)
    y = np.rint(y).astype(int)
    result = art[y.clip(0, h - 1), x.clip(0, w - 1)].copy()
    result[(x < 0) | (x >= w) | (y < 0) | (y >= h)] = 0
    return result


def _ink(art):
    """Recover the flat one-pixel rim added by pixel_views, when present."""
    mask = art[..., 3] > 0
    edge = mask & ~_cross(mask).all(axis=0)
    if not edge.any():
        return None
    colors, counts = np.unique(art[edge], axis=0, return_counts=True)
    index = counts.argmax()
    color = colors[index]
    ink = np.all(art == color, axis=2)
    if counts[index] >= .6 * edge.sum() and (ink & ~edge).sum() < .32 * ink.sum():
        return color
    return None


def _hem_row(art, mask, top, base):
    """Locate the sustained drop into the leg band around the actual footprint."""
    height = base - top + 1
    depth = max(2, round(.085 * height))
    _, feet = np.where(mask[base - depth + 1:base + 1])
    left, right = np.percentile(feet, (7, 93))
    margin = max(2, (right - left) * .29, .085 * height)
    part = slice(max(0, int(left - margin)), int(right + margin) + 1)
    band = mask[:, part]
    widths = band.sum(axis=1)
    window = max(1, round(height * .025))
    rows = np.arange(top + round(.49 * height), base)
    above = np.array([widths[y - window:y].mean() for y in rows])
    below = np.array([widths[y:y + window].mean() for y in rows])
    # Discount late taper inside a shoe. A skirt or crotch loses coverage and
    # leaves a band of narrower rows before the soles.
    remaining = (base - rows) / height
    score = (above - below) / np.maximum(above, 1) * np.minimum(1, remaining / .06)
    best = score.argmax()
    if score[best] >= .13:
        # The silhouette can narrow before the garment ends, or after it when
        # light-colored thighs touch. Look for the actual edge near that drop.
        y = int(rows[best])
        candidates = range(max(rows[0], y - window - 1), min(base, y + window))
        swatch = art[:, part, :3]
        medians = {r: np.median(swatch[r, band[r]], axis=0)
                   for r in range(candidates.start - 1, candidates.stop) if band[r].any()}
        return max(candidates, key=lambda r: (
            score[r - rows[0]] * 200
            + (np.linalg.norm(medians[r] - medians[r - 1]) if r in medians and r - 1 in medians else 0)
            - abs(r - y) * 13))
    return base - max(3, round(.26 * height))


@dataclass
class _Leg:
    art: np.ndarray
    x: float
    width: float
    hip: int
    knee: int
    boot: int
    sole: int


def _leg(art, mask, hem, base, overlap, height):
    """Keep source colors and shoe contours. Extend the thigh under the hem."""
    ys, xs = np.where(mask[hem:base + 1])
    if not xs.size:
        return None
    first, sole = hem + int(ys.min()), hem + int(ys.max())
    visible = sole - first
    short = visible < .105 * height
    if short:
        # A pixel of lace or a flared cuff can be wider than an entire short
        # leg. Use the footprint to set its center instead of copying the lace.
        core = xs[ys >= ys.max() - max(1, round(.42 * visible))]
    else:
        core = xs[ys <= ys.min() + max(1, round(.35 * visible))]
    left, right = np.percentile(core, (6, 94))
    width = max(2., right - left + 1)
    center = (left + right) / 2
    hip = max(0, min(hem - overlap, sole - 3))
    texture = np.zeros_like(art)
    texture[first:sole + 1] = np.where(mask[first:sole + 1, :, None], art[first:sole + 1], 0)
    if short and first < sole:
        upper = abs(np.arange(art.shape[1]) - center) <= max(1, .47 * width)
        texture[first:first + max(1, visible // 2), ~upper] = 0
    texture[hip:first] = texture[first]
    # A color break usually marks the top of the boot. Bias ambiguous art
    # toward the last third of the limb, where the foot pivots.
    boot = first + max(0, round(visible * .60))
    candidates = range(first + max(1, round(visible * .27)), sole)
    if candidates:
        colors = np.array([np.median(row[row[:, 3] > 0, :3], axis=0) if row[:, 3].any()
                           else (0, 0, 0) for row in texture[first:sole + 1]])
        boot = max(candidates, key=lambda y: np.linalg.norm(colors[y - first] - colors[y - first - 1])
                   - 110 * abs(y - boot) / max(1, visible))
    boot = max(hip + 2, min(sole - 1, boot))
    knee = hip + max(1, round(.62 * (boot - hip)))
    return _Leg(texture, center, width, hip, knee, boot, sole)


class _LowerBody:
    def __init__(self, img, paired):
        self.art = np.array(img.convert('RGBA'))
        alpha = self.art[..., 3] > 0
        self.ink = _ink(self.art)
        mask = alpha.copy()
        if self.ink is not None:
            mask &= ~(np.all(self.art == self.ink, axis=2) & ~_cross(alpha).all(axis=0))
        rows = np.flatnonzero(mask.any(axis=1))
        if len(rows) < 8:
            self.legs = ()
            return
        self.top, self.sole = rows[[0, -1]]
        self.height = self.sole - self.top + 1
        self.hem = _hem_row(self.art, mask, self.top, self.sole)
        overlap = max(2, round(.029 * self.height))
        self.y, self.x = np.indices(alpha.shape, dtype=float)
        band = mask[self.hem:self.sole + 1]
        _, feet = np.where(band)
        lower = band[-max(2, len(band) // 2):]
        counts = band.sum(axis=0) + lower.sum(axis=0)
        left, right = np.percentile(feet, (12, 88))
        middle = (left + right) / 2
        radius = max(1, round((right - left) * .18))
        center = round(middle)
        split = min(range(max(1, center - radius), min(alpha.shape[1] - 1, center + radius) + 1),
                    key=lambda x: counts[x - 1] + counts[x] + abs(x - .5 - middle) * 2,
                    default=center)
        gap = (lower[:, :split].any(axis=1) & lower[:, split:].any(axis=1)
               & ~lower[:, max(0, split - 1):split + 1].all(axis=1))
        # Some profiles already show two boots. When the second is fully
        # occluded, reconstruct it from the visible limb's texture.
        if paired or gap.sum() >= max(2, .60 * len(lower)):
            self.center = split - .5
            legs = [_leg(self.art, mask & half, self.hem, self.sole, overlap, self.height)
                    for half in (self.x < split, self.x >= split)]
            if not paired:
                legs.reverse()
        else:
            profile = _leg(self.art, mask, self.hem, self.sole, overlap, self.height)
            legs = [profile, profile]
            self.center = profile.x if profile else middle
        self.legs = legs if all(legs) else ()
        self.body = self.art.copy()
        self.body[self.hem:] = 0

    def side_padding(self):
        """Reserve a full stride for narrow atlases without changing sprite height."""
        reach = round(.118 * self.height) + 2
        left = right = 0
        for leg in self.legs:
            _, xs = np.where(leg.art[leg.boot:, :, 3] > 0)
            if xs.size:
                first = self.center + xs.min() - leg.x - reach
                last = self.center + xs.max() - leg.x + reach
                left = max(left, int(np.ceil(-first)))
                right = max(right, int(np.ceil(last - (self.art.shape[1] - 1))))
        return max(left, right)

    def torso(self, dy, sway=0, reveal=0):
        # Move the torso as a unit. A small cape shift fades out at the neck and hem.
        y = self.y - dy
        if reveal:
            # Long hems conceal even a planted foot when the character sinks.
            # Ease the lowest cloth rows up while keeping its artwork attached.
            fold = max(2 * reveal, round(.105 * self.height))
            y = y + reveal * np.clip((y - (self.hem - fold)) / (fold - reveal), 0, 1)
        t = np.clip((y - self.top - .38 * self.height)
                    / max(1, self.hem - self.top - .38 * self.height), 0, 1)
        return _sample(self.body, self.x - sway * np.sin(np.pi * t), y)

    def limb(self, leg, ys, offsets, scales=(1, 1, 1, 1), shade=1, toe=0, facing=-1):
        """Texture an articulated thigh, shin and boot using inverse scanlines."""
        hip, knee, boot, sole = ys
        knee = min(max(hip + 1, knee), sole - 2)
        boot = min(max(knee + 1, boot), sole - 1)
        profile = (hip, knee, boot, sole)
        x = self.x
        y = self.y
        if toe:
            toe_side = np.clip(.5 + facing * (x - leg.x - offsets[-1]) / leg.width, 0, 1)
            lift = (toe_side if toe > 0 else 1 - toe_side) * abs(toe)
            y = y + lift * np.clip((y - boot + 1) / max(1, sole - boot), 0, 1)
        sy = np.interp(y, profile, (leg.hip, leg.knee, leg.boot, leg.sole))
        sx = leg.x + (x - leg.x - np.interp(y, profile, offsets)) / np.interp(y, profile, scales)
        layer = _sample(leg.art, sx, sy)
        layer[(y < hip - .45) | (y > sole + .45)] = 0
        solid = layer[..., 3] > 0
        if self.ink is not None:
            layer[~solid & _cross(solid).any(axis=0)] = self.ink
        if shade != 1:
            layer[..., :3] = np.rint(layer[..., :3] * shade).astype(np.uint8)
        return layer

    def compose(self, *layers, cuff=None):
        frame = Image.fromarray(layers[0])
        for layer in layers[1:]:
            frame.alpha_composite(Image.fromarray(layer))
        pixels = np.array(frame)
        solid = pixels[..., 3] > 0
        if cuff is not None and self.ink is not None:
            # Draw the cut fabric edge only where it faces clear space, so a
            # new line of ink cannot cross a leg at its attachment.
            edge = ~solid & _cross(layers[cuff][..., 3] > 0)[0] & (self.y > self.hem - .12 * self.height)
            pixels[edge] = self.ink
            solid |= edge
        pixels[solid & (neighbors(solid) == 0)] = 0
        return Image.fromarray(pixels)

    def side_walk(self, step):
        passing = step % 2
        height = self.height
        bob = -max(1, round(.028 * height)) if passing else max(1, round(.012 * height))
        reveal = max(0, round(.145 * height) - (self.sole - self.hem))
        # Both profile legs start behind the original hem. The near leg
        # crosses in front of the far one, whose color is kept 13% darker.
        stride = .118 * height
        layers = []
        for index, leg in enumerate(self.legs):
            forward = (step < 2) == (index == 1)
            sign = -1 if forward else 1
            hip = leg.hip + bob - reveal
            if not passing:
                foot = sign * stride * (1 if forward else .88)
                sole = self.sole if forward else self.sole - max(1, round(.018 * height))
                ys = (hip, hip + .46 * (sole - hip), sole - (leg.sole - leg.boot), sole)
                offsets = (sign * .009 * height, .52 * foot, foot, foot)
                toe = max(1, round(.022 * height)) * (1 if forward else -1)
            elif forward:
                sole = self.sole
                ys = (hip, hip + .51 * (sole - hip), sole - (leg.sole - leg.boot), sole)
                offsets = (0, 0, 0, 0)
                toe = 0
            else:
                sole = max(hip + 3, self.sole - max(2, round(.078 * height)))
                ys = (hip, hip + .45 * (sole - hip), sole - .67 * (leg.sole - leg.boot), sole)
                reach = min(.11 * height, max(.084 * height, .80 * leg.width))
                offsets = (.12 * reach, -reach, .69 * reach, 1.02 * reach)
                toe = -max(1, round(.019 * height))
            settle = self.center - leg.x
            offsets = (offsets[0] + .78 * settle, *(offset + settle for offset in offsets[1:]))
            layers.append(self.limb(leg, ys, offsets, shade=(.87, 1)[index], toe=toe))
        sway = round(.011 * height) * (1 if step < 2 else -1)
        return self.compose(*layers, self.torso(bob, sway, reveal), cuff=2)

    def back_walk(self, step):
        leg_height = self.sole - self.hem + 1
        bob = -max(1, min(round(.024 * self.height), leg_height // 5)) if step % 2 else 0
        reveal = max(0, round(.105 * self.height) - leg_height)
        lifted = step // 2
        layers = []
        for index, leg in enumerate(self.legs):
            swing = index == lifted
            lift = min(leg_height + reveal - 1, max(1, round(.037 * self.height), round(.23 * leg_height)))
            if step % 2:
                lift = max(1, round(lift * .56))
            dz = lift if swing else 0
            hip = leg.hip + bob - reveal
            sole = self.sole - dz
            offsets = (0, (2 * index - 1) * .011 * self.height if swing else 0, 0, 0)
            ys = (hip, leg.knee + .5 * (bob - dz), leg.boot - dz, sole)
            layers.append(self.limb(leg, ys, offsets, shade=.89 if swing else 1))
        return self.compose(layers[lifted], layers[1 - lifted], self.torso(bob, reveal=reveal), cuff=2)

    def sit(self, step):
        height = self.height
        # Leave room for a bent knee and a foreshortened boot. Short exposed
        # legs already have a low hem, so borrow at most two rows of padding.
        ground = min(self.art.shape[0] - 1 - (self.ink is not None),
                     self.sole + min(2, round(height * .018)))
        clearance = max(3, round((self.sole - self.hem) * .38), round(.081 * height))
        reveal = max(0, min(round(.10 * height), round(.22 * height) - (self.sole - self.hem)))
        drop = max(1, ground - self.hem - clearance + reveal)
        bob = drop - step
        hem = self.hem + bob - reveal
        # The cloth pools over the seat behind the knees. Spread the original
        # skirt edge as it approaches the floor. Above the fold the sprite
        # is a pixel-identical translation of the standing reference.
        fold = min(self.hem - self.top - 1, max(2, round(.087 * height)))
        fold_y = self.hem + bob - fold
        bottom = self.body[self.hem - 1, :, 3] > 0
        width = max(2, np.count_nonzero(bottom))
        spread = np.abs(self.x - self.center) / (width * .67)
        seat_edge = ground - np.clip((spread - .46) * 3, 0, 1) * max(1, round(.029 * height))
        crease = np.clip((self.y - fold_y) / np.maximum(1, seat_edge - fold_y), 0, 1)
        # Sleeves and stray hair outside the lap still move with the torso.
        skirt = np.clip((1.24 - spread) * 5, 0, 1)
        x = self.center + (self.x - self.center) / (1 + .18 * crease * skirt)
        y = self.y - bob
        lap_y = self.hem - fold + crease * (fold - 1)
        y = np.where(self.y < fold_y, y, lap_y * skirt + y * (1 - skirt))
        torso = _sample(self.body, x, y)
        torso[(self.y >= fold_y) & (self.y > seat_edge) & (skirt > 0)] = 0
        shade = 1 - .12 * np.clip((crease - .55) / .45, 0, 1) * skirt
        torso[..., :3] = np.rint(torso[..., :3] * shade[..., None]).astype(np.uint8)
        layers = [torso]
        for index, leg in enumerate(self.legs):
            side = 2 * index - 1
            rocking = (1 if index == 0 else -1) * step
            hip = hem - max(1, round(.029 * height))
            ys = (hip, hem, ground - max(1, round(clearance * .53)), ground)
            splay = min(.047 * height, .68 * leg.width)
            offsets = (0, side * .46 * splay, side * .82 * splay, side * (splay + rocking))
            limb = self.limb(leg, ys, offsets, scales=(.82, 1.18, 1.18, 1.39),
                             toe=rocking, facing=side)
            # Keep the upper end under fabric and bring the rounded knees and
            # shoes forward over the hem.
            limb[self.y < hem - 1] = 0
            layers.append(limb)
        return self.compose(*layers, cuff=0)


def pose(img, step, sitting=False):
    """Animate a frontal or rear sprite while keeping the original canvas."""
    rig = _LowerBody(img, paired=True)
    if not rig.legs:
        return img.copy()
    return rig.sit(step) if sitting else rig.back_walk(step)


def _animate(image, rig, action, count):
    if not rig.legs:
        return [image.copy() for _ in range(count)]
    return [action(i) for i in range(count)]


def export(views,out,height,colors,sharpness=0.5):
    px=pixel_views(views,height,colors,sharpness)
    flip=Image.Transpose.FLIP_LEFT_RIGHT
    profiles = ('side',) if 'side' in px else ('left', 'right')
    rigs = {key: _LowerBody(px[key].transpose(flip) if key == 'right' else px[key], paired=False)
            for key in profiles}
    padding = max(rig.side_padding() for rig in rigs.values())
    if padding:
        for key, img in px.items():
            padded = Image.new('RGBA', (img.width + 2 * padding, img.height))
            padded.paste(img, (padding, 0))
            px[key] = padded
        rigs = {key: _LowerBody(px[key].transpose(flip) if key == 'right' else px[key], paired=False)
                for key in profiles}
    front,back=(px[k] for k in ('front','back'))
    left=px[profiles[0]]
    left_rig=rigs[profiles[0]]
    left_walk=_animate(left, left_rig, left_rig.side_walk, 4)
    if 'side' in px:
        right_walk=[frame.transpose(flip) for frame in left_walk]
    else:
        right_rig=rigs['right']
        right_walk=[frame.transpose(flip) for frame in
                    _animate(px['right'].transpose(flip), right_rig, right_rig.side_walk, 4)]
    back_rig=_LowerBody(back, paired=True)
    front_rig=_LowerBody(front, paired=True)
    groups={'front_idle':[front,blink(front)],'side_left_walk':left_walk,
            'side_right_walk':right_walk,
            'back_walk':_animate(back, back_rig, back_rig.back_walk, 4),
            'sit':_animate(front, front_rig, front_rig.sit, 2)}
    w,h=front.size
    sheet=Image.new('RGBA',(w*4,h*len(groups)))
    frames={}
    actions={}
    folder=out/'frames'
    folder.mkdir(exist_ok=True)
    for y,(action,images) in enumerate(groups.items()):
        actions[action]=[]
        for x,img in enumerate(images):
            a=np.array(img)
            m=a[:,:,3]>0
            a[m & (neighbors(m)==0)]=0
            img=Image.fromarray(a)
            name=f'{action}_{x}'
            img.save(folder/(name+'.png'))
            sheet.paste(img,(x*w,y*h))
            frames[name]={'frame':dict(x=x*w,y=y*h,w=w,h=h),'rotated':False,'trimmed':False,
                          'sourceSize':dict(w=w,h=h),'spriteSourceSize':dict(x=0,y=0,w=w,h=h)}
            actions[action].append(name)
    sheet.save(out/'spritesheet.png')
    (out/'spritesheet.json').write_text(json.dumps(dict(frames=frames,animations=actions,
            meta=dict(image='spritesheet.png',size=dict(w=sheet.width,h=sheet.height))),indent=2))
    yy,xx=np.indices((sheet.height,sheet.width))
    checker=Image.fromarray(np.where((xx//6+yy//6)%2,82,98).astype('uint8')).convert('RGBA')
    checker.alpha_composite(sheet)
    checker.resize((sheet.width*4,sheet.height*4),NEAR).save(out/'sprites_preview.png')
    demo=[]
    for img in groups['side_left_walk']:
        bg=Image.new('RGB',img.size,(46,49,65))
        bg.paste(img,mask=img.getchannel('A'))
        demo.append(bg.resize((w*3,h*3),NEAR))
    demo[0].save(out/'walk_demo.gif',save_all=True,append_images=demo[1:],duration=[130,110,130,110],loop=0)

