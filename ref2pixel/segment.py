"""Separate a horizontal turn sheet using four-connected exterior fill."""
import numpy as np
from PIL import Image, ImageDraw, ImageOps

VIEWS = ('front', 'side', 'back')
VIEW_ORDERS = {3: VIEWS, 4: ('front', 'left', 'right', 'back'),
               5: ('front', 'left', 'right', 'top', 'back')}


def neighbors(mask):
    p = np.pad(mask, 1)
    h, w = mask.shape
    return sum(p[y:y+h, x:x+w].astype('uint8') for y in range(3)
               for x in range(3) if (y, x) != (1, 1))


def _remove_captions(mask):
    """Find detached, short components under the figures before projecting columns."""
    if not mask.any():
        return mask
    labels = Image.fromarray(mask.astype(np.int32)).copy()
    pixels = labels.load()
    # One seed per horizontal run suffices to visit every four-connected component.
    starts = mask & ~np.pad(mask[:, :-1], ((0, 0), (1, 0)))
    label = 1
    for y, x in zip(*np.where(starts)):
        if pixels[int(x), int(y)] == 1:
            label += 1
            ImageDraw.floodfill(labels, (int(x), int(y)), label)
    labels = np.asarray(labels)
    y, x = np.where(mask)
    ids = labels[y, x]
    areas = np.bincount(ids, minlength=label + 1)
    top = np.full(label + 1, mask.shape[0])
    bottom = np.zeros(label + 1, dtype=int)
    left = np.full(label + 1, mask.shape[1])
    right = np.zeros(label + 1, dtype=int)
    np.minimum.at(top, ids, y)
    np.maximum.at(bottom, ids, y)
    np.minimum.at(left, ids, x)
    np.maximum.at(right, ids, x)
    heights = bottom - top + 1
    height = heights.max()
    figures = (heights >= .22 * height) & (areas >= .025 * areas.max())
    if not figures.any():
        return mask
    short = (heights <= .14 * height) & (areas <= .055 * areas.max())
    remove = np.zeros(label + 1, dtype=bool)
    gap = max(2, round(.009 * height))
    for i in np.flatnonzero(short & (areas > 0)):
        overlap = figures & (right >= left[i]) & (left <= right[i])
        remove[i] = overlap.any() and top[i] >= bottom[overlap].max() + gap
    return mask & ~remove[labels]


def _order(order):
    if isinstance(order, str):
        if order.strip().lower() == 'auto':
            return None
        order = tuple(name.strip().lower() for name in order.split(','))
    else:
        order = tuple(order)
    if len(order) not in VIEW_ORDERS or set(order) != set(VIEW_ORDERS[len(order)]):
        raise ValueError("order must be auto or a permutation of front,side,back; "
                         "front,left,right,back; or front,left,right,top,back")
    return order


def segment(source, order='auto'):
    order = _order(order)
    with Image.open(source) as im:
        if im.width * im.height > 48_000_000:
            raise ValueError("input exceeds 48 megapixels")
        im.thumbnail((1200, 960), Image.Resampling.LANCZOS)
        a = np.array(ImageOps.exif_transpose(im).convert('RGBA'))
    rgb = a[:, :, :3]
    if np.mean(a[:, :, 3] < 16) > .002:
        mask = a[:, :, 3] >= 128
    else:
        border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        bg = np.median(border, axis=0)
        distance = abs(rgb.astype('int16') - bg).max(2)
        candidate = np.pad(distance < 25, 1, constant_values=True)
        flood = Image.fromarray(candidate.astype('uint8')).copy()
        ImageDraw.floodfill(flood, (0, 0), 2)
        mask = np.asarray(flood)[1:-1, 1:-1] != 2
        # Remove pale antialiasing only at exposed edges.
        edge = mask & (neighbors(mask) < 8)
        mask &= ~(edge & (distance < 65))
    mask &= neighbors(mask) > 0
    mask = _remove_captions(mask)
    a[:, :, 3] = mask * 255
    cols = mask.sum(0)
    active = np.where(cols > max(1, mask.shape[0] * .009))[0]
    if len(active) < 9:
        raise ValueError("could not find character views")
    groups = np.split(active, np.where(np.diff(active) > max(2, len(cols)*.004))[0]+1)
    if order is None:
        largest = max(cols[g].sum() for g in groups)
        row_counts = [(mask[:, g].any(axis=1)).sum() for g in groups]
        tallest = max(row_counts)
        groups = [g for g, rows in zip(groups, row_counts)
                  if rows >= .20 * tallest and cols[g].sum() >= .035 * largest]
        order = VIEW_ORDERS.get(len(groups))
        if order is None:
            raise ValueError("expected 3, 4, or 5 views with visible background gutters")
    else:
        groups = sorted(sorted(groups, key=lambda g: cols[g].sum(), reverse=True)[:len(order)],
                        key=lambda g: g[0])
        if len(groups) != len(order):
            raise ValueError(f"leave visible background gutters between the {len(order)} views")
    cuts = [0] + [(l[-1]+r[0])//2 for l,r in zip(groups, groups[1:])] + [len(cols)]
    views = {}
    for name, left, right, group in zip(order, cuts, cuts[1:], groups):
        left, right = max(left,group[0]-2), min(right,group[-1]+3)
        part = a[:, left:right].copy()
        rows = np.where((part[:,:,3]>0).sum(1)>1)[0]
        if not len(rows):
            raise ValueError("empty character view")
        img = Image.fromarray(part[rows[0]:rows[-1]+1])
        views[name] = img.crop(img.getbbox())
    return views


def aligned(views, height):
    imgs = {k:v.resize((max(1,round(v.width*height/v.height)),height),
                        Image.Resampling.LANCZOS) for k,v in views.items()}
    width = max(i.width for i in imgs.values())
    output = {}
    for k,img in imgs.items():
        frame = Image.new('RGBA',(width,height))
        frame.paste(img,((width-img.width)//2,0))
        output[k] = frame
    return output

