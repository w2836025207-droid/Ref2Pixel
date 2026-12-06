"""Separate a horizontal turn sheet using four-connected exterior fill."""
import numpy as np
from PIL import Image, ImageDraw, ImageOps, ImageFilter

VIEWS = ('front', 'side', 'back')


def neighbors(mask):
    p = np.pad(mask, 1)
    h, w = mask.shape
    return sum(p[y:y+h, x:x+w].astype('uint8') for y in range(3)
               for x in range(3) if (y, x) != (1, 1))


def segment(source, order=VIEWS):
    if sorted(order) != sorted(VIEWS):
        raise ValueError("order must contain front, side, back once each")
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
    a[:, :, 3] = mask * 255
    cols = mask.sum(0)
    active = np.where(cols > max(1, mask.shape[0] * .009))[0]
    if len(active) < 9:
        raise ValueError("could not find three figures")
    groups = np.split(active, np.where(np.diff(active) > max(2, len(cols)*.004))[0]+1)
    groups = sorted(sorted(groups, key=lambda g: cols[g].sum(), reverse=True)[:3],
                    key=lambda g: g[0])
    if len(groups) != 3:
        raise ValueError("leave a visible background gap between the three views")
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

