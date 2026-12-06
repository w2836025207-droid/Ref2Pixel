import json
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
    bins, freq = np.unique(pixels // 5, axis=0, return_counts=True)
    rgb = np.minimum(bins.astype(int)*5+2,255).astype(np.uint8)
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
    original=aligned(views,height*2)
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
        lab=oklab(a[body,:3])
        a[body,:3]=palette[((lab[:,None]-centers)**2).sum(2).argmin(1)]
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


def pose(img, step, sitting=False):
    # Inverse-map every destination pixel. The hem moves as one continuous surface.
    a=np.array(img)
    h,w=a.shape[:2]
    y,x=np.indices((h,w),dtype=float)
    top,base=np.where(a[:,:,3].any(axis=1))[0][[0,-1]]
    span=max(1,base-top)
    center=(w-1)/2
    t=(y-top)/span
    if sitting:
        lift=.23*span-step
        knee=base-.14*span
        sy=np.interp(y,[0,top+lift,knee,base,h],[ -lift,top,top+.79*span,base,h])
        fullness=np.exp(-((y-(knee+1))/(span*.11))**2)*.19
        tuck=np.clip((y-knee)/(base-knee),0,1)*.28
        sx=center+(x-center)/(1+fullness-tuck)
    else:
        stride=(0,1,0,-1)[step]
        bob=step%2
        t=(y-bob-top)/span
        shoe=np.clip((t-.88)/.12,0,1)
        leg=np.tanh((x-center)/max(1,w*.085))
        lift=(1+leg*(1 if step<2 else -1))*.5
        sy=y-bob+shoe*lift*max(1,span*.042)
        swish=np.clip((t-.46)/.43,0,1)*stride*max(1,span*.021)
        sx=x-swish-shoe*leg*stride*max(1,span*.025)
    ix=np.rint(sx).astype(int)
    iy=np.rint(sy).astype(int)
    result=a[iy.clip(0,h-1),ix.clip(0,w-1)].copy()
    result[(ix<0)|(ix>=w)|(iy<0)|(iy>=h)]=0
    return Image.fromarray(result)


def export(views,out,height,colors,sharpness=0.5):
    px=pixel_views(views,height,colors,sharpness)
    front,side,back=(px[k] for k in ('front','side','back'))
    groups={'front_idle':[front,blink(front)],'side_left_walk':[pose(side,i) for i in range(4)],
            'side_right_walk':[pose(side,i).transpose(Image.Transpose.FLIP_LEFT_RIGHT) for i in range(4)],
            'back_walk':[pose(back,i) for i in range(4)],'sit':[pose(front,i,True) for i in range(2)]}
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
    demo[0].save(out/'walk_demo.gif',save_all=True,append_images=demo[1:],duration=130,loop=0)

