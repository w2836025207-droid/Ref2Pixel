import io
import json
import tempfile
import threading
import unittest
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen, build_opener, ProxyHandler
from urllib.error import HTTPError
import numpy as np
from PIL import Image, ImageDraw
from ref2pixel.segment import segment, neighbors
from ref2pixel.cli import generate, settings
from ref2pixel.stack3d import layers, render
from ref2pixel.sprite2d import blink, pose, tone
from ref2pixel.webui import make_server


def fixture(transparent=False):
    image=Image.new('RGBA',(210,85),(241,241,241,0 if transparent else 255))
    pen=ImageDraw.Draw(image)
    for x,col in zip((8,85,160),('salmon','navy','green')):
        pen.ellipse((x+3,8,x+33,40),fill=col,outline='black',width=2)
        pen.rectangle((x+6,36,x+29,66),fill='white',outline='black',width=3)
        for foot in (x+7,x+21):
            pen.rectangle((foot,66,foot+7,75),fill=col)
    pen.point((70,8),fill='black')
    data=io.BytesIO()
    if transparent:
        image.save(data,'PNG')
    else:
        image.convert('RGB').save(data,'JPEG',quality=94)
    data.seek(0)
    return data


class PipelineTests(unittest.TestCase):
    def test_presets_and_overrides(self):
        for quality, expected in [('retro',(48,96,36)),('fine',(64,144,64)),('master',(80,168,64))]:
            self.assertEqual(settings(quality), expected)
        self.assertEqual(settings('master',57,None,39),(57,168,39))
        with tempfile.TemporaryDirectory() as tmp:
            report=generate(fixture(),tmp,mode='2d')
            self.assertEqual((report['sprite_height'],report['colors']),(64,64))
            with self.assertRaises(ValueError):
                generate(fixture(),tmp,quality='typo')

    def test_paired_blink(self):
        a=np.zeros((72,57,4),dtype='uint8')
        skin=(249,214,192,255)
        a[17:41,16:41]=skin
        for x in (22,34):
            a[26:31,x-2:x+3]=(42,37,50,255)
        closed=np.asarray(blink(Image.fromarray(a)))
        changed=(closed!=a).any(axis=2)
        self.assertTrue(changed.any())
        np.testing.assert_array_equal(closed,closed[:,::-1])
        self.assertFalse(changed[:23].any() or changed[33:].any())
        self.assertFalse(changed[:,26:31].any())
        for x in (22,34):
            # A curved lid is a single dark pixel per column.
            window=closed[24:33,x-2:x+3,0]<80
            self.assertTrue((window.sum(0)==1).all())
            self.assertGreater(window.argmax(0).max(),window.argmax(0).min())

    def test_hem_continuity(self):
        a=np.zeros((72,56,4),dtype='uint8')
        a[3:60,10:46]=(90,80,120,255)
        a[60:67,17:23]=a[60:67,33:39]=(60,45,70,255)
        poses=[]
        for phase in range(4):
            frame=np.asarray(pose(Image.fromarray(a),phase))
            for row in frame[40:59,:,3]:
                xs=np.flatnonzero(row)
                self.assertEqual(len(xs),xs[-1]-xs[0]+1)
            poses.append(frame.tobytes())
        self.assertEqual(len(set(poses)),4)

    def test_segment_white_and_alpha(self):
        for alpha in (True,False):
            views=segment(fixture(alpha),('back','front','side'))
            self.assertEqual(list(views),['back','front','side'])
            for img in views.values():
                color=img.getpixel((img.width//2,img.height*2//3))
                self.assertTrue(min(color)>235)

    def test_invalid_order(self):
        with self.assertRaises(ValueError):
            segment(fixture(),('side','side','front'))

    def test_directional_surface_ownership(self):
        # Pure primaries label provenance even after AO and diffuse lighting.
        refs={key:Image.new('RGBA',(48,72),color) for key,color in
              [('front','red'),('side','lime'),('back','blue')]}
        volume=layers(refs,80,1,.65)
        mid=volume[len(volume)//2]
        occupied=mid[:,:,3]>0
        owner=mid[:,:,:3].argmax(2)
        np.testing.assert_array_equal((volume[:,:,:,:3]>0).sum(3),volume[:,:,:,3]>0)
        w=mid.shape[0]
        column=np.flatnonzero(occupied[:,w//2])
        self.assertEqual(owner[column[-1],w//2],0)
        self.assertEqual(owner[column[0],w//2],2)
        self.assertEqual(owner[column[-1]-6,w//2],1)
        for z in range(w//4,3*w//4):
            row=np.flatnonzero(occupied[z])
            self.assertEqual(owner[z,row[0]],1)
            self.assertEqual(owner[z,row[-1]],1)
        # The rendered profile's central band must also be free of frontal red.
        for angle in (np.pi/2,-np.pi/2):
            image=np.asarray(render(volume,angle))
            h,w=image.shape[:2]
            core=image[h//2-2:h//2+2,w//2-5:w//2+5]
            self.assertTrue((core[:,:,1]>0).all())
            self.assertFalse(core[:,:,[0,2]].any())


    def test_no_glitch_bands(self):
        """v1.4: no background bar inside the figure, no ink inside dark art."""
        bg=np.array([32,35,49],dtype=int)
        ink=np.array([26,28,40],dtype=int)

        def interior_ink(img):
            is_bg=(np.abs(img-bg).sum(2)<=3)
            solid=~is_bg
            is_ink=(np.abs(img-ink).sum(2)<=12)
            pad=np.pad(solid,3,constant_values=False)
            near_bg=np.zeros_like(solid)
            for dy in range(7):
                for dx in range(7):
                    near_bg|=pad[dy:dy+solid.shape[0],dx:dx+solid.shape[1]]
            return int((is_ink&~near_bg).sum())

        # (a) A solid figure must not be cut by a background-coloured band.
        refs={key:Image.new('RGBA',(48,72),c) for key,c in
              [('front','red'),('side','lime'),('back','blue')]}
        volume=layers(refs,144,1,.65)
        for angle in (0.0,np.pi/3,np.pi/2,np.pi):
            img=np.asarray(render(volume,angle)).astype(int)
            is_bg=(np.abs(img-bg).sum(2)<=3)
            for row in is_bg:
                idx=np.flatnonzero(~row)
                if idx.size>1:
                    run=best=0
                    for v in row[idx[0]:idx[-1]+1]:
                        if v:
                            run+=1; best=max(best,run)
                        else:
                            run=0
                    self.assertLess(best,2,f"glitch band {best}px at angle {angle}")
            self.assertLess(interior_ink(img),8)

        # (b) Artwork that is nearly the background colour (dark navy hair) must
        # not be mistaken for background: v1.3 painted black bars inside it.
        dark=Image.new('RGBA',(48,72),(0,0,0,0))
        ImageDraw.Draw(dark).rectangle([8,8,40,64],fill=(31,34,48,255))
        refs2={k:dark.copy() for k in ('front','side','back')}
        volume2=layers(refs2,144,1,.65)
        self.assertLess(interior_ink(np.asarray(render(volume2,0.0)).astype(int)),4)


    def test_sharpness_control(self):
        # 0 keeps the source pixels, negative softens, positive sharpens.
        src=Image.new('RGB',(64,64),(120,120,120))
        pen=ImageDraw.Draw(src)
        for i in range(0,64,8):
            pen.rectangle((i,0,i+4,63),fill=(200,40,40))
        src=src.convert('RGBA')
        natural=np.asarray(tone(src,0)).astype(float)
        natural[...,3]=255
        self.assertTrue(np.array_equal(np.asarray(tone(src,0)),np.asarray(src)))
        def detail(sh):
            a=np.asarray(tone(src,sh)).astype(float)
            return np.abs(np.diff(a[...,0],axis=1)).mean()
        self.assertLess(detail(-1.0),detail(0.0))
        self.assertGreater(detail(2.0),detail(0.0))
        self.assertGreater(detail(0.5),detail(0.0))
        for bad in (-1.01,2.01,-4,3):
            with self.assertRaises(ValueError):
                tone(src,bad)
        with tempfile.TemporaryDirectory() as tmp:
            for bad in (-1.5,2.5):
                with self.assertRaises(ValueError):
                    generate(fixture(),tmp,mode='2d',sharpness=bad)
            soft=Path(tmp)/'soft'
            hard=Path(tmp)/'hard'
            r_soft=generate(fixture(),soft,mode='2d',sharpness=-0.6)
            r_hard=generate(fixture(),hard,mode='2d',sharpness=1.8)
            self.assertEqual((r_soft['sharpness'],r_hard['sharpness']),(-0.6,1.8))
            a=(soft/'frames'/'front_idle_0.png').read_bytes()
            b=(hard/'frames'/'front_idle_0.png').read_bytes()
            self.assertNotEqual(a,b)

    def test_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            generate(fixture(),out,slices=160)
            atlas=json.loads((out/'spritesheet.json').read_text())
            self.assertEqual(len(atlas['frames']),16)
            with Image.open(out/'slices.png') as strip:
                for layer in np.asarray(strip)[:,:,3].reshape(160,strip.width,strip.width):
                    self.assertTrue(layer.any())
                    self.assertFalse(((layer>0)&(neighbors(layer>0)==0)).any())
            with Image.open(out/'spritesheet.png') as sheet:
                for key,item in atlas['frames'].items():
                    x,y,w,h=[item['frame'][k] for k in ('x','y','w','h')]
                    with Image.open(out/'frames'/(key+'.png')) as frame:
                        np.testing.assert_array_equal(frame,sheet.crop((x,y,x+w,y+h)))
            for name,n in [('walk_demo.gif',4),('turntable_360.gif',24)]:
                with Image.open(out/name) as gif:
                    self.assertEqual(gif.n_frames,n)

    def test_http(self):
        local=build_opener(ProxyHandler({})).open
        with tempfile.TemporaryDirectory() as tmp, make_server('127.0.0.1',0,tmp) as server:
            thread=threading.Thread(target=server.serve_forever)
            thread.start()
            base=f'http://127.0.0.1:{server.server_port}'
            try:
                with local(base) as r:
                    self.assertEqual(r.status,200)
                with local(Request(base+'/render?quality=retro&height=32&slices=16&sharpness=-0.5',data=fixture().getvalue())) as r:
                    job=json.load(r)['job']
                with self.assertRaises(HTTPError):
                    local(Request(base+'/render?quality=retro&slices=16&sharpness=9',data=fixture().getvalue()))
                for file in ('viewer.html','walk_demo.gif','assets.zip'):
                    with local(f'{base}/{job}/{file}') as r:
                        self.assertEqual(r.status,200)
                        data=r.read()
                        if file=='assets.zip':
                            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                                self.assertIn('turntable_360.gif',archive.namelist())
                with self.assertRaises(HTTPError):
                    local(Request(base+'/render',data=b'invalid'))
            finally:
                server.shutdown()
                thread.join()

