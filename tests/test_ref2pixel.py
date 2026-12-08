import base64
import io
import json
import tempfile
import threading
import unittest
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen, build_opener, ProxyHandler
from urllib.error import HTTPError
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from ref2pixel import scene, scene_depth
from ref2pixel.segment import segment, neighbors
from ref2pixel.cli import generate, main, settings
from ref2pixel.stack3d import _deband, _quantise, layers, render
from ref2pixel.sprite2d import blink, export, nearest_palette, oklab, pose, tone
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


def labeled_sheet(count, captions=True):
    image = Image.new('RGB', (count * 80, 100), 'white')
    draw = ImageDraw.Draw(image)
    for i in range(count):
        x = i * 80 + 22
        y, bottom = (20, 52) if count == 5 and i == 3 else (5, 80)
        draw.ellipse((x, y, x + 34, bottom), fill=(40 + i * 31, 110, 152))
        if captions:
            # Detached strokes under each drawing, including the short overhead view.
            draw.rectangle((x + 8, bottom + 5, x + 13, bottom + 10), fill='black')
            draw.rectangle((x + 17, bottom + 5, x + 23, bottom + 10), fill='black')
    data = io.BytesIO()
    image.save(data, 'JPEG', quality=97)
    data.seek(0)
    return data


def motion_views(height, long_legs):
    width = round(.64 * height)
    center = width // 2
    hem = round(height * (.57 if long_legs else .76))
    cuffs = hem + round((height - hem) * .52)
    views = {}
    for view in ('front', 'side', 'back'):
        image = Image.new('RGBA', (width, height))
        pen = ImageDraw.Draw(image)
        body = round(height * (.15 if view == 'side' else .21))
        feet = (center,) if view == 'side' else (center - body // 2, center + body // 2)
        for foot in feet:
            leg = max(2, round(height * .042))
            pen.rectangle((foot - leg, hem - 1, foot + leg, cuffs + 1), fill='#f1d5b9')
            toe = max(1, round(height * .024)) if view == 'side' else 1
            pen.polygon([(foot - leg, cuffs), (foot + leg, cuffs), (foot + leg, height - 2),
                         (foot + leg - 1, height - 1), (foot - leg - toe, height - 1),
                         (foot - leg - toe, height - 3)], fill='#c35821')
        chin = round(height * (.27 if long_legs else .43))
        pen.polygon([(center - body // 2, chin - 2), (center + body // 2, chin - 2),
                     (center + body, hem - 1), (center - body, hem - 1)], fill='#22689f')
        pen.ellipse((center - body, 0, center + body, chin), fill='#6ea06e')
        pen.rectangle((center - 2, chin // 2, center + 1, chin - 4), fill='#e9daa8')
        views[view] = image
    return views


def boot_mask(frame):
    red, green, blue, alpha = frame.astype(int).transpose(2, 0, 1)
    return (red > 115) & (red > 1.65 * green) & (green > 40) & (green > 1.6 * blue) & (alpha > 0)


def scene_fixture(size=(256, 144), format='PNG'):
    width, height = size
    y, x = np.indices((height, width))
    art = np.stack((28 + x * 60 / width + y * 55 / height,
                    50 + x * 70 / width + y * 75 / height,
                    90 + x * 80 / width + y * 30 / height), axis=-1)
    image = Image.fromarray(art.astype(np.uint8))
    pen = ImageDraw.Draw(image)
    pen.rectangle((width // 5, height // 3, width // 2, height * 2 // 3), fill='#785271')
    pen.polygon([(width // 6, height // 3), (width // 3, height // 6), (width * 5 // 9, height // 3)], fill='#492c57')
    pen.ellipse((width // 4, height // 2, width // 3, height * 3 // 5), fill='#ffb65b')
    pen.polygon([(width // 3, height - 1), (width * 3 // 5, height * 2 // 3),
                 (width * 4 // 5, height - 1)], fill='#436f64')
    data = io.BytesIO()
    image.save(data, format)
    data.seek(0)
    return data


class SceneTests(unittest.TestCase):
    def test_scene_2d_cli_aspect_preview_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source.png'
            source.write_bytes(scene_fixture().getvalue())
            out = root / 'scene'
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                result = main(['scene', str(source), '-o', str(out), '--mode', '2d',
                               '--colors', '32', '--depth-engine', 'heuristic', '--json'])
            self.assertEqual(result, 0)
            report = json.loads(stdout.getvalue())
            self.assertEqual((report['version'], report['width'], report['height'], report['colors']),
                             ('1.2.0', 320, 180, 32))
            self.assertIsNone(report['depth_engine_used'])
            self.assertGreaterEqual(report['seconds'], 0)
            self.assertEqual({p.name for p in out.iterdir()}, {'scene_2d.png', 'scene_2d_preview.png'})
            with Image.open(out / 'scene_2d.png') as pixels, Image.open(out / 'scene_2d_preview.png') as preview:
                self.assertEqual(pixels.size, (320, 180))
                self.assertLessEqual(len(pixels.getcolors(256)), 32)
                scale, remainder = divmod(preview.width, pixels.width)
                self.assertEqual(remainder, 0)
                self.assertGreater(scale, 1)
                np.testing.assert_array_equal(preview, pixels.resize(preview.size, Image.Resampling.NEAREST))
            for format, size, expected in [('JPEG', (160, 120), (128, 96)), ('WEBP', (96, 96), (128, 128))]:
                with self.subTest(format=format):
                    report = scene.generate(scene_fixture(size, format), root / format, mode='2d',
                                            width=128, depth_engine='heuristic')
                    self.assertEqual((report['width'], report['height']), expected)
            for options in ({'width': 641}, {'colors': 7}, {'sharpness': -1.1}, {'dither': 1.01}, {'depth': .19}):
                with self.subTest(options=options), self.assertRaises(ValueError):
                    scene.generate(scene_fixture(), out, mode='2d', depth_engine='heuristic', **options)

    def test_scene_input_budget_is_checked_before_loading(self):
        with patch.object(scene, 'MAX_INPUT_PIXELS', 32):
            with self.assertRaisesRegex(ValueError, 'resize the source image'):
                scene._scene_image(scene_fixture())

    def test_scene_dither_and_sharpness(self):
        ramp = np.broadcast_to(np.arange(256, dtype=np.uint8), (40, 256))
        gray = Image.fromarray(ramp).convert('RGB')
        plain = np.asarray(scene.pixel_scene(gray, 24, 0, 0))
        dither = np.asarray(scene.pixel_scene(gray, 24, 0, .25))
        changed = np.any(plain != dither, axis=2)
        self.assertGreater(changed.sum(), 0)
        self.assertLess(changed.mean(), .15)
        self.assertFalse(np.array_equal(changed[0], changed[1]))
        np.testing.assert_array_equal(changed[:-4], changed[4:])
        self.assertLessEqual(len(np.unique(dither.reshape(-1, 3), axis=0)), 24)

        stripe = Image.fromarray(np.where((ramp // 6) % 2, 160, 85).astype(np.uint8)).convert('RGB')
        soft = np.asarray(scene.pixel_scene(stripe, 32, -1, 0), dtype=int)
        hard = np.asarray(scene.pixel_scene(stripe, 32, 2, 0), dtype=int)
        self.assertLess(np.abs(np.diff(soft, axis=1)).mean(), np.abs(np.diff(hard, axis=1)).mean())

    def test_scene_relief_is_closed_with_lit_sides(self):
        depth = np.zeros((64, 96), dtype=np.uint8)
        depth[15:46, 24:61] = 255
        depth[37:, 65:96] = 150
        rgb = np.full((64, 96, 3), (80, 140, 200), dtype=np.uint8)
        rgb[depth == 255] = (230, 96, 55)
        relief = scene.Relief(Image.fromarray(rgb), depth, 1.5)
        flat = scene.Relief(Image.fromarray(rgb), np.zeros_like(depth), 1.5)
        size = (180, 140)
        angles = np.deg2rad([(0, 0), (-32, 10), (32, 10), (-29, 37)])
        scale = relief.frame(size, angles)
        for yaw, pitch in angles:
            with self.subTest(yaw=yaw, pitch=pitch):
                frame = relief.render(yaw, pitch, size, scale)
                alpha = ImageOps.expand(frame.getchannel('A'), border=1, fill=0)
                ImageDraw.floodfill(alpha, (0, 0), 128)
                self.assertFalse(np.any(np.asarray(alpha) == 0))
                self.assertGreater(np.count_nonzero(np.asarray(alpha) == 255), 2_000)
                if yaw:
                    tilted = np.asarray(frame)
                    base = np.asarray(flat.render(yaw, pitch, size, scale))
                    self.assertFalse(np.array_equal(tilted, base))
                    side_ink = (tilted[..., 0] > 140) & (tilted[..., 0] < 230) & (tilted[..., 2] < 60)
                    self.assertGreater(side_ink.sum(), 80)

        ramp = np.rint((np.arange(64) // 2) * 255 / scene.LEVELS).astype(np.uint8)
        slope = scene.Relief(Image.new('RGB', (96, 64), (168, 173, 178)),
                             np.broadcast_to(ramp[:, None], depth.shape), 1.5)
        angle = (0, np.deg2rad(37))
        frame = np.asarray(slope.render(*angle, size, slope.frame(size, [angle])))
        interior = frame[48:92, 55:125]
        self.assertTrue((interior[..., 3] == 255).all())
        self.assertGreater(np.count_nonzero(interior[..., 0] < 168), 5)
        self.assertGreaterEqual(interior[..., 0].min(), 165)

    def test_scene_layer_padding_and_offline_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            report = scene.generate(scene_fixture(), out, width=128, depth_engine='heuristic')
            self.assertEqual(report['depth_engine_used'], 'heuristic')
            with Image.open(out / 'depth_map.png') as depth:
                values = np.asarray(depth)
                self.assertEqual(depth.mode, 'L')
                self.assertEqual((values.min(), values.max()), (0, 255))
                self.assertGreater(values[-12:].mean() - values[:12].mean(), 80)
            paths = sorted((out / 'parallax_layers').glob('*.png'))
            self.assertEqual([path.name for path in paths], [f'layer_{i}.png' for i in range(4)])
            composited = Image.new('RGBA', (128, 72))
            coverage = np.zeros((72, 128), dtype=int)
            for path in paths:
                with Image.open(path) as layer:
                    self.assertEqual((layer.mode, layer.size), ('RGBA', (128, 72)))
                    alpha = np.asarray(layer.getchannel('A'))
                    self.assertEqual(set(np.unique(alpha)), {0, 255})
                    coverage += alpha > 0
                    composited.alpha_composite(layer)
            self.assertGreater((coverage > 1).sum(), 100)
            self.assertTrue(coverage.all())
            with Image.open(out / 'scene_2d.png') as pixels:
                np.testing.assert_array_equal(composited.convert('RGB'), pixels)
            with Image.open(out / 'scene_3d_orbit.gif') as orbit, Image.open(out / 'scene_3d_preview.png') as preview:
                self.assertEqual((orbit.n_frames, orbit.info['loop']), (24, 0))
                self.assertGreater(preview.width, 2 * orbit.width)
                self.assertGreater(preview.height, 2 * orbit.height)
            viewer = (out / 'scene_viewer.html').read_text(encoding='utf8')
            self.assertNotRegex(viewer, r'https?://|__SCENE_DATA__')
            for token in ('3D Voxel', '2.5D Parallax', 'getContext(\'webgl\'', 'id="depth"', 'id="zoom"'):
                self.assertIn(token, viewer)
            embedded, _ = json.JSONDecoder().raw_decode(viewer.split('const scene = ', 1)[1])
            for uri, path in zip([embedded['pixels'], embedded['depth'], *embedded['layers']],
                                 [out / 'scene_2d.png', out / 'depth_map.png', *paths]):
                prefix, data = uri.split(',', 1)
                self.assertEqual(prefix, 'data:image/png;base64')
                self.assertEqual(base64.b64decode(data), path.read_bytes())

    def test_orbit_export_can_be_skipped_or_drafted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            still = scene.generate(scene_fixture(), root / 'still', mode='3d', width=128,
                                  depth_engine='heuristic', orbit_frames=0)
            self.assertEqual(still['orbit_frames'], 0)
            self.assertNotIn('scene_3d_orbit.gif', still['exports'])
            self.assertFalse((root / 'still' / 'scene_3d_orbit.gif').exists())
            self.assertTrue((root / 'still' / 'scene_viewer.html').exists())
            scene.generate(scene_fixture(), root / 'draft', mode='3d', width=128,
                           depth_engine='heuristic', orbit_frames=12)
            with Image.open(root / 'draft' / 'scene_3d_orbit.gif') as gif:
                self.assertEqual((gif.n_frames, gif.info['duration']), (12, 160))
            with self.assertRaisesRegex(ValueError, 'orbit frames'):
                scene.generate(scene_fixture(), root, orbit_frames=1)

    def test_transparent_scene_angles_match_contact_sheet_without_holes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = scene.generate(scene_fixture(), root, mode='3d', width=128, depth_engine='heuristic')
            self.assertTrue(set(scene.VIEW_EXPORTS).issubset(report['exports']))
            self.assertNotIn('scene_2d.png', report['exports'])
            with Image.open(root / 'scene_3d_preview.png') as sheet:
                for i, name in enumerate(scene.VIEW_EXPORTS):
                    with Image.open(root / name) as png:
                        self.assertEqual(png.mode, 'RGBA')
                        self.assertEqual(set(np.unique(np.asarray(png.getchannel('A')))), {0, 255})
                        mask = ImageOps.expand(png.getchannel('A'), border=1)
                        ImageDraw.floodfill(mask, (0, 0), 128)
                        self.assertFalse((np.asarray(mask) == 0).any())
                        w, h = png.size
                        x, y = i % 2 * (w + 6), i // 2 * (h + 29)
                        flat = Image.new('RGB', png.size, scene.STAGE)
                        flat.paste(png, mask=png.getchannel('A'))
                        np.testing.assert_array_equal(flat, sheet.crop((x, y, x + w, y + h)))
            html = (root / 'scene_viewer.html').read_text(encoding='utf8')
            self.assertIn('id="snapshot"', html)
            self.assertIn('id="angle"', html)
            self.assertIn('value="perspective"', html)

    def test_scene_external_16_bit_depth_in_3d_mode(self):
        with tempfile.TemporaryDirectory() as tmp, patch('ref2pixel.scene_depth.ai_depth') as ai:
            out = Path(tmp) / 'model'
            near = np.tile(np.arange(128, dtype=np.uint16) * 500, (72, 1))
            supplied = out.parent / 'external.png'
            Image.fromarray(near).save(supplied)
            report = scene.generate(scene_fixture(), out, width=128, mode='3d',
                                    depth_engine='heuristic', depth_map=supplied)
            ai.assert_not_called()
            self.assertEqual(report['depth_engine_used'], 'external')
            self.assertFalse((out / 'scene_2d.png').exists())
            self.assertFalse((out / 'scene_2d_preview.png').exists())
            self.assertTrue((out / 'scene_viewer.html').exists())
            with Image.open(out / 'depth_map.png') as depth:
                image = np.asarray(depth)
                self.assertGreater(image[:, -10:].mean() - image[:, :10].mean(), 200)
                self.assertGreater(len(np.unique(image)), 100)

    def test_scene_auto_fallback_and_explicit_ai_error(self):
        with tempfile.TemporaryDirectory() as tmp, patch('ref2pixel.scene_depth.ai_depth',
                side_effect=scene_depth.DepthUnavailable('offline test')):
            root = Path(tmp)
            automatic = scene.generate(scene_fixture(), root / 'auto', mode='3d', width=128)
            self.assertEqual(automatic['depth_engine_used'], 'heuristic')
            self.assertEqual(automatic['depth_engine_message'], 'offline test')
            source = root / 'source.png'
            source.write_bytes(scene_fixture().getvalue())
            error = io.StringIO()
            with redirect_stderr(error):
                code = main(['scene', str(source), '-o', str(root / 'ai'), '--width', '128', '--depth-engine', 'ai'])
            self.assertEqual(code, 1)
            self.assertIn('offline test', error.getvalue())
            self.assertFalse((root / 'ai').exists())

    def test_scene_http(self):
        local = build_opener(ProxyHandler({})).open
        fixture = scene_fixture().getvalue()
        with tempfile.TemporaryDirectory() as tmp, make_server('127.0.0.1', 0, tmp) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            base = f'http://127.0.0.1:{server.server_port}'
            try:
                with local(base) as response:
                    html = response.read().decode('utf8')
                    for token in ('character-tab', 'scene-tab', 'scene-width', 'scene-engine', '/render-scene'):
                        self.assertIn(token, html)
                url = base + '/render-scene?width=128&colors=24&sharpness=-0.2&dither=0.4&depth=1.4&depth_engine=heuristic'
                with local(Request(url, data=fixture)) as response:
                    report = json.load(response)
                self.assertEqual((report['version'], report['width'], report['height'], report['depth_engine_used']),
                                 ('1.2.0', 128, 72, 'heuristic'))
                self.assertEqual((report['sharpness'], report['dither'], report['depth']), (-.2, .4, 1.4))
                mime_types = {'scene_2d_preview.png': 'image/png', 'scene_3d_orbit.gif': 'image/gif',
                              'scene_viewer.html': 'text/html', 'assets.zip': 'application/zip'}
                for file, mime in mime_types.items():
                    with local(base + '/' + report['job'] + '/' + file) as response:
                        self.assertEqual(response.headers.get_content_type(), mime)
                        data = response.read()
                    if file == 'assets.zip':
                        with zipfile.ZipFile(io.BytesIO(data)) as archive:
                            self.assertIsNone(archive.testzip())
                            self.assertEqual(set(archive.namelist()), set(mime_types) - {'assets.zip'} |
                                             {'scene_2d.png', 'depth_map.png', 'scene_3d_preview.png'} |
                                             set(scene.VIEW_EXPORTS) |
                                             {f'parallax_layers/layer_{i}.png' for i in range(4)})
                for query, upload in [('&width=99', fixture), ('&depth=nan', fixture), ('', b'invalid')]:
                    with self.assertRaises(HTTPError) as error:
                        local(Request(base + '/render-scene?depth_engine=heuristic' + query, data=upload))
                    self.assertEqual(error.exception.code, 400)
                self.assertEqual(len(list(Path(tmp).iterdir())), 1)
            finally:
                server.shutdown()
                thread.join()


class PipelineTests(unittest.TestCase):
    def test_presets_and_overrides(self):
        for quality, expected in [('retro',(48,96,36)),('fine',(64,144,64)),('master',(80,168,64)),
                                  ('hd',(120,192,80)),('ultra',(160,240,96))]:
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

    def test_auto_views_and_detached_captions(self):
        for order in [('front', 'side', 'back'), ('front', 'left', 'right', 'back'),
                      ('front', 'left', 'right', 'top', 'back')]:
            with self.subTest(order=order):
                views = segment(labeled_sheet(len(order)))
                clean = segment(labeled_sheet(len(order), captions=False))
                self.assertEqual(tuple(views), order)
                for key in order:
                    np.testing.assert_array_equal(np.asarray(views[key])[..., 3],
                                                  np.asarray(clean[key])[..., 3])
                explicit = segment(labeled_sheet(len(order)), ', '.join(reversed(order)))
                self.assertEqual(tuple(explicit), order[::-1])
                np.testing.assert_array_equal(views['front'], explicit['back'])

    def test_smooth_surface_seam_and_facial_ink(self):
        height, width = 96, 88
        y, x = np.indices((height, width))
        refs = {}
        for key, color, highlight in [('front', (50, 178, 219), 21), ('side', (24, 148, 190), 17),
                                      ('back', (69, 196, 232), 34)]:
            art = np.empty((height, width, 4), dtype=np.uint8)
            sheen = 26 * np.exp(-((x - highlight) ** 2 + (y - 42) ** 2) / 180)
            art[..., :3] = np.clip(np.array(color) + sheen[..., None], 0, 255)
            art[..., 3] = (((x - 43.5) / 43) ** 2 + ((y - 47.5) / 47) ** 2 <= 1) * 255
            refs[key] = Image.fromarray(art)
        vol = layers(refs, 96, 1, .65, sharpness=0)
        ring = vol[48]
        # Follow the perimeter in angular order, including every view boundary.
        center = (len(ring) - 1) / 2
        coords = []
        for angle in np.linspace(0, 2 * np.pi, 360, endpoint=False):
            radii = np.arange(0, center, .25)
            zs = np.rint(center + np.cos(angle) * radii).astype(int)
            xs = np.rint(center + np.sin(angle) * radii).astype(int)
            solid = ring[zs, xs, 3] > 0
            coords.append(ring[zs[solid][-1], xs[solid][-1], :3])
        edge = np.abs(np.diff(np.array(coords + coords[:1], dtype=int), axis=0)).max(axis=1)
        self.assertLessEqual(edge.max(), 12)
        self.assertLessEqual(np.percentile(edge, 95), 6)

        ImageDraw.Draw(refs['front']).ellipse((27, 38, 35, 52), fill=(255, 0, 120, 255))
        ImageDraw.Draw(refs['front']).ellipse((52, 38, 60, 52), fill=(255, 0, 120, 255))
        vol = layers(refs, 96, 1, .65, sharpness=0)
        for angle, expected in [(0, True), (np.pi / 2, False), (-np.pi / 2, False)]:
            image = np.asarray(render(vol, angle)).astype(int)
            ink = (image[..., 0] > 170) & (image[..., 1] < 70)
            self.assertEqual(bool(ink.any()), expected)

    def test_distinct_profiles_in_stack_and_sprite_atlas(self):
        refs = {name: Image.new('RGBA', (40, 72), color)
                for name, color in [('front', 'yellow'), ('left', 'red'), ('right', 'blue'), ('back', 'lime')]}
        mid = layers(refs, 72, 1, .65)[36]
        side_pixels = mid[len(mid) // 2]
        visible = side_pixels[side_pixels[:, 3] > 0]
        self.assertEqual(visible[0, :3].argmax(), 0)
        self.assertEqual(visible[-1, :3].argmax(), 2)
        with tempfile.TemporaryDirectory() as tmp:
            generate(labeled_sheet(4), tmp, mode='2d')
            medians = []
            for key in ('left', 'right'):
                with Image.open(Path(tmp) / 'frames' / f'side_{key}_walk_0.png') as frame:
                    art = np.asarray(frame)
                    medians.append(np.median(art[art[..., 3] > 0, 0]))
            self.assertGreater(medians[1] - medians[0], 20)

    def test_top_footprint_and_exposed_color(self):
        refs = {'front': Image.new('RGBA', (45, 112), '#45748c'),
                'back': Image.new('RGBA', (45, 112), '#45748c'),
                'left': Image.new('RGBA', (16, 112), '#45748c'),
                'right': Image.new('RGBA', (16, 112), '#45748c')}
        top = Image.new('RGBA', (45, 56))
        ImageDraw.Draw(top).polygon([(0, 17), (15, 0), (34, 0), (44, 13), (44, 44),
                                     (44, 55), (24, 55), (0, 28)], fill='#42eb27')
        with_top = layers(dict(refs, top=top), 112, 1, .65)
        without_top = layers(refs, 112, 1, .65)
        narrow_top = layers(dict(refs, top=top.resize((45, 15))), 112, 1, .65)
        body, fallback, narrow = [vol[50, ..., 3] > 0 for vol in (with_top, without_top, narrow_top)]
        self.assertGreater(body.any(axis=1).sum(), fallback.any(axis=1).sum() * 1.2)
        self.assertLess(narrow.any(axis=1).sum(), fallback.any(axis=1).sum())
        self.assertGreater(np.count_nonzero(body != body[:, ::-1]), 40)
        # Project the topmost voxel at every occupied x,z, as top_view.png does.
        height = len(with_top) - 1 - (with_top[::-1, ..., 3] > 0).argmax(axis=0)
        z, x = np.indices(height.shape)
        overhead = with_top[height, z, x].astype(int)
        self.assertGreater(np.count_nonzero(overhead[..., 1] - overhead[..., 2] > 55), 100)
        self.assertFalse((without_top[..., 1] > without_top[..., 2]).any())
        three = layers({k: refs[k] for k in ('front', 'back')} | {'side': refs['left']}, 112, 1, .65)
        # The three-view depth floor lifts broad sections above the 16px profile.
        self.assertGreater(three[50, ..., 3].any(axis=1).sum(), 30)

    def test_crown_ink_stays_out_of_stack_fill(self):
        for count in (120, 160):
            standing = Image.new('RGBA', (56, count), (142, 202, 173, 255))
            ImageDraw.Draw(standing).rectangle((0, 0, 55, 1), fill=(8, 10, 12, 255))
            refs = dict.fromkeys(('front', 'side', 'back'), standing)
            with self.subTest(count=count, views=3):
                volume = layers(refs, count, 1, .65, sharpness=0)
                w = volume.shape[1]
                # Check the solid cap and the next slice, which a pitched
                # sprite stack can expose even under the top projection.
                top = volume[-2:, w // 3:2 * w // 3, w // 3:2 * w // 3]
                self.assertTrue((top[..., 3] == 255).all())
                self.assertGreaterEqual(top[..., 1].min(), 198)

            with self.subTest(count=count, views=5):
                # Deliberate ink in the overhead art must remain visible.
                # Transparent black gutter RGB must never become crown paint.
                overhead = Image.new('RGBA', (56, 56), (0, 0, 0, 0))
                ImageDraw.Draw(overhead).rectangle((0, 0, 27, 55), fill=(5, 8, 12, 255))
                refs = dict.fromkeys(('front', 'left', 'right', 'back'), standing)
                volume = layers(dict(refs, top=overhead), count, 1, .65, sharpness=0)
                w = volume.shape[1]
                sampled = volume[-1, w // 2, [w // 3, 2 * w // 3]]
                np.testing.assert_array_equal(sampled[:, 3], [255, 255])
                self.assertLess(sampled[0, :3].max(), 55)
                self.assertGreaterEqual(sampled[1, 1], 198)

        # Dark pigment shared by the views has no lighter donor on the crown.
        black = Image.new('RGBA', (48, 120), (7, 9, 11, 255))
        volume = layers(dict.fromkeys(('front', 'side', 'back'), black), 120, 1, .65, sharpness=0)
        self.assertLess(volume[-1, ..., :3].max(), 20)

    def test_independent_leg_sections_and_walk_frames(self):
        front = Image.new('RGBA', (66, 96))
        draw = ImageDraw.Draw(front)
        draw.rectangle((9, 3, 56, 65), fill='#538a87')
        for x in (13, 39):
            draw.rectangle((x, 66, x + 12, 86), fill='#f6dab8')
            draw.rectangle((x - 1, 83, x + 13, 93), fill='#674221')
        side = Image.new('RGBA', (66, 96))
        draw = ImageDraw.Draw(side)
        draw.rectangle((20, 3, 45, 65), fill='#538a87')
        draw.rectangle((24, 66, 41, 86), fill='#f6dab8')
        draw.rectangle((21, 83, 44, 93), fill='#674221')
        refs = {'front': front, 'back': front, 'side': side}
        volume = layers(refs, 96, 1, .65)
        for level, expected_depth in [(5, 24), (15, 18)]:
            mask = volume[level, ..., 3] > 0
            columns = np.flatnonzero(mask.any(axis=0))
            legs = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
            self.assertEqual(len(legs), 2)
            for leg in legs:
                depth = mask[:, leg].sum(axis=0)
                self.assertGreaterEqual(depth.max(), expected_depth - 2)
                np.testing.assert_array_equal(depth, depth[::-1])
                self.assertGreater(depth[len(depth) // 2], depth[0])
            np.testing.assert_array_equal(mask[:, legs[0]], mask[:, legs[1]])
        for phase in range(4):
            alpha = np.asarray(pose(front, phase))[..., 3] > 0
            for row in alpha[72:87]:
                xs = np.flatnonzero(row)
                self.assertEqual(np.count_nonzero(np.diff(xs) > 1), 1)
            self.assertFalse((alpha & (neighbors(alpha) == 0)).any())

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
        ink=np.array([18,20,28],dtype=int)

        def interior_ink(img):
            is_bg=(np.abs(img-bg).sum(2)<=3)
            solid=~is_bg
            is_ink=(np.abs(img-ink).sum(2)<=3)
            pad=np.pad(solid,3,constant_values=False)
            near_bg=np.zeros_like(solid)
            for dy in range(7):
                for dx in range(7):
                    near_bg|=~pad[dy:dy+solid.shape[0],dx:dx+solid.shape[1]]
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

    def test_side_stride_spreads_two_feet_and_swaps_the_foreground_leg(self):
        for height in (32, 48, 64, 80, 120, 160):
            for long_legs in (False, True):
                with self.subTest(height=height, long_legs=long_legs), tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp)
                    views = motion_views(height, long_legs)
                    export(views, out, height, 32, sharpness=0)
                    frames = out / 'frames'
                    walk = [np.asarray(Image.open(frames / f'side_left_walk_{i}.png')) for i in range(4)]
                    stand = np.asarray(views['side'])
                    spans = [np.ptp(np.where(boot_mask(frame))[1]) for frame in [*walk, stand]]
                    self.assertGreaterEqual(min(spans[0], spans[2]) - max(spans[1], spans[3], spans[4]),
                                            max(2, round(.06 * height)))
                    for i in (0, 2):
                        shoes = boot_mask(walk[i])
                        x = np.flatnonzero(shoes.any(axis=0))
                        feet = np.split(x, np.flatnonzero(np.diff(x) > 1) + 1)
                        self.assertEqual(len(feet), 2)
                        brightness = [np.median(walk[i][:, foot, 0][shoes[:, foot]]) for foot in feet]
                        self.assertGreater((brightness[0] - brightness[1]) * (1 if i == 0 else -1), 10)
                    for i, frame in enumerate(walk):
                        with Image.open(frames / f'side_right_walk_{i}.png') as mirrored:
                            np.testing.assert_array_equal(mirrored, frame[:, ::-1])
                        self.assertLess(np.where(walk[i | 1][..., 3])[0].min(),
                                        np.where(walk[i & ~1][..., 3])[0].min())
                        solid = frame[..., 3] > 0
                        self.assertFalse((solid & (neighbors(solid) == 0)).any())

    def test_back_step_lifts_alternate_feet_and_keeps_the_support_sole_down(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            export(motion_views(80, True), out, 80, 32, sharpness=0)
            soles = []
            for i in range(4):
                with Image.open(out / 'frames' / f'back_walk_{i}.png') as frame:
                    left, right = np.array_split(boot_mask(np.asarray(frame)), 2, axis=1)
                    soles.append([np.where(half)[0].max() for half in (left, right)])
            self.assertGreater(soles[0][1] - soles[0][0], 4)
            self.assertGreater(soles[2][0] - soles[2][1], 4)
            self.assertEqual(soles[0][1], soles[1][1])
            self.assertEqual(soles[2][0], soles[3][0])
            self.assertEqual(soles[1][1], soles[3][0])

    def test_sitting_translates_upper_body_and_projects_both_boots(self):
        for height in (32, 48, 64, 80, 120, 160):
            for long_legs in (False, True):
                with self.subTest(height=height, long_legs=long_legs):
                    art = motion_views(height, long_legs)['front']
                    padded = ImageOps.expand(art, border=(4, 3, 4, 5))
                    standing = np.asarray(padded)
                    upper = 3 + round(height * (.42 if long_legs else .64))
                    standing_legs = boot_mask(standing)
                    drops = []
                    soles = []
                    for i in range(2):
                        sitting = np.asarray(pose(padded, i, sitting=True))
                        ys = np.where(sitting[..., 3])[0]
                        drop = ys.min() - 3
                        drops.append(drop)
                        self.assertGreaterEqual(drop, round(.09 * height))
                        self.assertGreater(ys.mean() - np.where(standing[..., 3])[0].mean(), .045 * height)
                        np.testing.assert_array_equal(sitting[drop:drop + upper], standing[:upper])
                        boots = boot_mask(sitting)
                        self.assertGreater(np.ptp(np.where(boots)[1]), np.ptp(np.where(standing_legs)[1]))
                        self.assertLess(np.ptp(np.where(boots)[0]), np.ptp(np.where(standing_legs)[0]))
                        soles.append(boots)
                    self.assertEqual(drops[0] - drops[1], 1)
                    self.assertFalse(np.array_equal(*soles))
                    for half in np.array_split(soles[0], 2, axis=1):
                        self.assertEqual(np.where(half)[0].max(), np.where(soles[0])[0].max())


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

    def test_palette_batches_and_deband_match_reference_math(self):
        rng = np.random.default_rng(618)
        pixels = rng.integers(0, 256, (8303, 3), dtype=np.uint8)
        centers = oklab(pixels[:73])
        lab = oklab(pixels)
        np.testing.assert_array_equal(nearest_palette(pixels, centers),
                                      ((lab[:, None] - centers) ** 2).sum(2).argmin(1))
        self.assertEqual(nearest_palette(pixels[:0], centers).size, 0)

        art = rng.integers(0, 256, (44, 69, 4), dtype=np.uint8)
        art[..., 3] = np.where(art[..., 3] > 64, 255, 0)
        solid = art[..., 3] > 0
        inside = (solid[1:-1, 1:-1] & solid[:-2, 1:-1] & solid[2:, 1:-1]
                  & solid[1:-1, :-2] & solid[1:-1, 2:])
        expected = art.copy()
        median = np.median(np.stack((art[:-2, 1:-1, :3], art[1:-1, 1:-1, :3],
                                    art[2:, 1:-1, :3])), axis=0)
        expected[1:-1, 1:-1, :3][inside] = median[inside]
        np.testing.assert_array_equal(_deband(Image.fromarray(art)), expected)

    def test_web_export_modes_and_invalid_image_message(self):
        local = build_opener(ProxyHandler({})).open
        with tempfile.TemporaryDirectory() as tmp, make_server('127.0.0.1', 0, tmp) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            base = f'http://127.0.0.1:{server.server_port}'
            try:
                with local(Request(base + '/render?mode=2d&quality=retro', data=fixture().getvalue())) as response:
                    report = json.load(response)
                    self.assertEqual(report['available'], ['assets.zip', 'spritesheet.png', 'walk_demo.gif'])
                with local(Request(base + '/render-scene?mode=3d&width=128&depth_engine=heuristic',
                                   data=scene_fixture().getvalue())) as response:
                    report = json.load(response)
                self.assertNotIn('scene_2d.png', report['available'])
                for name in scene.VIEW_EXPORTS:
                    self.assertIn(name, report['available'])
                    with local(f"{base}/{report['job']}/{name}") as response:
                        self.assertEqual(response.headers.get_content_type(), 'image/png')
                with self.assertRaises(HTTPError) as bad:
                    local(Request(base + '/render-scene', data=b'not an image'))
                with bad.exception as response:
                    self.assertEqual(response.code, 400)
                    self.assertIn(b'Try a PNG, JPEG, or WebP', response.read())
            finally:
                server.shutdown()
                thread.join()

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

    def test_high_resolution_cli_and_palette_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source.jpg'
            source.write_bytes(labeled_sheet(5).getvalue())
            for quality, height, mode in [('hd', 120, '2d'), ('ultra', 160, 'all')]:
                output = root / quality
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    self.assertEqual(main(['run', str(source), '-o', str(output),
                                           '--quality', quality, '--mode', mode, '--json']), 0)
                report = json.loads(stdout.getvalue())
                self.assertEqual(report['version'], '1.1.0')
                self.assertEqual(report['sprite_height'], height)
                self.assertEqual(report['views'], ['front', 'left', 'right', 'top', 'back'])
                with Image.open(output / 'frames' / 'front_idle_0.png') as frame:
                    self.assertEqual(frame.height, height + 8)
                    self.assertEqual(frame.getbbox()[3] - frame.getbbox()[1], height + 2)
                if mode == 'all':
                    with Image.open(output / 'slices.png') as strip:
                        self.assertEqual(strip.height, 240 * strip.width)
                    self.assertEqual(report['empty_layers'], 0)
            for flag, val in [('--sprite-height', '161'), ('--slices', '241')]:
                with self.subTest(flag=flag), self.assertRaises(ValueError):
                    generate(fixture(), root, **{flag[2:].replace('-', '_'): int(val)})

            first = root / 'few'
            second = root / 'many'
            for output, palette in [(first, 4), (second, 32)]:
                generate(fixture(), output, mode='3d', slices=32, colors=palette)
            with Image.open(first / 'slices.png') as few, Image.open(second / 'slices.png') as many:
                np.testing.assert_array_equal(np.asarray(few)[..., 3], np.asarray(many)[..., 3])
                self.assertNotEqual(few.tobytes(), many.tobytes())
            ramp = Image.new('RGBA', (8, 1))
            ramp.putdata([(i * 31, i * 19, 12, 255) for i in range(8)])
            quantised = _quantise({'front': ramp}, colors=4, sharpness=0)['front']
            self.assertLessEqual(len(np.unique(np.asarray(quantised).reshape(-1, 4), axis=0)), 3)

    def test_http(self):
        local=build_opener(ProxyHandler({})).open
        with tempfile.TemporaryDirectory() as tmp, make_server('127.0.0.1',0,tmp) as server:
            thread=threading.Thread(target=server.serve_forever)
            thread.start()
            base=f'http://127.0.0.1:{server.server_port}'
            try:
                with local(base) as r:
                    self.assertEqual(r.status,200)
                    html = r.read().decode('utf8')
                    for token in ('<option>hd</option>', '<option>ultra</option>', 'max="160"',
                                  'max="240"', 'id="order"'):
                        self.assertIn(token, html)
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
                for quality, height, count in [('hd', 120, 192), ('ultra', 160, 240)]:
                    params = 'quality=' + quality
                    if quality == 'ultra':
                        params += '&height=160&slices=240&order=front,left,right,top,back'
                    with local(Request(base + '/render?' + params,
                                       data=labeled_sheet(5).getvalue())) as response:
                        high_res = Path(tmp) / json.load(response)['job']
                    with Image.open(high_res / 'frames' / 'front_idle_0.png') as front:
                        self.assertEqual(front.height, height + 8)
                    with Image.open(high_res / 'slices.png') as strip:
                        self.assertEqual(strip.height, count * strip.width)
                with self.assertRaises(HTTPError) as error:
                    local(Request(base + '/render?slices=241', data=fixture().getvalue()))
                self.assertEqual(error.exception.code, 400)
            finally:
                server.shutdown()
                thread.join()

