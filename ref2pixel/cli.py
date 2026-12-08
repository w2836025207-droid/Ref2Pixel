import argparse
import json
import sys
import time
from pathlib import Path
from PIL import Image
from . import scene, segment, sprite2d, stack3d


PRESETS = {'retro': (48, 96, 36), 'fine': (64, 144, 64), 'master': (80, 168, 64),
           'hd': (120, 192, 80), 'ultra': (160, 240, 96)}


def settings(quality, height=None, layers=None, colors=None):
    if quality not in PRESETS:
        raise ValueError("unknown quality preset")
    return tuple(default if override is None else override for default, override in
                 zip(PRESETS[quality], (height, layers, colors)))


def generate(source,out,mode='all',sprite_height=None,slices=None,colors=None,
             order='auto',roundness=1.,bevel=.65,quality='fine',
             sharpness=0.5):
    start=time.perf_counter()
    sprite_height,slices,colors=settings(quality,sprite_height,slices,colors)
    if mode not in ('2d','3d','all'):
        raise ValueError('mode must be 2d, 3d, or all')
    if not (32<=sprite_height<=160 and 8<=slices<=240 and 4<=colors<=256):
        raise ValueError('height 32..160, slices 8..240, colors 4..256 required')
    if not (0<=roundness<=1 and 0<=bevel<=1):
        raise ValueError('round and bevel must be in [0,1]')
    if not -1.0<=sharpness<=2.0:
        raise ValueError('sharpness must be in [-1,2]')
    views=segment.segment(source,order)
    if any(v.width/v.height>2 for name,v in views.items() if name!='top'):
        raise ValueError('each character must fit a standing portrait')
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    report={'output':str(out),'mode':mode,'quality':quality,'sprite_height':sprite_height,
            'colors':colors,'sharpness':sharpness,'version':stack3d.VERSION,'views':list(views)}
    if mode!='3d':
        sprite2d.export(views,out,sprite_height,colors,sharpness)
        report['frames']=16
    if mode!='2d':
        report.update(stack3d.export(views,out,slices,roundness,bevel,sharpness,colors=colors))
    report['seconds']=round(time.perf_counter()-start,3)
    return report


def main(argv=None):
    parser=argparse.ArgumentParser(prog='ref2pixel')
    cmds=parser.add_subparsers(dest='command',required=True)
    run=cmds.add_parser('run')
    run.add_argument('source')
    run.add_argument('-o','--out',required=True)
    run.add_argument('--mode',choices=['all','2d','3d'],default='all')
    run.add_argument('--quality',choices=PRESETS,default='fine')
    for key in ('sprite-height','slices','colors'):
        run.add_argument('--'+key,type=int)
    run.add_argument('--order',default='auto',
                     help='auto or a comma-separated order for 3, 4, or 5 views')
    run.add_argument('--round',dest='roundness',type=float,default=1)
    run.add_argument('--bevel',type=float,default=.65)
    run.add_argument('--sharpness',type=float,default=.5)
    run.add_argument('--json',action='store_true')
    scene_cmd = cmds.add_parser('scene', help='convert a single image to a pixel scene and 3D relief')
    scene_cmd.add_argument('source')
    scene_cmd.add_argument('-o', '--out', required=True)
    scene_cmd.add_argument('--mode', choices=('all', '2d', '3d'), default='all')
    scene_cmd.add_argument('--width', type=int, default=320, help='native width in pixels (128..640)')
    scene_cmd.add_argument('--colors', type=int, default=64, help='palette size (8..256)')
    scene_cmd.add_argument('--sharpness', type=float, default=.5, help='soften or sharpen (-1..2)')
    scene_cmd.add_argument('--dither', type=float, default=.25, help='ordered dither strength (0..1)')
    scene_cmd.add_argument('--depth', type=float, default=1., help='relief extrusion strength (0.2..2.5)')
    scene_cmd.add_argument('--depth-engine', choices=('auto', 'ai', 'heuristic'), default='auto')
    scene_cmd.add_argument('--orbit-frames', type=int, choices=scene.ORBIT_FRAMES, default=24,
                           help='GIF frames: 12 draft, 24 standard, 48 smooth, or 0 to skip')
    scene_cmd.add_argument('--depth-map', help='external grayscale depth image, with white closest')
    scene_cmd.add_argument('--json', action='store_true')
    serve=cmds.add_parser('serve')
    serve.add_argument('--host',default='127.0.0.1')
    serve.add_argument('--port',type=int,default=8765)
    options=vars(parser.parse_args(argv))
    command = options.pop('command')
    if command=='serve':
        from .webui import serve_app
        serve_app(**options)
        return 0
    machine=options.pop('json')
    try:
        result = scene.generate(**options) if command == 'scene' else generate(**options)
    except (ValueError, OSError, Image.DecompressionBombError) as error:
        print(str(error),file=sys.stderr)
        return 1
    if not machine and result.get('depth_engine_message'):
        print(f"Using heuristic depth ({result['depth_engine_message']})", file=sys.stderr)
    print(json.dumps(result,ensure_ascii=True) if machine else f"Saved {result['output']} in {result['seconds']} s")
    return 0

