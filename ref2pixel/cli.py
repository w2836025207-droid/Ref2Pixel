import argparse
import json
import sys
import time
from pathlib import Path
from . import segment, sprite2d, stack3d


PRESETS = {'retro': (48, 96, 36), 'fine': (64, 144, 64), 'master': (80, 168, 64)}


def settings(quality, height=None, layers=None, colors=None):
    if quality not in PRESETS:
        raise ValueError("unknown quality preset")
    return tuple(default if override is None else override for default, override in
                 zip(PRESETS[quality], (height, layers, colors)))


def generate(source,out,mode='all',sprite_height=None,slices=None,colors=None,
             order='front,side,back',roundness=1.,bevel=.65,quality='fine',
             sharpness=0.5):
    start=time.perf_counter()
    sprite_height,slices,colors=settings(quality,sprite_height,slices,colors)
    if mode not in ('2d','3d','all') or not (32<=sprite_height<=96 and 8<=slices<=176 and 4<=colors<=256):
        raise ValueError('height 32..96, slices 8..160, colors 4..256 required')
    if not (0<=roundness<=1 and 0<=bevel<=1):
        raise ValueError('round and bevel must be in [0,1]')
    if not -1.0<=sharpness<=2.0:
        raise ValueError('sharpness must be in [-1,2]')
    views=segment.segment(source,order.split(','))
    if max(v.width/v.height for v in views.values())>2:
        raise ValueError('each character must fit a standing portrait')
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    report={'output':str(out),'mode':mode,'quality':quality,'sprite_height':sprite_height,
            'colors':colors,'sharpness':sharpness}
    if mode!='3d':
        sprite2d.export(views,out,sprite_height,colors,sharpness)
        report['frames']=16
    if mode!='2d':
        report.update(stack3d.export(views,out,slices,roundness,bevel,sharpness))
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
    run.add_argument('--order',default='front,side,back')
    run.add_argument('--round',dest='roundness',type=float,default=1)
    run.add_argument('--bevel',type=float,default=.65)
    run.add_argument('--sharpness',type=float,default=.5)
    run.add_argument('--json',action='store_true')
    serve=cmds.add_parser('serve')
    serve.add_argument('--host',default='127.0.0.1')
    serve.add_argument('--port',type=int,default=8765)
    options=vars(parser.parse_args(argv))
    if options.pop('command')=='serve':
        from .webui import serve_app
        serve_app(**options)
        return 0
    machine=options.pop('json')
    try:
        result=generate(**options)
    except (ValueError,OSError) as error:
        print(str(error),file=sys.stderr)
        return 1
    print(json.dumps(result,ensure_ascii=True) if machine else f"Saved {result['output']} in {result['seconds']} s")
    return 0

