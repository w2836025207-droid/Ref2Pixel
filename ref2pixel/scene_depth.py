"""Relative depth estimation for a single scene image."""

import hashlib
import os
import tempfile
import time
from functools import lru_cache
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageFilter, ImageOps


MODEL_REPO = 'onnx-community/depth-anything-v2-small'
MODEL_REVISION = '4472b7362082ad9968fee890ca0f1e5aca36b93d'
MODEL_SIZE = 27_258_801
MODEL_SHA256 = 'fcf51f1b230362b28690bb9d1809bf0431f29cad20534e3f589bd7285547f20d'


class DepthUnavailable(Exception):
    """The optional model or CPU runtime could not produce a depth map."""


def _model_path():
    target = Path.home() / '.cache' / 'ref2pixel' / 'models' / 'depth-anything-v2-small-quantized.onnx'
    if target.is_file() and target.stat().st_size == MODEL_SIZE:
        with target.open('rb') as model:
            digest = hashlib.sha256()
            for chunk in iter(lambda: model.read(1024**2), b''):
                digest.update(chunk)
        if digest.hexdigest() == MODEL_SHA256:
            return target

    target.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    endpoints = (os.environ.get('HF_ENDPOINT'), 'https://huggingface.co', 'https://hf-mirror.com')
    for endpoint in dict.fromkeys(filter(None, endpoints)):
        url = f'{endpoint.rstrip("/")}/{MODEL_REPO}/resolve/{MODEL_REVISION}/onnx/model_quantized.onnx'
        part = None
        try:
            deadline = time.monotonic() + 120
            request = Request(url, headers={'User-Agent': 'Ref2Pixel/1.2.0'})
            with urlopen(request, timeout=8) as response, tempfile.NamedTemporaryFile(
                    dir=target.parent, suffix='.part', delete=False) as download:
                part = Path(download.name)
                digest = hashlib.sha256()
                size = 0
                for chunk in iter(lambda: response.read(256 * 1024), b''):
                    size += len(chunk)
                    if size > MODEL_SIZE or time.monotonic() > deadline:
                        raise OSError('model download exceeded its size or time limit')
                    digest.update(chunk)
                    download.write(chunk)
                if size != MODEL_SIZE or digest.hexdigest() != MODEL_SHA256:
                    raise OSError('model download failed its integrity check')
            part.replace(target)
            return target
        except (OSError, ValueError, HTTPException) as error:
            errors.append(f'{endpoint}: {error}')
        finally:
            if part is not None:
                part.unlink(missing_ok=True)
    raise DepthUnavailable('could not download Depth Anything V2 Small: ' + ', '.join(errors))


@lru_cache(maxsize=1)
def _session():
    try:
        import onnxruntime as ort
    except (ImportError, OSError, RuntimeError) as error:
        raise DepthUnavailable('ONNX Runtime is unavailable (install ref2pixel[ai])') from error
    if 'CPUExecutionProvider' not in ort.get_available_providers():
        raise DepthUnavailable('ONNX Runtime CPUExecutionProvider is unavailable')
    try:
        model = _model_path()
    except OSError as error:
        raise DepthUnavailable(f'could not use the model cache: {error}') from error
    try:
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        return ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
    except Exception as error:  # ONNX Runtime exposes provider-specific exception types.
        raise DepthUnavailable(f'could not load Depth Anything V2 Small: {error}') from error


def ai_depth(image, size):
    session = _session()
    input_node = session.get_inputs()[0]
    # Use the model's spatial dimensions when fixed. Dynamic inputs keep the source
    # aspect ratio and stay within the model's 14-pixel patch grid and a CPU budget.
    long_side = min(924, 518 * max(image.size) / min(image.size))
    scale = long_side / max(image.size)
    dynamic_size = [max(14, round(dimension * scale / 14) * 14) for dimension in image.size]
    input_size = tuple(dimension if isinstance(dimension, int) and dimension > 0 else dynamic
                       for dimension, dynamic in zip(input_node.shape[2:][::-1], dynamic_size))
    rgb = np.asarray(image.resize(input_size, Image.Resampling.BICUBIC), dtype=np.float32) / 255
    rgb -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    rgb /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    batch = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
    try:
        result = session.run(None, {input_node.name: batch})[0].squeeze()
    except Exception as error:
        raise DepthUnavailable(f'Depth Anything V2 Small inference failed: {error}') from error
    if result.ndim != 2 or not np.isfinite(result).all():
        raise DepthUnavailable('Depth Anything V2 Small returned an invalid depth map')
    return _resize_depth(result, size)


def _resize_depth(depth, size):
    return np.asarray(Image.fromarray(depth.astype(np.float32)).resize(size, Image.Resampling.BILINEAR))


def external_depth(source, size):
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened)
        if image.mode not in ('I', 'F') and not image.mode.startswith('I;16'):
            image = image.convert('L')
        return _resize_depth(np.asarray(image), size)


def _normalize(values, low=0, high=100):
    values = np.asarray(values, dtype=np.float32)
    valid = np.isfinite(values)
    if not valid.any():
        return np.zeros_like(values)
    sample = values[valid]
    lo, hi = np.percentile(sample, (low, high))
    if hi - lo < 1e-6:
        lo, hi = sample.min(), sample.max()
    if hi - lo < 1e-6:
        return np.zeros_like(values)
    return np.clip((np.where(valid, values, lo) - lo) / (hi - lo), 0, 1).astype(np.float32)


def heuristic_depth(image):
    rgb = np.asarray(image, dtype=np.float32) / 255
    luma = rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)
    chroma = rgb.max(axis=2) - rgb.min(axis=2)

    def blur(values, radius):
        gray = Image.fromarray(np.rint(values * 255).astype(np.uint8))
        return np.asarray(gray.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32) / 255

    def contrast(radius):
        return np.sqrt(np.maximum(blur(luma * luma, radius) - blur(luma, radius) ** 2, 0))

    size = min(image.size)
    nearby_detail = contrast(max(1, size * .014))
    regional_detail = contrast(max(2, size * .045))
    atmosphere = .55 * _normalize(nearby_detail, 5, 95) + .45 * _normalize(regional_detail, 5, 95)
    saturation = _normalize(blur(chroma, max(1, size * .016)), 5, 95)
    y = np.linspace(0, 1, image.height, dtype=np.float32)[:, None]
    ground = (np.maximum(y - .40, 0) / .60) ** .78
    return .25 * y + .45 * ground + .21 * atmosphere + .09 * saturation


def smooth_depth(depth, image, gamma=1.):
    """Clip outliers, then smooth within surfaces using depth and RGB as guides."""
    depth = _normalize(depth, 1, 99)
    guide = np.asarray(image, dtype=np.float32) / 255
    height, width = depth.shape
    for step in (2, 1):
        padded_depth = np.pad(depth, step, mode='edge')
        padded_guide = np.pad(guide, ((step, step), (step, step), (0, 0)), mode='edge')
        total = depth.copy()
        weights = np.ones_like(depth)
        for dy, dx in ((0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            y, x = (dy + 1) * step, (dx + 1) * step
            neighbor = padded_depth[y:y + height, x:x + width]
            color = padded_guide[y:y + height, x:x + width]
            weight = np.exp(-((neighbor - depth) / .12) ** 2 - ((color - guide) ** 2).sum(axis=2) / .055)
            weight *= .48 if dx and dy else .75
            total += weight * neighbor
            weights += weight
        depth = total / weights
    return np.rint(_normalize(depth) ** gamma * 255).astype(np.uint8)
