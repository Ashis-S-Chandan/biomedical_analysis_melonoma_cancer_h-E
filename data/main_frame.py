"""Unified launcher + Interface 2 (OME-TIFF attention viewer) for the melanoma project.

Put this file next to ``interface1.py`` (the new Interface 1) and run it once::

    python main_frame.py

It starts:

* Interface 1 (model comparison, confusion matrix, beeswarm) at http://127.0.0.1:8050
* Interface 2 (OME-TIFF attention viewer) at http://127.0.0.1:8051

The data folder is found automatically (``<here>/data``, ``<here>``, or one level up), or set
``MELANOMA_DATA_DIR``. It must contain ``attention_scores/``, ``ome_tiff/`` (the *.ome.tiff slides),
``clinical_data/`` and ``combined_test/``, i.e. the same folders interface1.py reads.
Use ``python main_frame.py --only2`` to run just Interface 2.

Interface 1 opens Interface 2 (click a patient dot in the beeswarm) with a URL such as
``http://127.0.0.1:8051/?patient_id=16-263&model=UNIv2_model_A&slide_id=...``.
Interface 2 resolves that request:

1. the model name is matched fuzzily (``UNIv2_model_A`` == ``UNIv2 model A``);
2. if the patient has an OME-TIFF slide for that model, it is shown;
3. otherwise a random patient that *does* have attention data for the same
   encoder/model is shown, and a banner explains the substitution.

Interface 2 behaviour (this file):

* Click a patch on the left overview -> the OME-TIFF viewer on the right
  centres on that patch (zoom / pan with the mouse or the toolbar buttons).
* Pan or zoom in the viewer -> the red viewport rectangle on the left overview
  follows it live.
* High- and low-attention thumbnails are clickable and jump to that patch.
"""

from __future__ import annotations

import base64
import io
import importlib.util
import json
import math
import os
import random
import re
import sys
import threading
import traceback
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import imagecodecs
import tifffile
from dash import ALL, Dash, Input, Output, State, ctx, dcc, html, no_update
from flask import Response
from PIL import Image


HERE = Path(__file__).resolve().parent


def _find_data_dir() -> Path:
    """The folder holding attention_scores/ and ome_tiff/. MELANOMA_DATA_DIR wins; otherwise the first of
    <here>/data, <here>, <here>/.. , <here>/../data that looks right (so main_frame.py can sit next to
    interface1.py, inside data/, or inside data/ome_tiff/)."""
    env = os.environ.get("MELANOMA_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    for cand in (HERE / "data", HERE, HERE.parent, HERE.parent / "data"):
        if (cand / "attention_scores").is_dir() or (cand / "ome_tiff").is_dir():
            return cand
    return HERE / "data"


DATA_DIR = _find_data_dir()
APP_DIR = DATA_DIR / "ome_tiff" if (DATA_DIR / "ome_tiff").is_dir() else DATA_DIR   # where the *.ome.tiff live
os.environ["MELANOMA_DATA_DIR"] = str(DATA_DIR)       # Interface 1 reads the same folder
INTERFACE1_PORT, INTERFACE2_PORT = 8050, 8051
PATCH_SIZE = 512
OVERVIEW_SIZE = 1400
THUMBS_PER_ROW = 5
APP_VERSION = "2026-11-05-ome-tiff-v5"
TILE_VERSION = "__c2"   # part of the tile URL: bump it to make browsers ignore every previously cached tile


def _unversion(slide_id: str) -> str:
    return slide_id.removesuffix(TILE_VERSION)
IMAGE_LOCK = threading.RLock()
IMAGE_CACHE: dict[str, tuple[tuple[int, int], bytes]] = {}
PYRAMID_SHAPES_CACHE: dict[str, tuple[tuple[int, int], list[tuple[int, int]]]] = {}
TILE_ERRORS_LOGGED: set[str] = set()
VIRIDIS = [
    (0.0, (253, 231, 37)), (0.2, (94, 201, 98)), (0.4, (33, 145, 140)),
    (0.6, (59, 82, 139)), (0.8, (68, 51, 122)), (1.0, (68, 1, 84)),
]


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #

def _finite_float(value: Any, label: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite, got {value!r}.")
    return result


def _read_attention() -> pd.DataFrame:
    files = sorted((DATA_DIR / "attention_scores").glob("*_attention_scores.csv"))
    if not files:
        raise FileNotFoundError(f"No attention CSV files found in {DATA_DIR / 'attention_scores'}.")
    frames = []
    required = {"patient_id", "model_name", "rank", "attention_softmax", "x", "y", "deid_slide_name"}
    for path in files:
        frame = pd.read_csv(path, dtype={"patient_id": str, "model_name": str, "deid_slide_name": str})
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}.")
        frames.append(frame[list(required)])
    result = pd.concat(frames, ignore_index=True)
    for column in ("rank", "x", "y"):
        result[column] = pd.to_numeric(result[column], errors="raise").astype(int)
    result["attention_softmax"] = pd.to_numeric(result["attention_softmax"], errors="raise")
    if not np.isfinite(result["attention_softmax"]).all():
        raise ValueError("Attention CSVs contain non-finite attention_softmax values.")
    return result


def _read_clinical() -> pd.DataFrame:
    path = DATA_DIR / "clinical_data" / "clinical_data.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Clinical data was not found at {path}.")
    frame = pd.read_csv(path, dtype={"patient_id": str, "case_id": str})
    if "patient_id" not in frame and "case_id" in frame:      # older clinical file
        frame = frame.rename(columns={"case_id": "patient_id"})
    if "patient_id" not in frame:
        raise ValueError(f"{path.name} must contain patient_id (or case_id).")
    return frame.drop_duplicates("patient_id").set_index("patient_id", drop=False)


def _prediction_model_name(path: Path) -> str:
    """Same naming rule as interface1.py: TITAN_model_A_predictions.csv or TITAN_model_A/combined_test_predictions.csv
    -> 'TITAN_model_A'."""
    stem = path.stem
    if re.fullmatch(r"combined_test(_predictions)?", stem, re.I):
        stem = path.parent.name
    stem = re.sub(r"_?combined_test(_predictions)?_?", "", stem, flags=re.I) or stem
    return re.sub(r"_?predictions?$", "", stem, flags=re.I) or stem


def _read_predictions() -> pd.DataFrame:
    root = DATA_DIR / "combined_test"
    files = sorted(
        path for path in root.rglob("*.csv")
        if ".example." not in path.name.lower()
    ) if root.is_dir() else []
    frames = []
    for path in files:
        frame = pd.read_csv(path, dtype={"patient_id": str})
        if "patient_id" in frame and "rec_prob" in frame:
            frame = frame.drop_duplicates("patient_id")
            frame["prediction_model"] = _prediction_model_name(path)
            frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _slide_paths() -> dict[str, Path]:
    paths = {}
    for path in sorted(APP_DIR.iterdir()):
        if path.suffix.lower() not in {".tif", ".tiff"}:
            continue
        if not path.name.lower().endswith((".ome.tif", ".ome.tiff")):
            continue
        paths[path.name.removesuffix(".ome.tiff").removesuffix(".ome.tif")] = path
    if not paths:
        raise FileNotFoundError(f"No OME-TIFF files (*.ome.tif / *.ome.tiff) found in {APP_DIR}. "
                                f"Set MELANOMA_DATA_DIR if your data folder is elsewhere.")
    return paths


ATTENTION = _read_attention()
CLINICAL = _read_clinical()
PREDICTIONS = _read_predictions()
SLIDES = _slide_paths()
ATTENTION["deid_slide_name"] = ATTENTION["deid_slide_name"].str.strip()
ATTENTION = ATTENTION[ATTENTION["deid_slide_name"].isin(SLIDES)].copy()
if ATTENTION.empty:
    raise ValueError("None of the attention slide names match an OME-TIFF in data/ome_tiff.")
MODELS = sorted(ATTENTION["model_name"].unique())
PATIENTS = sorted(ATTENTION["patient_id"].unique())


def _model_key(model_name: str) -> str:
    return "".join(character.lower() for character in str(model_name) if character.isalnum())


def _attention_rows(patient_id: str, model_name: str | None = None) -> pd.DataFrame:
    rows = ATTENTION[ATTENTION.patient_id == str(patient_id)]
    if model_name is not None:
        key = _model_key(model_name)
        rows = rows[rows.model_name.map(_model_key) == key]
    return rows


def _canonical_model(model_name: str) -> str:
    key = _model_key(model_name)
    matches = [model for model in MODELS if _model_key(model) == key]
    if not matches:
        raise KeyError(f"No attention model matches {model_name!r}.")
    return matches[0]


def _resolve_model(query: str | None) -> str | None:
    """Fuzzy-match a model name coming from Interface 1 (or None)."""
    if not query:
        return None
    key = _model_key(query)
    for model in MODELS:
        if _model_key(model) == key:
            return model
    encoder = key.split("model")[0] if "model" in key else key
    family = [model for model in MODELS if encoder and _model_key(model).startswith(encoder)]
    if family:
        for model in family:
            if _model_key(model).endswith(key[-1:]):
                return model
        return family[0]
    for model in MODELS:
        model_key = _model_key(model)
        if model_key in key or key in model_key:
            return model
    return None


def _patients_with_model(model_name: str) -> list[str]:
    key = _model_key(model_name)
    rows = ATTENTION[ATTENTION.model_name.map(_model_key) == key]
    return sorted(rows["patient_id"].unique())


def _slide_id(
    patient_id: str,
    model_name: str | None = None,
    requested_slide: str | None = None,
) -> str:
    rows = _attention_rows(patient_id, model_name)
    if rows.empty:
        raise KeyError(f"No OME-TIFF attention data exists for patient {patient_id}.")
    if requested_slide and requested_slide in set(rows["deid_slide_name"]):
        return requested_slide
    # A patient can have several slides: default to the one that contains the
    # model's strongest attention region.
    return str(
        rows.groupby("deid_slide_name", as_index=False)["attention_softmax"]
        .max()
        .sort_values(["attention_softmax", "deid_slide_name"], ascending=[False, True])
        .iloc[0]["deid_slide_name"]
    )


def _slide_options(patient_id: str, model_name: str, requested_slide: str | None = None) -> list[dict[str, str]]:
    rows = _attention_rows(patient_id, model_name)
    slides = sorted(set(rows["deid_slide_name"]).intersection(SLIDES))
    return [
        {
            "label": f"{slide.split('_', 1)[1]} ({slide})" if "_" in slide else slide,
            "value": slide,
        }
        for slide in slides
    ]


def _fmt(value: float) -> str:
    """Plain decimal text (never scientific notation)."""
    return f"{float(value):.8f}"


# --------------------------------------------------------------------------- #
# OME-TIFF reading (robust against striped / non-JPEG pages)
# --------------------------------------------------------------------------- #

def _to_rgb_array(array: np.ndarray) -> np.ndarray:
    array = np.asarray(array)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    if array.ndim == 3 and array.shape[0] in (3, 4) and array.shape[-1] not in (3, 4):
        array = np.moveaxis(array, 0, -1)
    if array.shape[-1] > 3:
        array = array[:, :, :3]
    if array.dtype != np.uint8:
        array = (array.astype(np.float64) / max(1.0, float(array.max())) * 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def _tiff_level(slide_id: str, level: int = -1) -> tuple[np.ndarray, tuple[int, int]]:
    path = SLIDES[slide_id]
    with IMAGE_LOCK, tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        page = series.levels[level]
        array = page.asarray()
        dimensions = (int(series.shape[1]), int(series.shape[0]))
    return _to_rgb_array(array), dimensions


def _pyramid_shapes(slide_id: str) -> tuple[tuple[int, int], list[tuple[int, int]]]:
    with IMAGE_LOCK:
        cached = PYRAMID_SHAPES_CACHE.get(slide_id)
        if cached is not None:
            return cached
    with tifffile.TiffFile(SLIDES[slide_id]) as tif:
        series = tif.series[0]
        base = (int(series.shape[1]), int(series.shape[0]))
        levels = [(int(level.shape[1]), int(level.shape[0])) for level in series.levels]
    result = (base, levels)
    with IMAGE_LOCK:
        PYRAMID_SHAPES_CACHE[slide_id] = result
    return result


def _colour_cast(tile: np.ndarray) -> float:
    """Share of pixels with a colour no H&E slide has: green-dominant (tissue turned green) or strongly magenta
    (white background turned pink). Close to 0 for a correctly decoded tile."""
    t = np.asarray(tile)[..., :3].astype(np.int16)
    red, green, blue = t[..., 0], t[..., 1], t[..., 2]
    green_dominant = (green > red + 25) & (green > blue + 25)
    magenta = (red - green > 90) & (blue - green > 90)
    return float((green_dominant | magenta).mean())


def _decode_tile(page: Any, index: int, encoded: bytes) -> np.ndarray:
    """Decode one JPEG tile to RGB. Slides differ (and a slide can even mix tiles) in how the JPEG colour is
    stored: YCbCr or plain RGB. Decoding with the wrong one turns white into magenta and tissue green, so the
    file's own colour space is tried first and, only if the result has that tell-tale cast, the others."""
    def tifffile_default() -> np.ndarray:
        tile = np.asarray(page.decode(encoded, index, jpegtables=page.jpegtables)[0])
        while tile.ndim > 3:
            tile = tile[0]
        return tile

    def as_rgb() -> np.ndarray:
        return imagecodecs.jpeg_decode(encoded, tables=page.jpegtables, colorspace="RGB", outcolorspace="RGB")

    def as_ycbcr() -> np.ndarray:
        return imagecodecs.jpeg_decode(encoded, tables=page.jpegtables, colorspace="YCBCR", outcolorspace="RGB")

    best, best_cast = None, 2.0
    for decoder in (tifffile_default, as_rgb, as_ycbcr):
        try:
            tile = decoder()
        except Exception:
            continue
        cast = _colour_cast(tile)
        if cast < 0.02:
            return tile
        if cast < best_cast:
            best, best_cast = tile, cast
    if best is None:
        return imagecodecs.jpeg_decode(encoded, tables=page.jpegtables)
    return best


def _pyramid_crop(slide_id: str, level: int, box: tuple[int, int, int, int]) -> Image.Image:
    """Fast path: decode only the JPEG tiles that intersect ``box``."""
    left, top, right, bottom = box
    if right <= left or bottom <= top:
        return Image.new("RGB", (1, 1))
    with tifffile.TiffFile(SLIDES[slide_id]) as tif:
        page = tif.series[0].levels[level].pages[0]
        tile_width = int(page.tilewidth)
        tile_height = int(page.tilelength)
        image_width, image_height = int(page.shape[1]), int(page.shape[0])
        left = max(0, min(left, image_width))
        top = max(0, min(top, image_height))
        right = max(left + 1, min(right, image_width))
        bottom = max(top + 1, min(bottom, image_height))
        crop = np.empty((bottom - top, right - left, 3), dtype=np.uint8)
        with SLIDES[slide_id].open("rb") as stream:
            for tile_row in range(top // tile_height, (bottom - 1) // tile_height + 1):
                for tile_column in range(left // tile_width, (right - 1) // tile_width + 1):
                    tile_index = tile_row * math.ceil(image_width / tile_width) + tile_column
                    stream.seek(page.dataoffsets[tile_index])
                    encoded = stream.read(page.databytecounts[tile_index])
                    tile = _decode_tile(page, tile_index, encoded)
                    tile_bottom = min(tile_height, image_height - tile_row * tile_height)
                    tile_right = min(tile_width, image_width - tile_column * tile_width)
                    tile = tile[:tile_bottom, :tile_right, :3]
                    source_left = tile_column * tile_width
                    source_top = tile_row * tile_height
                    target_left = max(source_left, left) - left
                    target_top = max(source_top, top) - top
                    source_x = max(left, source_left) - source_left
                    source_y = max(top, source_top) - source_top
                    target_right = target_left + min(tile.shape[1] - source_x, right - max(source_left, left))
                    target_bottom = target_top + min(tile.shape[0] - source_y, bottom - max(source_top, top))
                    crop[target_top:target_bottom, target_left:target_right] = tile[
                        source_y:source_y + target_bottom - target_top,
                        source_x:source_x + target_right - target_left,
                    ]
    return Image.fromarray(crop, mode="RGB")


def _read_region(slide_id: str, level: int, box: tuple[int, int, int, int]) -> Image.Image:
    """Read a pixel box from one pyramid level, with progressively safer fallbacks."""
    try:
        return _pyramid_crop(slide_id, level, box)
    except Exception:  # striped pages, non-JPEG compression, odd tile tables...
        pass
    left, top, right, bottom = box
    try:
        import zarr  # optional

        with tifffile.TiffFile(SLIDES[slide_id]) as tif:
            store = tif.series[0].aszarr(level=level)
            try:
                data = np.asarray(zarr.open(store, mode="r")[top:bottom, left:right])
            finally:
                store.close()
        return Image.fromarray(_to_rgb_array(data), mode="RGB")
    except Exception:
        pass
    with IMAGE_LOCK, tifffile.TiffFile(SLIDES[slide_id]) as tif:
        full = tif.series[0].levels[level].asarray()
    data = full[top:bottom, left:right]
    return Image.fromarray(_to_rgb_array(data), mode="RGB")


def _deepzoom_level(slide_id: str, level: int) -> tuple[int, int, int]:
    base, pyramid = _pyramid_shapes(slide_id)
    max_level = math.ceil(math.log2(max(base)))
    requested_downsample = 2 ** max(0, max_level - level)
    ome_level = min(
        range(len(pyramid)),
        key=lambda index: abs(
            math.log2(max(base[0] / pyramid[index][0], base[1] / pyramid[index][1]))
            - math.log2(requested_downsample)
        ),
    )
    return max_level, ome_level, requested_downsample


def _overview(slide_id: str) -> tuple[tuple[int, int], bytes]:
    with IMAGE_LOCK:
        cached = IMAGE_CACHE.get(slide_id)
        if cached:
            return cached
    image, dimensions = _tiff_level(slide_id)
    pil = Image.fromarray(image, mode="RGB")
    scale = min(1.0, OVERVIEW_SIZE / max(pil.size))
    if scale < 1:
        pil = pil.resize((max(1, round(pil.width * scale)), max(1, round(pil.height * scale))), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    pil.save(output, "JPEG", quality=88)
    value = (dimensions, output.getvalue())
    with IMAGE_LOCK:
        IMAGE_CACHE[slide_id] = value
    return value


def _patch_image(slide_id: str, x: int, y: int, out_size: int = 384) -> bytes:
    """Sharp patch preview: use the coarsest pyramid level that keeps >=256 px."""
    base, pyramid = _pyramid_shapes(slide_id)
    chosen = 0
    for index in range(len(pyramid) - 1, -1, -1):
        if pyramid[index][0] / base[0] * PATCH_SIZE >= 256:
            chosen = index
            break
    scale_x = pyramid[chosen][0] / base[0]
    scale_y = pyramid[chosen][1] / base[1]
    box = (
        max(0, math.floor(x * scale_x)),
        max(0, math.floor(y * scale_y)),
        math.ceil((x + PATCH_SIZE) * scale_x),
        math.ceil((y + PATCH_SIZE) * scale_y),
    )
    crop = _read_region(slide_id, chosen, box).resize((out_size, out_size), Image.Resampling.LANCZOS)
    output = io.BytesIO()
    crop.save(output, "JPEG", quality=90)
    return output.getvalue()


# --------------------------------------------------------------------------- #
# Colour + figure
# --------------------------------------------------------------------------- #

def _build_lut() -> np.ndarray:
    positions = [position for position, _ in VIRIDIS]
    t = np.linspace(0, 1, 256)
    channels = [np.interp(t, positions, [colour[index] for _, colour in VIRIDIS]) for index in range(3)]
    return np.stack(channels, axis=1).astype(np.uint8)


LUT = _build_lut()


def _patches(model_name: str, patient_id: str, slide_id: str) -> pd.DataFrame:
    rows = _attention_rows(patient_id, model_name)
    return rows[rows.deid_slide_name == slide_id].sort_values("rank")


def _composite_uri(
    overview: bytes, rows: pd.DataFrame, dimensions: tuple[int, int],
    minimum: float, maximum: float, opacity: float,
) -> str:
    """H&E overview with the attention colours blended in (one image, always renders)."""
    base = Image.open(io.BytesIO(overview)).convert("RGBA")
    width, height = dimensions
    scale_x, scale_y = base.width / width, base.height / height
    layer = np.zeros((base.height, base.width, 4), dtype=np.uint8)
    span = maximum - minimum
    alpha = int(max(0.0, min(1.0, opacity)) * 255)
    for x, y, value in zip(rows["x"].to_numpy(), rows["y"].to_numpy(), rows["attention_softmax"].to_numpy()):
        t = 0.5 if span <= 0 else (float(value) - minimum) / span
        colour = LUT[int(max(0.0, min(1.0, t)) * 255)]
        x0, y0 = int(x * scale_x), int(y * scale_y)
        x1 = max(x0 + 1, int(math.ceil((x + PATCH_SIZE) * scale_x)))
        y1 = max(y0 + 1, int(math.ceil((y + PATCH_SIZE) * scale_y)))
        layer[y0:y1, x0:x1, :3] = colour
        layer[y0:y1, x0:x1, 3] = alpha
    merged = Image.alpha_composite(base, Image.fromarray(layer)).convert("RGB")
    output = io.BytesIO()
    merged.save(output, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(output.getvalue()).decode()


def _rect(x: float, y: float, w: float, h: float) -> tuple[list[float], list[float]]:
    return [x, x + w, x + w, x, x], [y, y, y + h, y + h, y]


def _figure(
    model_name: str,
    patient_id: str,
    slide_id: str,
    score_range: list[float],
    selected: dict[str, Any] | None,
    overlay_opacity: float = 0.78,
) -> go.Figure:
    dimensions, overview = _overview(slide_id)
    rows = _patches(model_name, patient_id, slide_id)
    low, high = sorted(map(float, score_range))
    visible = rows[rows.attention_softmax.between(low, high)]
    minimum, maximum = float(rows.attention_softmax.min()), float(rows.attention_softmax.max())
    width, height = dimensions
    figure = go.Figure()
    figure.add_layout_image(
        source=_composite_uri(overview, visible, dimensions, minimum, maximum, overlay_opacity),
        x=0, y=0, sizex=width, sizey=height, xref="x", yref="y", sizing="stretch", layer="below",
    )
    records = visible.to_dict("records")
    figure.add_trace(go.Scatter(
        name="patches",
        x=[row["x"] + PATCH_SIZE / 2 for row in records],
        y=[row["y"] + PATCH_SIZE / 2 for row in records],
        mode="markers",
        marker={"symbol": "square", "size": 14, "color": "rgba(0,0,0,0.01)"},
        customdata=[
            [int(row["rank"]), int(row["x"]), int(row["y"]), float(row["attention_softmax"]), row["deid_slide_name"]]
            for row in records
        ],
        hovertemplate=(
            "<b>R%{customdata[0]}</b><br>Attention: %{customdata[3]:.8f}"
            "<br>OME-TIFF (%{customdata[1]}, %{customdata[2]})<extra></extra>"
        ),
        hoverlabel={"bgcolor": "#1f2433", "font": {"color": "#ffffff", "size": 12}},
    ))
    sx, sy = (selected["x"], selected["y"]) if selected else (0, 0)
    px, py = _rect(sx, sy, PATCH_SIZE, PATCH_SIZE)
    figure.add_trace(go.Scatter(
        name="selected-patch", x=px if selected else [], y=py if selected else [],
        mode="lines", fill="toself", fillcolor="rgba(255,214,0,.28)",
        line={"color": "#ffb703", "width": 3}, hoverinfo="skip",
    ))
    pad = PATCH_SIZE * 1.5
    vx, vy = _rect(sx - pad, sy - pad, PATCH_SIZE + 2 * pad, PATCH_SIZE + 2 * pad)
    figure.add_trace(go.Scatter(
        name="wsi-viewport", x=vx, y=vy, mode="lines", fill="toself",
        fillcolor="rgba(255,59,0,0.07)", line={"color": "#ff3b00", "width": 3}, hoverinfo="skip",
    ))
    figure.update_layout(
        margin={"l": 0, "r": 0, "t": 0, "b": 0}, showlegend=False, dragmode="pan",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", clickmode="event",
        hovermode="closest", hoverdistance=24, uirevision=slide_id,
        xaxis={"range": [0, width], "visible": False},
        yaxis={"range": [height, 0], "visible": False, "scaleanchor": "x", "scaleratio": 1},
    )
    return figure


# --------------------------------------------------------------------------- #
# Clinical / prediction helpers
# --------------------------------------------------------------------------- #

def _stage(patient_id: str) -> str:
    if patient_id not in CLINICAL.index:
        return "NA"
    row = CLINICAL.loc[patient_id]
    return next((stage for stage in ("I", "II", "III") if row.get(f"Stage{stage}", 0) == 1), "NA")


def _recurrence_label(patient_id: str) -> bool | None:
    if patient_id not in CLINICAL.index:
        return None
    value = CLINICAL.loc[patient_id].get("rec_label")
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else bool(int(number))


def _prediction_row(patient_id: str, model_name: str) -> Any | None:
    if PREDICTIONS.empty:
        return None
    rows = PREDICTIONS[PREDICTIONS.patient_id == patient_id]
    if rows.empty:
        return None
    key = _model_key(model_name)
    matched = rows[rows.prediction_model.map(_model_key) == key]
    return (matched if not matched.empty else rows).iloc[0]


def _prediction_for(patient_id: str, model_name: str) -> float | None:
    row = _prediction_row(patient_id, model_name)
    if row is None:
        return None
    value = float(row.rec_prob)
    return None if math.isnan(value) else value


def _predicted_high(patient_id: str, model_name: str, risk: float) -> tuple[bool, str]:
    """(is predicted high risk, threshold note). Uses the F1-optimal label Interface 1 uses (predicted_label_f1)
    so both interfaces agree; falls back to 0.5 when the predictions file has no label."""
    row = _prediction_row(patient_id, model_name)
    for column in ("predicted_label_f1", "predicted_label"):
        if row is not None and column in row.index and pd.notna(row[column]):
            return bool(int(row[column])), "F1-optimal threshold"
    return risk >= 0.5, "threshold 0.5"


def _clinical_panel(patient_id: str) -> list[Any]:
    if patient_id not in CLINICAL.index:
        return [html.Div("No clinical record found.")]
    row = CLINICAL.loc[patient_id]
    labels = [
        ("Gender", {1: "Male", 0: "Female"}.get(row.get("gender"), "Unknown")),
        ("Recurrence label", row.get("rec_label", "NA")),
        ("RFS", row.get("RFS", "NA")),
        ("Thickness", row.get("thickness", "NA")),
        ("Ulceration", row.get("ulceration", "NA")),
        ("Stage", _stage(patient_id)),
    ]
    return [
        html.Div([html.Small(label), html.Strong(str(value))], className="clinical-item")
        for label, value in labels
    ]


def _outcome_panel(patient_id: str, model_name: str) -> list[Any]:
    risk = _prediction_for(patient_id, model_name)
    actual = _recurrence_label(patient_id)
    if risk is None or actual is None:
        return [
            html.Strong("Prediction vs. outcome"),
            html.P("No prediction or recurrence label is available for this patient and model."),
        ]
    predicted_high, threshold_note = _predicted_high(patient_id, model_name, risk)
    cells = {
        (True, True): "True positive", (False, True): "False negative",
        (True, False): "False positive", (False, False): "True negative",
    }
    active = (predicted_high, actual)

    def cell(key: tuple[bool, bool]) -> Any:
        is_active = key == active
        good = key in ((True, True), (False, False))
        classes = "oc-cell" + (" active" if is_active else "") + (" good" if good else " bad")
        return html.Div(
            [html.Span(cells[key]), html.Small("THIS CASE") if is_active else None], className=classes,
        )

    return [
        html.Div([
            html.Strong("Prediction vs. outcome"),
            html.Span(f"risk {risk:.2f} · {threshold_note}", className="oc-note"),
        ], className="oc-head"),
        html.Div([
            html.Div(className="oc-corner"),
            html.Div("Pred. high", className="oc-col"), html.Div("Pred. low", className="oc-col"),
            html.Div("Recurred", className="oc-row"), cell((True, True)), cell((False, True)),
            html.Div("No recurrence", className="oc-row"), cell((True, False)), cell((False, False)),
        ], className="oc-grid"),
    ]


def _kpis(patient: str, model: str, rows: pd.DataFrame, visible: int) -> list[Any]:
    items = [
        ("Patient", patient), ("Model", model),
        ("Patches shown", f"{visible:,} / {len(rows):,}"),
        ("AJCC stage", _stage(patient)), ("Peak attention", _fmt(rows.attention_softmax.max())),
    ]
    return [html.Div([html.Small(label), html.Strong(str(value))], className="kpi") for label, value in items]


def _selection_from_row(row: Any, slide: str, patient: str) -> dict[str, Any]:
    return {
        "rank": int(row["rank"]), "x": int(row["x"]), "y": int(row["y"]),
        "score": float(row["attention_softmax"]), "slide_id": slide, "patient_id": patient,
    }


def _initial_selection(model: str, patient: str, slide: str) -> dict[str, Any]:
    row = _patches(model, patient, slide).sort_values("attention_softmax", ascending=False).iloc[0]
    return _selection_from_row(row, slide, patient)


def _build_gallery(visible: pd.DataFrame, slide: str, patient: str) -> tuple[list[Any], list[Any], list[dict[str, Any]]]:
    if visible.empty:
        return [], [], []
    ordered = visible.sort_values("attention_softmax", ascending=False)
    count = max(1, min(THUMBS_PER_ROW, len(ordered) // 2))
    high = ordered.head(count)
    low = ordered.tail(count).iloc[::-1]
    items: list[dict[str, Any]] = []

    def thumbs(frame: pd.DataFrame, tone: str) -> list[Any]:
        children = []
        for row in frame.to_dict("records"):
            index = len(items)
            items.append(_selection_from_row(row, slide, patient))
            children.append(html.Button(
                [
                    html.Img(src=f"/slides/{slide}/patch/{int(row['x'])}/{int(row['y'])}.jpg", alt=f"Patch R{int(row['rank'])}"),
                    html.Div([
                        html.Strong(f"R{int(row['rank'])}"),
                        html.Small(_fmt(row["attention_softmax"])),
                    ], className="thumb-meta"),
                ],
                id={"type": "patch-thumb", "index": index}, n_clicks=0,
                className=f"thumb {tone}", title="Click to inspect this patch",
            ))
        return children

    return thumbs(high, "high"), thumbs(low, "low"), items


def _marks(low: float, high: float) -> dict[float, str]:
    return {round(low + (high - low) * index / 4, 12): _fmt(low + (high - low) * index / 4) for index in range(5)}


# --------------------------------------------------------------------------- #
# Initial state
# --------------------------------------------------------------------------- #

INITIAL_MODEL = MODELS[0]
INITIAL_PATIENT = PATIENTS[0]
INITIAL_SLIDE = _slide_id(INITIAL_PATIENT, INITIAL_MODEL)
INITIAL_ROWS = _patches(INITIAL_MODEL, INITIAL_PATIENT, INITIAL_SLIDE)
INITIAL_MIN, INITIAL_MAX = float(INITIAL_ROWS.attention_softmax.min()), float(INITIAL_ROWS.attention_softmax.max())
INITIAL_SELECTION = _initial_selection(INITIAL_MODEL, INITIAL_PATIENT, INITIAL_SLIDE)
INITIAL_FIGURE = _figure(
    INITIAL_MODEL, INITIAL_PATIENT, INITIAL_SLIDE, [INITIAL_MIN, INITIAL_MAX], INITIAL_SELECTION,
)
INITIAL_DIMENSIONS, _ = _overview(INITIAL_SLIDE)
INITIAL_HIGH, INITIAL_LOW, INITIAL_ITEMS = _build_gallery(INITIAL_ROWS, INITIAL_SLIDE, INITIAL_PATIENT)

app = Dash(__name__, title="OME-TIFF H&E Attention Visualization", suppress_callback_exceptions=True)
server = app.server


# --------------------------------------------------------------------------- #
# Flask routes
# --------------------------------------------------------------------------- #

@server.get("/health")
def health_route() -> Response:
    return Response(json.dumps({"service": "ome-tiff-interface", "version": APP_VERSION}), mimetype="application/json")


@server.get("/debug/<slide_id>")
def debug_route(slide_id: str) -> Response:
    """Diagnostics: what the OME-TIFF looks like and whether tiles decode."""
    if slide_id not in SLIDES:
        return Response(status=404)
    info: dict[str, Any] = {"slide": slide_id, "path": str(SLIDES[slide_id]), "tests": {}}
    try:
        with tifffile.TiffFile(SLIDES[slide_id]) as tif:
            series = tif.series[0]
            info["series_shape"], info["axes"] = list(series.shape), series.axes
            info["levels"] = []
            for index, level in enumerate(series.levels):
                page = level.pages[0]
                info["levels"].append({
                    "level": index, "shape": list(level.shape), "tiled": bool(page.is_tiled),
                    "tile": [int(page.tilewidth), int(page.tilelength)], "compression": str(page.compression),
                })
    except Exception:
        info["inspect_error"] = traceback.format_exc()
    count = len(info.get("levels", [])) or 1
    for name, level in (("finest_level", 0), ("coarsest_level", count - 1)):
        for label, reader in (("fast_decode", _pyramid_crop), ("with_fallbacks", _read_region)):
            try:
                info["tests"][f"{name}_{label}"] = {"ok": True, "size": list(reader(slide_id, level, (0, 0, 256, 256)).size)}
            except Exception:
                info["tests"][f"{name}_{label}"] = {"ok": False, "error": traceback.format_exc()}
    return Response(json.dumps(info, indent=2), mimetype="application/json")


@server.get("/slides/<slide_id>/overview.jpg")
def overview_route(slide_id: str) -> Response:
    slide_id = _unversion(slide_id)
    if slide_id not in SLIDES:
        return Response(status=404)
    _, image = _overview(slide_id)
    return Response(image, mimetype="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@server.get("/slides/<slide_id>/patch/<int:x>/<int:y>.jpg")
def patch_route(slide_id: str, x: int, y: int) -> Response:
    slide_id = _unversion(slide_id)
    if slide_id not in SLIDES:
        return Response(status=404)
    try:
        return Response(_patch_image(slide_id, x, y), mimetype="image/jpeg",
                        headers={"Cache-Control": "no-cache"})
    except Exception:
        traceback.print_exc()
        return Response(status=500)


@server.get("/slides/<slide_id>.dzi")
def slide_descriptor(slide_id: str) -> Response:
    slide_id = _unversion(slide_id)
    if slide_id not in SLIDES:
        return Response(status=404)
    dimensions, _ = _pyramid_shapes(slide_id)
    width, height = dimensions
    descriptor = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Image xmlns="http://schemas.microsoft.com/deepzoom/2008" '
        'Format="jpeg" Overlap="0" TileSize="256">'
        f'<Size Width="{width}" Height="{height}"/></Image>'
    )
    return Response(descriptor, mimetype="application/xml", headers={"Cache-Control": "public, max-age=86400"})


@server.get("/slides/<slide_id>_files/<int:level>/<int:column>_<int:row>.jpeg")
def slide_tile(slide_id: str, level: int, column: int, row: int) -> Response:
    slide_id = _unversion(slide_id)
    if slide_id not in SLIDES:
        return Response(status=404)
    base, pyramid = _pyramid_shapes(slide_id)
    _, ome_level, requested_downsample = _deepzoom_level(slide_id, level)
    level_width = math.ceil(base[0] / requested_downsample)
    level_height = math.ceil(base[1] / requested_downsample)
    left, top = column * 256, row * 256
    right, bottom = min(level_width, left + 256), min(level_height, top + 256)
    if right <= left or bottom <= top:
        return Response(status=404)
    source_width, source_height = pyramid[ome_level]
    source_box = (
        max(0, math.floor(left * source_width / level_width)),
        max(0, math.floor(top * source_height / level_height)),
        min(source_width, math.ceil(right * source_width / level_width)),
        min(source_height, math.ceil(bottom * source_height / level_height)),
    )
    try:
        tile = _read_region(slide_id, ome_level, source_box)
        tile = tile.resize((right - left, bottom - top), Image.Resampling.LANCZOS)
    except Exception:
        if slide_id not in TILE_ERRORS_LOGGED:  # log once per slide, keep the viewer alive
            TILE_ERRORS_LOGGED.add(slide_id)
            traceback.print_exc()
        tile = Image.new("RGB", (right - left, bottom - top), (232, 232, 236))
    output = io.BytesIO()
    tile.save(output, "JPEG", quality=90)
    return Response(output.getvalue(), mimetype="image/jpeg", headers={"Cache-Control": "public, max-age=86400"})


@server.get("/slides/<slide_id>_files/<int:level>/<int:column>_<int:row>.jpg")
def slide_tile_jpg(slide_id: str, level: int, column: int, row: int) -> Response:
    return slide_tile(slide_id, level, column, row)


# --------------------------------------------------------------------------- #
# Layout
# --------------------------------------------------------------------------- #

def _labeled(caption: str, component: Any) -> Any:
    return html.Div([html.Span(caption, className="sel-caption"), component], className="sel-group")


app.layout = html.Div(
    className="dashboard-shell",
    children=[
        dcc.Location(id="interface-url", refresh=False),
        html.Header(className="topbar", children=[
            html.Div(className="brand", children=[
                html.Span(className="brand-mark"),
                html.Div([
                    html.Strong("H&E Attention Visualization"),
                    html.Small("OME-TIFF attention over whole-slide images, linked to patient outcome"),
                ]),
            ]),
            html.Div(className="selectors", children=[
                _labeled("MODEL", dcc.Dropdown(
                    id="model-select", options=[{"label": m, "value": m} for m in MODELS],
                    value=INITIAL_MODEL, clearable=False, className="model-select")),
                _labeled("PATIENT", dcc.Dropdown(
                    id="patient-select", options=[{"label": p, "value": p} for p in PATIENTS],
                    value=INITIAL_PATIENT, clearable=False, searchable=True,
                    placeholder="Search patient ID...", className="patient-select")),
                _labeled("SLIDE", dcc.Dropdown(
                    id="slide-select", options=_slide_options(INITIAL_PATIENT, INITIAL_MODEL, INITIAL_SLIDE),
                    value=INITIAL_SLIDE, clearable=False, searchable=True, className="slide-select")),
            ]),
        ]),
        html.Div(id="notice-banner", className="notice-banner is-hidden", children=""),
        html.Div(id="kpi-row", className="kpi-row",
                 children=_kpis(INITIAL_PATIENT, INITIAL_MODEL, INITIAL_ROWS, len(INITIAL_ROWS))),
        html.Main(className="dashboard-main", children=[
            html.Section(className="primary-grid", children=[
                html.Article(className="card overview-card", children=[
                    html.Div(className="card-head", children=[
                        html.Div([html.H2("Slide Overview"),
                                  html.Small("Click a patch to open it in the viewer · the red box follows the viewer")]),
                    ]),
                    html.Div(className="filter-panel", children=[
                        html.Div(className="filter-labels", children=[
                            html.Div([html.Label("Min attention"),
                                      html.Span(_fmt(INITIAL_MIN), id="filter-min-value", className="filter-value")]),
                            html.Div([html.Label("Max attention"),
                                      html.Span(_fmt(INITIAL_MAX), id="filter-max-value", className="filter-value")]),
                        ]),
                        dcc.RangeSlider(
                            id="attention-range", min=INITIAL_MIN, max=INITIAL_MAX,
                            step=max((INITIAL_MAX - INITIAL_MIN) / 1000, 1e-9),
                            value=[INITIAL_MIN, INITIAL_MAX], marks=_marks(INITIAL_MIN, INITIAL_MAX),
                            allowCross=False, className="attention-slider"),
                        html.Div(className="filter-footer", children=[
                            html.Span(id="count-note", children=f"{len(INITIAL_ROWS):,} of {len(INITIAL_ROWS):,} patches visible"),
                            html.Button("Reset filter", id="reset-filter", n_clicks=0, className="reset-button"),
                        ]),
                    ]),
                    dcc.Graph(
                        id="overview-map", figure=INITIAL_FIGURE, className="overview-map",
                        config={"displayModeBar": True, "scrollZoom": True, "doubleClick": False,
                                "displaylogo": False, "modeBarButtonsToRemove": ["select2", "lasso2d"],
                                "responsive": True}),
                    html.Div(className="opacity-control", children=[
                        html.Label("Overlay opacity"),
                        dcc.Slider(id="overlay-opacity", min=0.05, max=1, step=0.05, value=0.78,
                                   marks={0.05: "0.05", 0.5: "0.50", 1: "1.00"},
                                   tooltip={"placement": "bottom", "always_visible": False}),
                    ]),
                    html.Div(className="attention-legend", children=[
                        html.Div(className="attention-gradient"),
                        html.Div(className="legend-ticks", children=[
                            html.Span(_fmt(INITIAL_MIN), id="legend-min"),
                            html.Span(_fmt((INITIAL_MIN + INITIAL_MAX) / 2), id="legend-mid"),
                            html.Span(_fmt(INITIAL_MAX), id="legend-max"),
                        ]),
                        html.Small("Softmax attention (yellow = low, purple = high)"),
                    ]),
                ]),
                html.Article(className="card viewer-card", children=[
                    html.Div(className="selected-heading", children=[
                        html.Div([
                            html.Span("SELECTED REGION", className="eyebrow"),
                            html.Div(className="region-title-row", children=[
                                html.Strong(f"R{INITIAL_SELECTION['rank']}", id="region-id"),
                                html.Span(
                                    f"Patient {INITIAL_PATIENT} · {PATCH_SIZE} × {PATCH_SIZE} px H&E patch",
                                    id="region-meta"),
                            ]),
                        ]),
                        html.Div(className="score-summary", children=[
                            html.Span("ATTENTION SCORE", className="eyebrow"),
                            html.Span(_fmt(INITIAL_SELECTION["score"]), id="region-score", className="score-value"),
                        ]),
                    ]),
                    html.Div(className="viewer-wrap", children=[
                        html.Div(id="osd-viewer", className="osd-viewer",
                                 title="Drag to pan · scroll to zoom · double-click to zoom in"),
                        html.Div(className="viewer-tools", children=[
                            html.Button("+", className="vbtn", title="Zoom in", **{"data-action": "zoom-in"}),
                            html.Button("−", className="vbtn", title="Zoom out", **{"data-action": "zoom-out"}),
                            html.Button("◎", className="vbtn", title="Fit selected patch", **{"data-action": "fit-patch"}),
                            html.Button("⤢", className="vbtn", title="Fit whole slide", **{"data-action": "fit-slide"}),
                        ]),
                    ]),
                    html.Div(className="viewer-caption", children=[
                        html.Span(
                            f"{INITIAL_SLIDE} · OME-TIFF level 0 · {INITIAL_DIMENSIONS[0]:,} × {INITIAL_DIMENSIONS[1]:,} px",
                            id="slide-dimensions"),
                        html.Span("Drag to pan · scroll to zoom"),
                    ]),
                ]),
            ]),
            html.Section(className="card gallery-card", children=[
                html.Div(className="card-head", children=[
                    html.Div([html.H2("High- vs. low-attention patches"),
                              html.Small("Within the current attention filter · click a thumbnail to jump to it")]),
                ]),
                html.Div(className="gallery-grid", children=[
                    html.Div([html.Div([html.Span(className="dot high"), "Most informative"], className="gallery-title"),
                              html.Div(INITIAL_HIGH, id="gallery-high", className="thumbs")]),
                    html.Div([html.Div([html.Span(className="dot low"), "Least informative"], className="gallery-title"),
                              html.Div(INITIAL_LOW, id="gallery-low", className="thumbs")]),
                ]),
                html.Small("High scores do not establish causality, and low scores do not prove that tissue is uninformative.",
                           className="gallery-note"),
            ]),
            html.Section(className="card patient-card", children=[
                html.Div(className="card-head", children=[
                    html.Div([html.H2("Selected Patient Details"),
                              html.Small(f"Position of {INITIAL_PATIENT} on each clinical scale",
                                         id="patient-details-subtitle")]),
                ]),
                html.Div(className="patient-details", children=[
                    html.Div(_clinical_panel(INITIAL_PATIENT), id="clinical-panel", className="clinical-fields"),
                    html.Div(_outcome_panel(INITIAL_PATIENT, INITIAL_MODEL), id="outcome-panel",
                             className="outcome-panel"),
                ]),
            ]),
        ]),
        dcc.Store(id="selection-store", data=INITIAL_SELECTION),
        dcc.Store(id="requested-slide-store"),
        dcc.Store(id="gallery-store", data=INITIAL_ITEMS),
        dcc.Store(id="thumb-store"),
        dcc.Store(id="slide-config-store", data={
            "patient_id": INITIAL_PATIENT,
            "tile_source": f"/slides/{INITIAL_SLIDE}{TILE_VERSION}.dzi",
            "selection": INITIAL_SELECTION,
        }),
        dcc.Store(id="viewer-command-store"),
    ],
)


# --------------------------------------------------------------------------- #
# Styling
# --------------------------------------------------------------------------- #

INLINE_CSS = r"""
:root{--ink:#1d2233;--muted:#6a7186;--line:#e5e8f1;--accent:#5b43d6;--accent-2:#14b8a6;--hot:#ff3b00;--card:#ffffff;
font-family:Inter,"Segoe UI",system-ui,Arial,sans-serif;color:var(--ink)}
*{box-sizing:border-box}
body{margin:0;min-width:360px;background:radial-gradient(1100px 520px at 8% -8%,#e8e4ff 0%,transparent 62%),radial-gradient(900px 480px at 100% 0%,#dcf7f2 0%,transparent 58%),#f5f6fb;background-attachment:fixed}
.dashboard-shell{max-width:1560px;margin:0 auto;padding:22px 26px 36px}
h2{margin:0;font-size:15px;font-weight:700}
.topbar{display:flex;align-items:center;justify-content:space-between;gap:24px;margin-bottom:16px;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:12px}
.brand-mark{width:34px;height:34px;border-radius:11px;background:linear-gradient(135deg,var(--accent-2),var(--accent) 72%);box-shadow:0 6px 16px rgba(91,67,214,.28)}
.brand strong{display:block;font-size:18px;letter-spacing:-.01em}.brand small{display:block;margin-top:3px;color:var(--muted);font-size:12px}
.selectors{display:flex;gap:12px;flex-wrap:wrap}.sel-group{display:flex;flex-direction:column;gap:4px}
.sel-caption{color:var(--muted);font-size:10px;font-weight:700;letter-spacing:.09em}
.model-select{width:190px}.patient-select{width:200px}.slide-select{width:290px}
.selectors .Select-control,.selectors .dash-dropdown{border-radius:10px!important;border-color:var(--line)!important;font-size:13px}
.notice-banner{display:flex;align-items:center;gap:10px;margin-bottom:12px;padding:11px 16px;border-radius:12px;font-size:13px;line-height:1.45;border:1px solid #fde1a6;background:#fff8e6;color:#7a5200}
.notice-banner.is-hidden{display:none}.notice-banner.is-info{border-color:#cfe0ff;background:#eef4ff;color:#27468a}
.kpi-row{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px;margin-bottom:14px}
.kpi{padding:12px 16px;border:1px solid var(--line);border-radius:14px;background:var(--card);box-shadow:0 1px 3px rgba(26,30,60,.04)}
.kpi small{display:block;color:var(--muted);font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.06em}
.kpi strong{display:block;margin-top:5px;font-size:16px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.dashboard-main{display:grid;gap:16px}
.primary-grid{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,4fr);gap:16px;align-items:stretch}
.card{min-width:0;border:1px solid var(--line);border-radius:18px;background:var(--card);box-shadow:0 8px 28px rgba(26,30,60,.06)}
.card-head{display:flex;align-items:flex-start;justify-content:space-between;margin-bottom:12px}
.card-head small{display:block;margin-top:4px;color:var(--muted);font-size:12px}
.overview-card{display:flex;flex-direction:column;padding:18px}
.filter-panel{padding:12px 14px 8px;border:1px solid var(--line);border-radius:12px;background:#fafbff}
.filter-labels{display:flex;gap:12px}.filter-labels>div{flex:1}
.filter-labels label,.opacity-control label{display:block;margin-bottom:5px;color:var(--muted);font-size:11px;font-weight:600}
.filter-value{display:block;padding:7px 10px;border:1px solid var(--line);border-radius:8px;background:#fff;color:var(--ink);font-size:13px;font-variant-numeric:tabular-nums;text-align:right}
.attention-slider{margin:16px 8px 22px}
.attention-slider input{display:none!important}
.attention-slider .rc-slider-track{background:var(--accent)}.attention-slider .rc-slider-handle{border-color:var(--accent)}
.attention-slider .rc-slider-mark-text,.opacity-control .rc-slider-mark-text{font-size:10px;color:var(--muted)}
.filter-footer{display:flex;align-items:center;justify-content:space-between;color:var(--muted);font-size:12px;padding-bottom:4px}
.reset-button{padding:6px 12px;border:1px solid var(--line);border-radius:8px;background:#fff;color:var(--accent);font-size:12px;font-weight:600;cursor:pointer}
.reset-button:hover{background:#f1eeff}
.overview-map{flex:1;width:100%;min-height:620px;margin-top:12px;border-radius:12px;background:#eceef5;overflow:hidden}
.overview-map .js-plotly-plot,.overview-map .plot-container,.overview-map .svg-container{width:100%!important;height:100%!important}
.opacity-control{margin:12px 6px 0}
.attention-legend{margin:14px 6px 0;text-align:center}
.attention-gradient{height:9px;border-radius:9px;background:linear-gradient(90deg,#fde725,#6ece58,#35b779,#26828e,#31688e,#3e4989,#482878,#440154)}
.legend-ticks{display:flex;justify-content:space-between;margin:5px 0 2px;color:var(--muted);font-size:11px;font-variant-numeric:tabular-nums}
.attention-legend small{color:var(--muted);font-size:11px}
.viewer-card{display:flex;flex-direction:column;padding:18px}
.selected-heading{display:flex;align-items:center;justify-content:space-between;gap:12px;padding-bottom:14px;border-bottom:1px solid var(--line)}
.eyebrow{display:block;color:var(--muted);font-size:10px;font-weight:700;letter-spacing:.09em}
.region-title-row{display:flex;align-items:baseline;gap:10px;margin-top:6px}.region-title-row strong{font-size:24px}
.region-title-row span{color:var(--muted);font-size:12px}
.score-summary{flex-shrink:0;padding-left:16px;border-left:1px solid var(--line);text-align:right}
.score-value{display:block;margin-top:4px;color:var(--accent);font-size:26px;font-weight:800;font-variant-numeric:tabular-nums}
.viewer-wrap{position:relative;margin-top:14px}
.osd-viewer{position:relative!important;width:100%;height:clamp(560px,76vh,820px)!important;overflow:hidden;border-radius:12px;background:#ececf1;cursor:grab;border:1px solid var(--line)}
.tile-warning{position:absolute;left:12px;bottom:12px;z-index:25;padding:6px 10px;border-radius:8px;background:rgba(255,235,230,.95);color:#8a2d2d;font-size:12px}
.osd-viewer:active{cursor:grabbing}
.viewer-tools{position:absolute;top:12px;left:12px;z-index:30;display:flex;flex-direction:column;gap:6px}
.vbtn{width:34px;height:34px;border:1px solid var(--line);border-radius:10px;background:rgba(255,255,255,.94);color:var(--ink);font-size:17px;line-height:1;cursor:pointer;box-shadow:0 2px 8px rgba(26,30,60,.14)}
.vbtn:hover{background:#f1eeff;color:var(--accent)}
.patch-highlight{border:3px solid var(--hot);background:transparent;box-shadow:0 0 0 2px rgba(255,255,255,.75);pointer-events:none}
.viewer-error{display:flex;flex-direction:column;height:100%;align-items:center;justify-content:center;padding:20px;text-align:center;color:#8a2d2d;font-size:13px}
.viewer-error img{max-width:70%;max-height:70%;margin-bottom:12px;border-radius:10px}.viewer-error small{display:block;margin-top:8px;color:#777;font-size:11px}
.viewer-caption{display:flex;justify-content:space-between;gap:8px;padding:10px 2px 0;color:var(--muted);font-size:12px}
.gallery-card{padding:18px}
.gallery-grid{display:grid;grid-template-columns:1fr 1fr;gap:22px}
.gallery-title{display:flex;align-items:center;gap:8px;margin-bottom:10px;font-size:13px;font-weight:700}
.dot{width:10px;height:10px;border-radius:50%}.dot.high{background:#440154}.dot.low{background:#fde725;border:1px solid #d9c400}
.thumbs{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}
.thumb{padding:0;border:2px solid transparent;border-radius:12px;background:#fff;cursor:pointer;overflow:hidden;text-align:left;box-shadow:0 2px 8px rgba(26,30,60,.10);transition:transform .12s,border-color .12s}
.thumb:hover{transform:translateY(-2px);border-color:var(--accent)}
.thumb img{display:block;width:100%;aspect-ratio:1/1;object-fit:cover;background:#ececf1}
.thumb-meta{display:flex;flex-direction:column;padding:6px 8px 7px;font-size:12px}.thumb-meta small{color:var(--muted);font-size:10px}
.thumb.high{border-bottom:3px solid #440154}.thumb.low{border-bottom:3px solid #fde725}
.gallery-note{display:block;margin-top:14px;color:var(--muted);font-size:11px}
.patient-card{padding:18px}
.patient-details{display:flex;gap:26px;align-items:stretch;flex-wrap:wrap}
.clinical-fields{display:grid;flex:1 1 55%;grid-template-columns:repeat(3,minmax(120px,1fr));gap:12px 16px}
.clinical-item{padding:10px 12px;border:1px solid var(--line);border-radius:12px;background:#fafbff;font-size:13px}
.clinical-item small{display:block;color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.05em}.clinical-item strong{display:block;margin-top:5px}
.outcome-panel{flex:1 1 34%;min-width:280px;padding:14px;border:1px solid var(--line);border-radius:14px;background:#fafbff;font-size:13px;color:var(--muted)}
.oc-head{display:flex;align-items:baseline;justify-content:space-between;margin-bottom:10px;color:var(--ink)}.oc-note{color:var(--muted);font-size:11px}
.oc-grid{display:grid;grid-template-columns:90px 1fr 1fr;gap:8px;align-items:stretch}
.oc-col{text-align:center;color:var(--muted);font-size:11px;font-weight:600}.oc-row{display:flex;align-items:center;color:var(--muted);font-size:11px;font-weight:600}
.oc-cell{display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:58px;padding:8px;border:1px dashed var(--line);border-radius:10px;background:#fff;color:#a0a5b8;font-size:12px;text-align:center}
.oc-cell small{margin-top:3px;font-size:9px;letter-spacing:.08em;font-weight:700}
.oc-cell.active{border:1px solid transparent;color:#fff;font-weight:700}.oc-cell.active.good{background:linear-gradient(135deg,#0f9d8a,#14b8a6)}.oc-cell.active.bad{background:linear-gradient(135deg,#c2410c,#ef4444)}
@media(max-width:1100px){.primary-grid{grid-template-columns:1fr}.kpi-row{grid-template-columns:repeat(2,1fr)}.gallery-grid{grid-template-columns:1fr}}
@media(max-width:700px){.dashboard-shell{padding:14px 12px 24px}.thumbs{grid-template-columns:repeat(3,1fr)}.clinical-fields{grid-template-columns:repeat(2,1fr)}.overview-map{min-height:380px}.osd-viewer{height:420px!important}.selected-heading{flex-direction:column;align-items:flex-start}}
"""


# --------------------------------------------------------------------------- #
# Browser-side viewer (OpenSeadragon) + live viewport rectangle on the overview
# --------------------------------------------------------------------------- #

VIEWER_JS = r"""
(function () {
  var PATCH = __PATCH__;
  var viewer = null, overlayEl = null, pendingSelection = null, currentSource = null, fallbackShown = false;

  function box() { return document.getElementById("osd-viewer"); }

  function showFallback(cfg) {
    var el = box(); if (!el || fallbackShown) return; fallbackShown = true;
    var m = /\/slides\/(.+)\.dzi/.exec(cfg.tile_source || ""), s = cfg.selection || {}, img = "";
    if (m) img = "<img src='/slides/" + m[1] + "/patch/" + s.x + "/" + s.y + ".jpg'>";
    el.innerHTML = "<div class='viewer-error'>" + img +
      "Interactive zoom needs the OpenSeadragon library (could not be downloaded).<small>Check your internet connection and reload. Showing the selected patch only.</small></div>";
  }

  function focusPatch(s, animate) {
    if (!viewer || !s || viewer.world.getItemCount() === 0) return;
    var vp = viewer.viewport;
    if (overlayEl) { viewer.removeOverlay(overlayEl); overlayEl = null; }
    overlayEl = document.createElement("div");
    overlayEl.className = "patch-highlight";
    viewer.addOverlay({element: overlayEl, location: vp.imageToViewportRectangle(+s.x, +s.y, PATCH, PATCH)});
    var pad = PATCH * 1.5;
    vp.fitBounds(vp.imageToViewportRectangle(+s.x - pad, +s.y - pad, PATCH + 2 * pad, PATCH + 2 * pad), !animate);
  }

  // Keep the red rectangle on the left overview in sync with the viewer.
  function syncViewport() {
    if (!viewer || viewer.world.getItemCount() === 0 || !window.Plotly) return;
    var gd = document.querySelector("#overview-map .js-plotly-plot");
    if (!gd || !gd.data) return;
    var idx = -1;
    for (var i = 0; i < gd.data.length; i++) { if (gd.data[i].name === "wsi-viewport") { idx = i; break; } }
    if (idx < 0) return;
    var size = viewer.world.getItemAt(0).getContentSize();
    var r = viewer.viewport.viewportToImageRectangle(viewer.viewport.getBounds(true));
    var x0 = Math.max(0, r.x), y0 = Math.max(0, r.y);
    var x1 = Math.min(size.x, r.x + r.width), y1 = Math.min(size.y, r.y + r.height);
    var t = gd.data[idx];
    if (t.x && t.y && t.x.length === 5 && Math.abs(t.x[0] - x0) < 1 && Math.abs(t.x[1] - x1) < 1 &&
        Math.abs(t.y[0] - y0) < 1 && Math.abs(t.y[2] - y1) < 1) return;
    Plotly.restyle(gd, {x: [[x0, x1, x1, x0, x0]], y: [[y0, y0, y1, y1, y0]]}, [idx]);
  }

  function start() {
    var el = box(), cfg = window.attentionDashboardInitialSlide;
    if (viewer || !el || !cfg) return;
    if (!window.OpenSeadragon) return;
    pendingSelection = cfg.selection; currentSource = cfg.tile_source;
    viewer = OpenSeadragon({
      element: el, tileSources: cfg.tile_source, showNavigationControl: false,
      showNavigator: true, navigatorPosition: "BOTTOM_RIGHT", navigatorSizeRatio: 0.2, navigatorAutoFade: false,
      animationTime: 0.35, blendTime: 0.1, visibilityRatio: 0.2, minZoomImageRatio: 0.6, maxZoomPixelRatio: 4,
      gestureSettingsMouse: {clickToZoom: false, dblClickToZoom: true, dragToPan: true, scrollToZoom: true}
    });
    viewer.addHandler("open", function () {
      if (viewer.forceResize) viewer.forceResize();
      focusPatch(pendingSelection, false); syncViewport();
    });
    viewer.addHandler("tile-load-failed", function (event) {
      if (el.querySelector(".tile-warning")) return;
      var note = document.createElement("div"); note.className = "tile-warning";
      note.textContent = "Some slide tiles failed to load (" + (event && event.message ? event.message : "error") +
        "). Open /debug/<slide id> or check the terminal.";
      el.appendChild(note);
    });
    window.setTimeout(function () { if (viewer && viewer.forceResize) { viewer.forceResize(); syncViewport(); } }, 400);
    viewer.addHandler("open-failed", function (event) {
      el.innerHTML = "<div class='viewer-error'>Unable to open the OME-TIFF viewer.<small>" +
        (event && event.message ? event.message : "Tile request failed") + "</small></div>";
    });
    ["animation", "animation-finish", "pan", "zoom", "resize"].forEach(function (name) {
      viewer.addHandler(name, syncViewport);
    });
  }

  window.attentionDashboardLoadSlide = function (config) {
    window.attentionDashboardInitialSlide = config;
    pendingSelection = config.selection;
    start();
    if (!viewer) { if (!window.OpenSeadragon) showFallback(config); return; }
    if (currentSource === config.tile_source) {
      if (viewer.world.getItemCount() > 0) focusPatch(config.selection, true);
      return;
    }
    currentSource = config.tile_source;
    viewer.open(config.tile_source);
  };

  document.addEventListener("click", function (event) {
    var button = event.target.closest ? event.target.closest("[data-action]") : null;
    if (!button || !viewer || viewer.world.getItemCount() === 0) return;
    var action = button.getAttribute("data-action"), vp = viewer.viewport;
    if (action === "zoom-in") { vp.zoomBy(1.6); vp.applyConstraints(); }
    else if (action === "zoom-out") { vp.zoomBy(1 / 1.6); vp.applyConstraints(); }
    else if (action === "fit-slide") { vp.goHome(); }
    else if (action === "fit-patch") { focusPatch(pendingSelection, true); }
  });

  window.addEventListener("load", function () {
    window.setTimeout(start, 400);
    window.setTimeout(function () {
      if (!viewer && !window.OpenSeadragon && window.attentionDashboardInitialSlide) showFallback(window.attentionDashboardInitialSlide);
    }, 4000);
  });
  var observer = new MutationObserver(function () { start(); if (viewer) observer.disconnect(); });
  observer.observe(document.documentElement, {childList: true, subtree: true});
  window.setInterval(syncViewport, 150);
}());
"""


app.index_string = """<!DOCTYPE html>
<html><head>
{%metas%}<title>H&amp;E Attention Visualization</title>{%favicon%}{%css%}
<script src="https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.1/openseadragon.min.js"></script>
<script>window.OpenSeadragon||document.write('<script src="https://cdn.jsdelivr.net/npm/openseadragon@4.1.1/build/openseadragon/openseadragon.min.js"><\\/script>');</script>
<style>__INLINE_CSS__</style>
<script>window.attentionDashboardInitialSlide=__INITIAL_SLIDE__;</script>
</head><body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}
<script>__VIEWER_JS__</script>
</footer></body></html>"""
app.index_string = (
    app.index_string
    .replace("__INLINE_CSS__", INLINE_CSS)
    .replace("__VIEWER_JS__", VIEWER_JS.replace("__PATCH__", str(PATCH_SIZE)))
    .replace("__INITIAL_SLIDE__", json.dumps({
        "patient_id": INITIAL_PATIENT,
        "tile_source": f"/slides/{INITIAL_SLIDE}{TILE_VERSION}.dzi",
        "selection": INITIAL_SELECTION,
    }))
)


# --------------------------------------------------------------------------- #
# Callbacks
# --------------------------------------------------------------------------- #

def _banner(message: str, kind: str = "is-warn") -> tuple[str, str]:
    return message, f"notice-banner {kind}"


@app.callback(
    Output("patient-select", "value"),
    Output("model-select", "value"),
    Output("requested-slide-store", "data"),
    Output("notice-banner", "children"),
    Output("notice-banner", "className"),
    Input("interface-url", "search"),
)
def route_from_url(search: str | None) -> tuple[Any, ...]:
    """Open the patient/model/slide requested by Interface 1, with a random fallback."""
    params = parse_qs((search or "").lstrip("?"))
    first = lambda name: (params.get(name) or [None])[0]  # noqa: E731
    patient = (first("patient_id") or first("patient") or "").strip() or None
    model_query = first("model") or first("encoder")
    slide_query = (first("slide_id") or first("slide") or "").strip() or None
    if not patient and not model_query:
        return no_update, no_update, no_update, no_update, no_update

    model = _resolve_model(model_query)
    notes: list[str] = []
    if model_query and model is None:
        notes.append(f"Model “{model_query}” has no attention data here.")

    if model is None and patient:
        for candidate in MODELS:
            if not _attention_rows(patient, candidate).empty:
                model = candidate
                break
    if model is None:
        model = INITIAL_MODEL

    if patient and not _attention_rows(patient, model).empty:
        valid_slide = slide_query if slide_query in set(_attention_rows(patient, model)["deid_slide_name"]) else None
        if slide_query and not valid_slide:
            notes.append(f"Slide {slide_query} is not available; showing the strongest-attention slide instead.")
        message, css = _banner(" ".join(notes), "is-info") if notes else ("", "notice-banner is-hidden")
        return patient, model, valid_slide, message, css

    # The requested patient has no OME-TIFF/attention data for this encoder: pick another one.
    pool = _patients_with_model(model)
    wanted = _recurrence_label(patient) if patient else None
    if wanted is not None:
        same_outcome = [p for p in pool if _recurrence_label(p) == wanted]
        pool = same_outcome or pool
    substitute = random.choice(pool)
    who = f"Patient {patient}" if patient else "The requested patient"
    outcome_note = " with the same recurrence outcome" if wanted is not None and _recurrence_label(substitute) == wanted else ""
    notes.append(
        f"{who} has no OME-TIFF slide for {model}. Showing random patient {substitute}{outcome_note} "
        f"that has attention scores for the same encoder."
    )
    message, css = _banner(" ".join(notes))
    return substitute, model, None, message, css


@app.callback(
    Output("slide-select", "options"),
    Output("slide-select", "value"),
    Input("model-select", "value"),
    Input("patient-select", "value"),
    Input("requested-slide-store", "data"),
)
def update_slide_choices(model: str, patient: str, requested_slide: str | None) -> tuple[list[dict[str, str]], str]:
    model = _canonical_model(model)
    options = _slide_options(patient, model, requested_slide)
    values = {option["value"] for option in options}
    selected = requested_slide if requested_slide in values else _slide_id(patient, model)
    return options, selected


@app.callback(
    Output("attention-range", "min"),
    Output("attention-range", "max"),
    Output("attention-range", "value"),
    Output("attention-range", "step"),
    Output("attention-range", "marks"),
    Output("selection-store", "data"),
    Output("overview-map", "figure"),
    Output("clinical-panel", "children"),
    Output("patient-details-subtitle", "children"),
    Output("filter-min-value", "children"),
    Output("filter-max-value", "children"),
    Output("legend-min", "children"),
    Output("legend-mid", "children"),
    Output("legend-max", "children"),
    Output("region-id", "children"),
    Output("region-meta", "children"),
    Output("region-score", "children"),
    Output("slide-dimensions", "children"),
    Output("count-note", "children"),
    Output("gallery-high", "children"),
    Output("gallery-low", "children"),
    Output("gallery-store", "data"),
    Output("outcome-panel", "children"),
    Output("kpi-row", "children"),
    Input("model-select", "value"),
    Input("patient-select", "value"),
    Input("slide-select", "value"),
    Input("attention-range", "value"),
    Input("overview-map", "clickData"),
    Input("reset-filter", "n_clicks"),
    Input("overlay-opacity", "value"),
    Input("thumb-store", "data"),
    State("selection-store", "data"),
)
def update_dashboard(
    model: str,
    patient: str,
    selected_slide: str | None,
    score_range: list[float] | None,
    click_data: dict[str, Any] | None,
    _reset_clicks: int,
    overlay_opacity: float,
    thumb: dict[str, Any] | None,
    selection: dict[str, Any] | None,
) -> tuple[Any, ...]:
    trigger = ctx.triggered_id
    model = _canonical_model(model)
    slide = _slide_id(patient, model, selected_slide)
    rows = _patches(model, patient, slide)
    minimum, maximum = float(rows.attention_softmax.min()), float(rows.attention_softmax.max())

    context_changed = trigger in (None, "model-select", "patient-select", "slide-select")
    if context_changed or trigger == "reset-filter" or not score_range:
        bounded = [minimum, maximum]
    else:
        bounded = [max(minimum, float(score_range[0])), min(maximum, float(score_range[1]))]
        if bounded[0] > bounded[1]:
            bounded = [minimum, maximum]

    if trigger == "overview-map" and click_data and click_data.get("points"):
        point = click_data["points"][0].get("customdata")
        if point:
            selection = {"rank": int(point[0]), "x": int(point[1]), "y": int(point[2]),
                         "score": float(point[3]), "slide_id": slide, "patient_id": patient}
    elif trigger == "thumb-store" and thumb and thumb.get("slide_id") == slide and thumb.get("patient_id") == patient:
        selection = {key: thumb[key] for key in ("rank", "x", "y", "score", "slide_id", "patient_id")}

    if not selection or selection.get("slide_id") != slide or selection.get("patient_id") != patient:
        selection = _initial_selection(model, patient, slide)
    else:  # the same patch can carry a different score for another model
        match = rows[(rows.x == int(selection["x"])) & (rows.y == int(selection["y"]))]
        selection = _selection_from_row(match.iloc[0], slide, patient) if not match.empty \
            else _initial_selection(model, patient, slide)

    low, high = bounded
    visible = rows[rows.attention_softmax.between(low, high)]
    dimensions, _ = _overview(slide)
    gallery_high, gallery_low, gallery_items = _build_gallery(visible, slide, patient)
    figure = _figure(model, patient, slide, bounded, selection, float(overlay_opacity or 0.78))
    return (
        minimum, maximum, bounded, max((maximum - minimum) / 1000, 1e-9), _marks(minimum, maximum),
        selection, figure, _clinical_panel(patient),
        f"Position of {patient} on each clinical scale",
        _fmt(low), _fmt(high), _fmt(minimum), _fmt((minimum + maximum) / 2), _fmt(maximum),
        f"R{selection['rank']}",
        f"Patient {patient} · {PATCH_SIZE} × {PATCH_SIZE} px H&E patch · OME-TIFF ({selection['x']:,}, {selection['y']:,})",
        _fmt(selection["score"]),
        f"{slide} · OME-TIFF level 0 · {dimensions[0]:,} × {dimensions[1]:,} px",
        f"{len(visible):,} of {len(rows):,} patches visible",
        gallery_high, gallery_low, gallery_items,
        _outcome_panel(patient, model),
        _kpis(patient, model, rows, len(visible)),
    )


@app.callback(
    Output("thumb-store", "data"),
    Input({"type": "patch-thumb", "index": ALL}, "n_clicks"),
    State("gallery-store", "data"),
    prevent_initial_call=True,
)
def thumbnail_click(clicks: list[int | None], items: list[dict[str, Any]] | None) -> Any:
    trigger = ctx.triggered_id
    if not isinstance(trigger, dict) or not items or not ctx.triggered[0].get("value"):
        return no_update
    index = int(trigger["index"])
    if index >= len(items):
        return no_update
    return {**items[index], "nonce": int(sum(c or 0 for c in clicks))}


@app.callback(
    Output("slide-config-store", "data"),
    Input("model-select", "value"),
    Input("patient-select", "value"),
    Input("slide-select", "value"),
    Input("selection-store", "data"),
)
def update_slide_config(
    model: str,
    patient: str,
    selected_slide: str | None,
    selection: dict[str, Any] | None,
) -> dict[str, Any]:
    model = _canonical_model(model)
    slide = _slide_id(patient, model, selected_slide)
    if not selection or selection.get("patient_id") != patient or selection.get("slide_id") != slide:
        selection = _initial_selection(model, patient, slide)
    return {"patient_id": patient, "tile_source": f"/slides/{slide}{TILE_VERSION}.dzi", "selection": selection}


app.clientside_callback(
    """
    function (config) {
        if (config && window.attentionDashboardLoadSlide) {
            window.attentionDashboardLoadSlide(config);
        }
        return config;
    }
    """,
    Output("viewer-command-store", "data"),
    Input("slide-config-store", "data"),
    prevent_initial_call=True,
)


# --------------------------------------------------------------------------- #
# Launcher
# --------------------------------------------------------------------------- #

def _load_interface1():
    """Import interface1.py (the new Interface 1) from next to this file, or from the data folder."""
    for cand in (HERE / "interface1.py", DATA_DIR / "interface1.py", HERE.parent / "interface1.py"):
        if cand.is_file():
            spec = importlib.util.spec_from_file_location("interface1", cand)
            module = importlib.util.module_from_spec(spec)
            sys.modules["interface1"] = module
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError("interface1.py was not found next to main_frame.py.")


def _port_in_use(port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        return probe.connect_ex(("127.0.0.1", port)) == 0


def run_unified() -> None:
    """Start Interface 1 (port 8050, background thread) and Interface 2 (port 8051, main thread)."""
    for port in (INTERFACE1_PORT, INTERFACE2_PORT):
        if _port_in_use(port):
            raise RuntimeError(f"Port {port} is already in use. Stop the old interface process "
                               f"before starting the unified launcher.")
    os.environ["INTERFACE2_URL"] = f"http://127.0.0.1:{INTERFACE2_PORT}"   # read by interface1.py when it loads
    interface1 = _load_interface1()
    if hasattr(interface1, "prefetch_all_patches"):          # warm the hover-patch cache in the background
        threading.Thread(target=interface1.prefetch_all_patches, daemon=True, name="patch-cache").start()
    threading.Thread(
        target=interface1.app.run,
        kwargs={"host": "127.0.0.1", "port": INTERFACE1_PORT, "debug": False, "dev_tools_ui": False},
        name="interface1-server", daemon=True,
    ).start()
    print(f"Data folder: {DATA_DIR}")
    print(f"Interface 1: http://127.0.0.1:{INTERFACE1_PORT}")
    print(f"Interface 2: http://127.0.0.1:{INTERFACE2_PORT}")
    print("Click a patient dot in Interface 1 to open the linked OME-TIFF view.")
    app.run(host="127.0.0.1", port=INTERFACE2_PORT, debug=False)


if __name__ == "__main__":
    if "--only2" in sys.argv:
        print(f"Interface 2 only: http://127.0.0.1:{INTERFACE2_PORT}")
        app.run(host="127.0.0.1", port=INTERFACE2_PORT, debug=False)
    else:
        run_unified()