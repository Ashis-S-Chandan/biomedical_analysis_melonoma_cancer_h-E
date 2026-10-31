"""Interactive H&E attention viewer for a local SVS and patch-attention CSV."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path
import tempfile
import threading
from typing import Any

import openslide
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
from flask import Response
from openslide.deepzoom import DeepZoomGenerator
from PIL import Image


APP_DIR = Path(__file__).resolve().parent
PATCH_SIZE = 512
DEEPZOOM_TILE_SIZE = 256
OVERVIEW_SIZE = 1200
MAX_SOURCE_PIXELS_PER_READ = 4_000_000
VIRIDIS = (
    (0.0, (253, 231, 37)),
    (0.111, (181, 222, 43)),
    (0.222, (109, 205, 89)),
    (0.333, (53, 183, 121)),
    (0.444, (31, 158, 137)),
    (0.556, (38, 130, 142)),
    (0.667, (49, 104, 142)),
    (0.778, (62, 73, 137)),
    (0.889, (72, 40, 120)),
    (1.0, (68, 1, 84)),
)


def find_attention_csv() -> Path:
    matches = sorted(APP_DIR.glob("patch_attention_*.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(
            "Expected exactly one patch_attention_*.csv beside interface2.py; "
            f"found {len(matches)}."
        )
    return matches[0]


def find_combined_attention_csv() -> Path:
    matches = sorted(APP_DIR.glob("combined_attention*.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(
            "Expected exactly one combined_attention*.csv beside interface2.py; "
            f"found {len(matches)}."
        )
    return matches[0]


def find_slides() -> dict[str, Path]:
    slides = sorted(APP_DIR.glob("*.svs"))
    if not slides:
        raise FileNotFoundError(f"No SVS slide was found in {APP_DIR}.")
    slide_paths: dict[str, Path] = {}
    for slide_path in slides:
        patient_id = slide_path.stem.split("_", 1)[0]
        if patient_id in slide_paths:
            raise ValueError(
                f"Multiple SVS files start with patient ID {patient_id}: "
                f"{slide_paths[patient_id].name} and {slide_path.name}."
            )
        slide_paths[patient_id] = slide_path
    return slide_paths


def load_attention_scores(csv_path: Path) -> dict[tuple[str, int], float]:
    scores: dict[tuple[str, int], float] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"patient_id", "rank", "attention_softmax"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"{csv_path.name} is missing required columns: {', '.join(sorted(missing))}."
            )

        for row in reader:
            patient_id = row["patient_id"].strip()
            rank = int(row["rank"])
            score = float(row["attention_softmax"])
            if not math.isfinite(score):
                raise ValueError(
                    f"Non-finite combined attention score for {patient_id} rank {rank}."
                )
            key = (patient_id, rank)
            if key in scores and scores[key] != score:
                raise ValueError(
                    f"Conflicting combined attention scores for {patient_id} rank {rank}."
                )
            scores[key] = score
    return scores


def load_patches(
    csv_path: Path,
    patient_id: str,
    dimensions: tuple[int, int],
    combined_scores: dict[tuple[str, int], float],
) -> list[dict[str, Any]]:
    slide_width, slide_height = dimensions
    patches: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"patient_id", "rank", "attention_softmax", "slide_deid_id", "x", "y"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"{csv_path.name} is missing required columns: {', '.join(sorted(missing))}."
            )

        for row in reader:
            if row["patient_id"].strip() != patient_id:
                continue
            x = int(row["x"])
            y = int(row["y"])
            rank = int(row["rank"])
            score = combined_scores.get(
                (patient_id, rank),
                float(row["attention_softmax"]),
            )
            if not math.isfinite(score):
                raise ValueError(f"Non-finite attention score for patch rank {rank}.")
            if x < 0 or y < 0 or x + PATCH_SIZE > slide_width or y + PATCH_SIZE > slide_height:
                raise ValueError(
                    f"Patch rank {rank} at ({x}, {y}) extends outside the "
                    f"{slide_width} x {slide_height} SVS."
                )
            patches.append(
                {
                    "rank": rank,
                    "patient_id": patient_id,
                    "score": score,
                    "slide_id": row["slide_deid_id"],
                    "x": x,
                    "y": y,
                }
            )

    if not patches:
        raise ValueError(
            f"No attention patches in {csv_path.name} match the SVS patient ID {patient_id}."
        )
    return sorted(patches, key=lambda patch: patch["rank"])


class SlideContext:
    def __init__(self, patient_id: str, path: Path) -> None:
        self.patient_id = patient_id
        self.path = path
        self.slide = openslide.OpenSlide(str(path))
        self.dimensions = self.slide.dimensions
        self.patches = load_patches(
            CSV_PATH,
            patient_id,
            self.dimensions,
            COMBINED_ATTENTION_SCORES,
        )
        self.deepzoom = DeepZoomGenerator(
            self.slide,
            tile_size=DEEPZOOM_TILE_SIZE,
            overlap=1,
            limit_bounds=True,
        )
        self.overview: Image.Image | None = None
        self.overview_bytes: bytes | None = None
        self.overview_dzi_level = 0


def get_slide_context(patient_id: str) -> SlideContext:
    if patient_id not in SLIDE_PATHS:
        raise KeyError(f"No SVS slide is registered for patient ID {patient_id}.")
    with CONTEXT_LOCK:
        if patient_id not in SLIDE_CONTEXTS:
            SLIDE_CONTEXTS[patient_id] = SlideContext(
                patient_id,
                SLIDE_PATHS[patient_id],
            )
    return SLIDE_CONTEXTS[patient_id]


def ensure_slide_overview(context: SlideContext) -> None:
    if context.overview is not None:
        return
    with OVERVIEW_LOCK:
        if context.overview is not None:
            return
        context.overview = load_or_build_overview(context)
        context.overview_dzi_level = max(
            (
                level
                for level, dimensions in enumerate(context.deepzoom.level_dimensions)
                if dimensions[0] <= context.overview.width
                and dimensions[1] <= context.overview.height
            ),
            default=0,
        )
        overview_bytes = io.BytesIO()
        context.overview.save(overview_bytes, format="JPEG", quality=88)
        context.overview_bytes = overview_bytes.getvalue()


def viridis_color(value: float, minimum: float, maximum: float) -> str:
    normalized = 0.5 if maximum <= minimum else (value - minimum) / (maximum - minimum)
    normalized = min(1.0, max(0.0, normalized))
    for index in range(1, len(VIRIDIS)):
        upper_position, upper_color = VIRIDIS[index]
        if normalized <= upper_position:
            lower_position, lower_color = VIRIDIS[index - 1]
            fraction = (normalized - lower_position) / (upper_position - lower_position)
            channels = tuple(
                round(start + (end - start) * fraction)
                for start, end in zip(lower_color, upper_color)
            )
            return f"rgb({channels[0]},{channels[1]},{channels[2]})"
    return "rgb(68,1,84)"


def selected_patch(patch: dict[str, Any]) -> dict[str, Any]:
    return {
        "patient_id": patch["patient_id"],
        "rank": patch["rank"],
        "score": patch["score"],
        "slide_id": patch["slide_id"],
        "x": patch["x"],
        "y": patch["y"],
    }


def build_overview(
    patches: list[dict[str, Any]],
    dimensions: tuple[int, int],
    score_range: list[float] | tuple[float, float],
    selection: dict[str, Any] | None,
    patient_id: str,
    viewport_state: dict[str, Any] | None = None,
) -> tuple[go.Figure, int]:
    slide_width, slide_height = dimensions
    score_min = min(patch["score"] for patch in patches)
    score_max = max(patch["score"] for patch in patches)
    low, high = sorted((float(score_range[0]), float(score_range[1])))
    visible = [patch for patch in patches if low <= patch["score"] <= high]

    figure = go.Figure()
    figure.add_layout_image(
        source=f"/slides/{patient_id}/overview.jpg",
        xref="x",
        yref="y",
        x=0,
        y=0,
        sizex=slide_width,
        sizey=slide_height,
        sizing="stretch",
        layer="below",
    )

    x_range = [0, slide_width]
    y_range = [slide_height, 0]
    if viewport_state:
        x_range = _read_axis_range(viewport_state, "xaxis", x_range)
        y_range = _read_axis_range(viewport_state, "yaxis", y_range)

    figure.update_layout(
        shapes=[
            {
                "type": "rect",
                "x0": patch["x"],
                "y0": patch["y"],
                "x1": patch["x"] + PATCH_SIZE,
                "y1": patch["y"] + PATCH_SIZE,
                "line": {"color": "rgba(0,0,0,0)", "width": 0},
                "fillcolor": viridis_color(patch["score"], score_min, score_max),
                "opacity": 0.82,
                "layer": "above",
            }
            for patch in visible
        ],
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        autosize=True,
        showlegend=False,
        hovermode="closest",
        dragmode="pan",
        paper_bgcolor="#f7f7f6",
        plot_bgcolor="#f7f7f6",
        xaxis={
            "range": x_range,
            "visible": False,
            "fixedrange": False,
            "constrain": "domain",
        },
        yaxis={
            "range": y_range,
            "visible": False,
            "fixedrange": False,
            "scaleanchor": "x",
            "scaleratio": 1,
            "constrain": "domain",
        },
        clickmode="event",
        uirevision=f"slide-overview-{patient_id}",
    )

    figure.add_trace(
        go.Scatter(
            x=[patch["x"] + PATCH_SIZE / 2 for patch in visible],
            y=[patch["y"] + PATCH_SIZE / 2 for patch in visible],
            mode="markers",
            customdata=[
                [
                    patch["rank"],
                    patch["x"],
                    patch["y"],
                    patch["score"],
                    patch["slide_id"],
                    patch["patient_id"],
                ]
                for patch in visible
            ],
            marker={
                "symbol": "square",
                "size": 10,
                "color": "rgba(0,0,0,0.005)",
                "line": {"width": 0},
            },
            hovertemplate=(
                "<b>R%{customdata[0]}</b><br>"
                "Attention: %{customdata[3]:.6f}<br>"
                "SVS coordinate: (%{customdata[1]}, %{customdata[2]})"
                "<extra></extra>"
            ),
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[dimensions[0] / 2],
            y=[dimensions[1] / 2],
            mode="markers",
            marker={
                "symbol": "circle",
                "size": 12,
                "color": "#f1260b",
                "line": {"color": "#fd0404", "width": 1.5},
            },
            hoverinfo="skip",
            showlegend=False,
        )
    )
    selected = next(
        (
            patch
            for patch in visible
            if selection and patch["rank"] == int(selection.get("rank", -1))
        ),
        None,
    )
    if selected:
        selected_x = selected["x"]
        selected_y = selected["y"]
        selected_xs = [
            selected_x,
            selected_x + PATCH_SIZE,
            selected_x + PATCH_SIZE,
            selected_x,
            selected_x,
        ]
        selected_ys = [
            selected_y,
            selected_y,
            selected_y + PATCH_SIZE,
            selected_y + PATCH_SIZE,
            selected_y,
        ]
    else:
        selected_xs = []
        selected_ys = []
    figure.add_trace(
        go.Scatter(
            x=selected_xs,
            y=selected_ys,
            mode="lines",
            fill="toself",
            fillcolor="rgba(116,116,124,0.68)",
            line={"color": "#56565d", "width": 2},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    return figure, len(visible)


def _read_axis_range(
    viewport_state: dict[str, Any],
    axis: str,
    default: list[float],
) -> list[float]:
    combined = viewport_state.get(f"{axis}.range")
    if isinstance(combined, (list, tuple)) and len(combined) == 2:
        return [float(combined[0]), float(combined[1])]

    lower = viewport_state.get(f"{axis}.range[0]")
    upper = viewport_state.get(f"{axis}.range[1]")
    if lower is not None and upper is not None:
        return [float(lower), float(upper)]
    return default


CSV_PATH = find_attention_csv()
COMBINED_ATTENTION_CSV_PATH = find_combined_attention_csv()
COMBINED_ATTENTION_SCORES = load_attention_scores(COMBINED_ATTENTION_CSV_PATH)
SLIDE_PATHS = find_slides()
PATIENT_IDS = sorted(SLIDE_PATHS)
SLIDE_CONTEXTS: dict[str, SlideContext] = {}
CONTEXT_LOCK = threading.Lock()
OVERVIEW_LOCK = threading.Lock()
INITIAL_PATIENT_ID = PATIENT_IDS[0]
INITIAL_CONTEXT = get_slide_context(INITIAL_PATIENT_ID)
INITIAL_SELECTION = selected_patch(
    max(INITIAL_CONTEXT.patches, key=lambda patch: patch["score"])
)
INITIAL_SLIDE_CONFIG = {
    "patient_id": INITIAL_PATIENT_ID,
    "tile_source": f"/slides/{INITIAL_PATIENT_ID}.dzi",
    "selection": INITIAL_SELECTION,
}


def build_bounded_overview(context: SlideContext) -> Image.Image:
    width, height = context.dimensions
    scale = min(OVERVIEW_SIZE / width, OVERVIEW_SIZE / height)
    thumbnail_width = max(1, round(width * scale))
    thumbnail_height = max(1, round(height * scale))
    background = "#" + context.slide.properties.get(
        openslide.PROPERTY_NAME_BACKGROUND_COLOR,
        "ffffff",
    )
    thumbnail = Image.new("RGB", (thumbnail_width, thumbnail_height), background)
    rows_per_read = max(1, MAX_SOURCE_PIXELS_PER_READ // width)

    for source_y in range(0, height, rows_per_read):
        source_bottom = min(height, source_y + rows_per_read)
        output_top = round(source_y * thumbnail_height / height)
        output_bottom = round(source_bottom * thumbnail_height / height)
        if output_bottom <= output_top:
            continue
        region = context.slide.read_region(
            (0, source_y),
            0,
            (width, source_bottom - source_y),
        )
        stripe = Image.new("RGB", region.size, background)
        stripe.paste(region, mask=region.getchannel("A"))
        stripe = stripe.resize(
            (thumbnail_width, output_bottom - output_top),
            Image.Resampling.LANCZOS,
        )
        thumbnail.paste(stripe, (0, output_top))
    return thumbnail


def load_or_build_overview(context: SlideContext) -> Image.Image:
    stat = context.path.stat()
    cache_key = hashlib.sha256(
        f"{context.path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode("utf-8")
    ).hexdigest()[:20]
    cache_path = Path(tempfile.gettempdir()) / f"he_attention_{cache_key}.jpg"
    if cache_path.is_file():
        with Image.open(cache_path) as cached:
            return cached.convert("RGB")

    thumbnail = build_bounded_overview(context)
    thumbnail.save(cache_path, format="JPEG", quality=88)
    return thumbnail


def render_deepzoom_tile(
    context: SlideContext,
    level: int,
    address: tuple[int, int],
) -> Image.Image:
    ensure_slide_overview(context)
    overview = context.overview
    if overview is None:
        raise RuntimeError(f"Overview image was not initialized for {context.patient_id}.")
    target_width, target_height = context.deepzoom.get_tile_dimensions(level, address)
    if level <= context.overview_dzi_level:
        level_width, level_height = context.deepzoom.level_dimensions[level]
        column, row = address
        left = column * DEEPZOOM_TILE_SIZE - (1 if column else 0)
        top = row * DEEPZOOM_TILE_SIZE - (1 if row else 0)
        box = (
            max(0, math.floor(left * overview.width / level_width)),
            max(0, math.floor(top * overview.height / level_height)),
            min(
                overview.width,
                math.ceil((left + target_width) * overview.width / level_width),
            ),
            min(
                overview.height,
                math.ceil((top + target_height) * overview.height / level_height),
            ),
        )
        return overview.crop(box).resize(
            (target_width, target_height),
            Image.Resampling.LANCZOS,
        )

    location, slide_level, source_size = context.deepzoom.get_tile_coordinates(level, address)
    source_width, source_height = source_size
    source_pixels = source_width * source_height
    target_pixels = target_width * target_height
    downsample = context.slide.level_downsamples[slide_level]
    background = "#" + context.slide.properties.get(
        openslide.PROPERTY_NAME_BACKGROUND_COLOR,
        "ffffff",
    )

    if source_pixels > MAX_SOURCE_PIXELS_PER_READ * target_pixels:
        sample_location = (
            location[0] + round((source_width // 2) * downsample),
            location[1] + round((source_height // 2) * downsample),
        )
        sample = context.slide.read_region(sample_location, slide_level, (1, 1))
        color = Image.new("RGB", (1, 1), background)
        color.paste(sample, mask=sample.getchannel("A"))
        return Image.new("RGB", (target_width, target_height), color.getpixel((0, 0)))

    if source_pixels <= MAX_SOURCE_PIXELS_PER_READ:
        region = context.slide.read_region(location, slide_level, source_size)
        tile = Image.new("RGB", region.size, background)
        tile.paste(region, mask=region.getchannel("A"))
        if tile.size != (target_width, target_height):
            tile = tile.resize(
                (target_width, target_height),
                Image.Resampling.LANCZOS,
            )
        return tile

    tile = Image.new("RGB", (target_width, target_height), background)
    max_source_rows = max(1, MAX_SOURCE_PIXELS_PER_READ // source_width)
    target_rows = max(
        1,
        min(
            target_height,
            max_source_rows * target_height // source_height,
        ),
    )
    for output_top in range(0, target_height, target_rows):
        output_bottom = min(target_height, output_top + target_rows)
        source_top = round(output_top * source_height / target_height)
        source_bottom = round(output_bottom * source_height / target_height)
        region = context.slide.read_region(
            (
                location[0],
                location[1] + round(source_top * downsample),
            ),
            slide_level,
            (source_width, max(1, source_bottom - source_top)),
        )
        stripe = Image.new("RGB", region.size, background)
        stripe.paste(region, mask=region.getchannel("A"))
        stripe = stripe.resize(
            (target_width, output_bottom - output_top),
            Image.Resampling.LANCZOS,
        )
        tile.paste(stripe, (0, output_top))
    return tile


app = Dash(__name__, title="H&E Attention Visualization")
server = app.server


@server.get("/slides/<patient_id>.dzi")
def slide_descriptor(patient_id: str) -> Response:
    try:
        context = get_slide_context(patient_id)
    except KeyError:
        return Response(status=404)
    return Response(context.deepzoom.get_dzi("jpeg"), mimetype="application/xml")


@server.get("/slides/<patient_id>_files/<int:level>/<int:column>_<int:row>.jpeg")
def slide_tile(patient_id: str, level: int, column: int, row: int) -> Response:
    try:
        context = get_slide_context(patient_id)
    except KeyError:
        return Response(status=404)
    tile = render_deepzoom_tile(context, level, (column, row))
    tile_bytes = io.BytesIO()
    tile.save(tile_bytes, format="JPEG", quality=90)
    return Response(
        tile_bytes.getvalue(),
        mimetype="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@server.get("/slides/<patient_id>/overview.jpg")
def slide_overview(patient_id: str) -> Response:
    try:
        context = get_slide_context(patient_id)
    except KeyError:
        return Response(status=404)
    ensure_slide_overview(context)
    if context.overview_bytes is None:
        raise RuntimeError(f"Overview bytes were not initialized for {patient_id}.")
    return Response(
        context.overview_bytes,
        mimetype="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )


INITIAL_SCORE_MIN = min(patch["score"] for patch in INITIAL_CONTEXT.patches)
INITIAL_SCORE_MAX = max(patch["score"] for patch in INITIAL_CONTEXT.patches)
initial_figure, initial_visible_count = build_overview(
    INITIAL_CONTEXT.patches,
    INITIAL_CONTEXT.dimensions,
    [INITIAL_SCORE_MIN, INITIAL_SCORE_MAX],
    INITIAL_SELECTION,
    INITIAL_PATIENT_ID,
)

app.layout = html.Div(
    className="dashboard-shell",
    children=[
        html.Header(
            className="topbar",
            children=[
                html.Div(
                    className="brand",
                    children=[
                        html.Span(className="brand-mark"),
                        html.Div(
                            [
                                html.Strong("H&E Attention Visualization"),
                                html.Small(
                                    "Combined attention over whole-slide images, linked to patient outcome"
                                ),
                            ]
                        ),
                    ],
                ),
                dcc.Dropdown(
                    id="patient-select",
                    options=[{"label": patient_id, "value": patient_id} for patient_id in PATIENT_IDS],
                    value=INITIAL_PATIENT_ID,
                    clearable=False,
                    searchable=True,
                    placeholder="Search patient ID...",
                    className="patient-select",
                ),
            ],
        ),
        html.Main(
            className="dashboard-main",
            children=[
                html.Section(
                    className="primary-grid",
                    children=[
                        html.Article(
                            className="card viewer-card",
                            children=[
                                html.Div(
                                    className="selected-heading",
                                    children=[
                                        html.Div(
                                            [
                                                html.Span("SELECTED REGION", className="eyebrow"),
                                                html.Div(
                                                    [
                                                        html.Strong(
                                                            f"R{INITIAL_SELECTION['rank']}",
                                                            id="region-id",
                                                        ),
                                                        html.Span(
                                                            f"Patient {INITIAL_PATIENT_ID} · "
                                                            f"{PATCH_SIZE} × {PATCH_SIZE} px H&E patch",
                                                            id="region-meta",
                                                        ),
                                                    ],
                                                    className="region-title-row",
                                                ),
                                            ]
                                        ),
                                        html.Div(
                                            [
                                                html.Span("ATTENTION SCORE", className="eyebrow"),
                                                html.Span(
                                                    f"{INITIAL_SELECTION['score']:.6f}",
                                                    id="region-score",
                                                    className="score-value",
                                                ),
                                            ],
                                            className="score-summary",
                                        ),
                                    ],
                                ),
                                html.Div(
                                    id="osd-viewer",
                                    className="osd-viewer",
                                    title=(
                                        "Drag to pan · scroll to zoom · "
                                        "double-click to zoom in"
                                    ),
                                ),
                                html.Div(
                                    [
                                        html.Span(
                                            f"SVS level 0 · {INITIAL_CONTEXT.dimensions[0]:,} × "
                                            f"{INITIAL_CONTEXT.dimensions[1]:,} px",
                                            id="slide-dimensions",
                                        ),
                                        html.Span("Drag to pan · scroll to zoom"),
                                    ],
                                    className="viewer-caption",
                                ),
                            ],
                        ),
                        html.Article(
                            className="card overview-card",
                            children=[
                                html.Div(
                                    [
                                        html.Div(
                                            [
                                                html.H2("Slide Overview"),
                                                html.Small("Click a patch to inspect it"),
                                            ],
                                            className="overview-title",
                                        ),
                                        html.Div(
                                            [
                                                html.Div(
                                                    [
                                                        html.Label("Min"),
                                                        html.Span(
                                                            f"{INITIAL_SCORE_MIN:.6f}",
                                                            className="filter-value",
                                                            id="filter-min-value",
                                                        ),
                                                    ]
                                                ),
                                                html.Div(
                                                    [
                                                        html.Label("Max"),
                                                        html.Span(
                                                            f"{INITIAL_SCORE_MAX:.6f}",
                                                            className="filter-value",
                                                            id="filter-max-value",
                                                        ),
                                                    ]
                                                ),
                                            ],
                                            className="filter-labels",
                                        ),
                                        dcc.RangeSlider(
                                            id="attention-range",
                                            min=INITIAL_SCORE_MIN,
                                            max=INITIAL_SCORE_MAX,
                                            step=max((INITIAL_SCORE_MAX - INITIAL_SCORE_MIN) / 1000, 1e-9),
                                            value=[INITIAL_SCORE_MIN, INITIAL_SCORE_MAX],
                                            allowCross=False,
                                            updatemode="mouseup",
                                            tooltip={"placement": "bottom", "always_visible": False},
                                            className="attention-slider",
                                        ),
                                        html.Div(
                                            [
                                                html.Span("Low"),
                                                html.Button(
                                                    "Reset",
                                                    id="reset-filter",
                                                    n_clicks=0,
                                                    className="reset-button",
                                                ),
                                                html.Span("High"),
                                            ],
                                            className="filter-footer",
                                        ),
                                        html.P(
                                            f"{initial_visible_count} patches shown · "
                                            "patches outside this range are hidden",
                                            id="patch-count",
                                            className="filter-note",
                                        ),
                                    ],
                                    className="filter-panel",
                                ),
                                dcc.Graph(
                                    id="overview-map",
                                    figure=initial_figure,
                                    config={
                                        "displayModeBar": True,
                                        "scrollZoom": True,
                                        "doubleClick": False,
                                        "modeBarButtonsToRemove": [
                                            "select2d",
                                            "lasso2d",
                                        ],
                                        "responsive": True,
                                    },
                                    className="overview-map",
                                ),
                                html.Div(
                                    [
                                        html.Div(className="attention-gradient"),
                                        html.Div(
                                            [
                                                html.Span(
                                                    f"{INITIAL_SCORE_MIN:.6f}",
                                                    id="legend-min",
                                                ),
                                                html.Span(
                                                    f"{(INITIAL_SCORE_MIN + INITIAL_SCORE_MAX) / 2:.6f}",
                                                    id="legend-mid",
                                                ),
                                                html.Span(
                                                    f"{INITIAL_SCORE_MAX:.6f}",
                                                    id="legend-max",
                                                ),
                                            ],
                                            className="legend-ticks",
                                        ),
                                        html.Small("Softmax attention"),
                                    ],
                                    className="attention-legend",
                                ),
                            ],
                        ),
                    ],
                ),
                html.Section(
                    className="card patient-card",
                    children=[
                        html.Div(
                            [
                                html.H2("Selected Patient Details"),
                                html.Small(
                                    f"Position of {INITIAL_PATIENT_ID} on each clinical scale",
                                    id="patient-details-subtitle",
                                ),
                            ],
                            className="patient-card-heading",
                        ),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Div(
                                            [html.Strong(label), html.Span("NA")]
                                        )
                                        for label in (
                                            "Stage",
                                            "Risk score",
                                            "Recurrence",
                                            "RFS",
                                        )
                                    ],
                                    className="clinical-fields",
                                ),
                                html.Div(
                                    [
                                        html.Strong("Prediction vs. outcome"),
                                        html.P(
                                            "NA — clinical stage, risk, recurrence, "
                                            "and outcome data were not supplied."
                                        ),
                                    ],
                                    className="outcome-placeholder",
                                ),
                            ],
                            className="patient-details",
                        ),
                    ],
                ),
            ],
        ),
        dcc.Store(id="selected-region-store", data=INITIAL_SELECTION),
        dcc.Store(id="slide-config-store", data=INITIAL_SLIDE_CONFIG),
        dcc.Store(id="viewer-command-store"),
    ],
)


app.clientside_callback(
    """
    function (slideConfig) {
        if (slideConfig && window.attentionDashboardLoadSlide) {
            window.attentionDashboardLoadSlide(slideConfig);
        }
        return slideConfig;
    }
    """,
    Output("viewer-command-store", "data"),
    Input("slide-config-store", "data"),
    prevent_initial_call=True,
)


@app.callback(
    Output("attention-range", "min"),
    Output("attention-range", "max"),
    Output("attention-range", "step"),
    Output("attention-range", "value"),
    Output("slide-config-store", "data"),
    Output("selected-region-store", "data"),
    Input("reset-filter", "n_clicks"),
    Input("patient-select", "value"),
    prevent_initial_call=True,
)
def update_selected_slide(
    _: int,
    patient_id: str,
) -> tuple[Any, Any, Any, list[float], Any, Any]:
    context = get_slide_context(patient_id)
    score_min = min(patch["score"] for patch in context.patches)
    score_max = max(patch["score"] for patch in context.patches)
    score_range = [score_min, score_max]
    if ctx.triggered_id == "reset-filter":
        return no_update, no_update, no_update, score_range, no_update, no_update

    selection = selected_patch(max(context.patches, key=lambda patch: patch["score"]))
    slide_config = {
        "patient_id": patient_id,
        "tile_source": f"/slides/{patient_id}.dzi",
        "selection": selection,
    }
    return (
        score_min,
        score_max,
        max((score_max - score_min) / 1000, 1e-9),
        score_range,
        slide_config,
        selection,
    )


@app.callback(
    Output("overview-map", "figure"),
    Input("attention-range", "value"),
    Input("patient-select", "value"),
    State("selected-region-store", "data"),
    State("overview-map", "relayoutData"),
)
def update_overview(
    score_range: list[float],
    patient_id: str,
    selection: dict[str, Any] | None,
    viewport_state: dict[str, Any] | None,
) -> go.Figure:
    context = get_slide_context(patient_id)
    if not selection or selection.get("patient_id") != patient_id:
        selection = selected_patch(max(context.patches, key=lambda patch: patch["score"]))
    if ctx.triggered_id == "patient-select":
        viewport_state = None
    figure, _ = build_overview(
        context.patches,
        context.dimensions,
        score_range,
        selection,
        patient_id,
        viewport_state,
    )
    return figure


@app.callback(
    Output("region-id", "children"),
    Output("region-meta", "children"),
    Output("region-score", "children"),
    Output("patch-count", "children"),
    Output("filter-min-value", "children"),
    Output("filter-max-value", "children"),
    Output("slide-dimensions", "children"),
    Output("patient-details-subtitle", "children"),
    Output("legend-min", "children"),
    Output("legend-mid", "children"),
    Output("legend-max", "children"),
    Input("attention-range", "value"),
    Input("selected-region-store", "data"),
    Input("patient-select", "value"),
)
def update_dashboard(
    score_range: list[float],
    selection: dict[str, Any] | None,
    patient_id: str,
) -> tuple[str, str, str, str, str, str, str, str, str, str, str]:
    context = get_slide_context(patient_id)
    if not selection or selection.get("patient_id") != patient_id:
        selection = selected_patch(max(context.patches, key=lambda patch: patch["score"]))
    low, high = sorted((float(score_range[0]), float(score_range[1])))
    visible_count = sum(low <= patch["score"] <= high for patch in context.patches)
    if selection:
        region_id = f"R{selection['rank']}"
        region_meta = (
            f"Patient {patient_id} · {PATCH_SIZE} × {PATCH_SIZE} px H&E patch · "
            f"SVS ({selection['x']:,}, {selection['y']:,})"
        )
        score_text = f"{float(selection['score']):.6f}"
    else:
        region_id = "NA"
        region_meta = f"Patient {patient_id} · select an attention patch"
        score_text = "NA"
    score_min = min(patch["score"] for patch in context.patches)
    score_max = max(patch["score"] for patch in context.patches)
    return (
        region_id,
        region_meta,
        score_text,
        f"{visible_count} / {len(context.patches)} patches shown · "
        "patches outside this range are hidden",
        f"{float(score_range[0]):.6f}",
        f"{float(score_range[1]):.6f}",
        f"SVS level 0 · {context.dimensions[0]:,} × {context.dimensions[1]:,} px",
        f"Position of {patient_id} on each clinical scale",
        f"{score_min:.6f}",
        f"{(score_min + score_max) / 2:.6f}",
        f"{score_max:.6f}",
    )


INLINE_CSS = r"""
:root {
    color-scheme: light;
    font-family: Inter, "Segoe UI", Arial, sans-serif;
    color: #24252a;
    background: #f5f5f3;
    font-synthesis: none;
}

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    min-width: 360px;
    background: #f5f5f3;
}

.dashboard-shell {
    max-width: 1480px;
    margin: 0 auto;
    padding: 22px 24px 28px;
}

.topbar,
.brand,
.selected-heading,
.region-title-row,
.score-summary,
.overview-title,
.filter-labels,
.filter-footer,
.patient-card-heading,
.patient-details,
.clinical-fields > div,
.viewer-caption {
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.topbar {
    gap: 22px;
    margin: 0 0 16px;
}

.brand {
    justify-content: flex-start;
    gap: 10px;
}

.brand-mark {
    width: 24px;
    height: 24px;
    border-radius: 7px;
    background: linear-gradient(135deg, #24b9a7, #49318f 70%);
}

.brand strong {
    display: block;
    font-size: 14px;
}

.brand small,
.topbar small,
.overview-title small,
.patient-card-heading small {
    display: block;
    margin-top: 3px;
    color: #747783;
    font-size: 9px;
}

.patient-select {
    width: 170px;
    font-size: 11px;
}

.patient-select .Select-control,
.patient-select .Select-menu-outer {
    border-color: #e6e5e2;
    border-radius: 7px;
}

.dashboard-main {
    display: grid;
    gap: 14px;
}

.primary-grid {
    display: grid;
    grid-template-columns: minmax(0, 3fr) minmax(0, 2fr);
    grid-template-areas: "overview viewer";
    align-items: stretch;
    gap: 14px;
}

.card {
    min-width: 0;
    border: 1px solid #e8e7e4;
    border-radius: 12px;
    background: #fff;
    box-shadow: 0 1px 2px rgba(20, 20, 25, 0.025);
}

.viewer-card {
    grid-area: viewer;
    padding: 16px;
}

.selected-heading {
    gap: 12px;
    padding-bottom: 13px;
    border-bottom: 1px solid #f0efed;
}

.eyebrow {
    display: block;
    color: #777a85;
    font-size: 8px;
    font-weight: 700;
    letter-spacing: 0.08em;
}

.region-title-row {
    justify-content: flex-start;
    gap: 10px;
    margin-top: 5px;
}

.region-title-row strong {
    font-size: 17px;
}

.region-title-row span {
    color: #656873;
    font-size: 10px;
}

.score-summary {
    flex-shrink: 0;
    gap: 8px;
    padding-left: 12px;
    border-left: 1px solid #eeeeec;
}

.score-value {
    color: #45318c;
    font-size: 24px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
}

.osd-viewer {
    position: relative;
    height: clamp(310px, 42vw, 540px);
    margin-top: 12px;
    overflow: hidden;
    border-radius: 7px;
    background: #f1f0ee;
    cursor: grab;
}

.osd-viewer:active {
    cursor: grabbing;
}

.patch-highlight {
    border: 2px solid rgba(72, 72, 78, 0.9);
    background: rgba(128, 128, 132, 0.28);
    pointer-events: none;
}

.viewer-caption {
    gap: 8px;
    padding: 9px 2px 0;
    color: #777983;
    font-size: 9px;
}

.overview-card {
    display: flex;
    flex-direction: column;
    grid-area: overview;
    padding: 14px 13px 12px;
}

.overview-title {
    gap: 8px;
    margin-bottom: 10px;
}

.overview-title h2,
.patient-card-heading h2 {
    margin: 0;
    font-size: 12px;
}

.overview-title small {
    flex: 0 0 auto;
    margin: 0;
}

.filter-panel {
    padding: 10px 10px 7px;
    border: 1px solid #ecebe8;
    border-radius: 8px;
    background: #fafaf9;
}

.filter-labels {
    gap: 8px;
}

.filter-labels > div {
    flex: 1 1 0;
}

.filter-labels label {
    display: block;
    margin-bottom: 4px;
    color: #747681;
    font-size: 8px;
}

.filter-value {
    display: block;
    padding: 5px 6px;
    border: 1px solid #e6e5e2;
    border-radius: 5px;
    background: #fff;
    color: #393a40;
    font-size: 9px;
    font-variant-numeric: tabular-nums;
}

.attention-slider {
    margin: 11px 5px 1px;
}

.attention-slider .rc-slider-track {
    background: #4b3597;
}

.attention-slider .rc-slider-handle {
    border: 2px solid #4b3597;
    box-shadow: 0 0 0 2px #fff;
}

.attention-slider .rc-slider-handle:focus,
.attention-slider .rc-slider-handle:active {
    border-color: #4b3597;
    box-shadow: 0 0 0 3px rgba(75, 53, 151, 0.15);
}

.filter-footer {
    min-height: 24px;
    color: #888a92;
    font-size: 8px;
}

.reset-button {
    padding: 4px 8px;
    border: 1px solid #e5e3df;
    border-radius: 5px;
    background: #fff;
    color: #4b3597;
    font-size: 8px;
    cursor: pointer;
}

.filter-note {
    margin: 3px 0 0;
    color: #7b7d85;
    font-size: 8px;
}

.overview-map {
    flex: 1 1 0;
    width: 100%;
    min-height: 195px;
    margin: 8px 0 0;
}

.overview-map .js-plotly-plot,
.overview-map .plot-container,
.overview-map .svg-container {
    width: 100% !important;
    height: 100% !important;
}

.attention-legend {
    margin: auto 8px 1px;
    text-align: center;
}

.attention-gradient {
    height: 7px;
    border-radius: 9px;
    background: linear-gradient(
        90deg,
        #fde725 0%,
        #6ece58 24%,
        #35b779 42%,
        #26828e 60%,
        #31688e 72%,
        #3e4989 84%,
        #482878 93%,
        #440154 100%
    );
}

.legend-ticks {
    display: flex;
    justify-content: space-between;
    margin: 4px 0 2px;
    color: #81838b;
    font-size: 7px;
    font-variant-numeric: tabular-nums;
}

.attention-legend small {
    color: #696b74;
    font-size: 8px;
}

.patient-card {
    padding: 13px 15px 15px;
}

.patient-card-heading {
    align-items: flex-start;
    margin-bottom: 12px;
}

.patient-card-heading small {
    margin-top: 0;
}

.patient-details {
    align-items: stretch;
    gap: 22px;
}

.clinical-fields {
    display: grid;
    flex: 1 1 62%;
    grid-template-columns: repeat(2, minmax(110px, 1fr));
    gap: 8px 14px;
}

.clinical-fields > div {
    min-height: 40px;
    padding: 0 8px;
    border-bottom: 1px solid #f0efed;
    font-size: 10px;
}

.clinical-fields span {
    color: #777983;
}

.outcome-placeholder {
    flex: 0 1 38%;
    padding: 9px 11px;
    border: 1px dashed #e4e2de;
    border-radius: 7px;
    color: #747681;
    font-size: 10px;
}

.outcome-placeholder strong {
    color: #383940;
    font-size: 10px;
}

.outcome-placeholder p {
    margin: 7px 0 0;
    line-height: 1.5;
}

@media (max-width: 760px) {
    .dashboard-shell {
        padding: 14px 12px 20px;
    }

    .primary-grid {
        grid-template-columns: minmax(0, 1fr);
        grid-template-areas:
            "overview"
            "viewer";
    }

    .osd-viewer {
        height: min(72vw, 440px);
        min-height: 250px;
    }

    .overview-map {
        min-height: 235px;
    }
}

@media (max-width: 480px) {
    .topbar {
        align-items: flex-start;
        flex-direction: column;
    }

    .patient-select {
        width: 100%;
    }

    .selected-heading {
        align-items: flex-start;
        flex-direction: column;
    }

    .score-summary {
        width: 100%;
        justify-content: space-between;
        padding: 8px 0 0;
        border-top: 1px solid #eeeeec;
        border-left: 0;
    }

    .region-title-row {
        align-items: flex-start;
        flex-direction: column;
        gap: 3px;
    }

    .patient-details {
        flex-direction: column;
    }
}
"""

INLINE_JS = r"""
(function () {
    "use strict";

    const patchSize = 512;
    const viewerId = "osd-viewer";
    const graphId = "overview-map";
    const storeId = "selected-region-store";
    let viewer = null;
    let selectedOverlay = null;
    let initialSelection = null;
    let currentPatientId = null;
    let syncQueued = false;

    function publishSelection(selection) {
        if (
            window.dash_clientside &&
            typeof window.dash_clientside.set_props === "function"
        ) {
            window.dash_clientside.set_props(storeId, { data: selection });
        }
    }

    function updateOverviewSelection(selection) {
        const graphWrapper = document.getElementById(graphId);
        const graph = graphWrapper && graphWrapper.querySelector(".js-plotly-plot");
        if (!graph || !graph.data || graph.data.length < 3 || !window.Plotly) {
            return;
        }
        const x = Number(selection.x);
        const y = Number(selection.y);
        window.Plotly.restyle(
            graph,
            {
                x: [[x, x + patchSize, x + patchSize, x, x]],
                y: [[y, y, y + patchSize, y + patchSize, y]]
            },
            [2]
        );
    }

    function addSelectionOverlay(selection) {
        if (!viewer || !viewer.world.getItemAt(0)) {
            return;
        }
        if (selectedOverlay) {
            viewer.removeOverlay(selectedOverlay);
        }
        selectedOverlay = document.createElement("div");
        selectedOverlay.className = "patch-highlight";
        const location = viewer.viewport.imageToViewportRectangle(
            Number(selection.x),
            Number(selection.y),
            patchSize,
            patchSize
        );
        viewer.addOverlay({
            element: selectedOverlay,
            location: location,
            checkResize: false
        });
    }

    function focusPatch(selection, animate) {
        if (!viewer || !viewer.world.getItemAt(0) || !selection) {
            return;
        }
        addSelectionOverlay(selection);
        const bounds = viewer.viewport.imageToViewportRectangle(
            Number(selection.x),
            Number(selection.y),
            patchSize,
            patchSize
        );
        viewer.viewport.fitBounds(bounds, Boolean(animate));
    }

    function syncOverviewMarker() {
        syncQueued = false;
        const graphWrapper = document.getElementById(graphId);
        const graph = graphWrapper && graphWrapper.querySelector(".js-plotly-plot");
        const item = viewer && viewer.world.getItemAt(0);
        if (!graph || !graph.data || graph.data.length < 2 || !item) {
            return;
        }
        const center = viewer.viewport.viewportToImageCoordinates(
            viewer.viewport.getCenter(true)
        );
        window.Plotly.restyle(
            graph,
            { x: [[center.x]], y: [[center.y]] },
            [1]
        );
    }

    function queueOverviewSync() {
        if (syncQueued) {
            return;
        }
        syncQueued = true;
        window.requestAnimationFrame(syncOverviewMarker);
    }

    function selectOverviewPatch(event, graph) {
        const fullLayout = graph._fullLayout;
        const xAxis = fullLayout && fullLayout.xaxis;
        const yAxis = fullLayout && fullLayout.yaxis;
        const patches = graph.data && graph.data[0] && graph.data[0].customdata;
        if (!xAxis || !yAxis || !patches || !patches.length) {
            return;
        }

        const graphBounds = graph.getBoundingClientRect();
        const plotX = event.clientX - graphBounds.left - xAxis._offset;
        const plotY = event.clientY - graphBounds.top - yAxis._offset;
        if (
            plotX < 0 ||
            plotY < 0 ||
            plotX > xAxis._length ||
            plotY > yAxis._length
        ) {
            return;
        }

        const imageX = xAxis.p2d(plotX);
        const imageY = yAxis.p2d(plotY);
        let match = null;
        let nearestDistance = Infinity;
        patches.forEach(function (data) {
            const x = Number(data[1]);
            const y = Number(data[2]);
            if (
                imageX >= x &&
                imageX <= x + patchSize &&
                imageY >= y &&
                imageY <= y + patchSize
            ) {
                const distance =
                    Math.abs(imageX - (x + patchSize / 2)) +
                    Math.abs(imageY - (y + patchSize / 2));
                if (distance < nearestDistance) {
                    nearestDistance = distance;
                    match = {
                        rank: Number(data[0]),
                        x: x,
                        y: y,
                        score: Number(data[3]),
                        slide_id: String(data[4]),
                        patient_id: String(data[5])
                    };
                }
            }
        });

        if (!match) {
            return;
        }
        updateOverviewSelection(match);
        publishSelection(match);
        focusPatch(match, true);
    }

    function attachGraphClick() {
        const graphWrapper = document.getElementById(graphId);
        const graph = graphWrapper && graphWrapper.querySelector(".js-plotly-plot");
        if (!graph || graph.__attentionClickAttached || typeof graph.on !== "function") {
            return;
        }
        graph.__attentionClickAttached = true;
        graph.on("plotly_afterplot", queueOverviewSync);
        graph.addEventListener("click", function (event) {
            selectOverviewPatch(event, graph);
        }, true);
    }

    function initializeViewer() {
        const container = document.getElementById(viewerId);
        if (!container || !window.OpenSeadragon || viewer) {
            return false;
        }
        const initialSlide = window.attentionDashboardInitialSlide || {};
        initialSelection = initialSlide.selection || null;
        currentPatientId = initialSlide.patient_id || null;
        viewer = window.OpenSeadragon({
            element: container,
            tileSources: initialSlide.tile_source,
            showNavigationControl: false,
            showNavigator: false,
            animationTime: 0.35,
            blendTime: 0,
            visibilityRatio: 0.2,
            minZoomImageRatio: 0.8,
            maxZoomPixelRatio: 4,
            gestureSettingsMouse: {
                clickToZoom: false,
                dblClickToZoom: true,
                dragToPan: true,
                scrollToZoom: true
            }
        });
        viewer.addHandler("open", function () {
            if (initialSelection) {
                focusPatch(initialSelection, false);
            }
            queueOverviewSync();
        });
        viewer.addHandler("viewport-change", queueOverviewSync);
        viewer.addHandler("animation-finish", queueOverviewSync);
        viewer.addHandler("resize", queueOverviewSync);
        return true;
    }

    window.attentionDashboardLoadSlide = function (slideConfig) {
        if (!slideConfig || !slideConfig.patient_id || !slideConfig.tile_source) {
            return;
        }
        initialSelection = slideConfig.selection || null;
        if (!viewer) {
            currentPatientId = slideConfig.patient_id;
            return;
        }
        if (selectedOverlay) {
            viewer.removeOverlay(selectedOverlay);
            selectedOverlay = null;
        }
        if (currentPatientId === slideConfig.patient_id) {
            focusPatch(initialSelection, true);
            return;
        }
        currentPatientId = slideConfig.patient_id;
        viewer.open(slideConfig.tile_source);
    };

    function observeDashboard() {
        attachGraphClick();
        initializeViewer();
    }

    function start() {
        const initialSlide = window.attentionDashboardInitialSlide || {};
        initialSelection = initialSlide.selection || null;
        currentPatientId = initialSlide.patient_id || null;
        observeDashboard();
        const observer = new MutationObserver(observeDashboard);
        observer.observe(document.body, { childList: true, subtree: true });
        let attempts = 0;
        const interval = window.setInterval(function () {
            observeDashboard();
            attempts += 1;
            if (viewer || attempts >= 120) {
                window.clearInterval(interval);
            }
        }, 250);
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", start, { once: true });
    } else {
        start();
    }
})();
"""


app.index_string = """<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>H&amp;E Attention Visualization</title>
        {%favicon%}
        {%css%}
        <script src="https://cdnjs.cloudflare.com/ajax/libs/openseadragon/4.1.1/openseadragon.min.js"></script>
        <style>__INLINE_CSS__</style>
        <script>window.attentionDashboardInitialSlide = __INITIAL_SLIDE__;</script>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
            <script>__INLINE_JS__</script>
        </footer>
    </body>
</html>"""
app.index_string = (
    app.index_string.replace("__INLINE_CSS__", INLINE_CSS)
    .replace("__INITIAL_SLIDE__", json.dumps(INITIAL_SLIDE_CONFIG))
    .replace("__INLINE_JS__", INLINE_JS)
)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8050, debug=False)
