#!/usr/bin/env python3

"""
Visualize top- and bottom-attention patches from Survival CLAM attention files.

Pipeline:

    stored attention
        |
        v
    global patch index
        |
        v
    patient-level mapping CSV
        |
        +--> processed slide name
        |
        +--> local patch index
        |
        v
    WSI folder mapping
        |
        v
    slide-level parquet
        |
        v
    x, y coordinates
        |
        v
    original SVS
        |
        +--> optional label-removed / de-identified SVS
        |
        v
    multi-slide visualization
        |
        +--> top/bottom attention visualization
        |
        +--> optional whole-WSI attention heatmap

No model inference is performed.

Top-attention patches are highlighted in RED.
Bottom-attention patches are highlighted in BLUE.

For WSI heatmap mode:
    - all patches are included
    - raw attention is min-max normalized per slide
    - minimum attention = WHITE
    - maximum attention = RED

Audit CSV contains exactly:

    patient_id
    encoder
    rank
    attention_raw
    attention_softmax
    slide_deid_id
    x
    y
    processed_slide_name
    svs_filename_original
    svs_filename
    imgsubgroup
    wsi_folder_name
    deid_svs_path


Example:

python visualize_survival_clam_attention.py \
    --patient 02-007 \
    --encoder TITAN \
    --run-name melanoma_surv_TITAN_s1 \
    --top-b 8 \
    --bottom-b 8

Batch example:

python visualize_survival_clam_attention.py \
    --patients 02-007 02-008 02-009 \
    --encoder TITAN \
    --run-name melanoma_surv_TITAN_s1

Whole-slide heatmap example:

python visualize_survival_clam_attention.py \
    --patient 02-007 \
    --encoder TITAN \
    --run-name melanoma_surv_TITAN_s1 \
    --wsi-heatmap

De-identified SVS + heatmap:

python visualize_survival_clam_attention.py \
    --patient 02-007 \
    --encoder TITAN \
    --run-name melanoma_surv_TITAN_s1 \
    --deid-svs \
    --wsi-heatmap

Or process every patient for which attention files exist:

python visualize_survival_clam_attention.py \
    --all \
    --encoder TITAN \
    --run-name melanoma_surv_TITAN_s1
"""

from pathlib import Path
import argparse
import re
import math
import warnings
import secrets
import string

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap, Normalize
import ast

try:
    import openslide
except ImportError:
    raise ImportError(
        "openslide-python is required. "
        "Please activate the environment containing OpenSlide."
    )

try:
    import tifffile
except ImportError:
    tifffile = None


# ============================================================
# USER CONFIGURATION
# ============================================================

# Patients to visualize.
#
# Add/remove patient IDs here.
# The script will search fold_0 ... fold_4 automatically.
#
PATIENT_IDS = [
    "02-007",
    # "02-001",
    # "02-005",
    # "02-008",
]


# Encoder to visualize.
#
# Later you can change this to:
#     "UNIv2"
#     "GigaPath"
#     "Virchow2"
#
ENCODER = "TITAN"


# Survival CLAM run name.
#
# Can be overridden with:
#
#     --run-name melanoma_surv_TITAN_s2
#
RUN_NAME = None


# Number of highest/lowest attention patches to show.
TOP_B = 8
BOTTOM_B = 8


# Patch size in level-0 SVS pixels.
PATCH_SIZE = 512


# Maximum dimension of the WSI thumbnail.
THUMB_SIZE = 1200


BASE = Path(
    "/gpfs/data/HernandoLab/Irineu_and_Shi_Data/"
    "SHi_HEmasterproject"
)

ATTENTION_ROOT = (
    BASE
    / "output"
    / "CLAM"
    / "results"
)

PATIENT_PT_ROOT = (
    BASE
    / "output"
    / "CLAM"
    / "pt_files"
)


WSI_FOLDER_MAPPING_CSV = (
    BASE
    / "WSI_images"
    / "csv"
    / "mapping_table_WSIfoldername_imgsubgroup.csv"
)

WSI_ROOT = BASE / "WSI_images"

OUTPUT_ROOT = (
    BASE
    / "output"
    / "CLAM"
    / "results"
    / ENCODER
    / "attention_visualization_data_shelter"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# HEATMAP CONFIGURATION
# ============================================================

# Minimum raw attention -> white
# Maximum raw attention -> red
WHITE_RED = LinearSegmentedColormap.from_list(
    "white_red",
    [
        (0.0, "white"),
        (1.0, "red"),
    ]
)


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def normalize_encoder_path_name(encoder):
    """
    Convert encoder names to the directory naming convention.

    Currently:
        TITAN
        UNIv2
        GigaPath
        Virchow2

    This function can be expanded later if needed.
    """
    return encoder


def generate_slide_deid_id(
    patient_id,
    length=8
):
    """
    Generate:

        {patient_id}_{random_characters}

    Example:

        02-007_A7K3P9Q2
    """

    alphabet = string.ascii_uppercase + string.digits

    random_part = "".join(
        secrets.choice(alphabet)
        for _ in range(length)
    )

    return (
        f"{patient_id}_{random_part}"
    )


def find_attention_file(
    patient_id,
    encoder,
    run_name=None
):
    """
    Search fold_0 ... fold_4 for the patient's attention file.

    Expected:

        results/{encoder}/{run_name}/fold_X/attention/{patient}.pt

    Default run_name:

        melanoma_surv_{encoder}_s1

    Returns:
        (fold_number, path)
    """

    if run_name is None:
        run_name = (
            f"melanoma_surv_{encoder}_s1"
        )

    encoder_root = (
        ATTENTION_ROOT
        / encoder
        / run_name
    )

    matches = []

    for fold in range(5):

        attention_dir = (
            encoder_root
            / f"fold_{fold}"
            / "attention"
        )

        attention_file = (
            attention_dir
            / f"{patient_id}_{encoder}.pt"
        )

        if attention_file.exists():
            matches.append(
                (fold, attention_file)
            )

    if len(matches) == 0:
        raise FileNotFoundError(
            f"No attention file found for patient {patient_id} "
            f"under {encoder_root}/fold_0 ... fold_4"
        )

    if len(matches) > 1:
        raise RuntimeError(
            f"Patient {patient_id} has attention files in multiple folds: "
            f"{matches}"
        )

    return matches[0]


def discover_patients(
    encoder,
    run_name=None
):
    """
    Discover all patients with attention files across folds.
    """

    if run_name is None:
        run_name = (
            f"melanoma_surv_{encoder}_s1"
        )

    encoder_root = (
        ATTENTION_ROOT
        / encoder
        / run_name
    )

    patients = {}

    for fold in range(5):

        attention_dir = (
            encoder_root
            / f"fold_{fold}"
            / "attention"
        )

        if not attention_dir.exists():
            continue

        for pt_file in attention_dir.glob("*.pt"):

            name = pt_file.stem

            suffix = f"_{encoder}"

            if name.endswith(suffix):
                patient_id = name[:-len(suffix)]
            else:
                patient_id = name

            if patient_id in patients:
                raise RuntimeError(
                    f"Patient {patient_id} appears in multiple folds."
                )

            patients[patient_id] = (
                fold,
                pt_file
            )

    return patients


def load_attention_file(attention_file):
    """
    Load stored attention output.

    Expected dictionary keys include:

        attention_raw
        attention_softmax
        patient_id
        slide_id
        wsi_risk
        clinical_risk
        total_risk
        time
        event
    """

    obj = torch.load(
        attention_file,
        map_location="cpu"
    )

    if not isinstance(obj, dict):
        raise TypeError(
            f"Expected attention file to contain a dictionary, "
            f"but got {type(obj)}: {attention_file}"
        )

    if "attention_raw" not in obj:
        raise KeyError(
            f"'attention_raw' not found in {attention_file}. "
            f"Available keys: {list(obj.keys())}"
        )

    attention_raw = obj["attention_raw"]

    if torch.is_tensor(attention_raw):
        attention_raw = (
            attention_raw
            .detach()
            .cpu()
            .numpy()
        )

    attention_raw = np.asarray(
        attention_raw
    ).reshape(-1)

    if "attention_softmax" in obj:

        attention_softmax = (
            obj["attention_softmax"]
        )

        if torch.is_tensor(
            attention_softmax
        ):
            attention_softmax = (
                attention_softmax
                .detach()
                .cpu()
                .numpy()
            )

        attention_softmax = (
            np.asarray(
                attention_softmax
            )
            .reshape(-1)
        )

    else:

        # Softmax is not needed for ranking, but calculate it
        # if it wasn't saved.

        x = (
            attention_raw
            - np.max(attention_raw)
        )

        exp_x = np.exp(x)

        attention_softmax = (
            exp_x
            / exp_x.sum()
        )

    if len(attention_raw) != len(
        attention_softmax
    ):
        raise ValueError(
            "attention_raw and attention_softmax have different "
            f"lengths: {len(attention_raw)} vs "
            f"{len(attention_softmax)}"
        )

    return (
        obj,
        attention_raw,
        attention_softmax
    )


def load_patient_mapping(
    patient_id,
    encoder
):
    mapping_csv = (
        PATIENT_PT_ROOT
        / encoder
        / "patient_level_pts"
        / f"{patient_id}_{encoder}_patch_manifest.csv"
    )

    if not mapping_csv.exists():
        raise FileNotFoundError(
            f"Mapping CSV not found: {mapping_csv}"
        )

    df = pd.read_csv(
        mapping_csv
    )

    required = {
        "patient_id",
        "global_patch_index",
        "local_patch_index",
    }

    missing = (
        required
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"Missing required columns in {mapping_csv}: "
            f"{missing}"
        )

    if "slides" in df.columns:
        slide_column = "slides"

    elif "slide_id" in df.columns:
        slide_column = "slide_id"

    else:
        raise ValueError(
            f"Neither 'slides' nor 'slide_id' found in {mapping_csv}"
        )

    df["patient_id"] = (
        df["patient_id"]
        .astype(str)
    )

    return (
        df,
        slide_column,
        mapping_csv
    )


def load_wsi_folder_mapping():
    """
    Load:

        mapping_table_WSIfoldername_imgsubgroup.csv

    Expected useful columns:

        foldername
        imgsubgroup
    """

    if not WSI_FOLDER_MAPPING_CSV.exists():
        raise FileNotFoundError(
            f"WSI folder mapping CSV not found:\n"
            f"{WSI_FOLDER_MAPPING_CSV}"
        )

    df = pd.read_csv(
        WSI_FOLDER_MAPPING_CSV,
        index_col=False
    )

    print(df)

    required = {
        "foldername",
        "imgsubgroup"
    }

    missing = (
        required
        - set(df.columns)
    )

    if missing:
        raise ValueError(
            f"WSI folder mapping is missing columns: "
            f"{sorted(missing)}\n"
            f"Available columns: {list(df.columns)}"
        )

    # Clean mapping values
    df["foldername"] = (
        df["foldername"]
        .astype(str)
        .str.strip()
    )

    df["imgsubgroup"] = (
        df["imgsubgroup"]
        .astype(str)
        .str.strip()
    )

    return df


# ============================================================
# PROCESSED SLIDE NAME PARSING
# ============================================================

def parse_processed_slide_name(
    processed_slide_name,
    patient_id
):
    """
    Parse a processed slide name.

    Example:

        02-001_CS00-9578__02-001__primsfromlocal_001_
        TITAN_CONCH_img_features

    Returns:

        svs_filename_base = 02-001_CS00-9578
        imgsubgroup       = primsfromlocal

    The processed slide name has the general structure:

        {SVS_FILENAME}__{PATIENT_ID}__{IMGSUBGROUP}_...
    """

    name = str(
        processed_slide_name
    )

    escaped_patient = (
        rf"(?:{re.escape(str(patient_id))}|"
        rf"{re.escape(str(patient_id).replace('-', '_'))})"
    )

    pattern = (
        rf"^(.+?)__{escaped_patient}__"
        rf"([^_]+)_"
    )

    match = re.search(
        pattern,
        name
    )

    if not match:
        raise ValueError(
            f"Could not parse processed slide name:\n"
            f"  patient_id: {patient_id}\n"
            f"  slides:     {name}\n"
            f"Expected something like:\n"
            f"  SVS_FILENAME__PATIENT_ID__IMGSUBGROUP_..."
        )

    svs_filename = match.group(1)
    imgsubgroup = match.group(2)

    return (
        svs_filename,
        imgsubgroup
    )


def normalize_svs_filename(
    svs_filename,
    patient_id
):
    """
    Correct known patient-ID underscore errors.

    Examples:

        02_001_CS00-9578
            -> 02-001_CS00-9578

        UC02_001_CS00-9578
            -> UC02-001_CS00-9578

    We do NOT globally replace underscores because underscores
    elsewhere in the filename may be legitimate.

    Instead, construct known variants of the patient ID and
    replace the matching variant at the beginning of the filename.
    """

    svs_filename = str(
        svs_filename
    )

    patient_id = str(
        patient_id
    )

    variants = [
        patient_id,
        patient_id.replace(
            "-",
            "_"
        ),
        f"UC{patient_id}",
        f"UC{patient_id.replace('-', '_')}",
    ]

    # Try longest variants first.
    variants = sorted(
        set(variants),
        key=len,
        reverse=True
    )

    for variant in variants:

        if svs_filename.startswith(
            variant
        ):

            corrected = (
                patient_id
                if variant == patient_id
                else (
                    f"UC{patient_id}"
                    if variant.startswith("UC")
                    else patient_id
                )
            )

            return (
                corrected
                + svs_filename[len(variant):]
            )

    # If no known variant matched, leave unchanged and
    # let the filesystem check determine whether it exists.
    return svs_filename


# ============================================================
# SLIDE / PARQUET RESOLUTION
# ============================================================

def find_wsi_folder(
    imgsubgroup,
    wsi_mapping_df
):
    """
    Find WSI folder name from image subgroup.
    """

    imgsubgroup = str(
        imgsubgroup
    ).strip()

    mapping_values = (
        wsi_mapping_df["imgsubgroup"]
        .astype(str)
        .str.strip()
    )

    matches = wsi_mapping_df[
        wsi_mapping_df["imgsubgroup"].astype(str)
        == str(imgsubgroup)
    ]

    if len(matches) == 0:

        print()
        print(
            "DEBUG WSI FOLDER LOOKUP"
        )

        print(
            f"Requested imgsubgroup: "
            f"[{imgsubgroup}]"
        )

        print(
            "Available imgsubgroup values:"
        )

        for value in sorted(
            mapping_values.unique()
        ):
            print(
                f"  [{value}]"
            )

        raise FileNotFoundError(
            f"No WSI folder mapping found for "
            f"imgsubgroup='{imgsubgroup}'"
        )

    if len(matches) > 1:

        folders = (
            matches["foldername"]
            .astype(str)
            .unique()
            .tolist()
        )

        if len(folders) > 1:
            raise RuntimeError(
                f"Multiple WSI folders found for "
                f"imgsubgroup='{imgsubgroup}': {folders}"
            )

    return str(
        matches.iloc[0]["foldername"]
    )


def resolve_slide_paths(
    processed_slide_name,
    patient_id,
    encoder,
    wsi_mapping_df
):
    """
    Resolve:

        processed slide
            -> image subgroup
            -> WSI folder
            -> parquet
            -> SVS
    """

    (
        svs_filename_base,
        imgsubgroup
    ) = parse_processed_slide_name(
        processed_slide_name,
        patient_id
    )

    wsi_folder = find_wsi_folder(
        imgsubgroup,
        wsi_mapping_df
    )

    parquet_path = (
        BASE
        / "output"
        / f"{encoder}_{wsi_folder}"
        / f"{processed_slide_name}.parquet"
    )

    corrected_svs_filename = (
        normalize_svs_filename(
            svs_filename_base,
            patient_id
        )
    )

    svs_path = (
        WSI_ROOT
        / wsi_folder
        / f"{corrected_svs_filename}.svs"
    )

    return {
        "processed_slide_name":
            processed_slide_name,

        "svs_filename_original":
            svs_filename_base,

        "svs_filename":
            corrected_svs_filename,

        "imgsubgroup":
            imgsubgroup,

        "wsi_folder_name":
            wsi_folder,

        "parquet_path":
            parquet_path,

        "svs_path":
            svs_path,
    }


# ============================================================
# PARQUET COORDINATE HANDLING
# ============================================================

def load_slide_coordinates(
    parquet_path
):
    """
    Read x/y coordinates from slide-level parquet.

    The existing feature extraction format has x and y
    coordinate columns.

    Returns:
        x array
        y array
    """

    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Parquet file not found:\n{parquet_path}"
        )

    df = pd.read_parquet(
        parquet_path
    )

    if (
        "x" not in df.columns
        or "y" not in df.columns
    ):
        raise ValueError(
            f"Parquet does not contain x/y columns:\n"
            f"{parquet_path}\n"
            f"Columns: {list(df.columns[:20])}"
        )

    x = df["x"].to_numpy(
        dtype=float
    )

    y = df["y"].to_numpy(
        dtype=float
    )

    return (
        x,
        y,
        len(df)
    )


# ============================================================
# PATCH EXTRACTION
# ============================================================

def extract_patch(
    slide,
    x,
    y,
    patch_size
):
    """
    Extract a level-0 patch from the SVS.

    x/y are assumed to be the top-left coordinates in
    level-0 SVS coordinates.
    """

    x = int(
        round(x)
    )

    y = int(
        round(y)
    )

    region = slide.read_region(
        (x, y),
        0,
        (
            patch_size,
            patch_size
        )
    )

    # OpenSlide returns RGBA.
    region = region.convert(
        "RGB"
    )

    return np.asarray(
        region
    )


def get_thumbnail(
    slide,
    thumb_size=1200
):
    """
    Generate a thumbnail while preserving aspect ratio.

    Returns:

        thumbnail
        scale_x
        scale_y
    """

    width, height = (
        slide.dimensions
    )

    scale = min(
        thumb_size / width,
        thumb_size / height
    )

    thumb_width = max(
        1,
        int(
            round(
                width * scale
            )
        )
    )

    thumb_height = max(
        1,
        int(
            round(
                height * scale
            )
        )
    )

    thumbnail = (
        slide.get_thumbnail(
            (
                thumb_width,
                thumb_height
            )
        )
        .convert("RGB")
    )

    return (
        np.asarray(thumbnail),
        thumb_width / width,
        thumb_height / height
    )


# ============================================================
# SELECT TOP / BOTTOM PATCHES
# ============================================================

def select_attention_indices(
    attention_raw,
    top_b,
    bottom_b
):
    """
    Select top-B and bottom-B attention indices.

    Attention raw and softmax produce identical rankings,
    so raw attention is used directly.
    """

    n = len(
        attention_raw
    )

    if n == 0:
        raise ValueError(
            "Attention vector is empty."
        )

    top_b = min(
        top_b,
        n
    )

    bottom_b = min(
        bottom_b,
        n
    )

    top_indices = np.argsort(
        attention_raw
    )[-top_b:][::-1]

    bottom_indices = np.argsort(
        attention_raw
    )[:bottom_b]

    return (
        top_indices,
        bottom_indices
    )


# ============================================================
# SLIDE DE-IDENTIFICATION
# ============================================================

def _page_contains_label_or_macro(
    page,
    remove_macro=False
):
    """
    Detect TIFF pages whose ImageDescription contains
    'label' or, optionally, 'macro'.

    This is intentionally conservative and heuristic.
    """

    try:

        tag = page.tags.get(
            "ImageDescription"
        )

        if tag is None:
            return False

        description = tag.value

        if isinstance(
            description,
            bytes
        ):
            description = (
                description.decode(
                    "utf-8",
                    errors="ignore"
                )
            )

        description = str(
            description
        ).lower()

        if "label" in description:
            return True

        if (
            remove_macro
            and "macro" in description
        ):
            return True

    except Exception:
        pass

    return False


def rewrite_without_label(
    input_path,
    output_path,
    remove_macro=False
):
    """
    Rewrite the SVS/TIFF while excluding pages whose
    ImageDescription contains 'label'.

    Optionally exclude pages containing 'macro'.

    IMPORTANT:

    Aperio SVS is a vendor-specific pyramidal TIFF format.
    This function intentionally does not overwrite the original.

    The resulting file must be validated with OpenSlide/QuPath
    before external use.
    """

    if tifffile is None:
        raise ImportError(
            "tifffile is required for --deid-svs."
        )

    input_path = Path(
        input_path
    )

    output_path = Path(
        output_path
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input SVS does not exist:\n{input_path}"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if output_path.exists():
        print(
            f"      De-ID SVS already exists:\n"
            f"        {output_path}"
        )

        return output_path

    print()
    print(
        "      Creating de-identified SVS:"
    )

    print(
        f"        Input:  {input_path}"
    )

    print(
        f"        Output: {output_path}"
    )

    with tifffile.TiffFile(
        str(input_path)
    ) as tif:

        pages_to_write = []

        for page_index, page in enumerate(
            tif.pages
        ):

            remove = (
                _page_contains_label_or_macro(
                    page,
                    remove_macro=remove_macro
                )
            )

            if remove:

                print(
                    f"        Removing TIFF page "
                    f"{page_index}"
                )

                continue

            pages_to_write.append(
                page
            )

        if len(pages_to_write) == 0:
            raise RuntimeError(
                "No TIFF pages remained after label removal."
            )

        with tifffile.TiffWriter(
            str(output_path),
            bigtiff=True
        ) as writer:

            for page in pages_to_write:

                data = page.asarray()

                description = None

                try:

                    tag = page.tags.get(
                        "ImageDescription"
                    )

                    if tag is not None:
                        description = tag.value

                except Exception:
                    description = None

                kwargs = {}

                if description is not None:
                    kwargs[
                        "description"
                    ] = description

                # Preserve basic tiling information where
                # available.
                if getattr(
                    page,
                    "is_tiled",
                    False
                ):

                    tile_width = getattr(
                        page,
                        "tilewidth",
                        None
                    )

                    tile_length = getattr(
                        page,
                        "tilelength",
                        None
                    )

                    if (
                        tile_width is not None
                        and tile_length is not None
                    ):

                        kwargs[
                            "tile"
                        ] = (
                            tile_length,
                            tile_width
                        )

                writer.write(
                    data,
                    **kwargs
                )

    if not output_path.exists():
        raise RuntimeError(
            f"Failed to create de-ID SVS:\n"
            f"{output_path}"
        )

    print(
        f"      Created:\n"
        f"        {output_path}"
    )

    return output_path


def get_slide_deid_id(
    patient_id,
    original_svs_path,
    slide_deid_mapping
):
    """
    Generate exactly one slide_deid_id per physical SVS
    during the current script run.

    Same physical SVS encountered again -> same ID.
    """

    original_svs_path = str(
        Path(
            original_svs_path
        ).resolve()
    )

    if original_svs_path not in (
        slide_deid_mapping
    ):

        slide_deid_mapping[
            original_svs_path
        ] = generate_slide_deid_id(
            patient_id
        )

    return slide_deid_mapping[
        original_svs_path
    ]


def create_deidentified_svs(
    original_svs_path,
    slide_deid_id,
    encoder,
    run_name,
    remove_macro=False
):
    """
    Create a de-identified SVS in a separate directory.

    Original SVS is never modified.

    Returns:
        deid_svs_path
    """

    deid_root = (
        BASE
        / "output"
        / "CLAM"
        / "deidentified_svs"
        / encoder
        / run_name
    )

    deid_root.mkdir(
        parents=True,
        exist_ok=True
    )

    deid_svs_path = (
        deid_root
        / f"{slide_deid_id}.svs"
    )

    if not deid_svs_path.exists():

        rewrite_without_label(
            input_path=original_svs_path,
            output_path=deid_svs_path,
            remove_macro=remove_macro
        )

    else:

        print(
            f"      De-ID SVS already exists:\n"
            f"        {deid_svs_path}"
        )

    return deid_svs_path


# ============================================================
# BUILD PATCH AUDIT INFORMATION
# ============================================================

def build_patch_records(
    patient_id,
    fold,
    encoder,
    attention_raw,
    attention_softmax,
    patient_mapping,
    slide_column,
    wsi_mapping_df,
    top_b,
    bottom_b,
    wsi_heatmap=False,
    slide_deid_mapping=None,
    deid_svs=False,
    run_name=None,
    remove_macro=False
):
    """
    Trace attention indices through the mapping CSV
    and resolve their slide/parquet/SVS information.

    If wsi_heatmap=False:
        only top-B and bottom-B patches are returned.

    If wsi_heatmap=True:
        ALL patches are returned.

    rank is GLOBAL raw-attention rank:

        rank 1 = highest attention
        rank N = lowest attention

    The audit no longer contains a 'selection' field.
    """

    n = len(
        attention_raw
    )

    if n == 0:
        raise ValueError(
            "Attention vector is empty."
        )

    # --------------------------------------------------------
    # Global rank by raw attention.
    # --------------------------------------------------------

    sort_order = np.argsort(
        attention_raw,
        kind="stable"
    )[::-1]

    global_rank = np.empty(
        n,
        dtype=np.int64
    )

    global_rank[
        sort_order
    ] = np.arange(
        1,
        n + 1
    )

    # --------------------------------------------------------
    # Determine selected global indices.
    # --------------------------------------------------------

    if wsi_heatmap:

        selected_indices = np.arange(
            n,
            dtype=np.int64
        )

    else:

        top_indices, bottom_indices = (
            select_attention_indices(
                attention_raw,
                top_b,
                bottom_b
            )
        )

        selected_indices = np.unique(
            np.concatenate(
                [
                    top_indices,
                    bottom_indices
                ]
            )
        )

    # --------------------------------------------------------
    # Patient rows.
    # --------------------------------------------------------

    patient_rows = patient_mapping[
        patient_mapping["patient_id"].astype(str)
        == str(patient_id)
    ].copy()

    if len(patient_rows) == 0:
        raise ValueError(
            f"No mapping rows found for patient {patient_id}"
        )

    # --------------------------------------------------------
    # Ensure global patch indices are unique.
    # --------------------------------------------------------

    if patient_rows[
        "global_patch_index"
    ].duplicated().any():

        duplicates = patient_rows[
            patient_rows[
                "global_patch_index"
            ].duplicated(
                keep=False
            )
        ]

        raise ValueError(
            f"Duplicate global_patch_index values found "
            f"for patient {patient_id}:\n"
            f"{duplicates[['global_patch_index', slide_column]].head()}"
        )

    mapping_by_global = (
        patient_rows
        .set_index(
            "global_patch_index"
        )
    )

    records = []

    for global_idx in selected_indices:

        global_idx = int(
            global_idx
        )

        if global_idx not in (
            mapping_by_global.index
        ):
            raise KeyError(
                f"Attention index {global_idx} not found "
                f"in mapping CSV for patient {patient_id}"
            )

        row = mapping_by_global.loc[
            global_idx
        ]

        processed_slide_name = str(
            row[slide_column]
        )

        local_patch_index = int(
            row["local_patch_index"]
        )

        slide_info = resolve_slide_paths(
            processed_slide_name=processed_slide_name,
            patient_id=patient_id,
            encoder=encoder,
            wsi_mapping_df=wsi_mapping_df
        )

        original_svs_path = Path(
            slide_info["svs_path"]
        )

        if not original_svs_path.exists():
            raise FileNotFoundError(
                f"Original SVS not found:\n"
                f"{original_svs_path}\n"
                f"Processed slide: {processed_slide_name}"
            )

        # ----------------------------------------------------
        # One ID per physical SVS.
        # ----------------------------------------------------

        if slide_deid_mapping is None:
            slide_deid_mapping = {}

        slide_deid_id = get_slide_deid_id(
            patient_id=patient_id,
            original_svs_path=original_svs_path,
            slide_deid_mapping=slide_deid_mapping
        )

        # ----------------------------------------------------
        # Optional de-ID SVS.
        # ----------------------------------------------------

        deid_svs_path = ""

        if deid_svs:

            deid_path = create_deidentified_svs(
                original_svs_path=original_svs_path,
                slide_deid_id=slide_deid_id,
                encoder=encoder,
                run_name=run_name,
                remove_macro=remove_macro
            )

            deid_svs_path = str(
                deid_path
            )

        # ----------------------------------------------------
        # Record.
        # ----------------------------------------------------

        record = {
            "patient_id":
                patient_id,

            "fold":
                fold,

            "encoder":
                encoder,

            "rank":
                int(
                    global_rank[
                        global_idx
                    ]
                ),

            "attention_raw":
                float(
                    attention_raw[
                        global_idx
                    ]
                ),

            "attention_softmax":
                float(
                    attention_softmax[
                        global_idx
                    ]
                ),

            "slide_deid_id":
                slide_deid_id,

            "global_patch_index":
                global_idx,

            "processed_slide_name":
                processed_slide_name,

            "local_patch_index":
                local_patch_index,

            "deid_svs_path":
                deid_svs_path,

            **slide_info,
        }

        records.append(
            record
        )

    return records


# ============================================================
# ADD COORDINATES
# ============================================================

def add_coordinates_to_records(
    records
):
    """
    Read parquet coordinates and add x/y to every record.

    The current assumption is:

        local_patch_index == parquet dataframe row index

    This is validated against parquet length.
    """

    parquet_cache = {}

    for record in records:

        parquet_path = Path(
            record["parquet_path"]
        )

        cache_key = str(
            parquet_path
        )

        if cache_key not in parquet_cache:

            (
                x,
                y,
                n_rows
            ) = load_slide_coordinates(
                parquet_path
            )

            parquet_cache[
                cache_key
            ] = (
                x,
                y,
                n_rows
            )

        (
            x,
            y,
            n_rows
        ) = parquet_cache[
            cache_key
        ]

        local_idx = record[
            "local_patch_index"
        ]

        if (
            local_idx < 0
            or local_idx >= n_rows
        ):
            raise IndexError(
                f"local_patch_index={local_idx} is outside "
                f"parquet range 0..{n_rows - 1}\n"
                f"Parquet: {parquet_path}\n"
                f"Patient: {record['patient_id']}"
            )

        record["x"] = float(
            x[local_idx]
        )

        record["y"] = float(
            y[local_idx]
        )

    return records


# ============================================================
# MULTI-SLIDE FIGURE
# ============================================================

def make_patient_figure(
    patient_id,
    records,
    output_path,
    patch_size=512,
    thumb_size=1200,
    dpi=200
):
    """
    Create a multi-slide top/bottom figure.

    Each slide gets one panel containing:

        left:
            WSI thumbnail

        right:
            top-attention patch montage
            bottom-attention patch montage

    Top = RED
    Bottom = BLUE
    """

    if len(records) == 0:
        raise ValueError(
            "No patch records available."
        )

    # Group selected records by processed slide.
    slide_groups = {}

    for record in records:

        key = record[
            "processed_slide_name"
        ]

        slide_groups.setdefault(
            key,
            []
        ).append(record)

    n_slides = len(
        slide_groups
    )

    # Figure sizing.
    fig_width = 18

    fig_height = max(
        6,
        5.5 * n_slides
    )

    fig = plt.figure(
        figsize=(
            fig_width,
            fig_height
        )
    )

    outer = fig.add_gridspec(
        n_slides,
        2,
        width_ratios=[
            1.0,
            1.8
        ],
        hspace=0.30,
        wspace=0.12
    )

    fig.suptitle(
        f"Patient {patient_id} — "
        f"Top / Bottom Survival CLAM Attention",
        fontsize=20,
        fontweight="bold",
        y=0.995
    )

    # Color definitions.
    top_color = "red"
    bottom_color = "blue"

    for slide_row, (
        processed_slide,
        slide_records
    ) in enumerate(
        slide_groups.items()
    ):

        # Use the de-ID SVS for visualization when available.
        if slide_records[0][
            "deid_svs_path"
        ]:

            slide_path = Path(
                slide_records[0][
                    "deid_svs_path"
                ]
            )

        else:

            slide_path = Path(
                slide_records[0][
                    "svs_path"
                ]
            )

        if not slide_path.exists():

            warnings.warn(
                f"SVS not found:\n{slide_path}"
            )

            continue

        slide = openslide.OpenSlide(
            str(slide_path)
        )

        thumbnail, sx, sy = (
            get_thumbnail(
                slide,
                thumb_size=thumb_size
            )
        )

        # ----------------------------------------------------
        # LEFT: WSI thumbnail
        # ----------------------------------------------------

        ax_wsi = fig.add_subplot(
            outer[
                slide_row,
                0
            ]
        )

        ax_wsi.imshow(
            thumbnail
        )

        ax_wsi.set_axis_off()

        slide_deid_id = slide_records[
            0
        ]["slide_deid_id"]

        short_slide_name = (
            slide_records[0][
                "svs_filename"
            ]
        )

        ax_wsi.set_title(
            f"Slide {slide_row + 1}: "
            f"{slide_deid_id}\n"
            f"subgroup: "
            f"{slide_records[0]['imgsubgroup']}",
            fontsize=12,
            fontweight="bold"
        )

        # ----------------------------------------------------
        # Draw selected patch boxes on WSI
        # ----------------------------------------------------

        for record in slide_records:

            # In top/bottom mode the selected records can
            # be classified using global rank.
            #
            # rank <= top_b:
            #     top attention
            #
            # rank > total - bottom_b:
            #     bottom attention
            #
            # For a top/bottom figure this is exact.

            n_total_patches = max(
                r["rank"]
                for r in records
                if (
                    r["processed_slide_name"]
                    == processed_slide
                )
            )

            if record["rank"] <= TOP_B:

                color = top_color

            elif record["rank"] > (
                n_total_patches - BOTTOM_B
            ):

                color = bottom_color

            else:

                # This case should not occur in the normal
                # top/bottom visualization mode.
                color = top_color

            tx = (
                record["x"]
                * sx
            )

            ty = (
                record["y"]
                * sy
            )

            rect_width = (
                patch_size
                * sx
            )

            rect_height = (
                patch_size
                * sy
            )

            rect = Rectangle(
                (tx, ty),
                rect_width,
                rect_height,
                fill=False,
                edgecolor=color,
                linewidth=2.0
            )

            ax_wsi.add_patch(
                rect
            )

            ax_wsi.text(
                tx,
                ty,
                str(
                    record["rank"]
                ),
                color=color,
                fontsize=9,
                fontweight="bold",
                bbox=dict(
                    facecolor="white",
                    edgecolor=color,
                    pad=1.5
                )
            )

        # ----------------------------------------------------
        # RIGHT: patch montages
        # ----------------------------------------------------

        right = outer[
            slide_row,
            1
        ].subgridspec(
            2,
            1,
            hspace=0.25
        )

        # Top patches
        ax_top_container = fig.add_subplot(
            right[0]
        )

        ax_top_container.axis(
            "off"
        )

        ax_top_container.set_title(
            "Top Attention — RED",
            loc="left",
            fontsize=12,
            fontweight="bold",
            color=top_color
        )

        # Bottom patches
        ax_bottom_container = fig.add_subplot(
            right[1]
        )

        ax_bottom_container.axis(
            "off"
        )

        ax_bottom_container.set_title(
            "Bottom Attention — BLUE",
            loc="left",
            fontsize=12,
            fontweight="bold",
            color=bottom_color
        )

        top_records = [
            r for r in slide_records
            if r["rank"] <= TOP_B
        ]

        bottom_records = [
            r for r in slide_records
            if r["rank"] > (
                max(
                    rr["rank"]
                    for rr in records
                )
                - BOTTOM_B
            )
        ]

        def draw_patch_row(
            parent_ax,
            patch_records,
            color
        ):

            if len(
                patch_records
            ) == 0:
                return

            n = len(
                patch_records
            )

            positions = np.linspace(
                0.03,
                0.97,
                n
            )

            for i, record in enumerate(
                patch_records
            ):

                try:

                    patch_slide = (
                        openslide.OpenSlide(
                            str(slide_path)
                        )
                    )

                    patch = extract_patch(
                        patch_slide,
                        record["x"],
                        record["y"],
                        patch_size
                    )

                    patch_slide.close()

                except Exception as e:

                    warnings.warn(
                        f"Could not extract patch "
                        f"{record['global_patch_index']} "
                        f"from {slide_path}: {e}"
                    )

                    continue

                left = (
                    positions[i]
                    - 0.09
                )

                left = max(
                    0.01,
                    min(
                        left,
                        0.80
                    )
                )

                inset = (
                    parent_ax.inset_axes(
                        [
                            left,
                            0.12,
                            0.17,
                            0.72
                        ]
                    )
                )

                inset.imshow(
                    patch
                )

                inset.set_xticks(
                    []
                )

                inset.set_yticks(
                    []
                )

                for spine in (
                    inset.spines.values()
                ):

                    spine.set_edgecolor(
                        color
                    )

                    spine.set_linewidth(
                        2.5
                    )

                inset.set_title(
                    f"#{record['rank']}\n"
                    f"{record['attention_raw']:.3f}",
                    fontsize=8,
                    color=color,
                    pad=3
                )

        draw_patch_row(
            ax_top_container,
            top_records,
            top_color
        )

        draw_patch_row(
            ax_bottom_container,
            bottom_records,
            bottom_color
        )

        slide.close()

    # --------------------------------------------------------
    # Legend / footer
    # --------------------------------------------------------

    fig.text(
        0.5,
        0.012,
        "RED = highest attention patches    |    "
        "BLUE = lowest attention patches    |    "
        f"Patch size = {patch_size} × {patch_size} "
        f"level-0 pixels",
        ha="center",
        fontsize=11
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        output_path,
        dpi=dpi,
        bbox_inches="tight"
    )

    plt.close(
        fig
    )


# ============================================================
# WHOLE-WSI ATTENTION HEATMAP
# ============================================================

def make_wsi_heatmap_figure(
    patient_id,
    records,
    output_path,
    patch_size=512,
    thumb_size=1200,
    dpi=200
):
    """
    Create a whole-WSI attention heatmap.

    ALL patches from the slide should be present in records.

    Raw attention is normalized independently within each slide:

        normalized_attention =
            (attention - min_attention)
            / (max_attention - min_attention)

    Color:

        minimum -> white
        maximum -> red

    This is intended as a spatial visualization of relative
    attention within a slide, not a cross-slide quantitative
    comparison.
    """

    if len(records) == 0:
        raise ValueError(
            "No records available for heatmap."
        )

    # Group by processed slide.
    slide_groups = {}

    for record in records:

        slide_groups.setdefault(
            record["processed_slide_name"],
            []
        ).append(record)

    n_slides = len(
        slide_groups
    )

    fig_height = max(
        6,
        6.0 * n_slides
    )

    fig = plt.figure(
        figsize=(
            15,
            fig_height
        )
    )

    axes = fig.subplots(
        n_slides,
        1,
        squeeze=False
    ).reshape(-1)

    fig.suptitle(
        f"Patient {patient_id} — "
        f"Survival CLAM WSI Attention Heatmap",
        fontsize=20,
        fontweight="bold"
    )

    for ax, (
        processed_slide,
        slide_records
    ) in zip(
        axes,
        slide_groups.items()
    ):

        # Use de-ID SVS if requested.
        if slide_records[0][
            "deid_svs_path"
        ]:

            slide_path = Path(
                slide_records[0][
                    "deid_svs_path"
                ]
            )

        else:

            slide_path = Path(
                slide_records[0][
                    "svs_path"
                ]
            )

        if not slide_path.exists():

            warnings.warn(
                f"SVS not found:\n{slide_path}"
            )

            ax.axis(
                "off"
            )

            continue

        slide = openslide.OpenSlide(
            str(slide_path)
        )

        thumbnail, sx, sy = (
            get_thumbnail(
                slide,
                thumb_size=thumb_size
            )
        )

        ax.imshow(
            thumbnail
        )

        # ----------------------------------------------------
        # Raw attention values.
        # ----------------------------------------------------

        attention = np.asarray(
            [
                r["attention_raw"]
                for r in slide_records
            ],
            dtype=float
        )

        attention_min = np.nanmin(
            attention
        )

        attention_max = np.nanmax(
            attention
        )

        if np.isclose(
            attention_min,
            attention_max
        ):

            normalized = np.zeros_like(
                attention,
                dtype=float
            )

        else:

            normalized = (
                attention
                - attention_min
            ) / (
                attention_max
                - attention_min
            )

        # ----------------------------------------------------
        # Draw every patch.
        # ----------------------------------------------------

        for record, value in zip(
            slide_records,
            normalized
        ):

            tx = (
                record["x"]
                * sx
            )

            ty = (
                record["y"]
                * sy
            )

            rect_width = (
                patch_size
                * sx
            )

            rect_height = (
                patch_size
                * sy
            )

            rectangle = Rectangle(
                (tx, ty),
                rect_width,
                rect_height,
                facecolor=WHITE_RED(
                    float(value)
                ),
                edgecolor="none",
                linewidth=0,
                alpha=0.72
            )

            ax.add_patch(
                rectangle
            )

        # ----------------------------------------------------
        # Colorbar.
        # ----------------------------------------------------

        sm = plt.cm.ScalarMappable(
            cmap=WHITE_RED,
            norm=Normalize(
                vmin=attention_min,
                vmax=attention_max
            )
        )

        sm.set_array([])

        colorbar = fig.colorbar(
            sm,
            ax=ax,
            fraction=0.025,
            pad=0.02
        )

        colorbar.set_label(
            "Raw CLAM attention"
        )

        # ----------------------------------------------------
        # Title.
        # ----------------------------------------------------

        slide_deid_id = (
            slide_records[0]
            ["slide_deid_id"]
        )

        ax.set_title(
            f"{slide_deid_id} | "
            f"Relative raw attention: "
            f"white = minimum, red = maximum",
            fontsize=11
        )

        ax.axis(
            "off"
        )

        slide.close()

    plt.tight_layout(
        rect=[
            0,
            0,
            1,
            0.97
        ]
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        output_path,
        dpi=dpi,
        bbox_inches="tight"
    )

    plt.close(
        fig
    )


# ============================================================
# AUDIT CSV
# ============================================================

AUDIT_COLUMNS = [
    "patient_id",
    "encoder",
    "rank",
    "attention_raw",
    "attention_softmax",
    "slide_deid_id",
    "x",
    "y",
    "processed_slide_name",
    "svs_filename_original",
    "svs_filename",
    "imgsubgroup",
    "wsi_folder_name",
    "deid_svs_path",
]


def save_audit_csv(
    records,
    output_path
):
    """
    Save exactly the requested audit columns.
    """

    audit_df = pd.DataFrame(
        records
    )

    # Make sure every requested field exists.
    for column in AUDIT_COLUMNS:

        if column not in audit_df.columns:
            audit_df[column] = ""

    # EXACT column order requested.
    audit_df = audit_df[
        AUDIT_COLUMNS
    ]

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    audit_df.to_csv(
        output_path,
        index=False
    )

    return audit_df


# ============================================================
# PROCESS ONE PATIENT
# ============================================================

def process_patient(
    patient_id,
    encoder,
    run_name,
    top_b,
    bottom_b,
    patch_size,
    thumb_size,
    output_root,
    mapping_df,
    slide_column,
    wsi_mapping_df,
    deid_svs=False,
    remove_macro=False,
    wsi_heatmap=False,
    slide_deid_mapping=None
):
    """
    Complete pipeline for one patient.
    """

    print()
    print("=" * 80)
    print(
        f"Processing patient: {patient_id}"
    )
    print(
        f"Encoder: {encoder}"
    )
    print(
        f"Run: {run_name}"
    )
    print("=" * 80)

    # --------------------------------------------------------
    # 1. Find attention file
    # --------------------------------------------------------

    (
        fold,
        attention_file
    ) = find_attention_file(
        patient_id,
        encoder,
        run_name=run_name
    )

    print(
        f"[1/6] Attention file "
        f"(fold {fold}):\n  {attention_file}"
    )

    (
        attention_obj,
        attention_raw,
        attention_softmax
    ) = load_attention_file(
        attention_file
    )

    print(
        f"      Number of patches: "
        f"{len(attention_raw)}"
    )

    # --------------------------------------------------------
    # 2. Patient mapping
    # --------------------------------------------------------

    patient_mapping = mapping_df[
        mapping_df["patient_id"].astype(str)
        == str(patient_id)
    ].copy()

    print(
        f"[2/6] Mapping rows: "
        f"{len(patient_mapping)}"
    )

    if len(patient_mapping) != len(
        attention_raw
    ):
        raise ValueError(
            f"PATCH COUNT MISMATCH for {patient_id}:\n"
            f"  attention length = {len(attention_raw)}\n"
            f"  mapping rows     = {len(patient_mapping)}\n\n"
            f"This must be investigated before visualization."
        )

    # --------------------------------------------------------
    # 3. Select top/bottom or all patches
    # --------------------------------------------------------

    if wsi_heatmap:

        selected_indices = np.arange(
            len(attention_raw)
        )

        print(
            f"[3/6] WSI heatmap mode: "
            f"using ALL {len(selected_indices)} patches"
        )

    else:

        (
            top_indices,
            bottom_indices
        ) = select_attention_indices(
            attention_raw,
            top_b,
            bottom_b
        )

        print(
            f"[3/6] Selected "
            f"{len(top_indices)} top + "
            f"{len(bottom_indices)} bottom patches"
        )

        print(
            "      Top indices:",
            top_indices.tolist()
        )

        print(
            "      Bottom indices:",
            bottom_indices.tolist()
        )

    # --------------------------------------------------------
    # 4. Trace mapping
    # --------------------------------------------------------

    records = build_patch_records(
        patient_id=patient_id,
        fold=fold,
        encoder=encoder,
        attention_raw=attention_raw,
        attention_softmax=attention_softmax,
        patient_mapping=patient_mapping,
        slide_column=slide_column,
        wsi_mapping_df=wsi_mapping_df,
        top_b=top_b,
        bottom_b=bottom_b,
        wsi_heatmap=wsi_heatmap,
        slide_deid_mapping=slide_deid_mapping,
        deid_svs=deid_svs,
        run_name=run_name,
        remove_macro=remove_macro
    )

    print(
        f"[4/6] Resolved "
        f"{len(records)} patch records"
    )

    # --------------------------------------------------------
    # 5. Coordinates
    # --------------------------------------------------------

    records = add_coordinates_to_records(
        records
    )

    slide_names = sorted(
        set(
            r["processed_slide_name"]
            for r in records
        )
    )

    print(
        f"[5/6] Coordinates resolved across "
        f"{len(slide_names)} slide(s)"
    )

    for slide_name in slide_names:

        slide_records = [
            r for r in records
            if r["processed_slide_name"]
            == slide_name
        ]

        print(
            f"      {slide_name}: "
            f"{len(slide_records)} patches"
        )

    # --------------------------------------------------------
    # 6. Save CSV + figure
    # --------------------------------------------------------

    patient_output = (
        output_root
        / patient_id
    )

    patient_output.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Audit CSV
    # --------------------------------------------------------

    audit_csv = (
        patient_output
        / f"{patient_id}_{encoder}_attention_audit.csv"
    )

    audit_df = save_audit_csv(
        records=records,
        output_path=audit_csv
    )

    # --------------------------------------------------------
    # Visualization
    # --------------------------------------------------------

    if wsi_heatmap:

        # If there are multiple slides, one figure contains
        # one heatmap panel per slide.

        slide_deid_ids = sorted(
            set(
                r["slide_deid_id"]
                for r in records
            )
        )

        if len(slide_deid_ids) == 1:

            figure_identifier = (
                slide_deid_ids[0]
            )

        else:

            figure_identifier = (
                f"{patient_id}_multi_slide"
            )

        figure_path = (
            patient_output
            / f"{figure_identifier}_wsi_attention_heatmap.png"
        )

        make_wsi_heatmap_figure(
            patient_id=patient_id,
            records=records,
            output_path=figure_path,
            patch_size=patch_size,
            thumb_size=thumb_size
        )

    else:

        # For the top/bottom figure, if one physical slide is
        # present, use its slide_deid_id in the filename.
        #
        # For multiple slides, use a patient-level filename.

        slide_deid_ids = sorted(
            set(
                r["slide_deid_id"]
                for r in records
            )
        )

        if len(slide_deid_ids) == 1:

            figure_identifier = (
                slide_deid_ids[0]
            )

        else:

            figure_identifier = (
                f"{patient_id}_multi_slide"
            )

        figure_path = (
            patient_output
            / f"{figure_identifier}_top_bottom_attention.png"
        )

        make_patient_figure(
            patient_id=patient_id,
            records=records,
            output_path=figure_path,
            patch_size=patch_size,
            thumb_size=thumb_size
        )

    print()
    print("[6/6] OUTPUT")
    print(
        f"      Figure: {figure_path}"
    )
    print(
        f"      Audit:  {audit_csv}"
    )

    return audit_df


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Visualize top/bottom Survival CLAM attention "
            "patches across multiple slides."
        )
    )

    patient_group = (
        parser.add_mutually_exclusive_group(
            required=True
        )
    )

    patient_group.add_argument(
        "--patient",
        type=str,
        help="Process one patient, e.g. 02-007"
    )

    patient_group.add_argument(
        "--patients",
        nargs="+",
        help=(
            "Process multiple patients, "
            "e.g. --patients 02-007 02-001 02-005"
        )
    )

    patient_group.add_argument(
        "--all",
        action="store_true",
        help="Process every patient with attention files"
    )

    parser.add_argument(
        "--encoder",
        type=str,
        default=ENCODER,
        help="Encoder name. Default: TITAN"
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default=RUN_NAME,
        help=(
            "Survival CLAM run name. "
            "Default: melanoma_surv_{encoder}_s1"
        )
    )

    parser.add_argument(
        "--top-b",
        type=int,
        default=TOP_B,
        help=(
            "Number of highest-attention patches "
            "per patient"
        )
    )

    parser.add_argument(
        "--bottom-b",
        type=int,
        default=BOTTOM_B,
        help=(
            "Number of lowest-attention patches "
            "per patient"
        )
    )

    parser.add_argument(
        "--patch-size",
        type=int,
        default=PATCH_SIZE,
        help=(
            "Patch size in level-0 SVS pixels. "
            "Default: 512"
        )
    )

    parser.add_argument(
        "--thumb-size",
        type=int,
        default=THUMB_SIZE,
        help=(
            "Maximum WSI thumbnail dimension. "
            "Default: 1200"
        )
    )

    parser.add_argument(
        "--output-root",
        type=str,
        default=str(
            OUTPUT_ROOT
        ),
        help="Output directory"
    )

    # --------------------------------------------------------
    # NEW: De-identification
    # --------------------------------------------------------

    parser.add_argument(
        "--deid-svs",
        action="store_true",
        help=(
            "Create and use a separate label-removed SVS "
            "for visualization. Original SVS is never modified."
        )
    )

    parser.add_argument(
        "--remove-macro",
        action="store_true",
        help=(
            "Also remove TIFF pages whose ImageDescription "
            "contains 'macro'."
        )
    )

    # --------------------------------------------------------
    # NEW: WSI heatmap
    # --------------------------------------------------------

    parser.add_argument(
        "--wsi-heatmap",
        action="store_true",
        help=(
            "Generate a whole-WSI attention heatmap using "
            "ALL patches. Raw attention is normalized "
            "per slide from white to red."
        )
    )

    args = parser.parse_args()

    encoder = args.encoder

    run_name = (
        args.run_name
        if args.run_name is not None
        else f"melanoma_surv_{encoder}_s1"
    )

    output_root = Path(
        args.output_root
    )

    # --------------------------------------------------------
    # Validate arguments
    # --------------------------------------------------------

    if args.top_b < 1:
        parser.error(
            "--top-b must be >= 1"
        )

    if args.bottom_b < 1:
        parser.error(
            "--bottom-b must be >= 1"
        )

    if args.patch_size < 1:
        parser.error(
            "--patch-size must be >= 1"
        )

    # --------------------------------------------------------
    # Determine patients
    # --------------------------------------------------------

    if args.patient:

        patients = [
            args.patient
        ]

    elif args.patients:

        patients = [
            str(x)
            for x in args.patients
        ]

    else:

        discovered = discover_patients(
            encoder,
            run_name=run_name
        )

        patients = sorted(
            discovered.keys()
        )

        print(
            f"\nDiscovered "
            f"{len(patients)} patients."
        )

    # --------------------------------------------------------
    # Print configuration
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print(
        "SURVIVAL CLAM ATTENTION VISUALIZATION"
    )
    print("=" * 80)
    print(
        f"Encoder:          {encoder}"
    )
    print(
        f"Run:              {run_name}"
    )
    print(
        f"Top B:            {args.top_b}"
    )
    print(
        f"Bottom B:         {args.bottom_b}"
    )
    print(
        f"Patch size:       {args.patch_size}"
    )
    print(
        f"Thumbnail size:   {args.thumb_size}"
    )
    print(
        f"WSI heatmap:      {args.wsi_heatmap}"
    )
    print(
        f"De-ID SVS:        {args.deid_svs}"
    )
    print(
        f"Remove macro:     {args.remove_macro}"
    )
    print(
        f"Output root:      {output_root}"
    )
    print("=" * 80)

    # --------------------------------------------------------
    # Load WSI folder mapping
    # --------------------------------------------------------

    print()
    print(
        "Loading WSI folder mapping..."
    )

    wsi_mapping_df = (
        load_wsi_folder_mapping()
    )

    print(
        f"WSI folder mapping:\n  "
        f"{WSI_FOLDER_MAPPING_CSV}"
    )

    # --------------------------------------------------------
    # One physical SVS -> one slide_deid_id
    # --------------------------------------------------------

    slide_deid_mapping = {}

    # --------------------------------------------------------
    # Process patients
    # --------------------------------------------------------

    all_audits = []

    failed = []

    for patient_id in patients:

        print()
        print("=" * 70)
        print(
            f"Processing patient: {patient_id}"
        )
        print("=" * 70)

        try:

            # ------------------------------------------------
            # Load this patient's mapping CSV
            # ------------------------------------------------

            (
                mapping_df,
                slide_column,
                mapping_csv
            ) = load_patient_mapping(
                patient_id,
                encoder
            )

            print(
                f"Patient mapping:\n  "
                f"{mapping_csv}"
            )

            print(
                f"Slide-name column: "
                f"{slide_column}"
            )

            # ------------------------------------------------
            # Process patient
            # ------------------------------------------------

            audit_df = process_patient(
                patient_id=patient_id,
                encoder=encoder,
                run_name=run_name,
                top_b=args.top_b,
                bottom_b=args.bottom_b,
                patch_size=args.patch_size,
                thumb_size=args.thumb_size,
                output_root=output_root,
                mapping_df=mapping_df,
                slide_column=slide_column,
                wsi_mapping_df=wsi_mapping_df,
                deid_svs=args.deid_svs,
                remove_macro=args.remove_macro,
                wsi_heatmap=args.wsi_heatmap,
                slide_deid_mapping=slide_deid_mapping
            )

            all_audits.append(
                audit_df
            )

        except Exception as e:

            print()
            print(
                f"ERROR processing {patient_id}:"
            )

            print(
                f"  {type(e).__name__}: {e}"
            )

            failed.append(
                (
                    patient_id,
                    str(e)
                )
            )

    # --------------------------------------------------------
    # Combine audit results
    # --------------------------------------------------------

    if all_audits:

        combined_audit = pd.concat(
            all_audits,
            ignore_index=True
        )

        # Ensure exact requested columns/order.
        for column in AUDIT_COLUMNS:

            if column not in combined_audit.columns:
                combined_audit[column] = ""

        combined_audit = combined_audit[
            AUDIT_COLUMNS
        ]

        combined_audit_path = (
            output_root
            / "combined_attention_audit.csv"
        )

        combined_audit_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        combined_audit.to_csv(
            combined_audit_path,
            index=False
        )

        print()
        print(
            f"Combined audit saved to:\n"
            f"  {combined_audit_path}"
        )

    # --------------------------------------------------------
    # Failure report
    # --------------------------------------------------------

    if failed:

        failed_df = pd.DataFrame(
            failed,
            columns=[
                "patient_id",
                "error"
            ]
        )

        failed_path = (
            output_root
            / "failed_patients.csv"
        )

        failed_df.to_csv(
            failed_path,
            index=False
        )

        print()
        print(
            f"Failed patients: "
            f"{len(failed)}"
        )

        print(
            f"Failure report:\n"
            f"  {failed_path}"
        )

    else:

        print()
        print(
            "All patients processed successfully."
        )


if __name__ == "__main__":
    main()