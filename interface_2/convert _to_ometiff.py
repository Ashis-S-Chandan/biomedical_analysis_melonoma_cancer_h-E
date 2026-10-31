"""Convert Aperio SVS slides in this folder to pyramidal OME-TIFF files."""

from __future__ import annotations

import argparse
import math
import os
import tempfile
from pathlib import Path
from typing import Iterator

import numpy as np
import openslide
import tifffile
from PIL import Image


ROWS_PER_STRIP = 32
MAX_PYRAMID_DIMENSION = 256


def _ome_metadata(slide: openslide.OpenSlide, name: str) -> dict[str, object]:
    metadata: dict[str, object] = {"axes": "YXS", "Name": name}
    for property_name, metadata_name in (
        (openslide.PROPERTY_NAME_MPP_X, "PhysicalSizeX"),
        (openslide.PROPERTY_NAME_MPP_Y, "PhysicalSizeY"),
    ):
        value = slide.properties.get(property_name)
        if value is not None:
            try:
                physical_size = float(value)
            except ValueError:
                continue
            if math.isfinite(physical_size) and physical_size > 0:
                metadata[metadata_name] = physical_size
                metadata[f"{metadata_name}Unit"] = "µm"
    return metadata


def _iter_rgb_strips(
    slide: openslide.OpenSlide,
    downsample: int,
    rows_per_strip: int,
) -> Iterator[np.ndarray]:
    width, height = slide.dimensions
    output_width = math.ceil(width / downsample)
    output_height = math.ceil(height / downsample)

    for output_y in range(0, output_height, rows_per_strip):
        output_rows = min(rows_per_strip, output_height - output_y)
        source_y = output_y * downsample
        source_rows = min(output_rows * downsample, height - source_y)
        strip = slide.read_region(
            (0, source_y),
            0,
            (width, source_rows),
        ).convert("RGB")
        if downsample > 1:
            strip = strip.resize(
                (output_width, output_rows),
                Image.Resampling.BOX,
            )
        yield np.asarray(strip, dtype=np.uint8)


def _write_level(
    writer: tifffile.TiffWriter,
    slide: openslide.OpenSlide,
    downsample: int,
    rows_per_strip: int,
    temporary_directory: Path,
    *,
    metadata: dict[str, object] | None = None,
    subifds: int | None = None,
) -> None:
    width, height = slide.dimensions
    shape = (
        math.ceil(height / downsample),
        math.ceil(width / downsample),
        3,
    )
    raw_path = temporary_directory / f"level-{downsample}.raw"
    image_data = np.memmap(raw_path, mode="w+", dtype=np.uint8, shape=shape)
    try:
        row = 0
        for strip in _iter_rgb_strips(slide, downsample, rows_per_strip):
            image_data[row : row + strip.shape[0]] = strip
            row += strip.shape[0]
        if row != shape[0]:
            raise RuntimeError(
                f"Expected {shape[0]} rows for pyramid level, wrote {row}"
            )
        image_data.flush()
        writer.write(
            data=image_data,
            shape=shape,
            dtype=np.uint8,
            photometric="rgb",
            compression="deflate",
            rowsperstrip=rows_per_strip,
            metadata=metadata,
            subifds=subifds,
            subfiletype=1 if downsample > 1 else 0,
        )
    finally:
        image_data._mmap.close()
        del image_data
        raw_path.unlink(missing_ok=True)


def convert_svs_to_ometiff(
    input_path: Path,
    output_path: Path,
    *,
    rows_per_strip: int = ROWS_PER_STRIP,
    overwrite: bool = False,
) -> None:
    if output_path.exists() and not overwrite:
        print(f"Skipping existing output (use --overwrite): {output_path}")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}.",
        suffix=".ome.tiff.tmp",
        dir=output_path.parent,
    )
    os.close(file_descriptor)
    temporary_path = Path(temporary_name)

    try:
        with tempfile.TemporaryDirectory(
            prefix=f".{output_path.stem}.work.",
            dir=output_path.parent,
        ) as working_directory:
            with openslide.OpenSlide(str(input_path)) as slide:
                width, height = slide.dimensions
                pyramid_downsamples: list[int] = []
                downsample = 2
                while True:
                    pyramid_downsamples.append(downsample)
                    if (
                        math.ceil(max(width, height) / downsample)
                        <= MAX_PYRAMID_DIMENSION
                    ):
                        break
                    downsample *= 2

                print(
                    f"Converting {input_path.name}: {width} x {height}, "
                    f"{len(pyramid_downsamples) + 1} pyramid level(s)"
                )
                with tifffile.TiffWriter(
                    temporary_path,
                    bigtiff=True,
                    ome=True,
                ) as writer:
                    _write_level(
                        writer,
                        slide,
                        1,
                        rows_per_strip,
                        Path(working_directory),
                        metadata=_ome_metadata(slide, input_path.name),
                        subifds=len(pyramid_downsamples) or None,
                    )
                    for downsample in pyramid_downsamples:
                        _write_level(
                            writer,
                            slide,
                            downsample,
                            rows_per_strip,
                            Path(working_directory),
                        )

        os.replace(temporary_path, output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    print(f"Saved {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert SVS whole-slide images to pyramidal OME-TIFF. "
            "With no input paths, converts every .svs file beside this script."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="*",
        type=Path,
        help="SVS files to convert (default: all .svs files beside this script)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="output directory (default: beside each input SVS)",
    )
    parser.add_argument(
        "--rows-per-strip",
        type=int,
        default=ROWS_PER_STRIP,
        help=f"number of image rows processed at a time (default: {ROWS_PER_STRIP})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing OME-TIFF outputs",
    )
    args = parser.parse_args()

    if args.rows_per_strip < 1:
        parser.error("--rows-per-strip must be at least 1")

    input_paths = args.inputs or sorted(Path(__file__).parent.glob("*.svs"))
    if not input_paths:
        parser.error("no .svs files found")

    for input_path in input_paths:
        if not input_path.is_file():
            parser.error(f"input file does not exist: {input_path}")
        output_directory = args.output_dir or input_path.parent
        output_path = output_directory / f"{input_path.stem}.ome.tiff"
        convert_svs_to_ometiff(
            input_path,
            output_path,
            rows_per_strip=args.rows_per_strip,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()