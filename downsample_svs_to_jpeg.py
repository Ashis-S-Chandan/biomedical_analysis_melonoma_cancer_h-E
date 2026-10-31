import openslide
from PIL import Image
import json
import os
import sys


# ============================================================
# SETTINGS
# ============================================================

# Maximum dimension of the generated thumbnail
MAX_THUMBNAIL_SIZE = 4000

# Output image format
OUTPUT_FORMAT = "JPEG"
JPEG_QUALITY = 95


# ============================================================
# MAIN FUNCTION
# ============================================================

def downsample_svs(input_svs, output_image, output_json):

    print("=" * 60)
    print(f"Input SVS: {input_svs}")
    print("=" * 60)

    # --------------------------------------------------------
    # Open WSI
    # --------------------------------------------------------
    slide = openslide.OpenSlide(input_svs)

    original_width, original_height = slide.dimensions

    print(f"Original WSI size: {original_width} x {original_height}")

    # --------------------------------------------------------
    # Calculate scale while preserving aspect ratio
    # --------------------------------------------------------
    largest_dimension = max(original_width, original_height)

    scale = MAX_THUMBNAIL_SIZE / largest_dimension

    thumbnail_width = round(original_width * scale)
    thumbnail_height = round(original_height * scale)

    print(f"Scale factor: {scale:.8f}")
    print(
        f"Thumbnail size: "
        f"{thumbnail_width} x {thumbnail_height}"
    )

    # --------------------------------------------------------
    # Read the entire WSI at the appropriate pyramid level
    # --------------------------------------------------------

    # OpenSlide chooses the closest available level.
    # We request the desired downsample factor.
    requested_downsample = 1.0 / scale

    level = slide.get_best_level_for_downsample(
        requested_downsample
    )

    actual_downsample = slide.level_downsamples[level]

    print(f"Selected pyramid level: {level}")
    print(f"Actual level downsample: {actual_downsample}")

    level_width, level_height = slide.level_dimensions[level]

    print(
        f"Level dimensions: "
        f"{level_width} x {level_height}"
    )

    # --------------------------------------------------------
    # Read image at selected pyramid level
    # --------------------------------------------------------

    image = slide.read_region(
        (0, 0),
        level,
        (level_width, level_height)
    )

    # Remove alpha channel
    image = image.convert("RGB")

    # --------------------------------------------------------
    # Resize to exact requested thumbnail dimensions
    # --------------------------------------------------------

    thumbnail = image.resize(
        (thumbnail_width, thumbnail_height),
        Image.Resampling.LANCZOS
    )

    # --------------------------------------------------------
    # Save thumbnail
    # --------------------------------------------------------

    thumbnail.save(
        output_image,
        format=OUTPUT_FORMAT,
        quality=JPEG_QUALITY
    )

    print(f"Saved thumbnail: {output_image}")

    # --------------------------------------------------------
    # Coordinate transformation metadata
    # --------------------------------------------------------

    metadata = {
        "source_file": os.path.basename(input_svs),

        "original_width": original_width,
        "original_height": original_height,

        "thumbnail_width": thumbnail_width,
        "thumbnail_height": thumbnail_height,

        "scale_x": thumbnail_width / original_width,
        "scale_y": thumbnail_height / original_height,

        "original_to_thumbnail": {
            "x": "thumbnail_x = original_x * scale_x",
            "y": "thumbnail_y = original_y * scale_y"
        },

        "thumbnail_to_original": {
            "x": "original_x = thumbnail_x / scale_x",
            "y": "original_y = thumbnail_y / scale_y"
        },

        "openslide_level": level,
        "openslide_level_downsample": actual_downsample
    }

    # --------------------------------------------------------
    # Save metadata
    # --------------------------------------------------------

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"Saved metadata: {output_json}")

    slide.close()

    print("=" * 60)
    print("DONE")
    print("=" * 60)


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    if len(sys.argv) != 4:
        print(
            "Usage:\n"
            "  python downsample_svs.py "
            "input.svs output.jpg output.json\n\n"
            "Example:\n"
            "  python downsample_svs.py "
            "patient01.svs "
            "patient01_thumbnail.jpg "
            "patient01_thumbnail.json"
        )
        sys.exit(1)

    input_svs = sys.argv[1]
    output_image = sys.argv[2]
    output_json = sys.argv[3]

    downsample_svs(
        input_svs,
        output_image,
        output_json
    )