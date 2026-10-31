import sys
from pathlib import Path

import matplotlib

# Use a desktop GUI backend when available. If Tk is missing, the script will still
# raise a clear error instead of silently failing.
try:
    matplotlib.use("TkAgg")
except Exception:
    pass

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import openslide


DEFAULT_SVS = r"E:\NYU\SEM1_CAP\09-167_OCU53FPY.svs"


def build_overview(slide, max_dim=1600):
    """Return a small thumbnail of the full slide to display in memory."""
    sw, sh = slide.dimensions
    scale = min(max_dim / sw, max_dim / sh)
    tw = max(1, int(sw * scale))
    th = max(1, int(sh * scale))
    thumb = slide.get_thumbnail((tw, th))
    return thumb, (tw, th), (sw, sh)


def map_click_to_slide(click_x, click_y, thumb_size, slide_size, crop_px=150):
    """Map a thumbnail click back to slide coordinates, then read a small crop."""
    tw, th = thumb_size
    sw, sh = slide_size

    sx = (click_x / tw) * sw
    sy = (click_y / th) * sh

    x0 = int(max(0, sx - crop_px / 2))
    y0 = int(max(0, sy - crop_px / 2))
    x1 = int(min(sw, x0 + crop_px))
    y1 = int(min(sh, y0 + crop_px))

    # Keep the crop centered and inside the image bounds.
    x0 = max(0, x1 - crop_px)
    y0 = max(0, y1 - crop_px)
    x1 = min(sw, x0 + crop_px)
    y1 = min(sh, y0 + crop_px)

    return (x0, y0, x1, y1)


def read_crop(slide, coords):
    x0, y0, x1, y1 = coords
    crop_w = x1 - x0
    crop_h = y1 - y0
    return slide.read_region((x0, y0), 0, (crop_w, crop_h)).convert("RGB")


def main():
    slide_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(DEFAULT_SVS)

    if not slide_path.exists():
        raise FileNotFoundError(f"SVS not found: {slide_path}")

    slide = openslide.OpenSlide(str(slide_path))
    thumbnail, thumb_size, slide_size = build_overview(slide, max_dim=1500)

    fig, (whole_ax, zoom_ax) = plt.subplots(1, 2, figsize=(14, 8))
    fig.suptitle(slide_path.name, fontsize=12)

    whole_ax.imshow(thumbnail)
    whole_ax.set_title("Whole slide")
    whole_ax.set_axis_off()

    zoom_ax.set_title("Selected region")
    zoom_ax.text(
        0.5,
        0.5,
        "Click anywhere on the left image",
        ha="center",
        va="center",
        transform=zoom_ax.transAxes,
        fontsize=12,
    )
    zoom_ax.set_axis_off()

    rect_patch = None

    def onclick(event):
        nonlocal rect_patch

        if event.inaxes != whole_ax:
            return
        if event.xdata is None or event.ydata is None:
            return

        click_x = int(max(0, min(event.xdata, thumb_size[0] - 1)))
        click_y = int(max(0, min(event.ydata, thumb_size[1] - 1)))

        slide_coords = map_click_to_slide(
            click_x,
            click_y,
            thumb_size,
            slide_size,
            crop_px=800,
        )

        crop = read_crop(slide, slide_coords)

        if rect_patch is not None:
            rect_patch.remove()

        x0, y0, x1, y1 = slide_coords
        sx, sy = slide_size
        rect_x = (x0 / sx) * thumb_size[0]
        rect_y = (y0 / sy) * thumb_size[1]
        rect_w = ((x1 - x0) / sx) * thumb_size[0]
        rect_h = ((y1 - y0) / sy) * thumb_size[1]

        rect_patch = Rectangle(
            (rect_x, rect_y),
            rect_w,
            rect_h,
            fill=False,
            edgecolor="red",
            linewidth=2,
        )
        whole_ax.add_patch(rect_patch)

        zoom_ax.clear()
        zoom_ax.imshow(crop)
        zoom_ax.set_title(f"Crop: ({x0}, {y0}) to ({x1}, {y1})")
        zoom_ax.set_axis_off()
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", onclick)
    plt.show()
    slide.close()


if __name__ == "__main__":
    main()
