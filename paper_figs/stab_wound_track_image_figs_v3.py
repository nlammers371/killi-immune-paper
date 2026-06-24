import os
from pathlib import Path

import dask.array as da
import matplotlib
import napari
import numpy as np
import pandas as pd
import zarr
from matplotlib import colors as mcolors
from matplotlib.collections import LineCollection
from napari.utils.colormaps import AVAILABLE_COLORMAPS, Colormap
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm


def add_matplotlib_cmap_to_napari(name: str):
    """Convert a Matplotlib cmap to a Napari Colormap and register it."""
    if name not in matplotlib.colormaps:
        raise ValueError(f"{name} not found in Matplotlib colormaps")

    cmap = matplotlib.colormaps[name]
    rgba = cmap(np.linspace(0, 1, 256))
    napari_cmap = Colormap(rgba, name=name)
    AVAILABLE_COLORMAPS[name] = napari_cmap
    return name


def get_font(size=24):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _infer_canvas_background_rgb(arr, corner_px=30):
    """
    Infer the rendered napari canvas background RGB from the screenshot corners.
    Works for dark theme, light theme, and non-black canvas backgrounds.
    """
    rgb = np.asarray(arr[..., :3], dtype=np.int16)
    h, w = rgb.shape[:2]
    c = min(corner_px, h // 4, w // 4)

    if c < 1:
        return np.array([0, 0, 0], dtype=np.int16)

    corner_samples = np.concatenate(
        [
            rgb[:c, :c].reshape(-1, 3),
            rgb[:c, -c:].reshape(-1, 3),
            rgb[-c:, :c].reshape(-1, 3),
            rgb[-c:, -c:].reshape(-1, 3),
        ],
        axis=0,
    )

    return np.median(corner_samples, axis=0).astype(np.int16)


def _make_background_transparent(arr, bg_rgb=None, tolerance=5):
    """
    Convert rendered canvas background pixels to true alpha=0 transparency.

    This patches napari screenshots where transparent layer regions have been
    composited over the viewer canvas background.
    """
    arr = np.asarray(arr).copy()

    if arr.ndim != 3:
        raise ValueError(f"Expected image with shape (H, W, C), got {arr.shape}")

    # Ensure RGBA
    if arr.shape[-1] == 3:
        alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
        arr = np.concatenate([arr, alpha], axis=-1)
    elif arr.shape[-1] != 4:
        raise ValueError(f"Expected RGB or RGBA image, got shape {arr.shape}")

    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if bg_rgb is None:
        bg_rgb = _infer_canvas_background_rgb(arr)

    rgb = arr[..., :3].astype(np.int16)
    bg_rgb = np.asarray(bg_rgb, dtype=np.int16)

    # Use max-channel distance so this works for black, white, gray, etc.
    bg_mask = np.max(np.abs(rgb - bg_rgb[None, None, :]), axis=-1) <= tolerance

    # True transparent background.
    arr[bg_mask, 3] = 0

    # Clear hidden RGB too; helps avoid black/white fringes downstream.
    arr[bg_mask, :3] = 0

    return arr


def save_canvas_png(
    viewer,
    outpath,
    scale_factor=1,
    label=None,
    text_color="white",
    transparent_background=False,
    bg_rgb=None,
    bg_tolerance=5,
):
    """
    Save the current napari canvas as a PNG, optionally with a time label.

    If transparent_background=True, pixels matching the napari canvas background
    are converted to alpha=0 before saving. The label is drawn after this step,
    so the label itself remains opaque.
    """
    arr = viewer.screenshot(canvas_only=True, scale=scale_factor)

    if transparent_background:
        arr = _make_background_transparent(
            arr,
            bg_rgb=bg_rgb,
            tolerance=bg_tolerance,
        )

    img = Image.fromarray(arr)

    if label is not None:
        draw = ImageDraw.Draw(img)
        font = get_font(24)
        pad = 24
        draw.text((pad, pad), label, fill=text_color, font=font)

    img.save(outpath)


def get_canvas_viewbox(viewer, scale_factor=1):
    """
    Compute the current 2D camera view bounds in the same world coordinates
    used by napari for the displayed layers.
    """
    canvas = viewer.window.qt_viewer.canvas.native
    canvas_w = int(canvas.width())
    canvas_h = int(canvas.height())

    # In 2D, napari camera center is (y, x)
    cy, cx = [float(v) for v in viewer.camera.center[-2:]]
    zoom = float(viewer.camera.zoom)

    half_w = canvas_w / (2.0 * zoom)
    half_h = canvas_h / (2.0 * zoom)

    return {
        "x0": cx - half_w,
        "x1": cx + half_w,
        "y0": cy - half_h,
        "y1": cy + half_h,
        "out_w": int(round(canvas_w * scale_factor)),
        "out_h": int(round(canvas_h * scale_factor)),
    }


from matplotlib.figure import Figure
from matplotlib.backends.backend_svg import FigureCanvasSVG


def save_tracks_svg(
    tracks_df,
    viewer,
    current_t,
    outpath,
    *,
    color_col="v_rad_smooth",
    cmap_name="RdBu",
    color_limits=(-1, 1),
    tail_length=120,
    tail_width_px=3,
    track_opacity=0.85,
    scale_factor=1,
):
    vb = get_canvas_viewbox(viewer, scale_factor=scale_factor)
    norm = mcolors.Normalize(vmin=color_limits[0], vmax=color_limits[1], clip=True)
    cmap = matplotlib.colormaps[cmap_name]

    segments = []
    seg_colors = []

    visible = tracks_df[
        (tracks_df["t"] >= current_t - tail_length) &
        (tracks_df["t"] <= current_t)
    ].copy()

    for _, g in visible.groupby("track_id", sort=False):
        g = g.sort_values("t")
        if len(g) < 2:
            continue

        xy = g[["x", "y"]].to_numpy()
        tt = g["t"].to_numpy()
        vv = g[color_col].to_numpy()

        for j in range(1, len(g)):
            p0 = xy[j - 1]
            p1 = xy[j]
            segments.append([p0, p1])

            rgba = np.array(cmap(norm(vv[j])), dtype=float)
            age = current_t - tt[j]
            fade = np.clip(1.0 - age / max(tail_length, 1), 0.0, 1.0)
            rgba[-1] *= fade * track_opacity
            seg_colors.append(rgba)

    dpi = 72
    fig = Figure(
        figsize=(vb["out_w"] / dpi, vb["out_h"] / dpi),
        dpi=dpi,
        frameon=False,
    )
    fig.patch.set_alpha(0.0)
    FigureCanvasSVG(fig)

    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor((0, 0, 0, 0))
    ax.set_xlim(vb["x0"], vb["x1"])
    ax.set_ylim(vb["y1"], vb["y0"])
    ax.set_aspect("equal")
    ax.axis("off")

    if segments:
        lc = LineCollection(
            segments,
            colors=seg_colors,
            linewidths=tail_width_px * scale_factor,
            capstyle="round",
            joinstyle="round",
        )
        ax.add_collection(lc)

    fig.savefig(outpath, format="svg", transparent=True)


def get_track_color_limits(tracks_df, color_col, override=None):
    """Match napari Tracks' default property-color normalization."""
    if override is not None:
        return tuple(float(v) for v in override)

    values = np.asarray(tracks_df[color_col], dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        raise ValueError(f"No finite values found in {color_col!r}")

    vmin = float(values.min())
    vmax = float(values.max())
    if vmin == vmax:
        vmax = vmin + 1e-10
    return vmin, vmax


# -----------------------------------------------------------------------------
# Register extra colormaps
# -----------------------------------------------------------------------------
add_matplotlib_cmap_to_napari("RdBu")
add_matplotlib_cmap_to_napari("RdYlGn")
add_matplotlib_cmap_to_napari("Spectral")
add_matplotlib_cmap_to_napari("PRGn")

# Custom orange map with transparent low end
base = AVAILABLE_COLORMAPS["bop orange"]
rgba = np.array(base.colors)
rgba[0, -1] = 0
bop_orange = Colormap(rgba, name="bop_orange")

# Custom blue map with transparent low end
base = AVAILABLE_COLORMAPS["bop blue"]
rgba = np.array(base.colors)[64:, :]
rgba[0, 3] = 1.0
rgba[0, -1] = 0
bop_blue_white = Colormap(rgba, name="bop_blue_white")


# -----------------------------------------------------------------------------
# Parameters
# -----------------------------------------------------------------------------
SMOOTH_WINDOW = 15
TRACK_COLOR_LIMITS = None  # Set to a (min, max) tuple to override napari's default.
N = 40
tail_length = 120
LCP_THRESH = 200
USE_MIP = True
MASK_R = 550
MASK_CENTER = (758.75, 791.25)  # (y, x)
HEADLESS = True
INVERT_NLS = False
DT = 60
stride = 2
scale_factor = 2
W, H = 800, 800

if INVERT_NLS:
    out_suffix = "_inv"
    nls_suffix = "_r"
    text_color = "black"
    lcp_color = ("bop_blue_white", bop_blue_white)
    tracks_cmap = "RdBu"
else:
    out_suffix = ""
    nls_suffix = ""
    text_color = "white"
    lcp_color = ("bop_blue_white", bop_orange)
    tracks_cmap = "RdBu"

suffix = "_mip" if USE_MIP else ""

root = Path(r"E:\Nick\killi_immuno_paper")
project_name = "20241126_LCP1-NLSMSC"
image_path = os.path.join(root, "built_data", "zarr_image_files", project_name + suffix + ".zarr")
track_name = "tracking_lcp_nuclei"
tracks_csv = os.path.join(root, "tracking", project_name, track_name, "track_0000_0719", "tracks_dist.csv")

OUTDIR = root / "figures" / "syd_paper" / f"{project_name}_v4" / f"frames{out_suffix}"
OUTDIR.mkdir(parents=True, exist_ok=True)

IMG_ONLY_DIR = OUTDIR / "image_only_png"
TRACKS_SVG_DIR = OUTDIR / "tracks_only_svg"
COMBO_DIR = OUTDIR / "composite_png"
for d in (IMG_ONLY_DIR, TRACKS_SVG_DIR, COMBO_DIR):
    d.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------------
# Load image data and metadata
# -----------------------------------------------------------------------------
image_da = da.from_zarr(image_path)
image_z = zarr.open(image_path, mode="r")

scale_vec = (
    image_z.attrs["PhysicalSizeZ"],
    image_z.attrs["PhysicalSizeY"],
    image_z.attrs["PhysicalSizeX"],
)

if USE_MIP:
    # Build a circular mask in image coordinates for channel 0
    shape = image_da.shape
    yg, xg = np.meshgrid(
        np.arange(0, shape[2]),
        np.arange(0, shape[3]),
        indexing="ij",
    )
    dist_arr = np.sqrt((yg - MASK_CENTER[0]) ** 2 + (xg - MASK_CENTER[1]) ** 2) * scale_vec[1]
    mask = dist_arr < MASK_R
else:
    mask = None


# -----------------------------------------------------------------------------
# Load tracks and compute smoothed radial velocity
# -----------------------------------------------------------------------------
tracks_df = pd.read_csv(tracks_csv)
tracks_df = tracks_df.sort_values(["track_id", "t"])

tracks_df["v_rad_smooth"] = (
    tracks_df.groupby("track_id")["v_radial_s"]
    .transform(lambda s: s.rolling(window=SMOOTH_WINDOW, center=True, min_periods=1).mean())
)
tracks_df = tracks_df.dropna(subset=["v_rad_smooth"])


# -----------------------------------------------------------------------------
# Create viewer and layers
# -----------------------------------------------------------------------------
if USE_MIP:
    viewer = napari.Viewer(ndisplay=2)
    scale_vec = (scale_vec[1], scale_vec[2])
else:
    viewer = napari.Viewer(ndisplay=3)

viewer.theme = "light" if INVERT_NLS else "dark"

# Match original orientation handling
image_da = np.moveaxis(image_da, 2, 3)

if USE_MIP and mask is not None:
    ch0 = image_da[:, 0, ::-1, :] * mask[::-1, :][None, :, :]
else:
    ch0 = image_da[:, 0, ::-1, :]

ch1 = image_da[:, 1, ::-1, :]

layer1 = viewer.add_image(
    ch1,
    colormap="gray" + nls_suffix,
    opacity=0.9,
    blending="translucent_no_depth",
    name="channel1",
    scale=scale_vec,
    contrast_limits=(0, 4000),
)

layer0 = viewer.add_image(
    ch0,
    colormap=lcp_color,
    opacity=0.6,
    blending="translucent_no_depth",
    name="channel0",
    scale=scale_vec,
    contrast_limits=(LCP_THRESH, 500),
)

image_layers = {
    "channel0": layer0,
    "channel1": layer1,
}

viewer.dims.set_current_step(0, int(N))

props = {
    "distance": -tracks_df["d_geo"].to_numpy(),
    "time": -tracks_df["t"].to_numpy(),
    "start_dist": tracks_df.groupby("track_id")["d_geo"].transform("first").to_numpy(),
    "v_rad": tracks_df["v_radial_s"].to_numpy(),
    "v_rad_smooth": tracks_df["v_rad_smooth"].to_numpy(),
}

# Match original x/y remap and y flip
tracks_df["x_orig"] = tracks_df["x"].to_numpy()
tracks_df["y_orig"] = tracks_df["y"].to_numpy()
tracks_df["x"] = tracks_df["y_orig"].copy()
tracks_df["y"] = tracks_df["x_orig"].copy()
tracks_df["y"] = (ch0.shape[-2] - 1) * scale_vec[-2] - tracks_df["y"]

if not USE_MIP:
    fields = ["track_id", "t", "z", "y", "x"]
    scale = (1, 1, 1)
else:
    fields = ["track_id", "t", "y", "x"]
    scale = (1, 1)

tracks_layer = viewer.add_tracks(
    tracks_df[fields].to_numpy(),
    name="tracks",
    scale=scale,
    properties=props,
    tail_length=tail_length,
    visible=True,
    opacity=0.85,
    tail_width=3,
    blending="translucent_no_depth",
)

viewer.layers.move(viewer.layers.index("tracks"), 1)

tracks_layer.color_by = "v_rad_smooth"
tracks_layer.colormap = tracks_cmap
svg_track_color_limits = get_track_color_limits(
    tracks_df,
    tracks_layer.color_by,
    override=TRACK_COLOR_LIMITS,
)
print(f"Using track color limits: {svg_track_color_limits}")

viewer.window.qt_viewer.canvas.native.setFixedSize(H, W)

viewer.scale_bar.visible = True
viewer.scale_bar.unit = "um"
viewer.scale_bar.color = text_color

if USE_MIP:
    center_world = (MASK_CENTER[0] * scale_vec[0], MASK_CENTER[1] * scale_vec[1])
else:
    center = (image_da.shape[1] / 2, image_da.shape[2] / 2, image_da.shape[3] / 2)
    center_world = (
        center[0] * scale_vec[0],
        center[1] * scale_vec[1],
        center[2] * scale_vec[2],
    )

viewer.camera.center = center_world
viewer.camera.zoom = 0.7


# -----------------------------------------------------------------------------
# Export
# -----------------------------------------------------------------------------
if HEADLESS:
    n_frames = image_da.shape[0]

    for i, t in enumerate(tqdm(range(0, n_frames, stride), "Exporting frames...")):
        viewer.dims.set_current_step(0, t)

        t_hr = np.round((t * DT) / 3600, 1)
        label = f"{t_hr} hrs"

        # (1) image-only PNGs, split by channel
        tracks_layer.visible = False
        for channel_name, channel_layer in image_layers.items():
            for layer in image_layers.values():
                layer.visible = layer is channel_layer

            save_canvas_png(
                viewer,
                IMG_ONLY_DIR / f"{project_name}_iter{i:04d}_image_{channel_name}.png",
                scale_factor=scale_factor,
                label=label,
                text_color=text_color,
                transparent_background=(channel_name == "channel0"),
                bg_tolerance=5,
            )

        for layer in image_layers.values():
            layer.visible = True

        # (2) tracks-only SVG
        tracks_layer.visible = True
        save_tracks_svg(
            tracks_df=tracks_df,
            viewer=viewer,
            current_t=t,
            outpath=TRACKS_SVG_DIR / f"{project_name}_iter{i:04d}_tracks.svg",
            color_col="v_rad_smooth",
            cmap_name=tracks_cmap,
            color_limits=svg_track_color_limits,
            tail_length=tail_length,
            tail_width_px=tracks_layer.tail_width,
            track_opacity=tracks_layer.opacity,
            scale_factor=scale_factor,
        )

        # (3) composite PNG
        save_canvas_png(
            viewer,
            COMBO_DIR / f"{project_name}_iter{i:04d}_combo.png",
            scale_factor=scale_factor,
            label=label,
            text_color=text_color,
        )
else:
    napari.run()

print("Done.")
