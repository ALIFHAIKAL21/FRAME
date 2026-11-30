"""
Generate High-Resolution Professional App Icon for FRAME Desktop Application
Extracts the official geometric monogram from assets/LOGO_UTAMA.jpg and builds
multi-resolution Windows ICO + transparent RGBA PNG icons.
"""

import pathlib
import numpy as np
from PIL import Image, ImageDraw

assets_dir = pathlib.Path(__file__).resolve().parent
logo_path = assets_dir / "LOGO_UTAMA.jpg"
icon_path = assets_dir / "frame_icon.ico"
png_path = assets_dir / "frame_icon.png"

BRAND_NAVY = (12, 38, 71)        # #0C2647 (exact navy from LOGO_UTAMA.jpg)
CARD_BG = (248, 250, 252, 255)   # #F8FAFC (crisp light surface for dark/light contrast)
BORDER_NAVY = (12, 38, 71, 255)


def extract_monogram_rgba(src_path: pathlib.Path) -> Image.Image:
    """Crop the top geometric F-monogram from LOGO_UTAMA.jpg with clean anti-aliased alpha."""
    im = Image.open(src_path).convert("RGB")
    arr = np.array(im, dtype=np.float32)
    h, w, _ = arr.shape

    # Top half contains the square monogram above the 'FRAME' wordmark
    top = arr[: int(h * 0.56), :, :]
    ink_mask = (top < 200.0).any(axis=-1)
    ys, xs = np.where(ink_mask)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())

    crop = top[y0 : y1 + 1, x0 : x1 + 1, :]
    # Luminance-based smooth alpha (removes off-white background & JPEG artifacts cleanly)
    lum = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
    alpha = np.clip((225.0 - lum) / (225.0 - 55.0), 0.0, 1.0) * 255.0

    rgba = np.zeros((crop.shape[0], crop.shape[1], 4), dtype=np.uint8)
    rgba[:, :, 0] = BRAND_NAVY[0]
    rgba[:, :, 1] = BRAND_NAVY[1]
    rgba[:, :, 2] = BRAND_NAVY[2]
    rgba[:, :, 3] = alpha.astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def build_app_icon(monogram: Image.Image, size: int = 512) -> Image.Image:
    """Render centered official monogram inside a crisp rounded squircle app icon."""
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    inset = int(round(size * 0.04))
    radius = int(round(size * 0.20))
    border_w = max(2, int(round(size * 0.024)))

    draw.rounded_rectangle(
        [inset, inset, size - inset - 1, size - inset - 1],
        radius=radius,
        fill=CARD_BG,
        outline=BORDER_NAVY,
        width=border_w,
    )

    # Fit monogram nicely (~64% of canvas width) keeping aspect ratio
    target_dim = int(round(size * 0.64))
    mw, mh = monogram.size
    scale = min(target_dim / mw, target_dim / mh)
    new_w, new_h = int(round(mw * scale)), int(round(mh * scale))
    mono_resized = monogram.resize((new_w, new_h), Image.Resampling.LANCZOS)

    px = (size - new_w) // 2
    py = (size - new_h) // 2
    canvas.alpha_composite(mono_resized, (px, py))
    return canvas


def main():
    if not logo_path.exists():
        raise FileNotFoundError(f"Master logo not found: {logo_path}")

    monogram = extract_monogram_rgba(logo_path)
    master_512 = build_app_icon(monogram, size=512)

    # Save 256x256 transparent RGBA PNG
    png_256 = master_512.resize((256, 256), Image.Resampling.LANCZOS)
    png_256.save(png_path, format="PNG", optimize=True)

    # Save true multi-resolution Windows ICO (valid 00 00 01 00 header) via atomic replace
    import os
    ico_sizes = [(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (24, 24), (16, 16)]
    tmp_ico = assets_dir / "frame_icon.tmp.ico"
    master_512.save(tmp_ico, format="ICO", sizes=ico_sizes)
    os.replace(tmp_ico, icon_path)

    print(f"[ICON] PNG saved: {png_path} ({png_path.stat().st_size:,} bytes)")
    print(f"[ICON] ICO saved: {icon_path} ({icon_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
