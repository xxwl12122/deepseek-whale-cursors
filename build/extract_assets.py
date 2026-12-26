"""Extract clean transparent RGBA assets for DeepSeek Whale Cursors:
1. Four chibi DeepSeek-chan (鲸鱼娘) stickers from the 2x2 generated sprite sheet
2. Official glossy whale tail from Row 4 of the reference sheet (+ seafoam pearl variant)
3. Vivid ocean-blue eyes + localized whale-fin-ear flap variants for 04_busy.ani
"""

import os
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_SHEET = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DEEPSEEK_REF_SHEET", "")
ASSETS_DIR = os.path.join(ROOT, "build", "assets")
CHIBI_RAW = os.path.join(ASSETS_DIR, "chibi_sheet_raw.png")


def remove_outer_white_bg(rgb: np.ndarray, bg_thresh: float = 240.0, soft_band: float = 30.0) -> np.ndarray:
    h, w, _ = rgb.shape
    f = rgb.astype(np.float32)
    dist = np.sqrt(np.mean((255.0 - f) ** 2, axis=2))
    is_bg_candidate = (f.min(axis=2) >= bg_thresh) | (dist <= 16.0)

    labeled, _ = ndimage.label(is_bg_candidate, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
    border_labels = set()
    border_labels.update(np.unique(labeled[0, :]))
    border_labels.update(np.unique(labeled[-1, :]))
    border_labels.update(np.unique(labeled[:, 0]))
    border_labels.update(np.unique(labeled[:, -1]))
    border_labels.discard(0)

    bg_mask = np.isin(labeled, list(border_labels))
    dist_from_bg = ndimage.distance_transform_edt(~bg_mask)
    edge_zone = (~bg_mask) & (dist_from_bg <= 2.2)

    alpha = np.where(bg_mask, 0.0, 1.0).astype(np.float32)
    fringe_alpha = np.clip((dist - 10.0) / soft_band, 0.0, 1.0)
    alpha = np.where(edge_zone & (f.min(axis=2) > 205), np.minimum(alpha, fringe_alpha), alpha)

    out_rgb = f.copy()
    semi = (alpha > 0.02) & (alpha < 0.98)
    for c in range(3):
        dec = (f[:, :, c] - (1.0 - alpha) * 255.0) / np.maximum(alpha, 0.08)
        out_rgb[:, :, c] = np.where(semi, np.clip(dec, 0, 255), out_rgb[:, :, c])

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(out_rgb, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return rgba


def keep_largest_component(rgba: np.ndarray) -> np.ndarray:
    opaque = rgba[:, :, 3] > 20
    dilated = ndimage.binary_dilation(opaque, iterations=3)
    labeled, num = ndimage.label(dilated)
    if num <= 1:
        return rgba
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    keep_labels = np.where(counts >= counts.max() * 0.04)[0]
    out = rgba.copy()
    out[~np.isin(labeled, keep_labels), 3] = 0
    return out


def trim_and_pad_square(rgba: np.ndarray, pad_ratio: float = 0.05, out_size: int = 256) -> Image.Image:
    ys, xs = np.where(rgba[:, :, 3] > 10)
    if len(xs) == 0:
        return Image.new("RGBA", (out_size, out_size), (0, 0, 0, 0))
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    crop = rgba[y0:y1, x0:x1]
    ch, cw, _ = crop.shape
    side = int(max(cw, ch) * (1.0 + 2.0 * pad_ratio))
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    crop_im = Image.fromarray(crop, mode="RGBA")
    canvas.paste(crop_im, ((side - cw) // 2, (side - ch) // 2), crop_im)
    return canvas.resize((out_size, out_size), Image.Resampling.LANCZOS)


def add_sticker_rim(im: Image.Image, rim_color=(255, 255, 255), rim_alpha=225, radius=4) -> Image.Image:
    arr = np.array(im, dtype=np.float32)
    alpha = arr[:, :, 3] / 255.0
    dist = ndimage.distance_transform_edt(alpha < 0.35)
    rim = np.clip(1.0 - (dist - (radius - 0.8)) / 1.4, 0.0, 1.0)
    rim_a = rim * (rim_alpha / 255.0)
    out_a = alpha + rim_a * (1.0 - alpha)
    out = np.zeros_like(arr)
    for c in range(3):
        fg = arr[:, :, c] * alpha
        bg = rim_color[c] * rim_a * (1.0 - alpha)
        out[:, :, c] = np.where(out_a > 1e-4, (fg + bg) / np.maximum(out_a, 1e-4), 0.0)
    out[:, :, 3] = out_a * 255.0
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGBA")


def make_seafoam_tail(im: Image.Image) -> Image.Image:
    arr = np.array(im, dtype=np.float32)
    rgb = arr[:, :, :3] / 255.0
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    r_out = np.clip(0.50 + 0.50 * (lum ** 0.9), 0.0, 1.0)
    g_out = np.clip(0.76 + 0.24 * (lum ** 0.85), 0.0, 1.0)
    b_out = np.clip(0.92 + 0.08 * lum, 0.0, 1.0)
    is_rim = rgb.min(axis=2) > 0.90
    r_out = np.where(is_rim, rgb[:, :, 0], r_out)
    g_out = np.where(is_rim, rgb[:, :, 1], g_out)
    b_out = np.where(is_rim, rgb[:, :, 2], b_out)
    out = np.zeros_like(arr)
    out[:, :, 0] = r_out * 255.0
    out[:, :, 1] = g_out * 255.0
    out[:, :, 2] = b_out * 255.0
    out[:, :, 3] = arr[:, :, 3]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGBA")


def extract_whale_tail() -> None:
    if not REF_SHEET or not os.path.exists(REF_SHEET):
        print("Skipping whale_tail extraction (pass ref sheet path as argv[1]).")
        return
    ref = Image.open(REF_SHEET).convert("RGB")
    arr = np.array(ref)
    # Row 4 whale tail in 2000x1369 reference sheet: X=[309,565], Y=[1040,1314]
    crop = arr[1040:1295, 295:578]
    rgba = remove_outer_white_bg(crop, bg_thresh=238.0, soft_band=30.0)
    rgba = keep_largest_component(rgba)
    im = trim_and_pad_square(rgba, pad_ratio=0.05, out_size=256)
    im = add_sticker_rim(im, rim_color=(244, 250, 255), rim_alpha=215, radius=3)
    out_path = os.path.join(ASSETS_DIR, "whale_tail.png")
    im.save(out_path)
    print(f"Saved {out_path}")

    sf = make_seafoam_tail(im)
    sf_path = os.path.join(ASSETS_DIR, "whale_tail_seafoam.png")
    sf.save(sf_path)
    print(f"Saved {sf_path}")


def extract_chibis() -> None:
    sheet = Image.open(CHIBI_RAW).convert("RGB")
    w, h = sheet.size
    arr = np.array(sheet)
    mx, my = w // 2, h // 2
    quads = {
        "chibi_wink.png": arr[0:my, 0:mx],
        "chibi_happy.png": arr[0:my, mx:w],
        "chibi_pout.png": arr[my:h, 0:mx],
        "chibi_curious.png": arr[my:h, mx:w],
    }
    for name, q in quads.items():
        rgba = remove_outer_white_bg(q, bg_thresh=236.0, soft_band=34.0)
        rgba = keep_largest_component(rgba)
        im = trim_and_pad_square(rgba, pad_ratio=0.05, out_size=256)
        im = add_sticker_rim(im, rim_color=(255, 255, 255), rim_alpha=225, radius=4)
        out_path = os.path.join(ASSETS_DIR, name)
        im.save(out_path)
        print(f"Saved {out_path}")

    # Montage check
    cols = ["chibi_wink.png", "chibi_happy.png", "chibi_pout.png", "chibi_curious.png", "whale_tail.png", "whale_tail_seafoam.png"]
    cell = 160
    montage = Image.new("RGBA", (cell * len(cols), cell * 2), (20, 28, 54, 255))
    light_strip = Image.new("RGBA", (cell * len(cols), cell), (244, 248, 255, 255))
    montage.paste(light_strip, (0, cell))
    for i, name in enumerate(cols):
        p = os.path.join(ASSETS_DIR, name)
        if not os.path.exists(p):
            continue
        im = Image.open(p).convert("RGBA").resize((cell - 16, cell - 16), Image.Resampling.LANCZOS)
        montage.alpha_composite(im, (i * cell + 8, 8))
        montage.alpha_composite(im, (i * cell + 8, cell + 8))
    montage.convert("RGB").save(os.path.join(ASSETS_DIR, "assets_check.png"))
    print("Saved assets_check.png")


def boost_blue_eyes(rgba: np.ndarray, both: bool = True) -> np.ndarray:
    """Enhance sapphire-ocean blue eye vibrancy + crisp cyan-white star glints for 32px readability."""
    out = rgba.astype(np.float32).copy()
    h, w, _ = out.shape
    yy, xx = np.mgrid[0:h, 0:w]
    R, G, B = out[:, :, 0], out[:, :, 1], out[:, :, 2]

    boxes = [(xx >= 130) & (xx <= 185) & (yy >= 115) & (yy <= 165)]
    if both:
        boxes.append((xx >= 70) & (xx <= 125) & (yy >= 115) & (yy <= 165))
    for bx in boxes:
        is_blue = bx & (out[:, :, 3] > 180) & (B > 135) & (B - R > 30)
        bw = np.clip(ndimage.gaussian_filter(is_blue.astype(np.float32), sigma=1.1) * 1.4, 0.0, 1.0) * bx
        out[:, :, 0] = np.clip(out[:, :, 0] - bw * 18.0, 0, 255)
        out[:, :, 1] = np.clip(out[:, :, 1] + bw * 20.0, 0, 255)
        out[:, :, 2] = np.clip(out[:, :, 2] + bw * 32.0, 0, 255)
    return np.clip(out, 0, 255).astype(np.uint8)


def warp_side_fins(rgba: np.ndarray, left_deg: float = 0.0, right_deg: float = 0.0,
                   left_dy: float = 0.0, right_dy: float = 0.0) -> np.ndarray:
    """Localized smooth flap warp strictly on the side whale-fin ears (outer x<78 or x>178, y<145)."""
    h, w, _ = rgba.shape
    f = rgba.astype(np.float32)
    alpha = f[:, :, 3:4] / 255.0
    prem = np.concatenate([f[:, :, :3] * alpha, f[:, :, 3:4]], axis=2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    y_gate = np.clip((145.0 - yy) / 28.0, 0.0, 1.0)
    y_gate = y_gate * y_gate * (3.0 - 2.0 * y_gate)
    lx_gate = np.clip((88.0 - xx) / 24.0, 0.0, 1.0)
    rx_gate = np.clip((xx - 168.0) / 24.0, 0.0, 1.0)

    m_l = np.exp(-((xx - 34.0) ** 2 / (2.0 * 32.0 ** 2) + (yy - 92.0) ** 2 / (2.0 * 28.0 ** 2))) * y_gate * lx_gate
    m_r = np.exp(-((xx - 222.0) ** 2 / (2.0 * 32.0 ** 2) + (yy - 92.0) ** 2 / (2.0 * 28.0 ** 2))) * y_gate * rx_gate

    src_x, src_y = xx.copy(), yy.copy()
    if abs(left_deg) > 1e-3 or abs(left_dy) > 1e-3:
        px, py = 74.0, 96.0
        ang = np.deg2rad(left_deg) * m_l
        dx, dy = xx - px, yy - py
        ca, sa = np.cos(-ang), np.sin(-ang)
        src_x += (px + dx * ca - dy * sa - xx)
        src_y += (py + dx * sa + dy * ca - left_dy * m_l - yy)
    if abs(right_deg) > 1e-3 or abs(right_dy) > 1e-3:
        px, py = 182.0, 96.0
        ang = np.deg2rad(right_deg) * m_r
        dx, dy = xx - px, yy - py
        ca, sa = np.cos(-ang), np.sin(-ang)
        src_x += (px + dx * ca - dy * sa - xx)
        src_y += (py + dx * sa + dy * ca - right_dy * m_r - yy)

    warped = np.zeros_like(prem)
    for c in range(4):
        warped[:, :, c] = ndimage.map_coordinates(prem[:, :, c], [src_y, src_x], order=3, mode="constant", cval=0.0)
    wa = np.clip(warped[:, :, 3:4], 0.0, 255.0)
    waf = wa / 255.0
    rgb = np.where(waf > 1e-3, warped[:, :, :3] / np.maximum(waf, 1e-3), 0.0)
    return np.concatenate([np.clip(rgb, 0.0, 255.0), wa], axis=2).astype(np.uint8)


def make_busy_variants() -> None:
    happy_raw = np.array(Image.open(os.path.join(ASSETS_DIR, "chibi_happy.png")).convert("RGBA"))
    wink_raw = np.array(Image.open(os.path.join(ASSETS_DIR, "chibi_wink.png")).convert("RGBA"))
    happy_enh = boost_blue_eyes(happy_raw, both=True)
    wink_enh = boost_blue_eyes(wink_raw, both=False)

    variants = {
        "busy_happy_idle.png": happy_enh,
        "busy_happy_fin_out.png": warp_side_fins(happy_enh, left_deg=-15.0, right_deg=15.0, left_dy=4.0, right_dy=4.0),
        "busy_happy_fin_L.png": warp_side_fins(happy_enh, left_deg=-20.0, right_deg=4.0, left_dy=5.0, right_dy=-1.0),
        "busy_wink_idle.png": wink_enh,
        "busy_wink_fin_out.png": warp_side_fins(wink_enh, left_deg=-16.0, right_deg=16.0, left_dy=4.0, right_dy=4.0),
    }
    for fname, arr in variants.items():
        Image.fromarray(arr, mode="RGBA").save(os.path.join(ASSETS_DIR, fname))
        print(f"Saved {fname}")

    names = list(variants.keys())
    cell = 176
    m = Image.new("RGBA", (cell * len(names), cell * 2 + 48), (18, 26, 52, 255))
    m.paste(Image.new("RGBA", (cell * len(names), cell), (244, 248, 255, 255)), (0, cell))
    d = ImageDraw.Draw(m)
    for i, nm in enumerate(names):
        im = Image.fromarray(variants[nm], mode="RGBA")
        im_b = im.resize((cell - 16, cell - 16), Image.Resampling.LANCZOS)
        m.alpha_composite(im_b, (i * cell + 8, 8))
        m.alpha_composite(im_b, (i * cell + 8, cell + 8))
        m.alpha_composite(im.resize((32, 32), Image.Resampling.LANCZOS), (i * cell + cell // 2 - 16, cell * 2 + 10))
        d.text((i * cell + 6, cell * 2 + 2), nm.replace("busy_", "").replace(".png", ""), fill=(220, 238, 255, 255))
    m.convert("RGB").save(os.path.join(ASSETS_DIR, "busy_variants_check.png"))
    print("Saved busy_variants_check.png")


if __name__ == "__main__":
    extract_whale_tail()
    if os.path.exists(CHIBI_RAW):
        extract_chibis()
        make_busy_variants()
    else:
        print("chibi_sheet_raw.png not ready yet.")
