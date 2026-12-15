import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from PIL import Image

VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")

BUTT3_YELLOW = np.array([253, 239, 202], dtype=np.uint8)
PURE_WHITE = np.array([255, 255, 255], dtype=np.uint8)
PURE_BLACK = np.array([0, 0, 0], dtype=np.uint8)


def max_filter_2d(arr, size):
    """Separable 2D maximum filter in pure numpy (O(H*W*size))."""
    pad = size // 2
    H, W = arr.shape
    # Horizontal pass
    p_h = np.pad(arr, ((0, 0), (pad, pad)), mode='edge')
    horiz = p_h[:, :W].copy()
    for d in range(1, size):
        horiz = np.maximum(horiz, p_h[:, d:d+W])
    # Vertical pass
    p_v = np.pad(horiz, ((pad, pad), (0, 0)), mode='edge')
    out = p_v[:H, :].copy()
    for d in range(1, size):
        out = np.maximum(out, p_v[d:d+H, :])
    return out


def min_filter_2d(arr, size):
    """Separable 2D minimum filter in pure numpy (O(H*W*size))."""
    pad = size // 2
    H, W = arr.shape
    p_h = np.pad(arr, ((0, 0), (pad, pad)), mode='edge')
    horiz = p_h[:, :W].copy()
    for d in range(1, size):
        horiz = np.minimum(horiz, p_h[:, d:d+W])
    p_v = np.pad(horiz, ((pad, pad), (0, 0)), mode='edge')
    out = p_v[:H, :].copy()
    for d in range(1, size):
        out = np.minimum(out, p_v[d:d+H, :])
    return out


def trench_strength_200(lum):
    """
    Compute 1D trench depth across 4 orientations (H, V, D1, D2) and radii d in {1..5}.
    A pixel has high trench_strength iff it is darker than BOTH opposite sides.
    """
    H, W = lum.shape
    pad = 6
    p = np.pad(lum, pad, mode='edge')
    trench = np.zeros_like(lum)

    dirs = [(0, 1), (1, 0), (1, 1), (1, -1)]
    for dy, dx in dirs:
        max_pos = np.full_like(lum, -1e9)
        max_neg = np.full_like(lum, -1e9)
        for d in (1, 2, 3, 4, 5):
            y1, x1 = pad + d * dy, pad + d * dx
            y2, x2 = pad - d * dy, pad - d * dx
            max_pos = np.maximum(max_pos, p[y1:y1+H, x1:x1+W])
            max_neg = np.maximum(max_neg, p[y2:y2+H, x2:x2+W])
        both_brighter = np.minimum(max_pos, max_neg) - lum
        trench = np.maximum(trench, both_brighter)
    return trench


def bilateral_smooth_100(rgb, valid_mask, size=5, color_sigma=22.0, iterations=3):
    """
    Edge-preserving smoothing on 100x100 RGB array to eliminate GIF dithering noise
    without blending across distinct hues.
    """
    H, W, _ = rgb.shape
    pad = size // 2
    cur = rgb.astype(np.float32).copy()
    for _ in range(iterations):
        padded = np.pad(cur, ((pad, pad), (pad, pad), (0, 0)), mode='edge')
        padded_m = np.pad(valid_mask, pad, mode='edge')
        acc = np.zeros_like(cur)
        w_sum = np.zeros((H, W), dtype=np.float32)

        cur_rb = cur[:, :, 0] - cur[:, :, 2]
        cur_rg = cur[:, :, 0] - cur[:, :, 1]
        cur_gb = cur[:, :, 1] - cur[:, :, 2]

        for dy in range(size):
            for dx in range(size):
                nb = padded[dy:dy+H, dx:dx+W]
                nb_m = padded_m[dy:dy+H, dx:dx+W]
                nb_rb = nb[:, :, 0] - nb[:, :, 2]
                nb_rg = nb[:, :, 0] - nb[:, :, 1]
                nb_gb = nb[:, :, 1] - nb[:, :, 2]

                same_hue_family = (
                    (np.abs(nb_rg - cur_rg) < 18.0) &
                    (np.abs(nb_gb - cur_gb) < 24.0) &
                    (np.abs(nb_rb - cur_rb) < 32.0)
                )
                dist_sq = np.sum((nb - cur) ** 2, axis=2)
                w = np.where(
                    (dist_sq < (color_sigma * 1.45) ** 2) & same_hue_family & nb_m,
                    np.exp(-dist_sq / (2.0 * color_sigma ** 2)),
                    0.0
                )
                acc += nb * w[:, :, None]
                w_sum += w
        upd = w_sum > 1e-5
        cur[upd] = acc[upd] / w_sum[upd, None]
    return np.clip(np.round(cur), 0, 255).astype(np.uint8)


def extract_clean_frame_100(rgba_200):
    H2, W2, _ = rgba_200.shape
    H, W = H2 // 2, W2 // 2

    rgb = rgba_200[:, :, :3].astype(np.float32)
    alpha = rgba_200[:, :, 3]
    opaque_200 = alpha >= 128
    has_transparency = not np.all(opaque_200)

    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    lum_work = np.where(opaque_200, lum, 255.0)

    trench = trench_strength_200(lum_work)
    lmin_3 = min_filter_2d(lum_work, 3)
    lmax_7 = max_filter_2d(lum_work, 7)
    lmax_9 = max_filter_2d(lum_work, 9)

    opaque_lums = lum[opaque_200]
    p2 = np.percentile(opaque_lums, 2) if len(opaque_lums) > 0 else 0.0

    max_line_lum = 148.0 if p2 > 48.0 else 125.0
    trench_thresh = 22.0 if p2 > 48.0 else 26.0
    solid_dark_thresh = np.clip(p2 + 16.0, 30.0, 65.0)

    is_line_200 = opaque_200 & (
        ((trench >= trench_thresh) & (lum_work < max_line_lum) & ((lum_work - lmin_3) <= 25.0)) |
        ((lum_work < solid_dark_thresh) & (lmax_9 > 90.0) & (trench >= 12.0))
    )

    if has_transparency:
        inner_opaque = min_filter_2d(opaque_200.astype(np.float32), 3) > 0.5
        boundary_200 = opaque_200 & (~inner_opaque)
        near_line = max_filter_2d(is_line_200.astype(np.float32), 5) > 0.5
        bright_fringe = boundary_200 & (lum_work >= 160.0) & near_line
        opaque_200 = opaque_200 & (~bright_fringe)
        inner_opaque = min_filter_2d(opaque_200.astype(np.float32), 3) > 0.5
        boundary_200 = opaque_200 & (~inner_opaque)
        is_line_200 = is_line_200 | (boundary_200 & (lum_work < 205.0))

    # Downsample opaque & line mask to 100x100
    opaque_blocks = opaque_200.reshape(H, 2, W, 2).sum(axis=(1, 3))
    alpha_100 = opaque_blocks >= 2

    line_blocks = is_line_200.reshape(H, 2, W, 2).sum(axis=(1, 3))
    thin_center_200 = is_line_200 & (trench >= 34.0) & (lum_work == lmin_3)
    thin_blocks = thin_center_200.reshape(H, 2, W, 2).sum(axis=(1, 3))

    line_100 = alpha_100 & ((line_blocks >= 2) | (thin_blocks >= 1))

    if has_transparency:
        inner_100 = min_filter_2d(alpha_100.astype(np.float32), 3) > 0.5
        bound_100 = alpha_100 & (~inner_100)
        lum_min_100 = lum_work.reshape(H, 2, W, 2).min(axis=(1, 3))
        line_100 = line_100 | (bound_100 & (lum_min_100 < 210.0))

    # Complete Halo Stripping on 200x200 (ONLY within 2px of actual black lines, and NEVER erasing chromatic features!)
    near_line_200 = max_filter_2d(is_line_200.astype(np.float32), 5) > 0.5
    is_chromatic_feature_200 = (
        ((rgb[:, :, 1] - rgb[:, :, 0]) >= 10.0) & ((rgb[:, :, 1] - rgb[:, :, 2]) >= 10.0) |  # green (e.g. rose stem)
        ((rgb[:, :, 0] - rgb[:, :, 1]) >= 22.0) & (rgb[:, :, 2] >= rgb[:, :, 1] - 10.0) |     # pink/magenta/red (e.g. rose, blush)
        ((rgb[:, :, 2] - rgb[:, :, 0]) >= 18.0)                                               # blue
    )
    is_halo_200 = is_line_200 | (near_line_200 & (~is_chromatic_feature_200) & ((trench >= 12.0) | ((lmax_7 - lum_work) >= 14.0)))
    clean_mask_200 = opaque_200 & (~is_halo_200)

    clean_rgb_200 = rgb.copy()
    clean_lum_200 = lum.copy()
    cur_valid = clean_mask_200.copy()

    for _ in range(3):
        need_fill = opaque_200 & (~cur_valid)
        if not np.any(need_fill):
            break
        pad = 2
        p_rgb = np.pad(clean_rgb_200, ((pad, pad), (pad, pad), (0, 0)), mode='edge')
        p_lum = np.pad(clean_lum_200, pad, mode='edge')
        p_valid = np.pad(cur_valid, pad, mode='constant', constant_values=False)

        best_score = np.full((H2, W2), -1e9, dtype=np.float32)
        best_rgb = clean_rgb_200.copy()

        denom = np.maximum(clean_lum_200 + 20.0, 40.0)
        c_rg = (clean_rgb_200[:, :, 0] - clean_rgb_200[:, :, 1]) / denom
        c_gb = (clean_rgb_200[:, :, 1] - clean_rgb_200[:, :, 2]) / denom

        for dy in range(2 * pad + 1):
            for dx in range(2 * pad + 1):
                nb_valid = p_valid[dy:dy+H2, dx:dx+W2]
                nb_rgb = p_rgb[dy:dy+H2, dx:dx+W2]
                nb_lum = p_lum[dy:dy+H2, dx:dx+W2]
                nb_denom = np.maximum(nb_lum + 20.0, 40.0)
                nb_rg = (nb_rgb[:, :, 0] - nb_rgb[:, :, 1]) / nb_denom
                nb_gb = (nb_rgb[:, :, 1] - nb_rgb[:, :, 2]) / nb_denom

                chroma_diff = np.abs(nb_rg - c_rg) + np.abs(nb_gb - c_gb)
                score = np.where(nb_valid, nb_lum - 160.0 * chroma_diff, -1e8)
                better = need_fill & (score > best_score)
                best_score = np.where(better, score, best_score)
                best_rgb[better] = nb_rgb[better]

        newly_filled = need_fill & (best_score > -1e7)
        clean_rgb_200[newly_filled] = best_rgb[newly_filled]
        clean_lum_200[newly_filled] = (
            0.299 * clean_rgb_200[newly_filled, 0] +
            0.587 * clean_rgb_200[newly_filled, 1] +
            0.114 * clean_rgb_200[newly_filled, 2]
        )
        cur_valid = cur_valid | newly_filled

    # Select the #1 cleanest pixel in each 2x2 block
    # Preserve thin saturated colored strokes (e.g. dark-pink rose outline, green stem)
    chroma_200 = np.maximum(np.maximum(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2]) - np.minimum(np.minimum(rgb[:, :, 0], rgb[:, :, 1]), rgb[:, :, 2])
    is_colored_stroke_200 = (~is_line_200) & (trench >= 16.0) & (chroma_200 >= 32.0)

    score_200 = (
        clean_lum_200 +
        np.where(clean_mask_200, 1000.0, np.where(cur_valid, 500.0, 0.0)) +
        np.where(is_colored_stroke_200, 600.0, 0.0)
    )
    flat_scores = score_200.reshape(H, 2, W, 2).transpose(0, 2, 1, 3).reshape(H, W, 4)
    flat_rgbs = clean_rgb_200.reshape(H, 2, W, 2, 3).transpose(0, 2, 1, 3, 4).reshape(H, W, 4, 3)
    idx0 = np.argmax(flat_scores, axis=2)
    iy, ix = np.ogrid[:H, :W]
    fill_100 = np.clip(np.round(flat_rgbs[iy, ix, idx0]), 0, 255).astype(np.uint8)

    colored_stroke_100 = is_colored_stroke_200.reshape(H, 2, W, 2).any(axis=(1, 3))
    smooth_mask_100 = alpha_100 & (~line_100) & (~colored_stroke_100)
    smoothed_100 = bilateral_smooth_100(fill_100, smooth_mask_100, size=5, color_sigma=22.0, iterations=3)
    fill_100 = np.where(colored_stroke_100[:, :, None], fill_100, smoothed_100)
    return alpha_100, line_100, fill_100


def perceptual_dist_sq(c1, c2):
    d_rgb = np.sum((c1 - c2) ** 2, axis=-1)
    rb1, rb2 = c1[..., 0] - c1[..., 2], c2[..., 0] - c2[..., 2]
    rg1, rg2 = c1[..., 0] - c1[..., 1], c2[..., 0] - c2[..., 1]
    gb1, gb2 = c1[..., 1] - c1[..., 2], c2[..., 1] - c2[..., 2]
    return d_rgb + 2.2 * (rb1 - rb2) ** 2 + 2.2 * (rg1 - rg2) ** 2 + 1.5 * (gb1 - gb2) ** 2


def compute_exterior_pale_bg_mask(fill_100, alpha_100, line_100):
    H, W = alpha_100.shape
    if not np.all(alpha_100):
        return np.zeros((H, W), dtype=bool)

    valid = alpha_100 & (~line_100)
    border = np.zeros((H, W), dtype=bool)
    border[0, :] = True
    border[-1, :] = True
    border[:, 0] = True
    border[:, -1] = True

    b_pts = fill_100[valid & border].astype(np.float32)
    if len(b_pts) < 40:
        return np.zeros((H, W), dtype=bool)

    pale_b = (b_pts[:, 0] > 235) & (b_pts[:, 1] > 230) & (b_pts[:, 2] > 212) & ((b_pts[:, 0] - b_pts[:, 2]) < 32)
    if np.mean(pale_b) < 0.45:
        return np.zeros((H, W), dtype=bool)

    bg_med = np.median(b_pts[pale_b], axis=0)
    f_flt = fill_100.astype(np.float32)
    dist_to_bg = np.linalg.norm(f_flt - bg_med[None, None, :], axis=2)
    rb = f_flt[:, :, 0] - f_flt[:, :, 2]

    can_be_bg = valid & (dist_to_bg < 22.0) & (rb < max(31.0, (bg_med[0] - bg_med[2]) + 8.0))
    sealed_barrier = max_filter_2d(line_100.astype(np.float32), 5) > 0.5
    safe_bg = can_be_bg & (~sealed_barrier)

    # Also seed any near-border pixel that is an exact match to bg_med (e.g. between motion lines on frame edge)
    near_edge = np.zeros((H, W), dtype=bool)
    near_edge[:6, :] = True
    near_edge[-6:, :] = True
    near_edge[:, :6] = True
    near_edge[:, -6:] = True
    visited = (border & safe_bg) | (near_edge & valid & (dist_to_bg < 5.0))

    for _ in range(120):
        pad = np.pad(visited, 1, mode='constant', constant_values=False)
        dil = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]
        nxt = visited | (dil & safe_bg)
        if np.array_equal(nxt, visited):
            break
        visited = nxt

    for _ in range(2):
        dil = max_filter_2d(visited.astype(np.float32), 3) > 0.5
        visited = visited | (dil & can_be_bg)

    return visited


def build_clean_palette_and_map(fill_frames, alpha_frames, line_frames, max_colors=16, merge_dist=26.0):
    all_pixels = []
    border_pixels = []
    pink_pixels = []

    for f, a, l in zip(fill_frames, alpha_frames, line_frames):
        near_line = max_filter_2d(l.astype(np.float32), 3) > 0.5
        valid = a & (~l)
        f_flt = f.astype(np.float32)
        is_chromatic = (
            ((f_flt[:, :, 0] - f_flt[:, :, 1]) >= 16.0) |
            ((f_flt[:, :, 1] - f_flt[:, :, 0]) >= 12.0) |
            ((f_flt[:, :, 2] - f_flt[:, :, 0]) >= 14.0)
        )
        core_valid = valid & ((~near_line) | is_chromatic)
        pts = f[core_valid]
        if len(pts) < 50:
            pts = f[valid]
        if len(pts) > 0:
            all_pixels.append(pts)

        is_pink = valid & (f_flt[:, :, 0] > 210) & ((f_flt[:, :, 0] - f_flt[:, :, 1]) >= 18.0) & (f_flt[:, :, 2] >= f_flt[:, :, 1] - 6.0)
        if np.any(is_pink):
            pink_pixels.append(f[is_pink])

        bmask = np.zeros_like(a)
        bmask[:2, :] = True
        bmask[-2:, :] = True
        bmask[:, :2] = True
        bmask[:, -2:] = True
        bpts = f[core_valid & bmask]
        if len(bpts) > 0:
            border_pixels.append(bpts)

    if not all_pixels:
        raw = np.array([BUTT3_YELLOW, PURE_WHITE], dtype=np.float32)
        disp = np.array([BUTT3_YELLOW, PURE_WHITE], dtype=np.uint8)
        return raw, disp

    pixels = np.concatenate(all_pixels, axis=0).astype(np.float32)
    if len(pixels) > 45000:
        rng = np.random.default_rng(42)
        pixels = pixels[rng.choice(len(pixels), size=45000, replace=False)]

    bins = (pixels // 4.0).astype(np.int32)
    packed = (bins[:, 0] << 12) | (bins[:, 1] << 6) | bins[:, 2]
    u_packed, counts = np.unique(packed, return_counts=True)
    order = np.argsort(-counts)

    centers = []
    for pk in u_packed[order]:
        b0 = (pk >> 12) & 63
        b1 = (pk >> 6) & 63
        b2 = pk & 63
        c = np.array([b0 * 4.0 + 2.0, b1 * 4.0 + 2.0, b2 * 4.0 + 2.0], dtype=np.float32)
        if len(centers) == 0:
            centers.append(c)
        else:
            dists = np.sqrt(perceptual_dist_sq(np.array(centers), c))
            if np.min(dists) >= 20.0:
                centers.append(c)
                if len(centers) >= max_colors:
                    break

    if pink_pixels:
        p_all = np.concatenate(pink_pixels, axis=0).astype(np.float32)
        if len(p_all) >= 4:
            p_med = np.median(p_all, axis=0)
            dists = np.sqrt(perceptual_dist_sq(np.array(centers), p_med))
            if np.min(dists) >= 18.0:
                centers.append(p_med)

    centers = np.array(centers, dtype=np.float32)

    for _ in range(8):
        dists = perceptual_dist_sq(pixels[:, None, :], centers[None, :, :])
        labels = np.argmin(dists, axis=1)
        new_centers = []
        for k in range(len(centers)):
            sel = pixels[labels == k]
            if len(sel) > 0:
                new_centers.append(np.mean(sel, axis=0))
        centers = np.array(new_centers, dtype=np.float32)

    dists = perceptual_dist_sq(pixels[:, None, :], centers[None, :, :])
    labels = np.argmin(dists, axis=1)
    counts = np.array([np.sum(labels == k) for k in range(len(centers))], dtype=np.float32)
    order = np.argsort(-counts)
    centers = centers[order]
    counts = counts[order]

    merged_centers = []
    merged_counts = []
    for c, cnt in zip(centers, counts):
        is_small_feature = ((c[0] - c[1]) >= 18.0) or ((c[1] - c[0]) >= 12.0)
        if cnt < (3 if is_small_feature else 8):
            continue
        merged = False
        for i, mc in enumerate(merged_centers):
            pdist = np.sqrt(perceptual_dist_sq(c, mc))
            if pdist < merge_dist:
                total = merged_counts[i] + cnt
                merged_centers[i] = (merged_centers[i] * merged_counts[i] + c * cnt) / total
                merged_counts[i] = total
                merged = True
                break
        if not merged:
            merged_centers.append(c.copy())
            merged_counts.append(cnt)

    if not merged_centers:
        merged_centers = [BUTT3_YELLOW.astype(np.float32)]
        merged_counts = [1.0]

    raw_centers = np.array(merged_centers, dtype=np.float32)
    p_counts = np.array(merged_counts, dtype=np.float32)
    display_palette = raw_centers.copy()

    has_trans = not all(np.all(a) for a in alpha_frames)
    border_frac = np.zeros(len(raw_centers), dtype=np.float32)
    if not has_trans and border_pixels:
        b_arr = np.concatenate(border_pixels, axis=0).astype(np.float32)
        b_labels = np.argmin(perceptual_dist_sq(b_arr[:, None, :], raw_centers[None, :, :]), axis=1)
        for k in range(len(raw_centers)):
            border_frac[k] = np.sum(b_labels == k) / max(1, len(b_arr))

    snapped_any_yellow = False
    for k, c in enumerate(raw_centers):
        r, g, b = c[0], c[1], c[2]
        rb, rg, gb = r - b, r - g, g - b
        has_more_yellow_interior = any(
            (m != k) and (p_counts[m] > 100) and
            (raw_centers[m, 0] >= 225) and (raw_centers[m, 1] >= 210) and
            ((raw_centers[m, 0] - raw_centers[m, 2]) > rb + 8.0) and
            (border_frac[m] < 0.25)
            for m in range(len(raw_centers))
        )
        is_pale_bg = (border_frac[k] > 0.30) and (rb < 26.0) and (b > 220.0) and has_more_yellow_interior
        if not is_pale_bg:
            if (r >= 228 and g >= 212 and 165 <= b <= 223 and r >= g > b and 22 <= rb <= 70 and 3 <= rg <= 28 and gb >= 13):
                display_palette[k] = BUTT3_YELLOW.astype(np.float32)
                snapped_any_yellow = True

    if not snapped_any_yellow:
        for k, c in enumerate(raw_centers):
            r, g, b = c[0], c[1], c[2]
            rb, rg, gb = r - b, r - g, g - b
            if (r >= 200 and g >= 188 and 155 <= b <= 224 and r >= g > b and 24 <= rb <= 65 and 5 <= rg <= 26 and gb >= 13):
                if p_counts[k] >= 120:
                    display_palette[k] = BUTT3_YELLOW.astype(np.float32)
                    snapped_any_yellow = True

    for k, c in enumerate(raw_centers):
        r, g, b = c[0], c[1], c[2]
        if r >= 246 and g >= 246 and b >= 242 and abs(r - b) <= 10 and abs(r - g) <= 8:
            display_palette[k] = PURE_WHITE.astype(np.float32)

    display_u8 = np.clip(np.round(display_palette), 0, 255).astype(np.uint8)
    return raw_centers, display_u8


def despeckle_labels_100_vec(labels, valid_mask, num_classes):
    """Fully vectorized 1px/2px isolated color noise removal."""
    H, W = labels.shape
    pad = np.pad(labels, 1, mode='edge')
    pad_m = np.pad(valid_mask, 1, mode='constant', constant_values=False)

    nbs = []
    nb_ms = []
    for dy in range(3):
        for dx in range(3):
            if dy == 1 and dx == 1:
                continue
            nbs.append(pad[dy:dy+H, dx:dx+W])
            nb_ms.append(pad_m[dy:dy+H, dx:dx+W])
    nbs = np.stack(nbs, axis=-1)
    nb_ms = np.stack(nb_ms, axis=-1)

    same_cnt = np.sum((nbs == labels[:, :, None]) & nb_ms, axis=-1)
    valid_nb_cnt = np.sum(nb_ms, axis=-1)
    isolated = valid_mask & (same_cnt <= 1) & (valid_nb_cnt >= 3)
    if not np.any(isolated):
        return labels

    best_cnt = np.full((H, W), -1, dtype=np.int32)
    best_lbl = labels.copy()
    for k in range(num_classes):
        cnt_k = np.sum((nbs == k) & nb_ms, axis=-1)
        better = isolated & (cnt_k > best_cnt)
        best_cnt = np.where(better, cnt_k, best_cnt)
        best_lbl = np.where(better, k, best_lbl)
    return best_lbl


def strip_outline_clinging_skin_vec(labels, valid_fill, line_100, fill_100, num_classes):
    """Fully vectorized removal of 1-2px border halo skins clinging to black outlines."""
    H, W = labels.shape
    f_flt = fill_100.astype(np.float32)
    is_protected = (
        ((f_flt[:, :, 0] - f_flt[:, :, 1]) >= 18.0) |  # pink/red/orange
        (((f_flt[:, :, 1] - f_flt[:, :, 0]) >= 10.0) & ((f_flt[:, :, 1] - f_flt[:, :, 2]) >= 10.0)) |  # green
        ((f_flt[:, :, 2] - f_flt[:, :, 0]) >= 16.0) |  # blue
        ((f_flt[:, :, 0] > 246) & (f_flt[:, :, 1] > 246) & (f_flt[:, :, 2] > 242))  # pure white highlight
    )

    near_line_1 = (max_filter_2d(line_100.astype(np.float32), 3) > 0.5) & valid_fill
    near_line_2 = (max_filter_2d(line_100.astype(np.float32), 5) > 0.5) & valid_fill
    core_fill = valid_fill & (~near_line_2)

    out = labels.copy()
    cur_core = core_fill.copy()

    for target_band in [(near_line_2 & (~near_line_1)), near_line_1]:
        to_update = target_band & (~is_protected)
        if not np.any(to_update):
            continue
        pad_lbl = np.pad(out, 1, mode='edge')
        pad_core = np.pad(cur_core, 1, mode='constant', constant_values=False)

        nbs = []
        nb_ms = []
        for dy in range(3):
            for dx in range(3):
                nbs.append(pad_lbl[dy:dy+H, dx:dx+W])
                nb_ms.append(pad_core[dy:dy+H, dx:dx+W])
        nbs = np.stack(nbs, axis=-1)
        nb_ms = np.stack(nb_ms, axis=-1)

        has_any_core = np.any(nb_ms, axis=-1)
        same_as_core = np.any((nbs == out[:, :, None]) & nb_ms, axis=-1)
        need_replace = to_update & has_any_core & (~same_as_core)

        if np.any(need_replace):
            best_cnt = np.full((H, W), -1, dtype=np.int32)
            best_lbl = out.copy()
            for k in range(num_classes):
                cnt_k = np.sum((nbs == k) & nb_ms, axis=-1)
                better = need_replace & (cnt_k > best_cnt)
                best_cnt = np.where(better, cnt_k, best_cnt)
                best_lbl = np.where(better, k, best_lbl)
            out = best_lbl
        cur_core = cur_core | (to_update & has_any_core)
    return out


def render_frame_100_rgba(alpha_100, line_100, fill_100, raw_centers, display_palette):
    H, W = alpha_100.shape
    valid_fill = alpha_100 & (~line_100)
    num_classes = len(raw_centers)

    dists = perceptual_dist_sq(fill_100.astype(np.float32)[:, :, None, :], raw_centers[None, None, :, :])
    labels = np.argmin(dists, axis=2)

    labels = strip_outline_clinging_skin_vec(labels, valid_fill, line_100, fill_100, num_classes)
    labels = despeckle_labels_100_vec(labels, valid_fill, num_classes)
    labels = despeckle_labels_100_vec(labels, valid_fill, num_classes)

    out_rgb_100 = display_palette[labels]

    ext_bg = compute_exterior_pale_bg_mask(fill_100, alpha_100, line_100)
    if np.any(ext_bg):
        f_flt = fill_100.astype(np.float32)
        interior_usagi_cream = (
            valid_fill & (~ext_bg) &
            (f_flt[:, :, 0] >= 235) & (f_flt[:, :, 1] >= 228) & (f_flt[:, :, 2] <= 227) &
            ((f_flt[:, :, 0] - f_flt[:, :, 2]) >= 12.0) &
            ((f_flt[:, :, 0] - f_flt[:, :, 1]) <= 22.0) &
            ((f_flt[:, :, 1] - f_flt[:, :, 2]) >= 8.0)
        )
        out_rgb_100[interior_usagi_cream] = BUTT3_YELLOW

    out_100 = np.zeros((H, W, 4), dtype=np.uint8)
    out_100[valid_fill, :3] = out_rgb_100[valid_fill]
    out_100[valid_fill, 3] = 255
    out_100[line_100, :3] = PURE_BLACK
    out_100[line_100, 3] = 255
    return out_100


def convert_single_file(in_path, out_path):
    im = Image.open(in_path)
    is_anim = getattr(im, "is_animated", False)
    n_frames = getattr(im, "n_frames", 1) if is_anim else 1

    raw_frames_200 = []
    durations = []
    for i in range(n_frames):
        im.seek(i)
        durations.append(im.info.get("duration", 80))
        rgba = np.array(im.convert("RGBA"))
        raw_frames_200.append(rgba)

    # Extract 100x100 clean components for all frames
    alpha_frames = []
    line_frames = []
    fill_frames = []
    for rgba in raw_frames_200:
        a100, l100, f100 = extract_clean_frame_100(rgba)
        alpha_frames.append(a100)
        line_frames.append(l100)
        fill_frames.append(f100)

    # Sample up to 12 frames across the animation to build a unified palette
    step = max(1, n_frames // 12)
    sample_idx = list(range(0, n_frames, step))[:12]
    raw_centers, display_palette = build_clean_palette_and_map(
        [fill_frames[i] for i in sample_idx],
        [alpha_frames[i] for i in sample_idx],
        [line_frames[i] for i in sample_idx],
    )

    # Render all frames to 200x200 RGBA
    rendered_200 = []
    has_any_trans = False
    for a100, l100, f100 in zip(alpha_frames, line_frames, fill_frames):
        out_100 = render_frame_100_rgba(a100, l100, f100, raw_centers, display_palette)
        if not np.all(a100):
            has_any_trans = True
        out_200 = np.repeat(np.repeat(out_100, 2, axis=0), 2, axis=1)
        rendered_200.append(out_200)

    ext = os.path.splitext(out_path)[1].lower()
    if ext == ".gif":
        # Build exact P-mode palette (zero dithering, zero color shift!)
        # Index 0: reserved for transparent (if has_any_trans) or PURE_BLACK
        unique_rgbs = [PURE_BLACK, BUTT3_YELLOW, PURE_WHITE]
        for c in display_palette:
            if not any(np.array_equal(c, u) for u in unique_rgbs):
                unique_rgbs.append(c)
        unique_rgbs = np.array(unique_rgbs, dtype=np.uint8)  # (M, 3)

        flat_pal = np.zeros(768, dtype=np.uint8)
        offset = 1 if has_any_trans else 0
        for idx_c, c in enumerate(unique_rgbs):
            p_idx = idx_c + offset
            flat_pal[3 * p_idx : 3 * p_idx + 3] = c
        flat_pal_list = flat_pal.tolist()

        # Map each 200x200 RGBA frame to exact palette index
        p_frames = []
        for rgba_f in rendered_200:
            H2, W2, _ = rgba_f.shape
            rgb_f = rgba_f[:, :, :3]
            a_f = rgba_f[:, :, 3]
            # Exact match lookup against unique_rgbs
            matches = np.all(rgb_f[:, :, None, :] == unique_rgbs[None, None, :, :], axis=-1)
            idx_map = np.argmax(matches, axis=2).astype(np.uint8) + offset
            if has_any_trans:
                idx_map[a_f < 128] = 0
            p_im = Image.fromarray(idx_map, mode="P")
            p_im.putpalette(flat_pal_list)
            p_frames.append(p_im)

        save_kwargs = dict(
            save_all=True,
            append_images=p_frames[1:],
            duration=durations,
            loop=im.info.get("loop", 0),
            disposal=2,
            optimize=False,
        )
        if has_any_trans:
            save_kwargs["transparency"] = 0
        p_frames[0].save(out_path, **save_kwargs)
    elif ext in (".jpg", ".jpeg"):
        rgb_im = Image.fromarray(rendered_200[0][:, :, :3], mode="RGB")
        rgb_im.save(out_path, quality=100, subsampling=0)
    else:
        if has_any_trans:
            Image.fromarray(rendered_200[0], mode="RGBA").save(out_path)
        else:
            Image.fromarray(rendered_200[0][:, :, :3], mode="RGB").save(out_path)
    return os.path.basename(in_path), n_frames


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert images and animated GIFs into crisp pixel-art style while preserving Usagi's pale yellow tone."
    )
    parser.add_argument(
        "-i", "--input",
        default="./orig",
        help="Input directory or single image file (default: ./orig)",
    )
    parser.add_argument(
        "-o", "--output",
        default="./output_images",
        help="Output directory or output file path (default: ./output_images)",
    )
    parser.add_argument(
        "-w", "--workers",
        type=int,
        default=None,
        help="Number of worker processes for batch conversion (default: CPU count)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    in_path = args.input
    out_path = args.output

    if not os.path.exists(in_path):
        print(f"Error: Input path not found: {in_path}", file=sys.stderr)
        sys.exit(1)

    t0 = time.time()

    if os.path.isfile(in_path):
        if os.path.isdir(out_path) or not os.path.splitext(out_path)[1]:
            os.makedirs(out_path, exist_ok=True)
            target_out = os.path.join(out_path, os.path.basename(in_path))
        else:
            parent = os.path.dirname(out_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            target_out = out_path
        fname, nf = convert_single_file(in_path, target_out)
        print(f"Converted {fname} ({nf} frames) -> {target_out} in {time.time() - t0:.1f}s")
        return

    os.makedirs(out_path, exist_ok=True)
    files = sorted([
        f for f in os.listdir(in_path)
        if f.lower().endswith(VALID_EXTENSIONS)
    ])
    if not files:
        print(f"No supported image files found in: {in_path}")
        return

    worker_count = args.workers or os.cpu_count()
    print(f"Starting pixel-art conversion of {len(files)} files ({worker_count} workers)...")
    tasks = [
        (os.path.join(in_path, f), os.path.join(out_path, f))
        for f in files
    ]

    done_cnt = 0
    total_frames = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(convert_single_file, inp, outp): inp for inp, outp in tasks}
        for fut in as_completed(futures):
            fname, nf = fut.result()
            done_cnt += 1
            total_frames += nf
            if done_cnt % 10 == 0 or done_cnt == len(files):
                print(f"[{done_cnt}/{len(files)}] Completed {fname} ({nf} frames) - elapsed {time.time() - t0:.1f}s")

    print(f"All {len(files)} files ({total_frames} frames) converted in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
