import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from PIL import Image
import convert

VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")

BUTT3_YELLOW = np.array([253, 239, 202], dtype=np.uint8)
PURE_WHITE = np.array([255, 255, 255], dtype=np.uint8)
FEATURE_DARK = np.array([24, 20, 18], dtype=np.uint8)


def box_sum_2d(arr, size):
    """Fast O(H*W) separable 2D box filter sum using cumulative sums."""
    pad = size // 2
    p = np.pad(arr.astype(np.int32), pad, mode='constant', constant_values=0)
    H, W = arr.shape
    cs_h = np.cumsum(p, axis=1)
    cs_h = np.pad(cs_h, ((0, 0), (1, 0)), mode='constant', constant_values=0)
    h_sum = cs_h[:, size:size + W] - cs_h[:, :W]
    cs_v = np.cumsum(h_sum, axis=0)
    cs_v = np.pad(cs_v, ((1, 0), (0, 0)), mode='constant', constant_values=0)
    return cs_v[size:size + H, :] - cs_v[:H, :]


def label_cc_8(mask):
    H, W = mask.shape
    labels = np.zeros((H, W), dtype=np.int32)
    ys, xs = np.where(mask)
    cur = 0
    for y, x in zip(ys.tolist(), xs.tolist()):
        if labels[y, x] == 0:
            cur += 1
            stack = [(y, x)]
            labels[y, x] = cur
            while stack:
                cy, cx = stack.pop()
                for dy in (-1, 0, 1):
                    ny = cy + dy
                    if 0 <= ny < H:
                        for dx in (-1, 0, 1):
                            nx = cx + dx
                            if 0 <= nx < W and mask[ny, nx] and labels[ny, nx] == 0:
                                labels[ny, nx] = cur
                                stack.append((ny, nx))
    return labels, cur


def label_cc_4(mask):
    H, W = mask.shape
    labels = np.zeros((H, W), dtype=np.int32)
    ys, xs = np.where(mask)
    cur = 0
    for y, x in zip(ys.tolist(), xs.tolist()):
        if labels[y, x] == 0:
            cur += 1
            stack = [(y, x)]
            labels[y, x] = cur
            while stack:
                cy, cx = stack.pop()
                if cy > 0 and mask[cy - 1, cx] and labels[cy - 1, cx] == 0:
                    labels[cy - 1, cx] = cur
                    stack.append((cy - 1, cx))
                if cy + 1 < H and mask[cy + 1, cx] and labels[cy + 1, cx] == 0:
                    labels[cy + 1, cx] = cur
                    stack.append((cy + 1, cx))
                if cx > 0 and mask[cy, cx - 1] and labels[cy, cx - 1] == 0:
                    labels[cy, cx - 1] = cur
                    stack.append((cy, cx - 1))
                if cx + 1 < W and mask[cy, cx + 1] and labels[cy, cx + 1] == 0:
                    labels[cy, cx + 1] = cur
                    stack.append((cy, cx + 1))
    return labels, cur


def detect_lines_and_exterior_200(rgba):
    """
    Detect all lines, facial features (face_keep), eye specular highlights (eye_white),
    exterior background (ext_bg), exterior silhouette outline to remove (remove_line),
    and internal/part outlines to keep (keep_line).
    """
    H, W, _ = rgba.shape
    rgb = rgba[:, :, :3].astype(np.float32)
    alpha = rgba[:, :, 3]
    opaque = alpha >= 128
    has_trans = not np.all(opaque)

    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    lum_work = np.where(opaque, lum, 255.0)
    trench = convert.trench_strength_200(lum_work)
    lmin_3 = convert.min_filter_2d(lum_work, 3)
    lmax_21 = convert.max_filter_2d(lum_work, 21)
    p2 = np.percentile(lum[opaque], 2) if np.any(opaque) else 0.0

    max_line_lum = 158.0 if p2 > 70.0 else (148.0 if p2 > 48.0 else 125.0)
    trench_thresh = 18.0 if p2 > 70.0 else (22.0 if p2 > 48.0 else 26.0)
    solid_dark_thresh = np.clip(p2 + (42.0 if p2 > 70.0 else 22.0), 35.0, 118.0)

    is_line = opaque & (
        ((trench >= trench_thresh) & (lum_work < max_line_lum) & ((lum_work - lmin_3) <= 25.0)) |
        ((lum_work < solid_dark_thresh) & (lmax_21 > 120.0) & ((lmax_21 - lum_work) >= 45.0))
    )

    near_trans = (convert.max_filter_2d((~opaque).astype(np.float32), 7) > 0.5) if has_trans else np.zeros((H, W), dtype=bool)
    lbl_l0, n_l0 = label_cc_8(is_line & (~near_trans))

    # 1. Pink Cheek Blush & Blush Ticks
    is_pink = opaque & (~is_line) & (
        (rgb[:, :, 0] >= 155.0) &
        ((rgb[:, :, 0] - rgb[:, :, 1]) >= 22.0) &
        (((rgb[:, :, 1] - rgb[:, :, 2]) <= 14.0) | (((rgb[:, :, 0] - rgb[:, :, 1]) >= 28.0) & ((rgb[:, :, 1] - rgb[:, :, 2]) <= 22.0))) &
        ((rgb[:, :, 0] - rgb[:, :, 2]) <= 68.0)
    )
    is_skin_like = opaque & (~is_line) & (~is_pink) & (
        (rgb[:, :, 0] >= 195.0) & (rgb[:, :, 1] >= 180.0) & (rgb[:, :, 2] >= 130.0) &
        ((rgb[:, :, 0] - rgb[:, :, 2]) >= -5.0) & ((rgb[:, :, 0] - rgb[:, :, 1]) <= 32.0)
    )

    # 2. Candidate Eye Whites & Eyes
    bright_spot = opaque & (~is_line) & (lum >= 155.0) & ((rgb[:, :, 0] - rgb[:, :, 2]) <= 55.0)
    lbl_b, n_b = label_cc_8(bright_spot)
    cand_eye_white = np.zeros((H, W), dtype=bool)
    for k in range(1, n_b + 1):
        m = (lbl_b == k)
        if 1 <= np.sum(m) <= 320:
            dil = convert.max_filter_2d(m.astype(np.float32), 5) > 0.5
            rim = dil & (~m)
            if np.mean(is_line[rim]) >= 0.48 and (np.max(lum[m]) - np.min(lum_work[dil])) >= 30.0:
                cand_eye_white |= m

    ew_dil = convert.max_filter_2d(cand_eye_white.astype(np.float32), 5) > 0.5
    raw_eye_centers = []
    for kl in range(1, n_l0 + 1):
        ml = (lbl_l0 == kl)
        if np.any(ml & ew_dil):
            sz_l = np.sum(ml)
            ys_l, xs_l = np.where(ml)
            h_l = ys_l.max() - ys_l.min() + 1
            w_l = xs_l.max() - xs_l.min() + 1
            if 14 <= sz_l <= 1400 and max(h_l, w_l) <= 75 and (0.35 <= w_l / h_l <= 2.8):
                raw_eye_centers.append(np.array([np.mean(ys_l), np.mean(xs_l)], dtype=np.float32))

    p_pink = np.pad(is_pink, 4, mode='constant', constant_values=False)
    sandwiched = np.zeros((H, W), dtype=bool)
    for d in (2, 3, 4):
        sandwiched |= (p_pink[4:4 + H, 4 - d:4 - d + W] & p_pink[4:4 + H, 4 + d:4 + d + W])
    sandwiched &= is_line

    pink_closed = convert.max_filter_2d(is_pink.astype(np.float32), 5) > 0.5
    lbl_p, n_p = label_cc_8(pink_closed)

    blush_ticks = np.zeros((H, W), dtype=bool)
    cheek_pink = np.zeros((H, W), dtype=bool)
    cheek_centers = []
    for kp in range(1, n_p + 1):
        mp = (lbl_p == kp)
        sz_p = np.sum(mp & is_pink)
        ys_p, xs_p = np.where(mp)
        span_p = max(ys_p.max() - ys_p.min(), xs_p.max() - xs_p.min())
        if 20 <= sz_p <= 4500 and span_p <= 105:
            mp_dil5 = convert.max_filter_2d(mp.astype(np.float32), 5) > 0.5
            mp_dil7 = convert.max_filter_2d(mp.astype(np.float32), 7) > 0.5
            rim_p = mp_dil7 & (~mp) & (~is_line)
            if not np.any(rim_p) or np.mean(is_skin_like[rim_p]) < 0.42:
                continue
            ticks = []
            ticks_mask = np.zeros((H, W), dtype=bool)
            for kl in range(1, n_l0 + 1):
                ml = (lbl_l0 == kl)
                if np.any(ml & mp_dil5):
                    sz_l = np.sum(ml)
                    ys_l, xs_l = np.where(ml)
                    span_l = max(ys_l.max() - ys_l.min(), xs_l.max() - xs_l.min())
                    if 2 <= sz_l <= 180 and span_l <= 38 and np.mean(mp_dil5[ml]) >= 0.55:
                        ticks.append(ml)
                        ticks_mask |= ml
            sw_m = sandwiched & mp
            sw_dil = (convert.max_filter_2d(sw_m.astype(np.float32), 5) > 0.5) & is_line & mp
            cc_cand = np.array([np.mean(ys_p), np.mean(xs_p)], dtype=np.float32)
            near_eye = any(np.linalg.norm(cc_cand - ec) <= 38.0 and ec[0] <= cc_cand[0] + 6.0 for ec in raw_eye_centers)
            if len(ticks) == 0 and np.sum(sw_m) >= 4 and near_eye:
                ticks.append(sw_dil)
                ticks_mask |= sw_dil
            perim5 = mp_dil5 & (~mp) & (~ticks_mask)
            perim_line = np.mean(is_line[perim5]) if np.any(perim5) else 1.0
            if (len(ticks) >= 2 and perim_line < 0.22) or (len(ticks) == 1 and perim_line < 0.08) or (near_eye and np.sum(sw_m) >= 4 and perim_line < 0.52):
                for t in ticks:
                    blush_ticks |= t
                cp_m = mp & is_pink
                cheek_pink |= cp_m
                cy, cx = np.where(cp_m)
                cheek_centers.append(np.array([np.mean(cy), np.mean(cx)], dtype=np.float32))

    eye_dark = np.zeros((H, W), dtype=bool)
    eye_white = np.zeros((H, W), dtype=bool)
    eye_centers = []
    max_cheek_sz = max([np.sum((lbl_p == kp) & is_pink) for kp in range(1, n_p + 1)], default=0)
    max_eye_dc = 115.0 if max_cheek_sz >= 800 else 68.0
    for kl in range(1, n_l0 + 1):
        ml = (lbl_l0 == kl)
        if np.any(ml & ew_dil):
            sz_l = np.sum(ml)
            ys_l, xs_l = np.where(ml)
            h_l = ys_l.max() - ys_l.min() + 1
            w_l = xs_l.max() - xs_l.min() + 1
            span_l = max(h_l, w_l)
            if 14 <= sz_l <= 1400 and span_l <= 75 and (0.35 <= w_l / h_l <= 2.8):
                ml_box_pink = is_pink[ys_l.min():ys_l.max() + 1, xs_l.min():xs_l.max() + 1]
                if np.sum(ml_box_pink) >= 12 and sz_l < 400:
                    continue
                ec = np.array([np.mean(ys_l), np.mean(xs_l)], dtype=np.float32)
                if len(cheek_centers) > 0:
                    dists_c = [np.linalg.norm(ec - cc) for cc in cheek_centers]
                    min_dc = min(dists_c)
                    nearest_cc = cheek_centers[int(np.argmin(dists_c))]
                    if min_dc > max_eye_dc or ec[0] > nearest_cc[0] + 8.0:
                        continue
                eye_dark |= ml
                eye_centers.append(ec)
                ml_dil = convert.max_filter_2d(ml.astype(np.float32), 5) > 0.5
                for kb in range(1, n_b + 1):
                    mb = (lbl_b == kb)
                    if np.any(mb & cand_eye_white) and np.any(mb & ml_dil):
                        eye_white |= mb

    mouth_zones = np.zeros((H, W), dtype=bool)
    brow_zones = np.zeros((H, W), dtype=bool)
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    if len(cheek_centers) >= 2:
        best_pair = (cheek_centers[0], cheek_centers[1])
        best_score = -1e9
        for i in range(len(cheek_centers)):
            for j in range(i + 1, len(cheek_centers)):
                d_ij = np.linalg.norm(cheek_centers[i] - cheek_centers[j])
                if 24.0 <= d_ij <= 185.0:
                    mid_ij = 0.5 * (cheek_centers[i] + cheek_centers[j])
                    eye_bonus = -2.0 * min(np.linalg.norm(ec - mid_ij) for ec in eye_centers) if len(eye_centers) > 0 else 0.0
                    if d_ij + eye_bonus > best_score:
                        best_score = d_ij + eye_bonus
                        best_pair = (cheek_centers[i], cheek_centers[j])
        c0, c1 = best_pair
        c_mid = 0.5 * (c0 + c1)
        d_vec = c1 - c0
        D = max(np.linalg.norm(d_vec), 36.0)
        u_axis = d_vec / np.linalg.norm(d_vec)
        v_cand = np.array([-u_axis[1], u_axis[0]], dtype=np.float32)
        if v_cand[0] > 0:
            v_cand = -v_cand
        v_axis = v_cand
        dy = yy - c_mid[0]
        dx = xx - c_mid[1]
        u = dy * u_axis[0] + dx * u_axis[1]
        v = dy * v_axis[0] + dx * v_axis[1]
        mouth_zones |= (np.abs(u) <= 0.36 * D) & (v >= -0.18 * D) & (v <= 0.36 * D)
        brow_zones |= (np.abs(u) <= 0.52 * D) & (v >= 0.04 * D) & (v <= 0.68 * D)
    elif len(cheek_centers) == 1:
        c0 = cheek_centers[0]
        if len(eye_centers) >= 1:
            e0 = eye_centers[0]
            v_vec = e0 - c0
            dist_ce = max(np.linalg.norm(v_vec), 16.0)
            v_axis = v_vec / np.linalg.norm(v_vec)
        else:
            dist_ce = 28.0
            v_axis = np.array([-1.0, 0.0], dtype=np.float32)
        u_axis = np.array([-v_axis[1], v_axis[0]], dtype=np.float32)
        dy = yy - c0[0]
        dx = xx - c0[1]
        u = dy * u_axis[0] + dx * u_axis[1]
        v = dy * v_axis[0] + dx * v_axis[1]
        z1 = (np.abs(u) <= 1.45 * dist_ce) & (v >= -0.40 * dist_ce) & (v <= 2.25 * dist_ce)
        mouth_zones |= z1
        brow_zones |= z1
    elif len(eye_centers) >= 1:
        e_mid = np.mean(eye_centers, axis=0)
        z_e = (np.abs(xx - e_mid[1]) <= 42.0) & ((yy - e_mid[0]) >= -28.0) & ((yy - e_mid[0]) <= 34.0)
        mouth_zones |= z_e
        brow_zones |= z_e

    # 3. Exterior Background & Complete Exterior Outline (remove_line) vs Internal Lines (keep_line)
    if has_trans:
        ext_bg = ~opaque
        lbl_op, n_op = label_cc_8(opaque)
        for k in range(1, n_op + 1):
            m = (lbl_op == k)
            if np.sum(m) < 120:
                ext_bg |= m
    else:
        near_pink = convert.max_filter_2d(is_pink.astype(np.float32), 5) > 0.5
        is_neon_bg = opaque & (~is_line) & (rgb[:, :, 0] >= 215.0) & (rgb[:, :, 1] >= 150.0) & (rgb[:, :, 2] <= 85.0)
        near_neon = convert.max_filter_2d(is_neon_bg.astype(np.float32), 3) > 0.5
        gx = np.linalg.norm(rgb[:, 1:] - rgb[:, :-1], axis=2)
        gy = np.linalg.norm(rgb[1:, :] - rgb[:-1, :], axis=2)
        grad = np.zeros((H, W), dtype=np.float32)
        grad[:, :-1] = np.maximum(grad[:, :-1], gx)
        grad[:-1, :] = np.maximum(grad[:-1, :], gy)

        soft_line = opaque & ((trench >= 8.0) & (lum_work < 225.0) & ((lum_work - lmin_3) <= 32.0))
        bar = convert.max_filter_2d((is_line | soft_line | ((grad >= 20.0) & (~near_pink) & (~near_neon))).astype(np.float32), 3) > 0.5
        lbl_r, n_r = label_cc_4(opaque & (~bar))

        reg_info = []
        bg_meds = []
        for k in range(1, n_r + 1):
            m = (lbl_r == k)
            sz = int(np.sum(m))
            tlr_upper = int(np.sum(m[:2, :]) + np.sum(m[:165, :2]) + np.sum(m[:165, -2:]))
            tlr_all = int(np.sum(m[:2, :]) + np.sum(m[:, :2]) + np.sum(m[:, -2:]))
            has_p = int(np.sum(m & is_pink))
            med = np.median(rgb[m], axis=0)
            is_usagi = (med[0] >= 225) and (med[1] >= 210) and (135 <= med[2] <= 215) and (28.0 <= (med[0] - med[2]) <= 95.0)
            is_char_def = (tlr_all < 4) or (is_usagi and (has_p >= 10 or (tlr_all / max(sz, 1) < 0.04))) or (has_p >= 30)
            reg_info.append([k, m, sz, tlr_upper, tlr_all, med, is_char_def, is_usagi, has_p, False])

        ext_bg_raw = np.zeros((H, W), dtype=bool)
        for item in reg_info:
            k, m, sz, tlr_u, tlr_all, med, is_char_def, is_usagi, has_p, _ = item
            if not is_char_def:
                if tlr_u >= 4 or tlr_all >= 35:
                    ext_bg_raw |= m
                    bg_meds.append(med)
                    item[9] = True

        if len(bg_meds) > 0:
            for _ in range(5):
                ext_dil11 = convert.max_filter_2d(ext_bg_raw.astype(np.float32), 13) > 0.5
                changed = False
                for item in reg_info:
                    k, m, sz, tlr_u, tlr_all, med, is_char_def, is_usagi, has_p, in_bg = item
                    if in_bg:
                        continue
                    if (not is_usagi) and has_p == 0 and sz < 2200 and np.any(m & ext_dil11) and not np.any(m & eye_white):
                        min_d = min(np.linalg.norm(med - bm) for bm in bg_meds)
                        if min_d < 18.0 or (tlr_all >= 4 and min_d < 28.0):
                            ext_bg_raw |= m
                            bg_meds.append(med)
                            item[9] = True
                            changed = True
                if not changed:
                    break

        ext_bg = ext_bg_raw.copy()
        for _ in range(2):
            ext_bg = (convert.max_filter_2d(ext_bg.astype(np.float32), 3) > 0.5) & opaque & (~is_line)

        if len(bg_meds) > 0:
            min_bg_dist = np.min(np.stack([np.linalg.norm(rgb - bm[None, None, :], axis=2) for bm in bg_meds], axis=2), axis=2)
            walk_bg = opaque & (~is_line) & (~soft_line) & (min_bg_dist < 14.0) & (~eye_white)
            lbl_wb, n_wb = label_cc_4(walk_bg)
            for kw in range(1, n_wb + 1):
                mw = (lbl_wb == kw)
                if np.any(mw & ext_bg):
                    ext_bg |= mw
            # Also absorb tiny enclosed background holes (e.g. inside text 'ㅇ' in speech bubbles)
            holes_bg, n_hb = label_cc_4(opaque & (~ext_bg) & (~eye_white) & (min_bg_dist < 14.0))
            ext_dil5 = convert.max_filter_2d(ext_bg.astype(np.float32), 7) > 0.5
            for khb in range(1, n_hb + 1):
                mhb = (holes_bg == khb)
                if np.sum(mhb) < 90 and np.any(mhb & ext_dil5):
                    ext_bg |= mhb

    near_ext_4 = convert.max_filter_2d(ext_bg.astype(np.float32), 9) > 0.5
    ext_soft_line = opaque & near_ext_4 & (~ext_bg) & (trench >= 11.0) & (lum_work < 168.0) & (~eye_white)
    work_line = is_line | ext_soft_line

    face_zone_all = mouth_zones | brow_zones
    face_keep = blush_ticks | eye_dark | (is_line & face_zone_all & (~near_ext_4))

    near_ext_2 = convert.max_filter_2d(ext_bg.astype(np.float32), 5) > 0.5
    near_ext_7 = convert.max_filter_2d(ext_bg.astype(np.float32), 15) > 0.5
    remove_line = work_line & near_ext_2 & (~face_keep)
    for _ in range(6):
        grow = (convert.max_filter_2d(remove_line.astype(np.float32), 3) > 0.5) & work_line & near_ext_7 & (~face_keep)
        remove_line |= grow

    ext_dil3 = convert.max_filter_2d(ext_bg.astype(np.float32), 5) > 0.5
    lbl_k, n_k = label_cc_8(is_line & (~remove_line) & (~face_keep))
    rem_dil = convert.max_filter_2d(remove_line.astype(np.float32), 3) > 0.5
    for k in range(1, n_k + 1):
        mk = (lbl_k == k)
        sz_k = np.sum(mk)
        if sz_k < 22 and np.any(mk & rem_dil):
            remove_line |= mk
        elif sz_k < 120 and np.mean(ext_dil3[mk]) >= 0.55:
            remove_line |= mk

    keep_line = is_line & (~remove_line)
    return opaque, work_line, keep_line, face_keep, remove_line, eye_white, ext_bg, is_pink, trench


def enforce_lineless_neighborhood_consistency(labels, valid_fill, remove_line, is_halo, is_prot, num_classes):
    H, W = labels.shape
    near_rem_2 = convert.max_filter_2d(remove_line.astype(np.float32), 5) > 0.5
    deep_core = valid_fill & (~near_rem_2) & (~is_halo)
    suspect = valid_fill & (near_rem_2 | is_halo) & (~is_prot)
    if not np.any(suspect):
        return labels

    win = 15
    cur_lbl = labels.copy()
    cur_core = deep_core.copy()
    iy, ix = np.ogrid[:H, :W]

    for _ in range(2):
        class_counts = np.zeros((H, W, num_classes), dtype=np.int32)
        for k in range(num_classes):
            class_counts[:, :, k] = box_sum_2d((cur_lbl == k) & cur_core, win)

        own_core_cnt = class_counts[iy, ix, cur_lbl]
        max_core_cnt = np.max(class_counts, axis=2)

        need_fix = suspect & (own_core_cnt < 4) & (max_core_cnt >= 4)
        if np.any(need_fix):
            best_k = np.argmax(class_counts, axis=2)
            cur_lbl = np.where(need_fix, best_k, cur_lbl)
        cur_core = cur_core | (suspect & (max_core_cnt >= 4))

    return cur_lbl


def smooth_label_boundaries_200(labels, valid_mask, num_classes, iterations=2):
    H, W = labels.shape
    cur = labels.copy()
    for _ in range(iterations):
        best_cnt = np.full((H, W), -1, dtype=np.int32)
        best_lbl = cur.copy()
        for k in range(num_classes):
            cnt_k = box_sum_2d((cur == k) & valid_mask, 5)
            better = valid_mask & (cnt_k > best_cnt)
            best_cnt = np.where(better, cnt_k, best_cnt)
            best_lbl = np.where(better, k, best_lbl)
        cur = best_lbl
    return cur


def reconstruct_lineless_frame_200(rgba):
    H, W, _ = rgba.shape
    rgb = rgba[:, :, :3].astype(np.float32)
    opaque, is_line, keep_line, face_keep, remove_line, eye_white, ext_bg, is_pink, trench = detect_lines_and_exterior_200(rgba)
    has_trans = not np.all(opaque)

    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    if has_trans:
        inner_opaque = convert.min_filter_2d(opaque.astype(np.float32), 3) > 0.5
        boundary_200 = opaque & (~inner_opaque)
        extra_bound_line = boundary_200 & (lum < 215.0) & (~keep_line) & (~eye_white)
    else:
        extra_bound_line = np.zeros((H, W), dtype=bool)

    remove_line = (remove_line | extra_bound_line) & (~keep_line)
    all_lines = is_line | remove_line | keep_line

    near_rem_3 = convert.max_filter_2d(remove_line.astype(np.float32), 7) > 0.5
    raw_green = ((rgb[:, :, 1] - rgb[:, :, 0]) >= 10.0) & ((rgb[:, :, 1] - rgb[:, :, 2]) >= 10.0) & (lum >= 125.0) & (~all_lines)
    lbl_g, n_g = label_cc_8(raw_green)
    true_green_stroke = np.zeros((H, W), dtype=bool)
    for kg in range(1, n_g + 1):
        mg = (lbl_g == kg)
        if np.sum(mg) >= 18 and np.mean((~near_rem_3)[mg]) >= 0.50:
            true_green_stroke |= mg

    raw_pink_stroke = (rgb[:, :, 0] >= 205.0) & ((rgb[:, :, 0] - rgb[:, :, 1]) >= 22.0) & ((rgb[:, :, 1] - rgb[:, :, 2]) <= 14.0) & (~all_lines)
    is_pure_usagi_yellow = (rgb[:, :, 0] >= 236.0) & (rgb[:, :, 1] >= 225.0) & (rgb[:, :, 2] >= 185.0) & ((rgb[:, :, 0] - rgb[:, :, 2]) >= 24.0) & (~all_lines)
    is_protected_chroma = true_green_stroke | (raw_pink_stroke & (~near_rem_3))

    lum_for_max = np.where(opaque & (~all_lines) & (~eye_white), lum, 0.0)
    lmax_15 = convert.max_filter_2d(lum_for_max, 15)

    near_any_2 = convert.max_filter_2d(all_lines.astype(np.float32), 5) > 0.5
    near_any_5 = convert.max_filter_2d(all_lines.astype(np.float32), 11) > 0.5
    if has_trans:
        near_any_5 = near_any_5 | (convert.max_filter_2d((~opaque).astype(np.float32), 7) > 0.5)

    is_halo = (~all_lines) & (~eye_white) & (~is_protected_chroma) & (~is_pure_usagi_yellow) & (
        (near_any_2 & ((lmax_15 - lum) >= 3.5)) |
        (near_any_5 & ((trench >= 5.5) | ((lmax_15 - lum) >= 8.0)))
    )

    clean_surface_mask = opaque & (~all_lines) & (~is_halo) & (~eye_white)

    if has_trans:
        lbl_op, n_op = label_cc_8(opaque)
        main_op = np.zeros((H, W), dtype=bool)
        for k in range(1, n_op + 1):
            m = (lbl_op == k)
            if np.sum(m) >= 120:
                main_op |= m
        non_line_interior = opaque & (~remove_line) & (lum >= 150.0)
        near_interior = convert.max_filter_2d(non_line_interior.astype(np.float32), 7) > 0.5
        eroded_op = convert.min_filter_2d(main_op.astype(np.float32), 3) > 0.5
        alpha_out = (eroded_op & near_interior) | keep_line | eye_white
    else:
        alpha_out = np.ones((H, W), dtype=bool)

    clean_rgb = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    clean_rgb = convert.bilateral_smooth_100(clean_rgb, clean_surface_mask, size=5, color_sigma=20.0, iterations=2)

    cur_valid = clean_surface_mask & alpha_out
    work_rgb = clean_rgb.astype(np.float32)
    # Prevent inner-ear/cheek pink from bleeding into the removed outer ear/head silhouette outline
    char_non_pink = cur_valid & (~ext_bg) & (~is_pink)

    for step in range(16):
        need_fill = alpha_out & (~cur_valid)
        if not np.any(need_fill):
            break
        pad = 1 if step < 8 else 2
        p_rgb = np.pad(work_rgb, ((pad, pad), (pad, pad), (0, 0)), mode='edge')
        use_val = char_non_pink if (step < 3 and np.any(char_non_pink)) else cur_valid
        p_val = np.pad(use_val, pad, mode='constant', constant_values=False)

        nbs_rgb = []
        nbs_val = []
        for dy in range(2 * pad + 1):
            for dx in range(2 * pad + 1):
                nbs_rgb.append(p_rgb[dy:dy + H, dx:dx + W])
                nbs_val.append(p_val[dy:dy + H, dx:dx + W])
        nbs_rgb = np.stack(nbs_rgb, axis=2)
        nbs_val = np.stack(nbs_val, axis=2)

        val_cnt = np.sum(nbs_val, axis=2)
        can_step = need_fill & (val_cnt >= 1)
        if not np.any(can_step):
            if step < 3:
                char_non_pink = cur_valid
            continue

        cs_rgb = nbs_rgb[can_step]
        cs_val = nbs_val[can_step]
        diff = cs_rgb[:, :, None, :] - cs_rgb[:, None, :, :]
        dist_mat = np.sum(diff ** 2, axis=-1)
        dist_mat = np.where(cs_val[:, None, :], dist_mat, 0.0)
        score_k = np.where(cs_val, -np.sum(dist_mat, axis=2), -1e12)
        best_k = np.argmax(score_k, axis=1)
        chosen_rgb = cs_rgb[np.arange(len(best_k)), best_k]

        work_rgb[can_step] = chosen_rgb
        cur_valid[can_step] = True
        char_non_pink[can_step & (~ext_bg)] = True

    fill_200 = np.clip(np.round(work_rgb), 0, 255).astype(np.uint8)
    exclude_from_palette = all_lines | is_halo | eye_white
    return alpha_out, keep_line, face_keep, eye_white, remove_line, is_halo, exclude_from_palette, fill_200, is_protected_chroma


def build_lineless_palette(fill_frames, alpha_frames, exclude_frames, max_colors=16, merge_dist=19.0):
    clean_masks = [a & (~ex) for a, ex in zip(alpha_frames, exclude_frames)]
    safe_fills = []
    for f, cm in zip(fill_frames, clean_masks):
        sf = f.copy()
        if np.any(cm):
            med = np.median(f[cm], axis=0).astype(np.uint8)
            sf[~cm] = med
        safe_fills.append(sf)
    return convert.build_clean_palette_and_map(
        safe_fills,
        alpha_frames,
        [~cm for cm in clean_masks],
        max_colors=max_colors,
        merge_dist=merge_dist,
    )


def render_lineless_frame_rgba(alpha_out, keep_line, face_keep, eye_white, remove_line, is_halo, fill_200, is_prot, raw_centers, display_palette):
    H, W = alpha_out.shape
    valid_fill = alpha_out & (~keep_line) & (~eye_white)
    num_classes = len(raw_centers)

    dists = convert.perceptual_dist_sq(fill_200.astype(np.float32)[:, :, None, :], raw_centers[None, None, :, :])
    labels = np.argmin(dists, axis=2)

    labels = enforce_lineless_neighborhood_consistency(labels, valid_fill, remove_line, is_halo, is_prot, num_classes)

    smooth_mask = valid_fill & (~is_prot)
    labels_sm = smooth_label_boundaries_200(labels, valid_fill, num_classes, iterations=2)
    labels = np.where(smooth_mask, labels_sm, labels)

    out_rgb = display_palette[labels].copy()

    # Color internal boundary lines (arms, ears, hood, clothes, props) by referencing the adjacent boundary surface color
    body_line = keep_line & (~face_keep) & alpha_out
    if np.any(body_line):
        bl_src = out_rgb[body_line].astype(np.float32)
        is_warm = (bl_src[:, 0] - bl_src[:, 2]) >= 18.0
        bl_shaded = np.where(
            is_warm[:, None],
            bl_src * np.array([0.70, 0.56, 0.40], dtype=np.float32),
            bl_src * 0.58,
        )
        out_rgb[body_line] = np.clip(np.round(bl_shaded), 0, 255).astype(np.uint8)

    out_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    out_rgba[alpha_out, :3] = out_rgb[alpha_out]
    out_rgba[alpha_out, 3] = 255
    out_rgba[eye_white, :3] = PURE_WHITE
    out_rgba[eye_white, 3] = 255
    out_rgba[face_keep & alpha_out, :3] = FEATURE_DARK
    out_rgba[face_keep & alpha_out, 3] = 255
    return out_rgba


def convert_single_file_lineless(in_path, out_path):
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

    extracted = []
    for rgba in raw_frames_200:
        extracted.append(reconstruct_lineless_frame_200(rgba))

    step = max(1, n_frames // 12)
    sample_idx = list(range(0, n_frames, step))[:12]
    raw_centers, display_palette = build_lineless_palette(
        [extracted[i][7] for i in sample_idx],
        [extracted[i][0] for i in sample_idx],
        [extracted[i][6] for i in sample_idx],
    )

    rendered_200 = []
    has_any_trans = False
    for alpha_out, keep_line, face_keep, eye_white, remove_line, is_halo, _, fill_200, is_prot in extracted:
        if not np.all(alpha_out):
            has_any_trans = True
        out_rgba = render_lineless_frame_rgba(
            alpha_out, keep_line, face_keep, eye_white, remove_line, is_halo, fill_200, is_prot, raw_centers, display_palette
        )
        rendered_200.append(out_rgba)

    ext = os.path.splitext(out_path)[1].lower()
    if ext == ".gif":
        # Build a clean palette including both surface colors and their shaded boundary-line counterparts
        unique_rgbs = [FEATURE_DARK, BUTT3_YELLOW, PURE_WHITE]
        for c in display_palette:
            if not any(np.array_equal(c, u) for u in unique_rgbs):
                unique_rgbs.append(c)
            c_flt = c.astype(np.float32)
            if (c_flt[0] - c_flt[2]) >= 18.0:
                c_sh = np.clip(np.round(c_flt * np.array([0.70, 0.56, 0.40], dtype=np.float32)), 0, 255).astype(np.uint8)
            else:
                c_sh = np.clip(np.round(c_flt * 0.58), 0, 255).astype(np.uint8)
            if not any(np.array_equal(c_sh, u) for u in unique_rgbs):
                unique_rgbs.append(c_sh)
        unique_rgbs = np.array(unique_rgbs[:254], dtype=np.uint8)

        flat_pal = np.zeros(768, dtype=np.uint8)
        offset = 1 if has_any_trans else 0
        for idx_c, c in enumerate(unique_rgbs):
            p_idx = idx_c + offset
            flat_pal[3 * p_idx : 3 * p_idx + 3] = c
        flat_pal_list = flat_pal.tolist()

        p_frames = []
        for rgba_f in rendered_200:
            rgb_f = rgba_f[:, :, :3]
            a_f = rgba_f[:, :, 3]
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
        description="Convert images and animated GIFs into a lineless style (exterior outlines removed, internal boundary lines preserved and color-matched)."
    )
    parser.add_argument(
        "-i", "--input",
        default="./orig",
        help="Input directory or single image file (default: ./orig)",
    )
    parser.add_argument(
        "-o", "--output",
        default="./output_lineless",
        help="Output directory or output file path (default: ./output_lineless)",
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
        fname, nf = convert_single_file_lineless(in_path, target_out)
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
    print(f"Starting lineless conversion of {len(files)} files ({worker_count} workers)...")
    tasks = [
        (os.path.join(in_path, f), os.path.join(out_path, f))
        for f in files
    ]

    done_cnt = 0
    total_frames = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(convert_single_file_lineless, inp, outp): inp for inp, outp in tasks}
        for fut in as_completed(futures):
            fname, nf = fut.result()
            done_cnt += 1
            total_frames += nf
            if done_cnt % 10 == 0 or done_cnt == len(files):
                print(f"[{done_cnt}/{len(files)}] Completed {fname} ({nf} frames) - elapsed {time.time() - t0:.1f}s")

    print(f"All {len(files)} files ({total_frames} frames) converted to lineless style in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
