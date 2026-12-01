"""
Open-NPU Tiling Calculator

Computes optimal tile dimensions and unified 10-bank (IFM / OFM / WGT) SRAM
partitioning for each layer based on hardware SRAM constraints.

SPDX-License-Identifier: Apache-2.0
"""

import math
from hw_config import HWConfig, DEFAULT_HW


def _wgt_sched_metrics(op_type, raw_wgt_bytes, kd_bytes, out_c, elem_size, wgt_bytes):
    """Return (oc_groups, grp_ch, no_wgt_pp, tile_oc) for a candidate wgt_bytes, or None."""
    if op_type not in ('conv', 'fc'):
        return (1, out_c, 0, out_c)
    if kd_bytes <= 0 or raw_wgt_bytes <= wgt_bytes:
        return (1, out_c, 0, out_c)
    grp_ch = 0
    for ch in (64, 32, 16, 8, 4, 2, 1):
        if ch * kd_bytes <= wgt_bytes:
            grp_ch = ch
            break
    if grp_ch == 0:
        return None
    oc_groups = math.ceil(out_c / grp_ch)
    no_wgt_pp = 0 if (grp_ch * kd_bytes <= (wgt_bytes // 2)) else 1
    tile_oc = min(out_c, max(1, wgt_bytes // kd_bytes))
    return (oc_groups, grp_ch, no_wgt_pp, tile_oc)


def estimate_tile_sched_cycles(
    op_type, in_h, in_w, in_c, out_h, out_w, out_c,
    kernel_h, kernel_w, kh_eff, kw_eff, stride_h, stride_w, elem_size,
    tile_h, tile_w, tile_num_h, tile_num_w,
    raw_wgt_bytes, oc_groups=1, grp_ch=64, double_buffer=False,
    profile=None,
):
    """Estimate single-layer wall-clock cycles (compute + exposed DDR DMA)."""
    if profile is None:
        profile = DEFAULT_HW
    ext_bw = max(4, int(getattr(profile, 'ext_bw_bytes', 16)))
    bw_num = max(2, (ext_bw * 13) // 20)
    in_mult = 2 if op_type == 'add' else 1
    out_px = out_h * out_w
    k_taps = max(1, kernel_h * kernel_w)

    if op_type == 'conv':
        macs = out_px * out_c * k_taps * in_c
        comp_cyc = ((macs + profile.mac_lanes - 1) // profile.mac_lanes
                    + (out_px * out_c + 7) // 8
                    + out_h * max(1, oc_groups) * 14)
    elif op_type == 'fc':
        macs = out_c * in_c
        comp_cyc = (macs + profile.mac_lanes - 1) // profile.mac_lanes + (out_c + 7) // 8 + 32
    elif op_type == 'dw':
        dw_lanes = max(1, profile.dw_parallel_ch)
        macs = out_px * out_c * k_taps
        comp_cyc = ((macs + dw_lanes - 1) // dw_lanes
                    + (out_px * out_c + 7) // 8
                    + out_h * ((out_c + dw_lanes - 1) // dw_lanes) * 8)
    elif op_type == 'pool':
        comp_cyc = 40 + (out_px * out_c * k_taps + 7) // 8
    else:
        comp_cyc = (out_px * out_c + 7) // 8

    full_in_bytes = in_mult * in_h * in_w * in_c * elem_size
    full_out_bytes = out_px * out_c * elem_size
    wgt_dma = (24 + (raw_wgt_bytes + bw_num - 1) // bw_num) if raw_wgt_bytes > 0 else 0

    if tile_h <= 0 or tile_w <= 0 or (tile_num_h * tile_num_w) <= 1:
        in_dma = 24 * in_mult + (full_in_bytes + bw_num - 1) // bw_num
        out_dma = 24 + (full_out_bytes + bw_num - 1) // bw_num
        wgt_tot = wgt_dma * max(1, oc_groups if raw_wgt_bytes > 0 else 0) if oc_groups > 1 else wgt_dma
        return wgt_tot + in_dma + comp_cyc + out_dma + 64

    nh, nw = max(1, tile_num_h), max(1, tile_num_w)
    ntiles = nh * nw
    sum_ih = out_h * stride_h + nh * (kh_eff - stride_h)
    sum_iw = out_w * stride_w + nw * (kw_eff - stride_w)
    clipped_in_bytes = in_mult * sum_ih * sum_iw * in_c * elem_size

    in_bursts = (in_mult * sum_ih * nw) if tile_w < out_w else (in_mult * ntiles)
    out_bursts = (out_h * nw) if tile_w < out_w else ntiles
    tot_in_dma = in_bursts * 12 + (clipped_in_bytes + bw_num - 1) // bw_num
    tot_out_dma = out_bursts * 12 + (full_out_bytes + bw_num - 1) // bw_num

    if double_buffer and oc_groups <= 1:
        ld_t = (tot_in_dma + ntiles - 1) // ntiles
        st_t = (tot_out_dma + ntiles - 1) // ntiles
        cp_t = (comp_cyc + ntiles - 1) // ntiles
        mid = max(0, ntiles - 2)
        return (wgt_dma + ld_t
                + max(cp_t, ld_t)
                + mid * max(cp_t, ld_t + st_t)
                + max(cp_t, st_t)
                + st_t + ntiles * 112 + 64)

    if oc_groups <= 1:
        ld_t = (tot_in_dma + ntiles - 1) // ntiles
        st_t = (tot_out_dma + ntiles - 1) // ntiles
        inter_dma = (ld_t + st_t) if op_type != 'add' else (ld_t + st_t + 24)
        return wgt_dma + ld_t + comp_cyc + ntiles * 48 + (ntiles - 1) * inter_dma + st_t + 64

    gm_ok = (op_type == 'conv' and not double_buffer
             and (out_c * elem_size) % 4 == 0
             and (grp_ch * elem_size) % 4 == 0)
    if gm_ok:
        return wgt_dma + oc_groups * tot_in_dma + comp_cyc + oc_groups * tot_out_dma + ntiles * oc_groups * 48
    return ntiles * wgt_dma + tot_in_dma + comp_cyc + tot_out_dma + ntiles * oc_groups * 48


def _solve_tiling_for_banks(op_type, in_h, in_w, in_c, out_h, out_w, out_c,
                            kh_eff, kw_eff, stride_h, stride_w, elem_size,
                            tile_oc, in_mult, ifm_bank, ofm_bank,
                            ifm_banks, wgt_banks=0,
                            allow_untiled=True, double_buffer=False,
                            kernel_h=1, kernel_w=1, raw_wgt_bytes=0,
                            oc_groups=1, grp_ch=64, profile=None):
    """Solve optimal tile dimensions for a fixed (ifm_bank, ofm_bank) capacity."""
    best_tile_h = None
    best_tile_w = None
    best_key = None

    if ofm_bank <= 0 or ifm_bank <= 0:
        raise ValueError("Non-positive SRAM partition capacity")

    max_tile_h = min(out_h, ofm_bank // max(1, tile_oc * elem_size))
    max_tile_w = min(out_w, ofm_bank // max(1, tile_oc * elem_size))

    force_full_width = (out_c * elem_size) % 4 != 0
    if force_full_width:
        tile_w_candidates = [out_w] if out_w <= max_tile_w else []
    else:
        tile_w_candidates = range(1, max_tile_w + 1)

    exact_pool_tiles = op_type == 'pool' and elem_size == 2
    add_elem_cap = 65535 if op_type == 'add' else None

    min_db_tiles = 1
    if not allow_untiled and (out_h * out_w) > 1:
        min_db_tiles = 3 if (double_buffer and out_h >= 6) else 2

    for tile_h in range(1, max_tile_h + 1):
        if exact_pool_tiles and out_h % tile_h:
            continue
        for tile_w in tile_w_candidates:
            if exact_pool_tiles and out_w % tile_w:
                continue
            if add_elem_cap is not None and (tile_h * tile_w * out_c) > add_elem_cap:
                break
            out_tile_size = tile_h * tile_w * tile_oc * elem_size
            if out_tile_size > ofm_bank:
                break

            in_tile_h = tile_h * stride_h + kh_eff - stride_h
            in_tile_w = tile_w * stride_w + kw_eff - stride_w
            in_tile_size = in_mult * in_tile_h * in_tile_w * in_c * elem_size
            if in_tile_size > ifm_bank:
                break

            nt_h = (out_h + tile_h - 1) // tile_h
            nt_w = (out_w + tile_w - 1) // tile_w
            nt = nt_h * nt_w
            if nt < min_db_tiles:
                continue
            not_full_w = 0 if tile_w == out_w else 1
            area = tile_h * tile_w
            cand_key = (nt, not_full_w, -area, abs(tile_h - tile_w))
            if best_key is None or cand_key < best_key:
                best_tile_h = tile_h
                best_tile_w = tile_w
                best_key = cand_key

    if best_tile_h is None or best_tile_w is None:
        reason = ("word-aligned full-width tiling is impossible"
                  if force_full_width else "even a 1x1 output tile exceeds SRAM")
        raise ValueError(
            f"No feasible tile for {op_type}: "
            f"in={in_h}x{in_w}x{in_c}, out={out_h}x{out_w}x{out_c}, "
            f"INT{elem_size * 8}; {reason}"
        )

    tile_h = best_tile_h
    tile_w = best_tile_w

    # The output SRAM accumulates all out_c channels, not only tile_oc.
    while tile_h > 1 or tile_w > 1:
        in_tile_h = tile_h * stride_h + kh_eff - stride_h
        in_tile_w = tile_w * stride_w + kw_eff - stride_w
        real_in  = in_mult * in_tile_h * in_tile_w * in_c * elem_size
        real_out = tile_h * tile_w * out_c * elem_size
        add_ok = (add_elem_cap is None) or ((tile_h * tile_w * out_c) <= add_elem_cap)
        if real_in <= ifm_bank and real_out <= ofm_bank and add_ok:
            break
        if tile_h >= tile_w and tile_h > 1:
            tile_h -= 1
        elif tile_w > 1:
            tile_w -= 1
        else:
            tile_h -= 1

    in_tile_h = tile_h * stride_h + kh_eff - stride_h
    in_tile_w = tile_w * stride_w + kw_eff - stride_w
    real_in = in_mult * in_tile_h * in_tile_w * in_c * elem_size
    real_out = tile_h * tile_w * out_c * elem_size
    if (real_in > ifm_bank or real_out > ofm_bank
            or (add_elem_cap is not None and (tile_h * tile_w * out_c) > add_elem_cap)):
        raise ValueError(
            f"No feasible SRAM-safe tile for {op_type}: 1x1 requires "
            f"input={real_in}B/{ifm_bank}B output={real_out}B/{ofm_bank}B"
        )

    tile_num_h = math.ceil(out_h / tile_h)
    tile_num_w = math.ceil(out_w / tile_w)

    if tile_num_h == 1 and tile_num_w == 1 and tile_oc == out_c:
        return {'tile_h': 0, 'tile_w': 0, 'tile_num_h': 0, 'tile_num_w': 0,
                'tile_oc': out_c, 'per_tile_store_en': False,
                'ifm_banks': ifm_banks, 'wgt_banks': wgt_banks}

    return {
        'tile_h': tile_h,
        'tile_w': tile_w,
        'tile_num_h': tile_num_h,
        'tile_num_w': tile_num_w,
        'tile_oc': tile_oc,
        'per_tile_store_en': True,
        'ifm_banks': ifm_banks,
        'wgt_banks': wgt_banks,
    }


def compute_tiling(op_type, in_h, in_w, in_c, out_h, out_w, out_c,
                   kernel_h=1, kernel_w=1, stride_h=1, stride_w=1,
                   dilation_h=1, dilation_w=1, elem_size=2,
                   double_buffer=False, profile=None, allow_untiled=None):
    """Compute optimal tile dimensions and 3-way (IFM/OFM/WGT) bank split for a layer."""
    if profile is None:
        profile = DEFAULT_HW
    if allow_untiled is None:
        allow_untiled = (not double_buffer) or ((out_h * out_w) <= 1)

    ifm_bank_def = profile.act_bank_size // 2 if double_buffer else profile.act_bank_size
    ofm_bank_def = profile.ofm_bank_size // 2 if double_buffer else profile.ofm_bank_size
    act_bank = min(ifm_bank_def, ofm_bank_def)
    param_max_ch = profile.param_sram_max_ch

    if op_type == 'conv':
        kd_bytes = kernel_h * kernel_w * in_c * elem_size
        raw_wgt_bytes = out_c * kd_bytes
    elif op_type == 'fc':
        kd_bytes = in_c * elem_size
        raw_wgt_bytes = out_c * kd_bytes
    elif op_type == 'dw':
        kd_bytes = kernel_h * kernel_w * elem_size
        raw_wgt_bytes = in_c * kd_bytes
    else:
        kd_bytes = 0
        raw_wgt_bytes = 0

    wgt_cands = (profile.candidate_wgt_banks(raw_wgt_bytes, op_type)
                 if hasattr(profile, 'candidate_wgt_banks') else [0])

    # FC doesn't do spatial tiling, but heavy FC layers (> 80KB) can expand WGT banks
    if op_type == 'fc':
        full_in = in_h * in_w * in_c * elem_size
        full_out = out_h * out_w * out_c * elem_size
        best_fc = (0, 0)
        best_fc_cost = None
        for wb_code in wgt_cands:
            wgt_b = profile.resolve_wgt_bytes(wb_code) if hasattr(profile, 'resolve_wgt_bytes') else profile.weight_buf_size
            wm = _wgt_sched_metrics('fc', raw_wgt_bytes, kd_bytes, out_c, elem_size, wgt_b)
            if wm is None:
                continue
            oc_groups, _, no_wgt_pp, _ = wm
            splits = profile.act_pool_splits(wb_code) if hasattr(profile, 'act_pool_splits') else [
                (0, profile.act_bank_size, profile.ofm_bank_size)
            ]
            for ib_code, raw_ifm, raw_ofm in splits:
                if full_in <= raw_ifm and full_out <= raw_ofm:
                    cost = (oc_groups, no_wgt_pp,
                            0 if wb_code == 0 else 1, wb_code,
                            0 if ib_code == 0 else 1)
                    if best_fc_cost is None or cost < best_fc_cost:
                        best_fc_cost = cost
                        best_fc = (ib_code, wb_code)
                    break
        return {'tile_h': 0, 'tile_w': 0, 'tile_num_h': 0, 'tile_num_w': 0,
                'tile_oc': out_c, 'per_tile_store_en': False,
                'ifm_banks': best_fc[0], 'wgt_banks': best_fc[1]}

    # Global depthwise kernels use the RTL's dedicated channel-slice streaming
    # path; their full activation tensor intentionally does not reside in SRAM.
    if (op_type == 'dw' and out_h == 1 and out_w == 1
            and kernel_h == in_h and kernel_w == in_w):
        return {'tile_h': 0, 'tile_w': 0, 'tile_num_h': 0, 'tile_num_w': 0,
                'tile_oc': out_c, 'per_tile_store_en': False,
                'ifm_banks': 0, 'wgt_banks': 0}

    # Global pooling has the corresponding RTL channel-slice stream path.
    if (op_type == 'pool' and out_h == 1 and out_w == 1
            and kernel_h == in_h and kernel_w == in_w):
        return {'tile_h': 0, 'tile_w': 0, 'tile_num_h': 0, 'tile_num_w': 0,
                'tile_oc': out_c, 'per_tile_store_en': False,
                'ifm_banks': 0, 'wgt_banks': 0}

    # Concat: keep conservative single-bank accounting (ifm_banks=0, wgt_banks=0).
    if op_type == 'concat':
        full_in = in_h * in_w * in_c * elem_size
        full_out = out_h * out_w * out_c * elem_size
        if not double_buffer and (full_in + full_out) <= act_bank:
            return {'tile_h': 0, 'tile_w': 0, 'tile_num_h': 0, 'tile_num_w': 0,
                    'tile_oc': out_c, 'per_tile_store_en': False,
                    'ifm_banks': 0, 'wgt_banks': 0}
        bank = profile.act_bank_size
        per_row = out_w * (in_c + out_c) * elem_size
        tile_h = max(1, min(out_h, bank // per_row))
        tile_num_h = math.ceil(out_h / tile_h)
        return {'tile_h': tile_h, 'tile_w': out_w,
                'tile_num_h': tile_num_h, 'tile_num_w': 1,
                'tile_oc': out_c, 'per_tile_store_en': True,
                'ifm_banks': 0, 'wgt_banks': 0}

    kh_eff = (kernel_h - 1) * dilation_h + 1
    kw_eff = (kernel_w - 1) * dilation_w + 1

    in_mult = 2 if op_type == 'add' else 1
    full_input_size = in_mult * in_h * in_w * in_c * elem_size
    full_output_size = out_h * out_w * out_c * elem_size
    untiled_add_ok = (op_type != 'add') or ((out_h * out_w * out_c) <= 65535)

    # 1. Check if any 3-way (IFM, OFM, WGT) split lets the whole tensor coexist untiled.
    if allow_untiled and out_c <= param_max_ch and untiled_add_ok:
        best_untiled = None
        best_untiled_cost = None
        for wb_code in wgt_cands:
            wgt_b = profile.resolve_wgt_bytes(wb_code) if hasattr(profile, 'resolve_wgt_bytes') else profile.weight_buf_size
            if op_type == 'dw' and max(raw_wgt_bytes, 64 * kd_bytes) > wgt_b:
                continue
            wm = _wgt_sched_metrics(op_type, raw_wgt_bytes, kd_bytes, out_c, elem_size, wgt_b)
            if wm is None:
                continue
            oc_groups, _, no_wgt_pp, tile_oc_cand = wm
            tile_oc_eff = min(tile_oc_cand, param_max_ch)
            splits = profile.act_pool_splits(wb_code) if hasattr(profile, 'act_pool_splits') else [
                (0, profile.act_bank_size, profile.ofm_bank_size)
            ]
            for ib_code, raw_ifm, raw_ofm in splits:
                ifm_b = raw_ifm // 2 if double_buffer else raw_ifm
                ofm_b = raw_ofm // 2 if double_buffer else raw_ofm
                if full_input_size <= ifm_b and full_output_size <= ofm_b:
                    cost = (oc_groups, no_wgt_pp,
                            0 if wb_code == 0 else 1, wb_code,
                            0 if ib_code == 0 else 1)
                    if best_untiled_cost is None or cost < best_untiled_cost:
                        best_untiled_cost = cost
                        best_untiled = {
                            'tile_h': 0, 'tile_w': 0,
                            'tile_num_h': 0, 'tile_num_w': 0,
                            'tile_oc': tile_oc_eff,
                            'per_tile_store_en': False,
                            'ifm_banks': ib_code,
                            'wgt_banks': wb_code,
                        }
                    break
        if best_untiled is not None:
            return best_untiled

    # 2. Joint search across 3-way (IFM, OFM, WGT) splits to minimize DDR traffic & tile count.
    best_res = None
    best_cost = None
    last_err = None
    for wb_code in wgt_cands:
        wgt_b = profile.resolve_wgt_bytes(wb_code) if hasattr(profile, 'resolve_wgt_bytes') else profile.weight_buf_size
        if op_type == 'dw' and max(raw_wgt_bytes, 64 * kd_bytes) > wgt_b:
            continue
        wm = _wgt_sched_metrics(op_type, raw_wgt_bytes, kd_bytes, out_c, elem_size, wgt_b)
        if wm is None:
            continue
        oc_groups, grp_ch, no_wgt_pp, tile_oc_cand = wm
        tile_oc_eff = min(tile_oc_cand, param_max_ch)

        splits = profile.act_pool_splits(wb_code) if hasattr(profile, 'act_pool_splits') else [
            (0, profile.act_bank_size, profile.ofm_bank_size)
        ]
        for ib_code, raw_ifm, raw_ofm in splits:
            ifm_b = raw_ifm // 2 if double_buffer else raw_ifm
            ofm_b = raw_ofm // 2 if double_buffer else raw_ofm
            try:
                res = _solve_tiling_for_banks(
                    op_type, in_h, in_w, in_c, out_h, out_w, out_c,
                    kh_eff, kw_eff, stride_h, stride_w, elem_size,
                    tile_oc_eff, in_mult, ifm_b, ofm_b, ib_code, wb_code,
                    allow_untiled=allow_untiled, double_buffer=double_buffer,
                    kernel_h=kernel_h, kernel_w=kernel_w,
                    raw_wgt_bytes=raw_wgt_bytes, oc_groups=oc_groups,
                    grp_ch=grp_ch, profile=profile,
                )
            except ValueError as exc:
                last_err = exc
                continue

            if res['tile_h'] == 0:
                return res

            th, tw = res['tile_h'], res['tile_w']
            nh, nw = res['tile_num_h'], res['tile_num_w']
            ntiles = nh * nw
            sum_ih = sum((min(th, out_h - ty * th) - 1) * stride_h + kh_eff for ty in range(nh))
            sum_iw = sum((min(tw, out_w - tx * tw) - 1) * stride_w + kw_eff for tx in range(nw))
            clipped_in_elems = sum_ih * sum_iw
            clipped_in_bytes = in_mult * clipped_in_elems * in_c * elem_size

            # Exact external DDR read traffic across single-group, group-major, and tile-major modes
            if oc_groups <= 1:
                ext_rd_bytes = raw_wgt_bytes + clipped_in_bytes
                primary = (0, ntiles, ext_rd_bytes, 0)
            else:
                gm_ok = (op_type == 'conv' and not double_buffer
                         and (out_c * elem_size) % 4 == 0
                         and (grp_ch * elem_size) % 4 == 0)
                if gm_ok:
                    ext_rd_bytes = raw_wgt_bytes + oc_groups * clipped_in_bytes
                else:
                    ext_rd_bytes = ntiles * raw_wgt_bytes + clipped_in_bytes
                primary = (1, ext_rd_bytes, no_wgt_pp, ntiles)

            non_def_w = 0 if wb_code == 0 else 1
            non_def_i = 0 if ib_code == 0 else 1
            cost = (*primary, non_def_w, wb_code, non_def_i, -(th * tw), abs(th - tw))
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_res = res

    if best_res is None:
        raise last_err
    return best_res


def print_tiling_summary(layers_info, label=""):
    """Print a summary of tiling decisions for all layers."""
    if label:
        print(f"\n  [{label}]")
    print(f"\n{'Layer':>6} {'Op':>5} {'InHxWxC':>14} {'OutHxWxC':>14} "
          f"{'Tile HxW':>10} {'TileOC':>6} {'Tiles':>8} {'Banks':>7} {'InTile':>8} {'OutTile':>8}")
    print("-" * 108)

    for i, info in enumerate(layers_info):
        tile = info['tiling']
        b_str = f"{tile.get('ifm_banks', 0)}/{tile.get('wgt_banks', 0)}"
        if tile['tile_num_h'] == 0:
            tile_str = "none"
            tiles_str = "1x1"
            in_t_str = "-"
            out_t_str = "-"
            oc_str = str(tile.get('tile_oc', info['out_c']))
        else:
            tile_str = f"{tile['tile_h']}x{tile['tile_w']}"
            tiles_str = f"{tile['tile_num_h']}x{tile['tile_num_w']}"
            oc_str = str(tile.get('tile_oc', info['out_c']))
            kh_eff = (info.get('kernel_h', 1) - 1) * info.get('dilation_h', 1) + 1
            kw_eff = (info.get('kernel_w', 1) - 1) * info.get('dilation_w', 1) + 1
            in_tile_h = tile['tile_h'] * info.get('stride_h', 1) + kh_eff - info.get('stride_h', 1)
            in_tile_w = tile['tile_w'] * info.get('stride_w', 1) + kw_eff - info.get('stride_w', 1)
            in_t_str = f"{in_tile_h * in_tile_w * info['in_c'] * info['elem_size'] // 1024}KB"
            t_oc = tile.get('tile_oc', info['out_c'])
            out_t_str = f"{tile['tile_h'] * tile['tile_w'] * t_oc * info['elem_size'] // 1024}KB"

        print(f"{i:>6} {info['op_type']:>5} "
              f"{info['in_h']:>3}x{info['in_w']:>3}x{info['in_c']:>4} "
              f"{info['out_h']:>3}x{info['out_w']:>3}x{info['out_c']:>4} "
              f"{tile_str:>10} {oc_str:>6} {tiles_str:>8} {b_str:>7} {in_t_str:>8} {out_t_str:>8}")


if __name__ == '__main__':
    print("=== Tiling Calculator: Unified 10x16KB Pool (INT8) ===\n")

    test_layers = [
        {'op_type': 'conv', 'in_h': 224, 'in_w': 224, 'in_c': 3,
         'out_h': 112, 'out_w': 112, 'out_c': 32,
         'kernel_h': 7, 'kernel_w': 7, 'stride_h': 2, 'stride_w': 2},
        {'op_type': 'pool', 'in_h': 112, 'in_w': 112, 'in_c': 32,
         'out_h': 56, 'out_w': 56, 'out_c': 32,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 2, 'stride_w': 2},
        {'op_type': 'conv', 'in_h': 56, 'in_w': 56, 'in_c': 32,
         'out_h': 56, 'out_w': 56, 'out_c': 32,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 1, 'stride_w': 1},
        {'op_type': 'add', 'in_h': 56, 'in_w': 56, 'in_c': 32,
         'out_h': 56, 'out_w': 56, 'out_c': 32,
         'kernel_h': 1, 'kernel_w': 1, 'stride_h': 1, 'stride_w': 1},
        {'op_type': 'conv', 'in_h': 56, 'in_w': 56, 'in_c': 32,
         'out_h': 28, 'out_w': 28, 'out_c': 64,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 2, 'stride_w': 2},
        {'op_type': 'conv', 'in_h': 28, 'in_w': 28, 'in_c': 64,
         'out_h': 28, 'out_w': 28, 'out_c': 64,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 1, 'stride_w': 1},
        {'op_type': 'conv', 'in_h': 28, 'in_w': 28, 'in_c': 64,
         'out_h': 14, 'out_w': 14, 'out_c': 128,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 2, 'stride_w': 2},
        {'op_type': 'conv', 'in_h': 14, 'in_w': 14, 'in_c': 128,
         'out_h': 14, 'out_w': 14, 'out_c': 128,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 1, 'stride_w': 1},
        {'op_type': 'conv', 'in_h': 14, 'in_w': 14, 'in_c': 128,
         'out_h': 7, 'out_w': 7, 'out_c': 256,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 2, 'stride_w': 2},
        {'op_type': 'conv', 'in_h': 7, 'in_w': 7, 'in_c': 256,
         'out_h': 7, 'out_w': 7, 'out_c': 256,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 1, 'stride_w': 1},
        {'op_type': 'pool', 'in_h': 7, 'in_w': 7, 'in_c': 256,
         'out_h': 1, 'out_w': 1, 'out_c': 256,
         'kernel_h': 7, 'kernel_w': 7, 'stride_h': 7, 'stride_w': 7},
        {'op_type': 'fc', 'in_h': 1, 'in_w': 1, 'in_c': 256,
         'out_h': 1, 'out_w': 1, 'out_c': 10,
         'kernel_h': 1, 'kernel_w': 1, 'stride_h': 1, 'stride_w': 1},
    ]

    elem_size = 1
    for db_mode, label in [(False, "Single-Buffer"), (True, "Double-Buffer")]:
        layers_info = []
        for layer in test_layers:
            tile = compute_tiling(elem_size=elem_size,
                                  dilation_h=layer.get('dilation_h', 1),
                                  dilation_w=layer.get('dilation_w', 1),
                                  double_buffer=db_mode,
                                  **{k: v for k, v in layer.items()
                                     if k not in ('dilation_h', 'dilation_w')})
            info = {**layer, 'tiling': tile, 'elem_size': elem_size}
            layers_info.append(info)
        print_tiling_summary(layers_info, label)
