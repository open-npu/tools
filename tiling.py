"""
Open-NPU Tiling Calculator

Computes optimal tile dimensions for each layer based on hardware SRAM constraints.
Hardware parameters come from hw_profile.py (profile-driven).

SPDX-License-Identifier: Apache-2.0
"""

import math
from hw_config import HWConfig, DEFAULT_HW


def _solve_tiling_for_banks(op_type, in_h, in_w, in_c, out_h, out_w, out_c,
                            kh_eff, kw_eff, stride_h, stride_w, elem_size,
                            tile_oc, in_mult, ifm_bank, ofm_bank, ifm_banks):
    """Solve optimal tile dimensions for a fixed (ifm_bank, ofm_bank) capacity."""
    best_tile_h = None
    best_tile_w = None
    best_area = 0

    max_tile_h = min(out_h, ofm_bank // (tile_oc * elem_size))
    max_tile_w = min(out_w, ofm_bank // (tile_oc * elem_size))

    force_full_width = (out_c * elem_size) % 4 != 0
    if force_full_width:
        tile_w_candidates = [out_w] if out_w <= max_tile_w else []
    else:
        tile_w_candidates = range(1, max_tile_w + 1)

    exact_pool_tiles = op_type == 'pool' and elem_size == 2

    for tile_h in range(1, max_tile_h + 1):
        if exact_pool_tiles and out_h % tile_h:
            continue
        for tile_w in tile_w_candidates:
            if exact_pool_tiles and out_w % tile_w:
                continue
            out_tile_size = tile_h * tile_w * tile_oc * elem_size
            if out_tile_size > ofm_bank:
                break

            in_tile_h = tile_h * stride_h + kh_eff - stride_h
            in_tile_w = tile_w * stride_w + kw_eff - stride_w
            in_tile_size = in_mult * in_tile_h * in_tile_w * in_c * elem_size
            if in_tile_size > ifm_bank:
                break

            area = tile_h * tile_w
            if area > best_area or (area == best_area and
                                    abs(tile_h - tile_w) < abs(best_tile_h - best_tile_w)):
                best_tile_h = tile_h
                best_tile_w = tile_w
                best_area = area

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
        if real_in <= ifm_bank and real_out <= ofm_bank:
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
    if real_in > ifm_bank or real_out > ofm_bank:
        raise ValueError(
            f"No feasible SRAM-safe tile for {op_type}: 1x1 requires "
            f"input={real_in}B/{ifm_bank}B output={real_out}B/{ofm_bank}B"
        )

    tile_num_h = math.ceil(out_h / tile_h)
    tile_num_w = math.ceil(out_w / tile_w)

    if tile_num_h == 1 and tile_num_w == 1 and tile_oc == out_c:
        return {'tile_h': 0, 'tile_w': 0, 'tile_num_h': 0, 'tile_num_w': 0,
                'tile_oc': out_c, 'per_tile_store_en': False,
                'ifm_banks': ifm_banks}

    return {
        'tile_h': tile_h,
        'tile_w': tile_w,
        'tile_num_h': tile_num_h,
        'tile_num_w': tile_num_w,
        'tile_oc': tile_oc,
        'per_tile_store_en': True,
        'ifm_banks': ifm_banks,
    }


def compute_tiling(op_type, in_h, in_w, in_c, out_h, out_w, out_c,
                   kernel_h=1, kernel_w=1, stride_h=1, stride_w=1,
                   dilation_h=1, dilation_w=1, elem_size=2,
                   double_buffer=False, profile=None):
    """Compute optimal tile dimensions and IFM/OFM pool bank split for a layer."""
    if profile is None:
        profile = DEFAULT_HW

    ifm_bank_def = profile.act_bank_size // 2 if double_buffer else profile.act_bank_size
    ofm_bank_def = profile.ofm_bank_size // 2 if double_buffer else profile.ofm_bank_size
    act_bank = min(ifm_bank_def, ofm_bank_def)
    weight_buf = profile.weight_buf_size
    param_max_ch = profile.param_sram_max_ch

    # FC doesn't do spatial tiling
    if op_type == 'fc':
        return {'tile_h': 0, 'tile_w': 0, 'tile_num_h': 0, 'tile_num_w': 0,
                'tile_oc': out_c, 'per_tile_store_en': False, 'ifm_banks': 0}

    # Global depthwise kernels use the RTL's dedicated channel-slice streaming
    # path; their full activation tensor intentionally does not reside in SRAM.
    if (op_type == 'dw' and out_h == 1 and out_w == 1
            and kernel_h == in_h and kernel_w == in_w):
        return {'tile_h': 0, 'tile_w': 0, 'tile_num_h': 0, 'tile_num_w': 0,
                'tile_oc': out_c, 'per_tile_store_en': False, 'ifm_banks': 0}

    # Global pooling has the corresponding RTL channel-slice stream path.
    if (op_type == 'pool' and out_h == 1 and out_w == 1
            and kernel_h == in_h and kernel_w == in_w):
        return {'tile_h': 0, 'tile_w': 0, 'tile_num_h': 0, 'tile_num_w': 0,
                'tile_oc': out_c, 'per_tile_store_en': False, 'ifm_banks': 0}

    # Concat: keep conservative single-bank accounting (ifm_banks = 0).
    if op_type == 'concat':
        full_in = in_h * in_w * in_c * elem_size
        full_out = out_h * out_w * out_c * elem_size
        if not double_buffer and (full_in + full_out) <= act_bank:
            return {'tile_h': 0, 'tile_w': 0, 'tile_num_h': 0, 'tile_num_w': 0,
                    'tile_oc': out_c, 'per_tile_store_en': False, 'ifm_banks': 0}
        bank = profile.act_bank_size
        per_row = out_w * (in_c + out_c) * elem_size
        tile_h = max(1, min(out_h, bank // per_row))
        tile_num_h = math.ceil(out_h / tile_h)
        return {'tile_h': tile_h, 'tile_w': out_w,
                'tile_num_h': tile_num_h, 'tile_num_w': 1,
                'tile_oc': out_c, 'per_tile_store_en': True, 'ifm_banks': 0}

    kh_eff = (kernel_h - 1) * dilation_h + 1
    kw_eff = (kernel_w - 1) * dilation_w + 1

    if op_type in ('conv',):
        weight_per_oc = kernel_h * kernel_w * in_c * elem_size
        if weight_per_oc > 0:
            tile_oc = min(out_c, weight_buf // weight_per_oc)
            tile_oc = min(tile_oc, param_max_ch)
            tile_oc = max(tile_oc, 1)
        else:
            tile_oc = out_c
    else:
        tile_oc = out_c

    in_mult = 2 if op_type == 'add' else 1
    full_input_size = in_mult * in_h * in_w * in_c * elem_size
    full_output_size = out_h * out_w * out_c * elem_size

    splits = profile.act_pool_splits() if hasattr(profile, 'act_pool_splits') else [
        (0, profile.act_bank_size, profile.ofm_bank_size)
    ]

    # 1. Check if any elastic pool split lets the whole tensor coexist untiled
    #    (default split is checked first so ties keep ifm_banks == 0).
    for cand_banks, raw_ifm, raw_ofm in splits:
        ifm_b = raw_ifm // 2 if double_buffer else raw_ifm
        ofm_b = raw_ofm // 2 if double_buffer else raw_ofm
        if (full_input_size <= ifm_b and full_output_size <= ofm_b
                and out_c <= param_max_ch):
            return {'tile_h': 0, 'tile_w': 0, 'tile_num_h': 0, 'tile_num_w': 0,
                    'tile_oc': tile_oc, 'per_tile_store_en': False,
                    'ifm_banks': cand_banks}

    # 2. Search across all elastic pool splits to minimize tile count and Halo traffic.
    best_res = None
    best_cost = None
    last_err = None
    for cand_banks, raw_ifm, raw_ofm in splits:
        ifm_b = raw_ifm // 2 if double_buffer else raw_ifm
        ofm_b = raw_ofm // 2 if double_buffer else raw_ofm
        try:
            res = _solve_tiling_for_banks(
                op_type, in_h, in_w, in_c, out_h, out_w, out_c,
                kh_eff, kw_eff, stride_h, stride_w, elem_size,
                tile_oc, in_mult, ifm_b, ofm_b, cand_banks,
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
        non_def = 0 if cand_banks == 0 else 1
        cost = (ntiles, clipped_in_elems, non_def, -(th * tw), abs(th - tw))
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
          f"{'Tile HxW':>10} {'TileOC':>6} {'Tiles':>8} {'InTile':>8} {'OutTile':>8}")
    print("-" * 100)

    for i, info in enumerate(layers_info):
        tile = info['tiling']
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
            # Compute actual sizes for display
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
              f"{tile_str:>10} {oc_str:>6} {tiles_str:>8} {in_t_str:>8} {out_t_str:>8}")


if __name__ == '__main__':
    # Self-test: verify tiling for multi-stage INT8 layers (single vs double buffer)
    print("=== Tiling Calculator: Single-Buffer vs Double-Buffer (INT8) ===\n")

    test_layers = [
        # Layer 0: Conv 7x7/2, 3→32, 224→112
        {'op_type': 'conv', 'in_h': 224, 'in_w': 224, 'in_c': 3,
         'out_h': 112, 'out_w': 112, 'out_c': 32,
         'kernel_h': 7, 'kernel_w': 7, 'stride_h': 2, 'stride_w': 2},
        # Layer 1: MaxPool 3x3/2, 32→32, 112→56
        {'op_type': 'pool', 'in_h': 112, 'in_w': 112, 'in_c': 32,
         'out_h': 56, 'out_w': 56, 'out_c': 32,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 2, 'stride_w': 2},
        # Layer 2: Conv 3x3, 32→32, 56→56
        {'op_type': 'conv', 'in_h': 56, 'in_w': 56, 'in_c': 32,
         'out_h': 56, 'out_w': 56, 'out_c': 32,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 1, 'stride_w': 1},
        # Layer 4: Add, 56x56x32
        {'op_type': 'add', 'in_h': 56, 'in_w': 56, 'in_c': 32,
         'out_h': 56, 'out_w': 56, 'out_c': 32,
         'kernel_h': 1, 'kernel_w': 1, 'stride_h': 1, 'stride_w': 1},
        # Layer 8: Conv 3x3/2, 32→64, 56→28
        {'op_type': 'conv', 'in_h': 56, 'in_w': 56, 'in_c': 32,
         'out_h': 28, 'out_w': 28, 'out_c': 64,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 2, 'stride_w': 2},
        # Layer 12: Conv 3x3, 64→64, 28→28
        {'op_type': 'conv', 'in_h': 28, 'in_w': 28, 'in_c': 64,
         'out_h': 28, 'out_w': 28, 'out_c': 64,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 1, 'stride_w': 1},
        # Layer 15: Conv 3x3/2, 64→128, 28→14
        {'op_type': 'conv', 'in_h': 28, 'in_w': 28, 'in_c': 64,
         'out_h': 14, 'out_w': 14, 'out_c': 128,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 2, 'stride_w': 2},
        # Layer 19: Conv 3x3, 128→128, 14→14
        {'op_type': 'conv', 'in_h': 14, 'in_w': 14, 'in_c': 128,
         'out_h': 14, 'out_w': 14, 'out_c': 128,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 1, 'stride_w': 1},
        # Layer 22: Conv 3x3/2, 128→256, 14→7
        {'op_type': 'conv', 'in_h': 14, 'in_w': 14, 'in_c': 128,
         'out_h': 7, 'out_w': 7, 'out_c': 256,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 2, 'stride_w': 2},
        # Layer 26: Conv 3x3, 256→256, 7→7
        {'op_type': 'conv', 'in_h': 7, 'in_w': 7, 'in_c': 256,
         'out_h': 7, 'out_w': 7, 'out_c': 256,
         'kernel_h': 3, 'kernel_w': 3, 'stride_h': 1, 'stride_w': 1},
        # Layer 29: GlobalAvgPool, 256, 7→1
        {'op_type': 'pool', 'in_h': 7, 'in_w': 7, 'in_c': 256,
         'out_h': 1, 'out_w': 1, 'out_c': 256,
         'kernel_h': 7, 'kernel_w': 7, 'stride_h': 7, 'stride_w': 7},
        # Layer 30: FC, 256→10
        {'op_type': 'fc', 'in_h': 1, 'in_w': 1, 'in_c': 256,
         'out_h': 1, 'out_w': 1, 'out_c': 10,
         'kernel_h': 1, 'kernel_w': 1, 'stride_h': 1, 'stride_w': 1},
    ]

    elem_size = 1  # INT8

    for db_mode, label in [(False, "Single-Buffer (32KB act, 64KB wgt)"),
                           (True,  "Double-Buffer (16KB act, 32KB wgt)")]:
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

    # Constraint verification for double-buffer mode
    print("\n\n=== Constraint Verification (Double-Buffer Mode) ===")
    act_bank = DEFAULT_HW.act_bank_size // 2
    weight_buf = DEFAULT_HW.weight_buf_size // 2
    print(f"  Effective act_bank = {act_bank // 1024}KB, weight_buf = {weight_buf // 1024}KB\n")

    layers_info_db = []
    for layer in test_layers:
        tile = compute_tiling(elem_size=elem_size,
                              dilation_h=layer.get('dilation_h', 1),
                              dilation_w=layer.get('dilation_w', 1),
                              double_buffer=True,
                              **{k: v for k, v in layer.items()
                                 if k not in ('dilation_h', 'dilation_w')})
        info = {**layer, 'tiling': tile, 'elem_size': elem_size}
        layers_info_db.append(info)

    for i, info in enumerate(layers_info_db):
        tile = info['tiling']
        if tile['tile_num_h'] == 0:
            continue

        kh_eff = (info['kernel_h'] - 1) * info.get('dilation_h', 1) + 1
        kw_eff = (info['kernel_w'] - 1) * info.get('dilation_w', 1) + 1
        in_tile_h = tile['tile_h'] * info['stride_h'] + kh_eff - info['stride_h']
        in_tile_w = tile['tile_w'] * info['stride_w'] + kw_eff - info['stride_w']

        in_tile_bytes = in_tile_h * in_tile_w * info['in_c'] * elem_size
        out_tile_bytes = tile['tile_h'] * tile['tile_w'] * tile['tile_oc'] * elem_size

        # Weight constraint for conv
        if info['op_type'] == 'conv':
            w_per_oc = info['kernel_h'] * info['kernel_w'] * info['in_c'] * elem_size
            w_tile_bytes = w_per_oc * tile['tile_oc']
            oc_groups = math.ceil(info['out_c'] / tile['tile_oc'])
        else:
            w_tile_bytes = 0
            oc_groups = 1

        in_ok = "ok" if in_tile_bytes <= act_bank else "FAIL"
        out_ok = "ok" if out_tile_bytes <= act_bank else "FAIL"
        w_ok = "ok" if w_tile_bytes <= weight_buf else "FAIL"

        print(f"  Layer {i}: in={in_tile_bytes//1024}KB [{in_ok}]  "
              f"out={out_tile_bytes//1024}KB [{out_ok}]  "
              f"wgt={w_tile_bytes//1024}KB [{w_ok}]  "
              f"tile_oc={tile['tile_oc']}  oc_groups={oc_groups}")
