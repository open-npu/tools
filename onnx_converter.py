#!/usr/bin/env python3
"""
Open-NPU ONNX → NPU1 Converter with PTQ (Post-Training Quantization)

Converts a float32 ONNX model to NPU1 binary format using per-channel
weight quantization and per-tensor activation quantization with calibration data.

Usage:
  python3 onnx_converter.py --model MODEL.onnx --calib CALIB_DIR --output model.npu1.bin \
      --input INPUT.bin --input-format int8-nchw

SPDX-License-Identifier: Apache-2.0
"""

import argparse
import copy
import math
import os
import sys
import glob
import tempfile
import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference
import onnxruntime as ort
from PIL import Image

# Import our model_packer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_packer import (
    MAC_LANES,
    WGT_LAYOUT_OC_MAJOR, WGT_LAYOUT_K_MAJOR,
    conv_weights_to_blob, conv_weights_from_blob, dw_weights_to_blob,
    LayerConfig, PerChannelParam, AddParam, pack_model,
    OP_CONV2D, OP_DW_CONV, OP_FC, OP_POOLING, OP_ELTWISE_ADD, OP_RESIZE, OP_CONCAT,
    POST_BIAS_EN, POST_ZP_EN, POST_RELU_EN, POST_RELU6_EN, POST_INT16_OUT,
    PPU_MODE_CONV_REQ, PPU_MODE_ADD, PPU_MODE_RELU_ONLY, PPU_MODE_PASSTHROUGH,
    SCHED_CTRL_DB_EN, SCHED_CTRL_FUSE_START, SCHED_CTRL_FUSE_MID, SCHED_CTRL_FUSE_END,
    SCHED_CTRL_PER_TILE_STORE, SCHED_CTRL_FUSE_STRIP, SCHED_CTRL_SUPER_BLOCK,
)
from tiling import compute_tiling, estimate_tile_sched_cycles
from layer_fusion import (
    detect_fusible_blocks, compute_fused_tiling, stamp_fused_tiling,
    apply_super_block_fusion, apply_conv_pool_strip_fusion, apply_untiled_sram_fusion,
)
from hw_config import DEFAULT_HW, add_hw_args, hw_config_from_args
from ptq_mse_admm import (
    mse_clip_range, admm_quantize_weight_perchannel, reservoir_chunks,
)


# ─── Utility ───

def preprocess_image_from_file(path, input_shape, mean=None, std=None):
    """Load and preprocess calibration image (resize to HxW, normalize to float32).

    If mean/std are provided, applies per-channel RGB normalization:
        arr = (pixel/255 - mean) / std
    Otherwise falls back to default:
        arr = (pixel - 127.5) / 255  → range [-0.5, 0.5]
    """
    _, c, h, w = input_shape
    if c == 1:
        img = Image.open(path).convert('L')
        img = img.resize((w, h), Image.BILINEAR)
        arr = np.array(img, dtype=np.float32)  # [H,W]
        arr = arr[np.newaxis, :, :]  # [1,H,W]
    else:
        img = Image.open(path).convert('RGB')
        img = img.resize((w, h), Image.BILINEAR)
        arr = np.array(img, dtype=np.float32)  # [H,W,3]
        arr = arr.transpose(2, 0, 1)  # [3,H,W]
    if mean is not None and std is not None:
        # Per-channel RGB normalization: (pixel/255 - mean) / std
        mean_arr = np.array(mean, dtype=np.float32).reshape(c, 1, 1)
        std_arr = np.array(std, dtype=np.float32).reshape(c, 1, 1)
        arr = arr / 255.0
        arr = (arr - mean_arr) / std_arr
    else:
        # Default: (pixel - 127.5) / 255 → range [-0.5, 0.5]
        arr = (arr - 127.5) / 255.0
    return arr[np.newaxis, ...]  # [1,C,H,W]


def preprocess_int8_input(path, input_shape):
    """Load debug.bin (uint8 NCHW) and convert to float32 for ONNX Runtime.
    Transform: (uint8_value - 127.5) / 255
    """
    _, c, h, w = input_shape
    data = np.fromfile(path, dtype=np.uint8).reshape(1, c, h, w)
    return (data.astype(np.float32) - 127.5) / 255.0


# ─── ONNX Graph Parser ───

class OnnxNode:
    """Parsed ONNX node with resolved attributes."""
    def __init__(self, node, weights, shape_map):
        self.op_type = node.op_type
        self.name = node.name or node.output[0]
        self.inputs = list(node.input)
        self.outputs = list(node.output)
        self.attrs = {}

        for a in node.attribute:
            if a.type == onnx.AttributeProto.INT:
                self.attrs[a.name] = a.i
            elif a.type == onnx.AttributeProto.INTS:
                self.attrs[a.name] = list(a.ints)
            elif a.type == onnx.AttributeProto.FLOAT:
                self.attrs[a.name] = a.f
            elif a.type == onnx.AttributeProto.FLOATS:
                self.attrs[a.name] = list(a.floats)
            elif a.type == onnx.AttributeProto.STRING:
                self.attrs[a.name] = a.s.decode('utf-8')

        # Resolve weight and bias
        self.weight = weights.get(node.input[1]) if len(node.input) > 1 else None
        self.bias = weights.get(node.input[2]) if len(node.input) > 2 else None

        # Shapes
        self.input_shape = shape_map.get(node.input[0]) if len(node.input) > 0 else None
        self.output_shape = shape_map.get(node.output[0]) if len(node.output) > 0 else None


def normalize_onnx_model(model):
    """Normalize an ONNX ModelProto prior to calibration and NPU IR lowering.

    1. Decomposes PRelu(x, alpha) into exact standard NPU ops:
         Relu(x) + (-alpha) * Relu(-x)
       fusing the sign flip directly into a single-consumer preceding Conv when
       present to avoid extra quantization stages.
    2. Folds dynamic Reshape target-shape subgraphs (Shape/Gather/Unsqueeze/Concat)
       into static INT64 initializers using inferred output shapes.
    3. Strips terminal post-processing heads (Sigmoid / Softmax) that feed
       graph.output with no internal consumers.
    4. Prunes dead shape/metadata nodes and non-float value_info entries so
       ONNX Runtime calibration only inspects live float activation tensors.
    """
    model = copy.deepcopy(model)
    model = shape_inference.infer_shapes(model)

    init_map = {}
    for init in model.graph.initializer:
        init_map[init.name] = numpy_helper.to_array(init)
    for node in model.graph.node:
        if node.op_type == 'Constant' and node.output:
            for attr in node.attribute:
                if attr.name == 'value':
                    init_map[node.output[0]] = numpy_helper.to_array(attr.t)

    def _build_shape_map(m):
        smap = {}
        for seq in (m.graph.value_info, m.graph.input, m.graph.output):
            for vi in seq:
                if vi.type.HasField('tensor_type') and vi.type.tensor_type.HasField('shape'):
                    smap[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        return smap

    shape_map = _build_shape_map(model)

    # ── Pass 1: PRelu exact decomposition ──
    has_prelu = any(n.op_type == 'PRelu' for n in model.graph.node)
    if has_prelu:
        consumer_counts = {}
        producer_map = {}
        for n in model.graph.node:
            for inp in n.input:
                if inp:
                    consumer_counts[inp] = consumer_counts.get(inp, 0) + 1
            for out in n.output:
                if out:
                    producer_map[out] = n
        graph_out_names = {o.name for o in model.graph.output}

        graph_in_names = {i.name for i in model.graph.input}
        replaced_convs = set()
        for n in model.graph.node:
            if n.op_type != 'PRelu':
                continue
            x_name = n.input[0]
            prev = producer_map.get(x_name)
            if (prev is not None and prev.op_type == 'Conv'
                    and prev.input[0] not in graph_in_names
                    and consumer_counts.get(x_name, 0) == 1
                    and x_name not in graph_out_names
                    and len(prev.input) >= 2 and prev.input[1] in init_map):
                replaced_convs.add(id(prev))

        new_nodes = []
        prelu_count = 0
        for idx_n, n in enumerate(model.graph.node):
            if id(n) in replaced_convs:
                continue  # emitted inline at its consuming PRelu
            if n.op_type != 'PRelu':
                new_nodes.append(n)
                continue

            x_name, slope_name = n.input[0], n.input[1]
            y_name = n.output[0]
            if slope_name not in init_map:
                raise ValueError(f"PRelu '{n.name or y_name}' has non-constant slope '{slope_name}'")
            slope_raw = init_map[slope_name].astype(np.float32).reshape(-1)
            x_shape = shape_map.get(x_name)
            ch = x_shape[1] if (x_shape and len(x_shape) >= 2 and x_shape[1] > 0) else slope_raw.size
            if slope_raw.size == 1 and ch > 1:
                slope = np.full((ch,), float(slope_raw[0]), dtype=np.float32)
            elif slope_raw.size == ch:
                slope = slope_raw
            else:
                raise ValueError(f"PRelu slope size {slope_raw.size} != channel count {ch}")

            uid = f"__prelu_{idx_n}"
            prev = producer_map.get(x_name)
            if prev is not None and id(prev) in replaced_convs:
                w_pos = init_map[prev.input[1]].astype(np.float32)
                b_pos = (init_map[prev.input[2]].astype(np.float32)
                         if len(prev.input) > 2 and prev.input[2] in init_map
                         else np.zeros((ch,), dtype=np.float32))

                pos_pre = f"{y_name}{uid}_pos_pre"
                pos_out = f"{y_name}{uid}_pos_relu"
                conv_pos = copy.deepcopy(prev)
                conv_pos.output[:] = [pos_pre]
                relu_pos = helper.make_node('Relu', [pos_pre], [pos_out], name=f"{uid}_relu_pos")

                w_neg_name = f"{prev.input[1]}{uid}_neg_w"
                b_neg_name = f"{prev.input[1]}{uid}_neg_b"
                model.graph.initializer.append(numpy_helper.from_array((-w_pos).astype(np.float32), name=w_neg_name))
                model.graph.initializer.append(numpy_helper.from_array((-b_pos).astype(np.float32), name=b_neg_name))

                neg_pre = f"{y_name}{uid}_neg_pre"
                neg_relu = f"{y_name}{uid}_neg_relu"
                conv_neg = copy.deepcopy(prev)
                conv_neg.name = (prev.name or y_name) + f"{uid}_conv_neg"
                conv_neg.input[:] = [prev.input[0], w_neg_name, b_neg_name]
                conv_neg.output[:] = [neg_pre]
                relu_neg = helper.make_node('Relu', [neg_pre], [neg_relu], name=f"{uid}_relu_neg")
                new_nodes.extend([conv_pos, relu_pos, conv_neg, relu_neg])
            else:
                eye = np.zeros((ch, ch, 1, 1), dtype=np.float32)
                eye[np.arange(ch), np.arange(ch), 0, 0] = 1.0
                w_pos_name = f"{y_name}{uid}_id_pos_w"
                w_neg_name = f"{y_name}{uid}_id_neg_w"
                model.graph.initializer.append(numpy_helper.from_array(eye, name=w_pos_name))
                model.graph.initializer.append(numpy_helper.from_array(-eye, name=w_neg_name))

                pos_pre = f"{y_name}{uid}_pos_pre"
                pos_out = f"{y_name}{uid}_pos_relu"
                neg_pre = f"{y_name}{uid}_neg_pre"
                neg_relu = f"{y_name}{uid}_neg_relu"
                new_nodes.extend([
                    helper.make_node('Conv', [x_name, w_pos_name], [pos_pre],
                                     name=f"{uid}_conv_pos", kernel_shape=[1, 1]),
                    helper.make_node('Relu', [pos_pre], [pos_out], name=f"{uid}_relu_pos"),
                    helper.make_node('Conv', [x_name, w_neg_name], [neg_pre],
                                     name=f"{uid}_conv_neg", kernel_shape=[1, 1]),
                    helper.make_node('Relu', [neg_pre], [neg_relu], name=f"{uid}_relu_neg"),
                ])

            w_scale = np.zeros((ch, ch, 1, 1), dtype=np.float32)
            w_scale[np.arange(ch), np.arange(ch), 0, 0] = -slope
            w_scale_name = f"{y_name}{uid}_scale_w"
            model.graph.initializer.append(numpy_helper.from_array(w_scale, name=w_scale_name))
            neg_scaled = f"{y_name}{uid}_neg_scaled"
            conv_scale = helper.make_node('Conv', [neg_relu, w_scale_name], [neg_scaled],
                                          name=f"{uid}_conv_scale", kernel_shape=[1, 1])
            add_node = helper.make_node('Add', [pos_out, neg_scaled], [y_name],
                                        name=f"{uid}_add")
            new_nodes.extend([conv_scale, add_node])
            prelu_count += 1

        del model.graph.node[:]
        model.graph.node.extend(new_nodes)
        del model.graph.value_info[:]
        model = shape_inference.infer_shapes(model)
        shape_map = _build_shape_map(model)
        for init in model.graph.initializer:
            if init.name not in init_map:
                init_map[init.name] = numpy_helper.to_array(init)
        print(f"  Normalized {prelu_count} PRelu node(s) into exact Conv+ReLU+Add subgraphs")

    # ── Pass 2: Fold dynamic Reshape shape inputs into static initializers ──
    dyn_reshapes = [
        (idx_n, n) for idx_n, n in enumerate(model.graph.node)
        if n.op_type == 'Reshape' and len(n.input) >= 2 and n.input[1] not in init_map
    ]
    if dyn_reshapes:
        # Static shape_inference leaves dynamic Concat([Gather(Shape(x)), -1])
        # outputs unknown ([0, 0]). Evaluate concrete shapes once via ORT when needed.
        need_ort = [
            n.output[0] for _, n in dyn_reshapes
            if not (shape_map.get(n.output[0]) and all(d > 0 for d in shape_map[n.output[0]]))
        ]
        if need_ort:
            probe_m = copy.deepcopy(model)
            existing_outs = {o.name for o in probe_m.graph.output}
            for tname in need_ort:
                if tname not in existing_outs:
                    probe_m.graph.output.append(
                        helper.make_tensor_value_info(tname, onnx.TensorProto.FLOAT, None))
            in_vi = probe_m.graph.input[0]
            in_dims = [max(1, d.dim_value) for d in in_vi.type.tensor_type.shape.dim]
            sess_p = ort.InferenceSession(probe_m.SerializeToString(),
                                          providers=['CPUExecutionProvider'])
            outs_p = sess_p.run(need_ort, {in_vi.name: np.zeros(in_dims, dtype=np.float32)})
            for tname, val in zip(need_ort, outs_p):
                shape_map[tname] = list(val.shape)

        folded_reshapes = 0
        for idx_n, n in dyn_reshapes:
            out_dims = shape_map.get(n.output[0])
            if out_dims and all(d > 0 for d in out_dims):
                sname = f"{n.output[0]}__static_shape_{idx_n}"
                arr = np.array(out_dims, dtype=np.int64)
                model.graph.initializer.append(numpy_helper.from_array(arr, name=sname))
                init_map[sname] = arr
                n.input[1] = sname
                folded_reshapes += 1
        if folded_reshapes:
            print(f"  Folded {folded_reshapes} dynamic Reshape shape subgraph(s) to static initializers")

    # ── Pass 3: Strip terminal Sigmoid / Softmax post-processing heads ──
    consumer_counts = {}
    producer_map = {}
    for n in model.graph.node:
        for inp in n.input:
            if inp:
                consumer_counts[inp] = consumer_counts.get(inp, 0) + 1
        for out in n.output:
            if out:
                producer_map[out] = n

    stripped_heads = []
    for out_idx, out_vi in enumerate(model.graph.output):
        prod = producer_map.get(out_vi.name)
        if (prod is not None
                and prod.op_type in ('Sigmoid', 'Softmax')
                and consumer_counts.get(out_vi.name, 0) == 0):
            stripped_heads.append((out_idx, prod.op_type, out_vi.name, prod.input[0]))
            out_vi.name = prod.input[0]
    if stripped_heads:
        print("  Stripped terminal post-processing head(s): "
              + ", ".join(f"{op}({old}->{new})" for _, op, old, new in stripped_heads))

    # ── Pass 4: Backward live-node reachability pruning ──
    producer_idx = {}
    for idx_n, n in enumerate(model.graph.node):
        for out in n.output:
            if out:
                producer_idx[out] = idx_n

    live_node_idxs = set()
    worklist = [o.name for o in model.graph.output]
    visited_tensors = set()
    while worklist:
        tname = worklist.pop()
        if not tname or tname in visited_tensors:
            continue
        visited_tensors.add(tname)
        pidx = producer_idx.get(tname)
        if pidx is not None and pidx not in live_node_idxs:
            live_node_idxs.add(pidx)
            for inp in model.graph.node[pidx].input:
                if inp:
                    worklist.append(inp)

    if len(live_node_idxs) < len(model.graph.node):
        pruned_n = len(model.graph.node) - len(live_node_idxs)
        kept_nodes = [n for idx_n, n in enumerate(model.graph.node) if idx_n in live_node_idxs]
        del model.graph.node[:]
        model.graph.node.extend(kept_nodes)
        print(f"  Pruned {pruned_n} dead metadata/postproc node(s)")

    live_outputs = {out for n in model.graph.node for out in n.output if out}
    live_inputs = {inp for n in model.graph.node for inp in n.input if inp}
    live_tensors = live_outputs | live_inputs | {o.name for o in model.graph.output}
    kept_inits = [init for init in model.graph.initializer if init.name in live_tensors]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_inits)
    del model.graph.value_info[:]
    model = shape_inference.infer_shapes(model)

    return model, stripped_heads


def _parse_onnx_graph_ext(model_path):
    """Parse normalized ONNX model and return multi-output metadata."""
    raw_model = onnx.load(model_path)
    model, stripped_heads = normalize_onnx_model(raw_model)

    # Build weight map
    weights = {}
    for init in model.graph.initializer:
        weights[init.name] = numpy_helper.to_array(init)
    # Clip bounds and reshape parameters may be emitted as Constant nodes
    # rather than initializers. Resolve them before operator fusion.
    for node in model.graph.node:
        if node.op_type != 'Constant' or not node.output:
            continue
        for attr in node.attribute:
            if attr.name == 'value':
                weights[node.output[0]] = numpy_helper.to_array(attr.t)

    # Build shape map
    shape_map = {}
    for vi in model.graph.value_info:
        shape_map[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    for vi in model.graph.input:
        shape_map[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    for vi in model.graph.output:
        shape_map[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]

    # Parse nodes
    nodes = []
    for node in model.graph.node:
        nodes.append(OnnxNode(node, weights, shape_map))

    input_name = model.graph.input[0].name
    input_shape = shape_map[input_name]
    output_names = [o.name for o in model.graph.output]

    return model, nodes, input_name, input_shape, output_names, weights, stripped_heads


def parse_onnx_graph(model_path):
    """Parse ONNX model into list of OnnxNodes."""
    _, nodes, input_name, input_shape, output_names, weights, _ = _parse_onnx_graph_ext(model_path)
    return nodes, input_name, input_shape, output_names[0], weights


# ─── Calibration: collect activation ranges ───

def calibrate_model(model_path, calib_dir, input_shape, num_images=50, mean=None, std=None,
                    normalized_model=None):
    """Run calibration images through ONNX Runtime to collect per-tensor activation ranges.

    Args:
        mean, std: If provided, use per-channel RGB normalization for calibration.
                   This ensures activation ranges are measured with correct input distribution.

    Returns:
        activation_ranges: dict { tensor_name: (min, max) }
        activation_histograms: dict { tensor_name: (percentile_min, percentile_max) }
        activation_samples: dict { tensor_name: 1-D float samples } for MSE clip
    """
    print(f"Calibrating with images from: {calib_dir}")

    # Get all intermediate float tensor names on the normalized graph
    if normalized_model is not None:
        model = copy.deepcopy(normalized_model)
    else:
        model, _ = normalize_onnx_model(onnx.load(model_path))

    tensor_names = set()
    for vi in model.graph.value_info:
        if (vi.type.HasField('tensor_type')
                and vi.type.tensor_type.elem_type in (0, onnx.TensorProto.FLOAT)):
            tensor_names.add(vi.name)
    for inp in model.graph.input:
        tensor_names.add(inp.name)

    # Create session with all intermediate outputs
    for name in tensor_names:
        if not any(o.name == name for o in model.graph.output):
            model.graph.output.append(
                onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))

    # Save temp model (unique per-process to avoid conflicts)
    tmp_fd = tempfile.NamedTemporaryFile(suffix='.onnx', prefix='npu_calib_', delete=False)
    temp_path = tmp_fd.name
    tmp_fd.close()
    onnx.save(model, temp_path)

    sess = ort.InferenceSession(temp_path, providers=['CPUExecutionProvider'])
    input_name = sess.get_inputs()[0].name

    # Collect images (search recursively to support subdirectory structures)
    image_files = sorted(glob.glob(os.path.join(calib_dir, '**', '*.jpg'), recursive=True) +
                         glob.glob(os.path.join(calib_dir, '**', '*.png'), recursive=True))
    if len(image_files) == 0:
        raise ValueError(f"No images found in {calib_dir}")
    image_files = image_files[:num_images]
    print(f"  Using {len(image_files)} calibration images")

    # Collect min/max AND percentile data
    ranges = {}  # tensor_name -> (running_min, running_max)
    # For percentile: collect per-image percentile values
    percentile_data = {}  # tensor_name -> list of (p_low, p_high)

    PERCENTILE_LOW = 0.1   # 0.1th percentile
    PERCENTILE_HIGH = 99.9  # 99.9th percentile
    SAMPLE_PER_IMAGE = 2048
    rng = np.random.default_rng(0)
    sample_chunks = {}

    for i, img_path in enumerate(image_files):
        inp = preprocess_image_from_file(img_path, input_shape, mean=mean, std=std)
        outputs = sess.run(None, {input_name: inp})
        output_names = [o.name for o in sess.get_outputs()]

        for name, val in zip(output_names, outputs):
            val = val.astype(np.float64).flatten()
            vmin, vmax = float(val.min()), float(val.max())
            p_low = float(np.percentile(val, PERCENTILE_LOW))
            p_high = float(np.percentile(val, PERCENTILE_HIGH))

            if name in ranges:
                old_min, old_max = ranges[name]
                ranges[name] = (min(old_min, vmin), max(old_max, vmax))
                old_pl, old_ph = percentile_data[name]
                percentile_data[name] = (min(old_pl, p_low), max(old_ph, p_high))
            else:
                ranges[name] = (vmin, vmax)
                percentile_data[name] = (p_low, p_high)

            if val.size > SAMPLE_PER_IMAGE:
                chunk = rng.choice(val, SAMPLE_PER_IMAGE, replace=False).astype(np.float32)
            else:
                chunk = val.astype(np.float32)
            sample_chunks.setdefault(name, []).append(chunk)

        if (i + 1) % 10 == 0:
            print(f"  Calibrated {i+1}/{len(image_files)} images")

    # Add input range
    if mean is not None and std is not None:
        # Compute input range from mean/std normalization: x = (pixel/255 - mean) / std
        # pixel ∈ [0, 255] → pixel/255 ∈ [0, 1]
        mean_arr = np.array(mean, dtype=np.float32)
        std_arr = np.array(std, dtype=np.float32)
        ch_mins = (0.0 - mean_arr) / std_arr
        ch_maxs = (1.0 - mean_arr) / std_arr
        in_min = float(ch_mins.min())
        in_max = float(ch_maxs.max())
        ranges[input_name] = (in_min, in_max)
        percentile_data[input_name] = (in_min, in_max)
    else:
        # Default normalization: (pixel - 127.5) / 255 → [-0.5, 0.5]
        ranges[input_name] = (-0.5, 0.5)
        percentile_data[input_name] = (-0.5, 0.5)

    act_samples = reservoir_chunks(sample_chunks, rng)
    print(f"  Collected ranges for {len(ranges)} tensors, "
          f"MSE samples for {len(act_samples)} tensors")

    # Cleanup
    os.remove(temp_path)
    return ranges, percentile_data, act_samples


# ─── PTQ Quantization ───

def pick_wgt_layout(cfg, profile, bits):
    """Choose the weight blob layout for a dense, FC, or depthwise layer.

    Dense conv and FC choose the widest power-of-two output group that fits
    the row's weight SRAM. K_MAJOR is legal whenever at least one output
    channel fits; narrower groups pack multiple output pixels into 64 lanes.
    """
    if cfg.op_type == OP_DW_CONV:
        return WGT_LAYOUT_K_MAJOR
    if cfg.op_type not in (OP_CONV2D, OP_FC):
        return WGT_LAYOUT_OC_MAJOR
    elem = 2 if bits == 16 else 1
    k_depth = cfg.kernel_h * cfg.kernel_w * cfg.in_c
    if k_depth == 0:
        return WGT_LAYOUT_OC_MAJOR
    one_oc = k_depth * elem
    max_wgt_buf = (profile.resolve_wgt_bytes(8)
                   if hasattr(profile, 'resolve_wgt_bytes') else profile.weight_buf_size)
    if one_oc > max_wgt_buf:
        raise ValueError(
            f"Dense K vector ({one_oc} bytes per output channel) exceeds "
            f"the {max_wgt_buf}-byte row weight buffer")
    return WGT_LAYOUT_K_MAJOR


def row_group_channels(cfg, profile, bits, wgt_bytes_override=None):
    """Widest power-of-two dense output group that fits active weight SRAM."""
    elem = 2 if bits == 16 else 1
    k_depth = cfg.kernel_h * cfg.kernel_w * cfg.in_c
    cap = wgt_bytes_override if wgt_bytes_override is not None else profile.weight_buf_size
    for channels in (64, 32, 16, 8, 4, 2, 1):
        if channels * k_depth * elem <= cap:
            return channels
    return 0


def compute_scale_zp_symmetric(vmin, vmax, bits=8):
    """Compute symmetric quantization scale (zp=0).
    INT8:  [-127, 127], scale = max_abs / 127
    INT16: [-32767, 32767], scale = max_abs / 32767
    """
    qmax = (1 << (bits - 1)) - 1  # 127 for 8-bit, 32767 for 16-bit
    max_abs = max(abs(vmin), abs(vmax))
    if max_abs < 1e-10:
        max_abs = 1e-10
    scale = max_abs / qmax
    return scale, 0


def compute_scale_zp_asymmetric(vmin, vmax, bits=8):
    """Compute asymmetric quantization scale and zero point.
    Range: [vmin, vmax] → [-128, 127] (int8) or [-32768, 32767] (int16)
    """
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    qrange = qmax - qmin  # 255 for 8-bit, 65535 for 16-bit
    if vmax - vmin < 1e-10:
        vmax = vmin + 1e-10
    scale = (vmax - vmin) / qrange
    zp = int(np.round(qmin - vmin / scale))
    zp = max(qmin, min(qmax, zp))
    return scale, zp


def compute_ms(eff_scale):
    """Compute 15-bit multiplier M and 6-bit shift S such that M / 2^S ≈ eff_scale.
    Used for Add dual-rescale and Concat per-branch requantize.
    """
    best_s, best_m = 0, max(1, int(np.round(eff_scale)))
    for s in range(64):  # S field is 6-bit, supports 0..63
        m = eff_scale * (2.0 ** s)
        if 1.0 <= m <= 32767.0:
            best_s = s
            best_m = int(np.round(m))
            if best_m >= 16384:
                break
    return max(1, min(32767, best_m)), best_s


def quantize_weight_perchannel(weight, out_axis=0, bits=8,
                               scale_in=None, scale_out=None, bias=None):
    """Per-channel symmetric weight quantization.
    Returns: weight_q (int8 or int16), scale_w (float per channel)
    """
    qmax = (1 << (bits - 1)) - 1  # 127 or 32767
    qmin = -qmax
    out_c = weight.shape[out_axis]
    scale_w = np.zeros(out_c, dtype=np.float64)
    dtype = np.int8 if bits == 8 else np.int16
    weight_q = np.zeros_like(weight, dtype=dtype)
    max_safe_bias_q = float(1 << 41)  # 4x headroom inside 44-bit signed accumulator

    for c in range(out_c):
        if out_axis == 0:
            w_ch = weight[c]
        else:
            raise ValueError("Unsupported out_axis")
        max_abs = float(np.abs(w_ch).max())
        if max_abs < 1e-10:
            max_abs = 1e-10
        sw = max_abs / qmax
        if (bias is not None and scale_in is not None and scale_in > 0.0
                and abs(float(bias[c])) > 0.0):
            min_sw_for_bias = abs(float(bias[c])) / (float(scale_in) * max_safe_bias_q)
            if sw < min_sw_for_bias:
                sw = min_sw_for_bias
        w_ch_q = np.round(w_ch / sw).astype(np.int32)
        w_ch_q = np.clip(w_ch_q, qmin, qmax).astype(dtype)
        if (np.all(w_ch_q == 0) and scale_in is not None and scale_in > 0.0
                and scale_out is not None and scale_out > 0.0):
            # Constant-bias / zero-weight channel: acc is identically 0, so map
            # scale_in * scale_w == scale_out (eff_scale = 1.0) to avoid S=63
            # shift underflow and 44-bit bias_q saturation.
            sw = float(scale_out) / float(scale_in)
        scale_w[c] = sw
        if out_axis == 0:
            weight_q[c] = w_ch_q

    return weight_q, scale_w


def compute_requant_params(scale_in, scale_w_perchannel, scale_out, bias_float=None):
    """Compute per-channel requantize parameters M, S, bias_q.

    The requantize equation:
        output_q = round(acc * (scale_in * scale_w[ch] / scale_out) ) + zp_out

    We represent scale_in * scale_w[ch] / scale_out as M[ch] * 2^(-S[ch]):
        M[ch] = round(effective_scale * 2^S)
        Choose S such that M fits in 15 bits (0 < M <= 32767)

    Bias quantization:
        bias_q = round(bias / (scale_in * scale_w[ch]))
        Stored as int64 to handle INT16 where scales are very small.
    """
    out_c = len(scale_w_perchannel)
    M_arr = np.zeros(out_c, dtype=np.int32)
    S_arr = np.zeros(out_c, dtype=np.int32)
    bias_q_arr = np.zeros(out_c, dtype=np.int64)

    for c in range(out_c):
        # Effective scale
        eff_scale = (scale_in * scale_w_perchannel[c]) / scale_out

        # Find S such that M = round(eff_scale * 2^S) fits in [1, 32767]
        # S is a 6-bit field (0..63). Search until M is in [16384, 32767] for
        # maximum precision, or until S reaches the hardware limit.
        best_s = 0
        best_m = max(1, int(np.round(eff_scale)))
        for s in range(64):  # S field is 6-bit, supports 0..63
            m = eff_scale * (2.0 ** s)  # use float pow to avoid int overflow
            if m >= 1.0 and m <= 32767.0:
                best_s = s
                best_m = int(np.round(m))
                # Try to get M as large as possible for precision
                if best_m >= 16384:  # good enough precision
                    break

        # Ensure M is in valid range
        best_m = max(1, min(32767, best_m))
        M_arr[c] = best_m
        S_arr[c] = best_s

        # Quantize bias: bias_q = round(bias / (scale_in * scale_w[ch]))
        if bias_float is not None:
            denom = scale_in * scale_w_perchannel[c]
            if not np.isfinite(denom) or denom <= 0.0:
                # quantize_weight_perchannel always supplies a positive scale;
                # only reject genuinely invalid values. INT16 scale products
                # are routinely below 1e-10 and still produce essential bias.
                bias_q_arr[c] = 0
            else:
                # Compute bias_q at full precision (stored as int64)
                bq_f64 = np.float64(bias_float[c]) / denom
                bias_q_arr[c] = int(np.round(bq_f64))
            # Clamp to the Phase-1 ACC_WIDTH=44 signed datapath.
            max_bias = (1 << 43) - 1
            if bias_q_arr[c] > max_bias:
                bias_q_arr[c] = max_bias
            elif bias_q_arr[c] < -max_bias - 1:
                bias_q_arr[c] = -max_bias - 1
        else:
            bias_q_arr[c] = 0

    return M_arr, S_arr, bias_q_arr


# ─── Graph Fusion ───

def fold_batchnorm(nodes, weights):
    """Fold BatchNormalization into preceding Conv/Gemm/MatMul weight/bias (float32 level).

    For each BN node immediately following a single-consumer Conv, Gemm, or
    constant-weight MatMul:
        w_new = w * (gamma / sqrt(var + eps))
        b_new = (b - mean) * (gamma / sqrt(var + eps)) + beta

    Modifies weights dict in-place, updates producer output name to the post-BN
    tensor (preserving calibrated post-BN activation ranges and graph outputs),
    and removes folded BN nodes from graph.
    """
    output_to_node = {}
    consumer_counts = {}
    for node in nodes:
        for inp in node.inputs:
            if inp:
                consumer_counts[inp] = consumer_counts.get(inp, 0) + 1
        for out in node.outputs:
            output_to_node[out] = node

    bn_nodes_to_remove = set()

    for node in nodes:
        if node.op_type != 'BatchNormalization':
            continue

        # BN inputs: [x, gamma, beta, mean, var]
        if len(node.inputs) < 5:
            continue

        bn_input = node.inputs[0]
        if consumer_counts.get(bn_input, 0) != 1:
            continue
        pred_node = output_to_node.get(bn_input)
        if pred_node is None or pred_node.op_type not in ('Conv', 'Gemm', 'MatMul'):
            continue
        if len(pred_node.inputs) < 2 or pred_node.inputs[1] not in weights:
            continue

        # Extract BN parameters from weights
        gamma = weights.get(node.inputs[1])
        beta = weights.get(node.inputs[2])
        mean = weights.get(node.inputs[3])
        var = weights.get(node.inputs[4])
        if gamma is None or beta is None or mean is None or var is None:
            continue

        eps = node.attrs.get('epsilon', 1e-5)

        # Compute fold factors
        inv_std = (gamma / np.sqrt(var + eps)).astype(np.float32).reshape(-1)
        C = inv_std.shape[0]
        weight_name = pred_node.inputs[1]
        w = weights[weight_name].astype(np.float32)

        if pred_node.op_type == 'Conv':
            if w.shape[0] != C:
                continue
            w_new = w * inv_std.reshape(C, *([1] * (w.ndim - 1)))
            alpha = 1.0
            beta_fc = 1.0
        elif pred_node.op_type == 'Gemm':
            if pred_node.attrs.get('transA', 0) != 0 or w.ndim != 2:
                continue
            alpha = float(pred_node.attrs.get('alpha', 1.0))
            beta_fc = float(pred_node.attrs.get('beta', 1.0))
            transB = pred_node.attrs.get('transB', 0)
            if transB:
                if w.shape[0] != C:
                    continue
                w_new = (w * alpha) * inv_std.reshape(C, 1)
            else:
                if w.shape[1] != C:
                    continue
                w_new = (w * alpha) * inv_std.reshape(1, C)
            pred_node.attrs['alpha'] = 1.0
            pred_node.attrs['beta'] = 1.0
        else:  # MatMul
            if w.ndim != 2 or w.shape[1] != C:
                continue
            w_new = w * inv_std.reshape(1, C)
            alpha = 1.0
            beta_fc = 1.0

        weights[weight_name] = w_new
        pred_node.weight = w_new

        # Fold into bias (create if absent, including on MatMul)
        if len(pred_node.inputs) > 2 and pred_node.inputs[2] in weights:
            bias_name = pred_node.inputs[2]
            b = weights[bias_name].astype(np.float32) * beta_fc
        else:
            b = np.zeros(C, dtype=np.float32)
            bias_name = weight_name + '_folded_bias'
            if len(pred_node.inputs) <= 2:
                pred_node.inputs.append(bias_name)
            else:
                pred_node.inputs[2] = bias_name

        b_new = ((b - mean.astype(np.float32)) * inv_std + beta.astype(np.float32)).astype(np.float32)
        weights[bias_name] = b_new
        pred_node.bias = b_new

        # Producer now directly emits the post-BN tensor name
        bn_output = node.outputs[0]
        pred_node.outputs[0] = bn_output
        if node.output_shape:
            pred_node.output_shape = node.output_shape
        output_to_node[bn_output] = pred_node
        bn_nodes_to_remove.add(id(node))

    if not bn_nodes_to_remove:
        return nodes

    # Remove folded BN nodes; raise if an unfoldable standalone BN remains
    filtered = [n for n in nodes if id(n) not in bn_nodes_to_remove]
    leftover_bn = [n.name or n.outputs[0] for n in filtered if n.op_type == 'BatchNormalization']
    if leftover_bn:
        raise ValueError(f"Unfolded standalone BatchNormalization node(s): {leftover_bn}")
    print(f"  Folded {len(bn_nodes_to_remove)} BatchNorm node(s) into Conv/FC")
    return filtered


def fold_mean_std(nodes, weights, graph_input_name, mean, std):
    """Fold input mean/std normalization into the first Conv layer.

    After folding, the model produces correct output when fed x_current = (pixel-127.5)/255
    instead of requiring x_norm = (pixel/255 - mean) / std.

    Math:
        x_norm[c] = (x_current[c] + 0.5 - mean[c]) / std[c]
                   = x_current[c] / std[c] + offset[c]
        where offset[c] = (0.5 - mean[c]) / std[c]

        W_new[oc, c, :, :] = W[oc, c, :, :] / std[c]
        b_new[oc] = b[oc] + sum_c(sum_hw(W[oc, c, :, :]) * offset[c])

    Modifies weights dict in-place.
    """
    mean = np.array(mean, dtype=np.float32)
    std = np.array(std, dtype=np.float32)

    # Find first Conv node that takes graph input
    first_conv = None
    for node in nodes:
        if node.op_type == 'Conv' and node.inputs[0] == graph_input_name:
            first_conv = node
            break

    if first_conv is None:
        print("  WARNING: No Conv node directly consuming graph input — skipping fold")
        return nodes

    # A spatially constant offset can be folded into one bias only when every
    # output position sees the complete kernel. With implicit zero padding,
    # border positions see fewer input samples, so a single bias correction is
    # mathematically insufficient (and silently changes edge activations).
    pads = first_conv.attrs.get('pads', [0, 0, 0, 0])
    offset_c = (0.5 - mean) / std
    if any(int(p) != 0 for p in pads) and np.any(np.abs(offset_c) > 1e-12):
        raise ValueError(
            "Cannot fold mean/std with a non-zero input offset into a padded "
            "first Conv: border correction is position-dependent. Preprocess "
            "the input explicitly or use mean=0.5."
        )

    # Get weight
    weight_name = first_conv.inputs[1]
    W = weights[weight_name]  # [OC, IC, KH, KW]
    OC, IC = W.shape[0], W.shape[1]

    # Compute per-channel scale and offset
    scale_c = 1.0 / std  # [IC]
    offset_c = (0.5 - mean) / std  # [IC]

    # Transform weight: W_new[oc, c, :, :] = W[oc, c, :, :] / std[c]
    W_new = W * scale_c.reshape(1, IC, 1, 1)

    # Transform bias: b_new[oc] = b[oc] + sum_c(sum_hw(W[oc,c,:,:]) * offset[c])
    # sum_hw(W[oc,c,:,:]) has shape [OC, IC]
    W_sum_hw = W.sum(axis=(2, 3))  # [OC, IC]
    bias_correction = (W_sum_hw * offset_c.reshape(1, IC)).sum(axis=1)  # [OC]

    # Get or create bias
    if len(first_conv.inputs) > 2 and first_conv.inputs[2] in weights:
        bias_name = first_conv.inputs[2]
        b = weights[bias_name]
    else:
        b = np.zeros(OC, dtype=np.float32)
        bias_name = weight_name + '_mean_std_bias'
        if len(first_conv.inputs) <= 2:
            first_conv.inputs.append(bias_name)
        else:
            first_conv.inputs[2] = bias_name

    b_new = b + bias_correction

    # Update weights dict and node
    weights[weight_name] = W_new
    weights[bias_name] = b_new
    first_conv.weight = W_new
    first_conv.bias = b_new

    print(f"  Folded mean={mean.tolist()} std={std.tolist()} into first Conv ({weight_name})")
    print(f"    Weight scale range: [{scale_c.min():.4f}, {scale_c.max():.4f}]")
    print(f"    Bias correction range: [{bias_correction.min():.6f}, {bias_correction.max():.6f}]")
    return nodes


def fuse_graph(nodes, weights):
    """Fuse Relu/Clip into preceding Conv/Add nodes, skip shape-only ops.

    Returns:
        fused: list of fused operation descriptors
            {type: 'conv'/'dw'/'add'/'pool'/'fc', node: OnnxNode, relu: bool, relu6: bool, ...}
        passthrough_map: dict { output_tensor → input_tensor } for shape-only ops
            (Reshape, Flatten, Squeeze, Unsqueeze) — used to propagate quantization params
    """
    fused = []
    output_to_op = {}  # tensor_name → index in fused list

    skip_outputs = set()  # outputs that are consumed by fused relu/clip

    # Build passthrough map: shape-only ops redirect output → input
    # (these ops don't change values, just tensor shape)
    passthrough_map = {}  # output_name → input_name (the data source)
    for node in nodes:
        if node.op_type in ('Reshape', 'Flatten', 'Squeeze', 'Unsqueeze'):
            passthrough_map[node.outputs[0]] = node.inputs[0]

    # Resolve transitive passthrough (e.g. Reshape → Flatten chain)
    def resolve_passthrough(tensor_name):
        """Trace through passthrough ops to find the original data tensor."""
        visited = set()
        while tensor_name in passthrough_map and tensor_name not in visited:
            visited.add(tensor_name)
            tensor_name = passthrough_map[tensor_name]
        return tensor_name

    # First pass: mark relu/clip nodes that can be fused
    relu_inputs = {}   # input_tensor → output_tensor (for Relu)
    relu6_inputs = {}  # input_tensor → output_tensor (for Clip(0,6) aka ReLU6)
    for node in nodes:
        if node.op_type == 'Relu':
            relu_inputs[node.inputs[0]] = node.outputs[0]
        elif node.op_type == 'Clip':
            # Detect Clip(min=0, max=6) as ReLU6
            # ONNX opset 11+: inputs = [input, min, max]
            # ONNX opset 6:  attributes min/max
            clip_min, clip_max = None, None
            if len(node.inputs) >= 3:
                # opset 11+: min/max are constant inputs
                min_name = node.inputs[1] if len(node.inputs) > 1 else ''
                max_name = node.inputs[2] if len(node.inputs) > 2 else ''
                if min_name and min_name in weights:
                    clip_min = float(weights[min_name].flatten()[0])
                elif min_name == '':
                    clip_min = None  # unbounded
                if max_name and max_name in weights:
                    clip_max = float(weights[max_name].flatten()[0])
                elif max_name == '':
                    clip_max = None  # unbounded
            else:
                # opset 6: attributes
                clip_min = node.attrs.get('min', None)
                clip_max = node.attrs.get('max', None)

            if clip_min is not None and clip_min == 0.0 and clip_max is not None and clip_max == 6.0:
                # ReLU6
                relu6_inputs[node.inputs[0]] = node.outputs[0]
            elif clip_min is not None and clip_min == 0.0 and clip_max is None:
                # Just ReLU
                relu_inputs[node.inputs[0]] = node.outputs[0]
            else:
                raise ValueError(
                    f"Unsupported Clip bounds in node {node.name or node.outputs[0]}: "
                    f"min={clip_min}, max={clip_max}; only ReLU and Clip(0, 6) "
                    "are supported"
                )

    # Second pass: build fused ops
    for node in nodes:
        if node.op_type in ('Relu', 'Clip'):
            continue  # handled by fusion
        if node.op_type in ('Constant', 'Reshape', 'Flatten', 'Squeeze',
                            'Unsqueeze', 'BatchNormalization'):
            continue  # skip shape-only / utility ops (BN should already be folded)

        if node.op_type == 'Conv':
            group = node.attrs.get('group', 1)
            is_dw = (group > 1 and node.weight is not None and
                     group == node.weight.shape[0] and
                     node.weight.shape[1] == 1)
            if group != 1 and not is_dw:
                raise ValueError(
                    f"Unsupported grouped Conv in node {node.name or node.outputs[0]}: "
                    f"group={group}, weight_shape={getattr(node.weight, 'shape', None)}; "
                    "only dense and depthwise Conv are supported"
                )
            out_tensor = node.outputs[0]
            op = {
                'type': 'dw' if is_dw else 'conv',
                'node': node,
                'relu': out_tensor in relu_inputs,
                'relu6': out_tensor in relu6_inputs,
                'relu_output': relu_inputs.get(out_tensor) or relu6_inputs.get(out_tensor),
            }
            fused.append(op)

        elif node.op_type == 'Add':
            out_tensor = node.outputs[0]
            op = {
                'type': 'add',
                'node': node,
                'relu': out_tensor in relu_inputs,
                'relu6': out_tensor in relu6_inputs,
                'relu_output': relu_inputs.get(out_tensor) or relu6_inputs.get(out_tensor),
            }
            fused.append(op)

        elif node.op_type in ('MaxPool', 'AveragePool', 'GlobalAveragePool', 'ReduceMean'):
            out_tensor = node.outputs[0]
            op = {
                'type': 'pool',
                'node': node,
                'relu': out_tensor in relu_inputs,
                'relu6': out_tensor in relu6_inputs,
                'relu_output': relu_inputs.get(out_tensor) or relu6_inputs.get(out_tensor),
            }
            fused.append(op)

        elif node.op_type in ('Gemm', 'MatMul'):
            out_tensor = node.outputs[0]
            op = {
                'type': 'fc',
                'node': node,
                'relu': out_tensor in relu_inputs,
                'relu6': out_tensor in relu6_inputs,
                'relu_output': relu_inputs.get(out_tensor) or relu6_inputs.get(out_tensor),
            }
            fused.append(op)

        elif node.op_type == 'Concat':
            out_tensor = node.outputs[0]
            op = {
                'type': 'concat',
                'node': node,
                'relu': out_tensor in relu_inputs,
                'relu6': out_tensor in relu6_inputs,
                'relu_output': relu_inputs.get(out_tensor) or relu6_inputs.get(out_tensor),
            }
            fused.append(op)

        elif node.op_type in ('Resize', 'Upsample'):
            out_tensor = node.outputs[0]
            op = {
                'type': 'resize',
                'node': node,
                'relu': out_tensor in relu_inputs,
                'relu6': out_tensor in relu6_inputs,
                'relu_output': relu_inputs.get(out_tensor) or relu6_inputs.get(out_tensor),
            }
            fused.append(op)

        else:
            raise ValueError(
                f"Unsupported ONNX operator {node.op_type!r} in node "
                f"{node.name or node.outputs[0]}; refusing to generate a "
                "semantically incomplete model"
            )

    return fused, passthrough_map


# ─── Main Conversion ───

def convert_model(model_path, calib_dir, input_path, output_path,
                  input_format='int8-nchw', num_calib=50, bits=8,
                  mean=None, std=None, profile=None, no_fuse=False,
                  ptq_method='default'):
    """Full conversion pipeline: ONNX float32 → NPU1 quantized.

    Args:
        mean, std: Per-channel normalization params (list of 3 floats).
                   If provided, the normalization (pixel/255 - mean)/std is folded
                   into the first Conv layer weights. Default: no fold (uses [-0.5, 0.5]).
        profile: HWConfig instance for tiling/fusion constraints.
        no_fuse: If True, skip super-layer fusion (no FUSE_START/MID/END bits);
                 every layer runs independently with its own tiling + DDR round-trip.
        ptq_method: 'default' (INT8 percentile / INT16 minmax),
                    'mse' (MSE activation clip),
                    'admm' (ADMM per-channel weights),
                    'mse_admm' (both).
    """
    if profile is None:
        profile = DEFAULT_HW
    ptq_method = (ptq_method or 'default').lower()
    if ptq_method not in ('default', 'mse', 'admm', 'mse_admm'):
        raise ValueError(f"unknown ptq_method={ptq_method!r}")

    # 1. Parse graph
    print(f"=== Parsing ONNX model (INT{bits} mode) ===")
    norm_model, nodes, input_name, input_shape, output_names, all_weights, stripped_heads = \
        _parse_onnx_graph_ext(model_path)
    output_name = output_names[0]
    print(f"  Input: {input_name} {input_shape}")
    print(f"  Output(s): {output_names}")
    print(f"  Nodes: {len(nodes)}")

    # 2. Calibrate (with correct mean/std preprocessing to get accurate activation ranges)
    print("\n=== Running PTQ Calibration ===")
    act_ranges, act_percentiles, act_samples = calibrate_model(
        model_path, calib_dir, input_shape, num_calib, mean=mean, std=std,
        normalized_model=norm_model)

    # 2.5. Fold BatchNorm into Conv (graph optimization, float32 level)
    print("\n=== Folding BatchNorm ===")
    nodes = fold_batchnorm(nodes, all_weights)

    # 2.6. Fold input mean/std normalization into first Conv
    if mean is not None and std is not None:
        print("\n=== Folding input normalization (mean/std) ===")
        nodes = fold_mean_std(nodes, all_weights, input_name, mean, std)
        # After fold, model expects x_current = (pixel-127.5)/255 ∈ [-0.5, 0.5]
        # Override input range to match post-fold expectation
        act_ranges[input_name] = (-0.5, 0.5)
        act_percentiles[input_name] = (-0.5, 0.5)

    # 3. Fuse graph
    print("\n=== Fusing graph ===")
    fused_ops, passthrough_map = fuse_graph(nodes, all_weights)

    # Helper: resolve passthrough tensors (Reshape/Flatten/Squeeze don't change data)
    def resolve_passthrough(tensor_name):
        visited = set()
        while tensor_name in passthrough_map and tensor_name not in visited:
            visited.add(tensor_name)
            tensor_name = passthrough_map[tensor_name]
        return tensor_name

    print(f"  Fused ops: {len(fused_ops)}")
    if passthrough_map:
        print(f"  Passthrough (shape-only) ops: {len(passthrough_map)}")
    for i, op in enumerate(fused_ops):
        act_str = '+ReLU6' if op.get('relu6') else ('+ReLU' if op['relu'] else '')
        if op['type'] in ('conv', 'dw'):
            n = op['node']
            ks = n.attrs.get('kernel_shape') or (list(n.weight.shape[2:]) if n.weight is not None else [1, 1])
            print(f"    [{i:2d}] {op['type'].upper():4s} {ks} {n.input_shape} → {n.output_shape} {act_str}")
        elif op['type'] == 'pool':
            n = op['node']
            print(f"    [{i:2d}] POOL {n.op_type} {n.input_shape} → {n.output_shape} {act_str}")
        elif op['type'] == 'fc':
            n = op['node']
            print(f"    [{i:2d}] FC   {n.op_type} {n.input_shape} → {n.output_shape} {act_str}")
        elif op['type'] == 'concat':
            n = op['node']
            n_inputs = len([inp for inp in n.inputs if inp not in all_weights])
            print(f"    [{i:2d}] CAT  {n_inputs} inputs → {n.output_shape} {act_str}")
        elif op['type'] == 'resize':
            n = op['node']
            print(f"    [{i:2d}] RSZ  {n.op_type} {n.input_shape} → {n.output_shape} {act_str}")
        else:
            n = op['node']
            print(f"    [{i:2d}] ADD  {n.input_shape} {act_str}")

    # 4. Quantize each layer
    print(f"\n=== Quantizing layers (INT{bits} per-channel, ptq={ptq_method}) ===")
    npu_layers = []
    weight_blobs = []

    qmin = -(1 << (bits - 1))      # -128 or -32768
    qmax = (1 << (bits - 1)) - 1   # 127 or 32767

    # Map: tensor_name → quantization params (scale, zp)
    tensor_quant = {}
    # Several identical Relu nodes may consume one tensor. Fusion keeps one,
    # so every duplicate output must still resolve to that fused layer.
    relu_aliases = {}
    for node in nodes:
        if node.op_type == 'Relu' and node.inputs and node.outputs:
            relu_aliases.setdefault(node.inputs[0], []).append(node.outputs[0])

    class LayerIndex(dict):
        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            for source in {key, resolve_passthrough(key)}:
                for alias in relu_aliases.get(source, []):
                    if alias not in self:
                        super().__setitem__(alias, value)

    tensor_to_layer_idx = LayerIndex()

    def compute_input_src(input_tensor_name):
        """Determine input_src for a layer given its primary input tensor name.
        Returns -1 if input comes from immediately previous layer, else the source layer index."""
        prev_idx = len(npu_layers) - 1  # index that will be "previous layer" for the next layer
        resolved = resolve_passthrough(input_tensor_name)
        src_idx = tensor_to_layer_idx.get(input_tensor_name,
                    tensor_to_layer_idx.get(resolved, -1))
        if src_idx < 0 or src_idx == prev_idx:
            return -1  # default: read from previous layer (or graph input)
        return src_idx

    def get_tensor_quant(tensor_name):
        """Look up quantization params, resolving passthrough ops."""
        if tensor_name in tensor_quant:
            return tensor_quant[tensor_name]
        resolved = resolve_passthrough(tensor_name)
        if resolved in tensor_quant:
            # Cache for future lookups
            tensor_quant[tensor_name] = tensor_quant[resolved]
            return tensor_quant[tensor_name]
        return None

    # Helper: get calibrated range
    def get_range(tensor_name, is_relu_output=False):
        """Get calibration range.
        
        For INT8: use 99.9th percentile (more robust to outliers, since INT8
        has coarse step size where clipping a few outliers hurts less than
        widening the range for all values).
        
        For INT16: use full min/max (INT16 has fine step size, so widening
        the range costs very little precision, but clipping hurts significantly
        because the clipping error dominates the tiny quantization noise).
        """
        # Resolve passthrough (Reshape/Flatten output → original data tensor)
        resolved = resolve_passthrough(tensor_name)
        use_mse = (ptq_method in ('mse', 'mse_admm') and bits < 16
                   and resolved != input_name and tensor_name != input_name)
        if use_mse:
            samp = act_samples.get(resolved)
            if samp is None:
                samp = act_samples.get(tensor_name)
            if samp is not None and samp.size > 32:
                return mse_clip_range(samp, bits=bits, is_relu=is_relu_output)
        if bits >= 16:
            # INT16: use full min/max range to avoid clipping
            r = act_ranges.get(resolved) or act_ranges.get(tensor_name)
            if r is None:
                r = act_percentiles.get(resolved) or act_percentiles.get(tensor_name, (-1.0, 1.0))
        else:
            # INT8: use percentile for robustness
            r = act_percentiles.get(resolved) or act_percentiles.get(tensor_name)
            if r is None:
                r = act_ranges.get(resolved) or act_ranges.get(tensor_name, (-1.0, 1.0))
        vmin, vmax = r
        if is_relu_output:
            vmin = 0.0  # ReLU outputs are non-negative
        return vmin, vmax

    # Input quantization
    in_min, in_max = get_range(input_name)
    in_scale, in_zp = compute_scale_zp_symmetric(in_min, in_max, bits)
    tensor_quant[input_name] = (in_scale, in_zp)
    print(f"  Input scale={in_scale:.8f}, zp={in_zp}")

    def quantize_w(weight, scale_in=None, scale_out=None, bias=None):
        if ptq_method in ('admm', 'mse_admm') and bits < 16:
            wq, sw = admm_quantize_weight_perchannel(weight, out_axis=0, bits=bits)
            if (scale_in is not None and scale_in > 0.0
                    and scale_out is not None and scale_out > 0.0):
                for c in range(weight.shape[0]):
                    if np.all(wq[c] == 0):
                        sw[c] = float(scale_out) / float(scale_in)
            return wq, sw
        return quantize_weight_perchannel(
            weight, out_axis=0, bits=bits,
            scale_in=scale_in, scale_out=scale_out, bias=bias)

    for i, op in enumerate(fused_ops):
        node = op['node']
        # Determine the effective output tensor name (after relu/clip fusion)
        has_act = op['relu'] or op.get('relu6', False)
        if has_act and op['relu_output']:
            eff_output = op['relu_output']
        else:
            eff_output = node.outputs[0]

        if op['type'] in ('conv', 'dw'):
            # Get input scale
            input_tensor = node.inputs[0]
            if get_tensor_quant(input_tensor) is None:
                r = get_range(input_tensor)
                s, z = compute_scale_zp_symmetric(r[0], r[1], bits)
                tensor_quant[input_tensor] = (s, z)
            scale_in, zp_in = tensor_quant[input_tensor]

            # Determine output scale from activation ranges
            out_range = get_range(eff_output, is_relu_output=has_act)
            scale_out, zp_out = compute_scale_zp_symmetric(out_range[0], out_range[1], bits)
            tensor_quant[eff_output] = (scale_out, zp_out)

            # Quantize weights per-channel (with bias headroom protection)
            weight = node.weight
            bias = node.bias
            weight_q, scale_w = quantize_w(weight, scale_in, scale_out, bias)

            # Compute requantize params
            M_arr, S_arr, bias_q_arr = compute_requant_params(
                scale_in, scale_w, scale_out, bias)

            # Build NPU LayerConfig
            _, _, ih, iw = node.input_shape if node.input_shape else [1, 1, 1, 1]
            _, oc, oh, ow = node.output_shape if node.output_shape else [1, 1, 1, 1]
            ic = weight.shape[1] if op['type'] == 'conv' else weight.shape[0]  # DW: groups=ic
            if op['type'] == 'dw':
                ic = weight.shape[0]

            ks = node.attrs.get('kernel_shape') or list(weight.shape[2:])
            strides = node.attrs.get('strides', [1, 1])
            pads = node.attrs.get('pads', [0, 0, 0, 0])
            dilations = node.attrs.get('dilations', [1, 1])
            if (len(dilations) != 2 or dilations[0] < 1 or dilations[1] < 1
                    or dilations[0] > 255 or dilations[1] > 255):
                raise ValueError(
                    f"Unsupported Conv dilation {dilations} in {node.name}"
                )

            cfg = LayerConfig(
                op_type=OP_DW_CONV if op['type'] == 'dw' else OP_CONV2D,
                data_type=1 if bits == 16 else 0,
                in_h=ih, in_w=iw, in_c=ic,
                out_h=oh, out_w=ow, out_c=oc,
                kernel_h=ks[0], kernel_w=ks[1],
                stride_h=strides[0], stride_w=strides[1],
                dilation_h=dilations[0], dilation_w=dilations[1],
                pad_top=pads[0], pad_bottom=pads[2],
                pad_left=pads[1], pad_right=pads[3],
                post_ctrl=POST_BIAS_EN | PPU_MODE_CONV_REQ,
                clamp_min=qmin, clamp_max=qmax,
                in_zp=int(zp_in),
            )
            cfg.wgt_layout = pick_wgt_layout(cfg, profile, bits)
            if bits == 16:
                cfg.post_ctrl |= POST_INT16_OUT
            if op.get('relu6'):
                cfg.post_ctrl |= POST_RELU6_EN
                # ReLU6: clamp_max = min(qmax, round(6.0 / scale_out))
                relu6_qmax = int(np.round(6.0 / scale_out))
                cfg.clamp_max = min(qmax, relu6_qmax)
            elif op['relu']:
                cfg.post_ctrl |= POST_RELU_EN
            if zp_out != 0:
                cfg.post_ctrl |= POST_ZP_EN

            # Per-channel params
            ch_params = []
            for c in range(oc):
                ch_params.append(PerChannelParam(
                    M=int(M_arr[c]),
                    S=int(S_arr[c]),
                    zp=int(zp_out),
                    bias_q=int(bias_q_arr[c]),
                ))
            cfg.ch_params = ch_params

            # Determine input source layer
            cfg.input_src = compute_input_src(input_tensor)
            if cfg.input_src >= 0:
                print(f"    ** Conv[{len(npu_layers)}] input_src=L{cfg.input_src} "
                      f"(non-sequential input)")

            npu_layers.append(cfg)
            # Track this layer's output tensor
            tensor_to_layer_idx[eff_output] = len(npu_layers) - 1
            # Also map the raw conv output (before relu) to same layer
            tensor_to_layer_idx[node.outputs[0]] = len(npu_layers) - 1

            # Weight blob
            if op['type'] == 'dw':
                # DW weight: ONNX [C,1,KH,KW] → NPU [C,KH,KW]
                w_npu = weight_q.reshape(oc, ks[0], ks[1])
                weight_blobs.append(dw_weights_to_blob(w_npu, cfg.wgt_layout))
            else:
                # Conv weight: ONNX [OC,IC,KH,KW] → NPU [OC,KH,KW,IC]
                w_npu = weight_q.transpose(0, 2, 3, 1)
                lanes = (max(1, row_group_channels(cfg, profile, bits))
                         if cfg.wgt_layout == WGT_LAYOUT_K_MAJOR else MAC_LANES)
                weight_blobs.append(
                    conv_weights_to_blob(w_npu, cfg.wgt_layout, lanes=lanes))

        elif op['type'] == 'add':
            # Add node: both inputs should already be quantized
            input_a_name = node.inputs[0]
            input_b_name = node.inputs[1]

            # Get scales for both inputs
            if get_tensor_quant(input_a_name) is None:
                r = get_range(input_a_name)
                tensor_quant[input_a_name] = compute_scale_zp_symmetric(r[0], r[1], bits)
            if get_tensor_quant(input_b_name) is None:
                r = get_range(input_b_name)
                tensor_quant[input_b_name] = compute_scale_zp_symmetric(r[0], r[1], bits)

            scale_a, _ = tensor_quant[input_a_name]
            scale_b, _ = tensor_quant[input_b_name]

            # Output scale
            out_range = get_range(eff_output, is_relu_output=has_act)
            scale_out, zp_out = compute_scale_zp_symmetric(out_range[0], out_range[1], bits)
            tensor_quant[eff_output] = (scale_out, zp_out)

            # Compute M_A, S_A, M_B, S_B
            eff_a = scale_a / scale_out
            eff_b = scale_b / scale_out
            M_A, S_A = compute_ms(eff_a)
            M_B, S_B = compute_ms(eff_b)

            _, _, ih, iw = node.input_shape if node.input_shape else [1, 1, 1, 1]
            ic = node.input_shape[1] if node.input_shape else 1
            _, oc, oh, ow = node.output_shape if node.output_shape else [1, 1, 1, 1]

            cfg = LayerConfig(
                op_type=OP_ELTWISE_ADD,
                data_type=1 if bits == 16 else 0,
                in_h=ih, in_w=iw, in_c=ic,
                out_h=oh, out_w=ow, out_c=oc,
                post_ctrl=PPU_MODE_ADD,
                clamp_min=qmin, clamp_max=qmax,
            )
            if bits == 16:
                cfg.post_ctrl |= POST_INT16_OUT
            if op.get('relu6'):
                cfg.post_ctrl |= POST_RELU6_EN
                relu6_qmax = int(np.round(6.0 / scale_out))
                cfg.clamp_max = min(qmax, relu6_qmax)
            elif op['relu']:
                cfg.post_ctrl |= POST_RELU_EN

            cfg.add_params = AddParam(M_A=M_A, S_A=S_A, M_B=M_B, S_B=S_B)

            # Determine residual source:
            # In the sequential execution model, current tensor = input_a (latest output).
            # input_b = the residual/shortcut from an earlier layer.
            # The "current" flowing into Add is input_a (the one just produced by previous layer).
            # input_b is the skip connection from an older layer.
            # We need to figure out which is which:
            #   - input_a_name is one of the Add's inputs
            #   - input_b_name is the other
            # The "current" tensor is the output of the immediately preceding fused layer.
            prev_layer_idx = len(npu_layers) - 1
            prev_output_tensors = set()
            # Identify which input comes from the immediately previous layer (= "current")
            # and which comes from an earlier skip layer (= "residual_src")
            idx_a = tensor_to_layer_idx.get(input_a_name,
                    tensor_to_layer_idx.get(resolve_passthrough(input_a_name), -1))
            idx_b = tensor_to_layer_idx.get(input_b_name,
                    tensor_to_layer_idx.get(resolve_passthrough(input_b_name), -1))

            if idx_a == prev_layer_idx:
                # input_a is current, input_b is residual
                cfg.residual_src = idx_b
            elif idx_b == prev_layer_idx:
                # input_b is current, input_a is residual
                # Swap M_A/S_A and M_B/S_B since A=current, B=residual in PPU
                cfg.add_params = AddParam(M_A=M_B, S_A=S_B, M_B=M_A, S_B=S_A)
                cfg.residual_src = idx_a
            else:
                # Fallback: pick the one with higher index as "current"
                if idx_a > idx_b:
                    cfg.residual_src = idx_b
                    cfg.input_src = idx_a
                else:
                    cfg.add_params = AddParam(M_A=M_B, S_A=S_B, M_B=M_A, S_B=S_A)
                    cfg.residual_src = idx_a
                    cfg.input_src = idx_b

            print(f"    Add[{len(npu_layers)}]: input_a=L{idx_a}, input_b=L{idx_b}, "
                  f"residual_src=L{cfg.residual_src}")

            npu_layers.append(cfg)
            tensor_to_layer_idx[eff_output] = len(npu_layers) - 1
            tensor_to_layer_idx[node.outputs[0]] = len(npu_layers) - 1

        elif op['type'] == 'pool':
            # Pooling: no weight, passthrough quantization
            input_tensor = node.inputs[0]
            if get_tensor_quant(input_tensor) is None:
                r = get_range(input_tensor)
                s, z = compute_scale_zp_symmetric(r[0], r[1], bits)
                tensor_quant[input_tensor] = (s, z)
            scale_in, zp_in = tensor_quant[input_tensor]

            # Pool output inherits input scale (values stay in same domain)
            tensor_quant[eff_output] = (scale_in, zp_in)

            # Dimensions
            _, _, ih, iw = node.input_shape if node.input_shape else [1, 1, 1, 1]
            ic = node.input_shape[1] if node.input_shape else 1
            _, oc, oh, ow = node.output_shape if node.output_shape else [1, 1, 1, 1]

            # Parse pooling attributes
            is_global = (node.op_type in ('GlobalAveragePool', 'ReduceMean'))
            pool_mode = 0 if node.op_type == 'MaxPool' else 1  # 0=Max, 1=Avg

            if is_global:
                kernel_shape = [ih, iw]
                pool_strides = [ih, iw]
                pads = [0, 0, 0, 0]
            else:
                kernel_shape = node.attrs.get('kernel_shape', [2, 2])
                pool_strides = node.attrs.get('strides', [2, 2])
                pads = node.attrs.get('pads', [0, 0, 0, 0])

            # Offline AvgPool -> SumPool folding: when AvgPool has zero padding,
            # fold 1/(pool_h * pool_w) directly into PPU requantize (M, S) so hardware
            # skips the 64-cycle serial S_POOL_VEC_DIV stage completely!
            fold_sumpool = (pool_mode == 1) and all(int(p) == 0 for p in pads)
            if fold_sumpool:
                pool_mode = 2  # SumPool

            post_ctrl = PPU_MODE_CONV_REQ if fold_sumpool else PPU_MODE_PASSTHROUGH
            if bits == 16:
                post_ctrl |= POST_INT16_OUT
            if op.get('relu6'):
                post_ctrl |= POST_RELU6_EN
                if not fold_sumpool:
                    post_ctrl = (post_ctrl & ~0x03) | PPU_MODE_RELU_ONLY
            elif op['relu']:
                post_ctrl |= POST_RELU_EN
                if not fold_sumpool:
                    post_ctrl = (post_ctrl & ~0x03) | PPU_MODE_RELU_ONLY

            cfg = LayerConfig(
                op_type=OP_POOLING,
                data_type=1 if bits == 16 else 0,
                in_h=ih, in_w=iw, in_c=ic,
                out_h=oh, out_w=ow, out_c=oc,
                pool_mode=pool_mode,
                pool_h=kernel_shape[0], pool_w=kernel_shape[1],
                pool_stride_h=pool_strides[0], pool_stride_w=pool_strides[1],
                global_pool=1 if is_global else 0,
                pad_top=pads[0], pad_bottom=pads[2] if len(pads) > 2 else pads[0],
                pad_left=pads[1] if len(pads) > 1 else 0,
                pad_right=pads[3] if len(pads) > 3 else (pads[1] if len(pads) > 1 else 0),
                post_ctrl=post_ctrl,
                clamp_min=qmin, clamp_max=qmax,
            )

            if fold_sumpool:
                win_area = max(1, int(kernel_shape[0]) * int(kernel_shape[1]))
                m_arr, s_arr, _ = compute_requant_params(
                    1.0, np.full(oc, 1.0 / float(win_area)), 1.0
                )
                ch_params = [
                    PerChannelParam(M=int(m_arr[c]), S=int(s_arr[c]), zp=0, bias_q=0)
                    for c in range(oc)
                ]
            else:
                ch_params = [
                    PerChannelParam(M=1, S=0, zp=int(zp_in), bias_q=0)
                    for _ in range(oc)
                ]
            cfg.ch_params = ch_params
            cfg.wgt_layout = pick_wgt_layout(cfg, profile, bits)

            print(f"    Pool[{len(npu_layers)}]: {node.op_type} "
                  f"k={kernel_shape} s={pool_strides} "
                  f"{ih}x{iw}x{ic} → {oh}x{ow}x{oc}")

            # Determine input source layer
            cfg.input_src = compute_input_src(input_tensor)

            npu_layers.append(cfg)
            tensor_to_layer_idx[eff_output] = len(npu_layers) - 1
            tensor_to_layer_idx[node.outputs[0]] = len(npu_layers) - 1
            # No weight blob for pooling

        elif op['type'] == 'fc':
            # Fully-connected: Gemm or MatMul with constant weight
            # Gemm: Y = alpha * A * B + beta * C (typical: alpha=1, beta=1, transB=1)
            # Input may come through Flatten/Reshape — resolve passthrough
            input_tensor = node.inputs[0]
            if get_tensor_quant(input_tensor) is None:
                r = get_range(input_tensor)
                s, z = compute_scale_zp_symmetric(r[0], r[1], bits)
                tensor_quant[input_tensor] = (s, z)
            scale_in, zp_in = tensor_quant[input_tensor]

            # Get weight matrix
            weight_name = node.inputs[1]
            weight = all_weights.get(weight_name)
            if weight is None:
                print(f"  WARNING: FC weight '{weight_name}' not found, skipping")
                continue

            # Handle Gemm transB / MatMul B transpose to [out_c, in_c]
            # ONNX Gemm: Y = alpha * A * B' + beta * C
            #   transB=1: B stored as [out_c, in_c]
            #   transB=0: B stored as [in_c, out_c] -> transpose
            # ONNX MatMul: Y = A * B where B is always [in_c, out_c] -> transpose
            if node.op_type == 'Gemm':
                transB = node.attrs.get('transB', 0)
                if not transB:
                    weight = weight.T.copy()
            elif node.op_type == 'MatMul' and weight.ndim == 2:
                weight = weight.T.copy()

            out_c, in_c = weight.shape[0], weight.shape[1]

            # Reorder FC weight columns from NCHW to NHWC layout
            # csim stores activation tensors in NHWC order, but ONNX Flatten produces
            # NCHW order. We need to permute the weight's input dimension accordingly.
            # Only needed when FC input comes from a spatial tensor (H>1 or W>1).
            fc_input_tensor = resolve_passthrough(node.inputs[0])
            # Find the 4D shape of the tensor before flatten/reshape
            fc_in_4d = None
            for n in nodes:
                if n.outputs and n.outputs[0] == fc_input_tensor and n.output_shape:
                    fc_in_4d = n.output_shape
                    break
            if fc_in_4d is None:
                # Try node.input_shape (for Gemm directly on graph input)
                fc_in_4d = node.input_shape

            if fc_in_4d is not None and len(fc_in_4d) == 4:
                _, fc_c, fc_h, fc_w = fc_in_4d
                if fc_h > 1 or fc_w > 1:
                    # Need to reorder: NCHW flatten order → NHWC flatten order
                    # NCHW index: c*H*W + h*W + w
                    # NHWC index: h*W*C + w*C + c
                    assert in_c == fc_c * fc_h * fc_w, \
                        f"FC in_c={in_c} != {fc_c}*{fc_h}*{fc_w}={fc_c*fc_h*fc_w}"
                    # Build permutation: for each NHWC position, find NCHW source
                    perm = np.zeros(in_c, dtype=np.int32)
                    for c in range(fc_c):
                        for h in range(fc_h):
                            for w in range(fc_w):
                                nchw_idx = c * fc_h * fc_w + h * fc_w + w
                                nhwc_idx = h * fc_w * fc_c + w * fc_c + c
                                perm[nhwc_idx] = nchw_idx
                    weight = weight[:, perm]

            # Get bias (Gemm input[2] or None)
            bias = None
            if len(node.inputs) > 2 and node.inputs[2] in all_weights:
                bias = all_weights[node.inputs[2]]

            # Output scale
            out_range = get_range(eff_output, is_relu_output=has_act)
            scale_out, zp_out = compute_scale_zp_symmetric(out_range[0], out_range[1], bits)
            tensor_quant[eff_output] = (scale_out, zp_out)

            # Quantize weight per-channel (with bias headroom protection)
            weight_q, scale_w = quantize_w(
                weight.reshape(out_c, 1, 1, in_c), scale_in, scale_out, bias)
            weight_q = weight_q.reshape(out_c, in_c)

            # Compute requantize params
            M_arr, S_arr, bias_q_arr = compute_requant_params(
                scale_in, scale_w, scale_out, bias)

            # Build LayerConfig for FC
            # csim FC expects: in_h=1, in_w=1, in_c=features, out_h=1, out_w=1, out_c=outputs
            cfg = LayerConfig(
                op_type=OP_FC,
                data_type=1 if bits == 16 else 0,
                in_h=1, in_w=1, in_c=in_c,
                out_h=1, out_w=1, out_c=out_c,
                post_ctrl=POST_BIAS_EN | PPU_MODE_CONV_REQ,
                clamp_min=qmin, clamp_max=qmax,
                in_zp=int(zp_in),
            )
            cfg.wgt_layout = pick_wgt_layout(cfg, profile, bits)
            if bits == 16:
                cfg.post_ctrl |= POST_INT16_OUT
            if op.get('relu6'):
                cfg.post_ctrl |= POST_RELU6_EN
                relu6_qmax = int(np.round(6.0 / scale_out))
                cfg.clamp_max = min(qmax, relu6_qmax)
            elif op['relu']:
                cfg.post_ctrl |= POST_RELU_EN
            if zp_out != 0:
                cfg.post_ctrl |= POST_ZP_EN

            # Per-channel params
            ch_params = []
            for c in range(out_c):
                ch_params.append(PerChannelParam(
                    M=int(M_arr[c]),
                    S=int(S_arr[c]),
                    zp=int(zp_out),
                    bias_q=int(bias_q_arr[c]),
                ))
            cfg.ch_params = ch_params

            # Determine input source layer
            cfg.input_src = compute_input_src(input_tensor)

            npu_layers.append(cfg)
            tensor_to_layer_idx[eff_output] = len(npu_layers) - 1
            tensor_to_layer_idx[node.outputs[0]] = len(npu_layers) - 1

            # FC is a 1x1 dense convolution on the row.
            w_npu = weight_q.reshape(out_c, 1, 1, in_c)
            lanes = (max(1, row_group_channels(cfg, profile, bits))
                     if cfg.wgt_layout == WGT_LAYOUT_K_MAJOR else MAC_LANES)
            weight_blobs.append(
                conv_weights_to_blob(w_npu, cfg.wgt_layout, lanes=lanes))

            print(f"    FC[{len(npu_layers)-1}]: {node.op_type} "
                  f"{in_c} → {out_c}"
                  f"{' +ReLU6' if op.get('relu6') else ' +ReLU' if op['relu'] else ''}")

        elif op['type'] == 'concat':
            # Concat: emit one sub-layer per input branch
            # Each sub-layer copies its input channels into the output at concat_offset
            # Per-branch requantize: rescale each branch to unified output scale
            axis = node.attrs.get('axis', 1)  # typically axis=1 (channel dim in NCHW)

            # Get all non-weight inputs (the data inputs to concat)
            concat_inputs = [inp for inp in node.inputs if inp not in all_weights]

            # Determine total output channels and per-input channel counts
            total_c = 0
            input_channels = []
            for inp_name in concat_inputs:
                resolved = resolve_passthrough(inp_name)
                # Find shape: check shape_map via nodes or calibration data
                inp_shape = None
                for n in nodes:
                    if n.outputs and n.outputs[0] == resolved and n.output_shape:
                        inp_shape = n.output_shape
                        break
                    if n.outputs and n.outputs[0] == inp_name and n.output_shape:
                        inp_shape = n.output_shape
                        break
                if inp_shape is None and node.output_shape:
                    # Fallback: can't determine individual input shape
                    # This shouldn't happen with shape inference
                    print(f"  WARNING: Can't determine shape for concat input '{inp_name}'")
                    continue
                # Channel dim depends on axis (NCHW: axis=1 → dim[1])
                c = inp_shape[axis] if inp_shape else 0
                input_channels.append(c)
                total_c += c

            # Verify against output shape
            if node.output_shape:
                expected_total_c = node.output_shape[axis]
                if total_c != expected_total_c:
                    # Use output shape as ground truth
                    total_c = expected_total_c

            # Spatial dimensions from output
            if node.output_shape and len(node.output_shape) == 4:
                _, _, oh, ow = node.output_shape
            else:
                oh, ow = 1, 1

            # Compute unified output scale BEFORE emitting branches
            out_range = get_range(eff_output)
            scale_out, zp_out = compute_scale_zp_symmetric(out_range[0], out_range[1], bits)
            tensor_quant[eff_output] = (scale_out, zp_out)

            # Emit one Concat sub-layer per input
            offset = 0
            for branch_idx, (inp_name, ch_count) in enumerate(
                    zip(concat_inputs, input_channels)):
                # Resolve quantization for this input
                if get_tensor_quant(inp_name) is None:
                    r = get_range(inp_name)
                    s, z = compute_scale_zp_symmetric(r[0], r[1], bits)
                    tensor_quant[inp_name] = (s, z)

                # Per-branch requantize: M/S to convert from branch scale to output scale
                scale_branch, _ = tensor_quant[inp_name]
                eff_branch = scale_branch / scale_out
                M_branch, S_branch = compute_ms(eff_branch)

                # Determine source layer for residual_src
                resolved_inp = resolve_passthrough(inp_name)
                src_layer_idx = tensor_to_layer_idx.get(inp_name,
                    tensor_to_layer_idx.get(resolved_inp, -1))

                # For the first sub-layer: if source is immediately preceding,
                # use -1 (current); otherwise use residual_src
                prev_layer_idx = len(npu_layers) - 1
                if branch_idx == 0 and src_layer_idx == prev_layer_idx:
                    residual = -1  # read from current
                else:
                    residual = src_layer_idx

                cfg = LayerConfig(
                    op_type=OP_CONCAT,
                    data_type=1 if bits == 16 else 0,
                    in_h=oh, in_w=ow, in_c=ch_count,
                    out_h=oh, out_w=ow, out_c=total_c,
                    concat_offset=offset,
                    concat_total_c=total_c,
                    post_ctrl=PPU_MODE_PASSTHROUGH,
                    clamp_min=qmin, clamp_max=qmax,
                    residual_src=residual,
                    add_params=AddParam(M_A=M_branch, S_A=S_branch, M_B=0, S_B=0),
                )
                if bits == 16:
                    cfg.post_ctrl |= POST_INT16_OUT

                npu_layers.append(cfg)
                offset += ch_count

            # Track the concat output tensor
            tensor_to_layer_idx[eff_output] = len(npu_layers) - 1
            tensor_to_layer_idx[node.outputs[0]] = len(npu_layers) - 1

            print(f"    Concat[{len(npu_layers)-len(concat_inputs)}..{len(npu_layers)-1}]: "
                  f"{len(concat_inputs)} branches, channels={input_channels}, total={total_c}, "
                  f"requantize to scale={scale_out:.6f}")

        elif op['type'] == 'resize':
            # Resize/Upsample: no weights, passthrough quantization
            # csim uses in_h/in_w/out_h/out_w + resize_mode to compute output
            input_tensor = node.inputs[0]
            if get_tensor_quant(input_tensor) is None:
                r = get_range(input_tensor)
                s, z = compute_scale_zp_symmetric(r[0], r[1], bits)
                tensor_quant[input_tensor] = (s, z)
            scale_in, zp_in = tensor_quant[input_tensor]

            # Determine resize mode from ONNX attributes
            # Resize (opset 11+): mode attribute = "nearest" or "linear"
            # Upsample (opset 7-9): mode attribute = "nearest" or "linear"/"bilinear"
            mode_str = node.attrs.get('mode', 'nearest')
            if mode_str in ('linear', 'bilinear'):
                resize_mode = 1  # bilinear
            else:
                resize_mode = 0  # nearest

            # Determine output size from ONNX Resize inputs/attributes
            # Opset 11+ Resize: inputs = [X, roi, scales, sizes]
            #   - If sizes is provided (non-empty), use it for output shape
            #   - Else use scales to compute output shape
            # Opset 7-9 Upsample: inputs = [X, scales] or attribute 'scales'
            _, _, ih, iw = node.input_shape if node.input_shape else [1, 1, 1, 1]
            ic = node.input_shape[1] if node.input_shape else 1

            if node.output_shape:
                # Shape inference gave us the output shape directly
                _, oc, oh, ow = node.output_shape
            else:
                # Fallback: compute from scales
                scales = None
                if node.op_type == 'Upsample' and 'scales' in node.attrs:
                    scales = node.attrs['scales']
                elif len(node.inputs) >= 3 and node.inputs[2] in all_weights:
                    scales = all_weights[node.inputs[2]].flatten().tolist()
                elif len(node.inputs) >= 4 and node.inputs[3] in all_weights:
                    sizes = all_weights[node.inputs[3]].flatten().tolist()
                    oh, ow = int(sizes[2]), int(sizes[3])
                    oc = ic
                    scales = None

                if scales is not None and len(scales) >= 4:
                    oh = int(ih * scales[2])
                    ow = int(iw * scales[3])
                    oc = ic
                elif scales is not None and len(scales) == 2:
                    oh = int(ih * scales[0])
                    ow = int(iw * scales[1])
                    oc = ic
                elif 'oh' not in dir():
                    # Last fallback: assume 2x
                    oh, ow, oc = ih * 2, iw * 2, ic

            # Resize output inherits input scale (values stay in same domain)
            tensor_quant[eff_output] = (scale_in, zp_in)

            post_ctrl = PPU_MODE_PASSTHROUGH
            if bits == 16:
                post_ctrl |= POST_INT16_OUT
            if op.get('relu6'):
                post_ctrl |= POST_RELU6_EN
                post_ctrl = (post_ctrl & ~0x03) | PPU_MODE_RELU_ONLY
            elif op['relu']:
                post_ctrl |= POST_RELU_EN
                post_ctrl = (post_ctrl & ~0x03) | PPU_MODE_RELU_ONLY

            cfg = LayerConfig(
                op_type=OP_RESIZE,
                data_type=1 if bits == 16 else 0,
                in_h=ih, in_w=iw, in_c=ic,
                out_h=oh, out_w=ow, out_c=oc,
                resize_mode=resize_mode,
                post_ctrl=post_ctrl,
                clamp_min=qmin, clamp_max=qmax,
            )

            # Determine input source layer
            cfg.input_src = compute_input_src(input_tensor)

            npu_layers.append(cfg)
            tensor_to_layer_idx[eff_output] = len(npu_layers) - 1
            tensor_to_layer_idx[node.outputs[0]] = len(npu_layers) - 1

            mode_name = 'bilinear' if resize_mode == 1 else 'nearest'
            print(f"    Resize[{len(npu_layers)-1}]: {mode_name} "
                  f"{ih}x{iw}x{ic} → {oh}x{ow}x{oc}")

    # 4b. Compute single-buffer tiling and converge double-buffer admission.
    op_type_names = {OP_CONV2D: 'conv', OP_DW_CONV: 'dw', OP_FC: 'fc',
                     OP_POOLING: 'pool', OP_ELTWISE_ADD: 'add',
                     OP_RESIZE: 'resize', OP_CONCAT: 'concat'}
    elem_size = 2 if bits == 16 else 1
    half_ifm = profile.act_bank_size // 2
    half_ofm = profile.ofm_bank_size // 2
    tiled_count = 0
    db_count = 0
    for idx_l, cfg in enumerate(npu_layers):
        op_name = op_type_names.get(cfg.op_type, 'conv')
        # Pool layers use pool_h/w as kernel, pool_stride as stride
        if cfg.op_type == OP_POOLING:
            eff_kh = cfg.pool_h
            eff_kw = cfg.pool_w
            eff_sh = cfg.pool_stride_h
            eff_sw = cfg.pool_stride_w
        else:
            eff_kh = cfg.kernel_h
            eff_kw = cfg.kernel_w
            eff_sh = cfg.stride_h
            eff_sw = cfg.stride_w
        tile_sb = compute_tiling(
            op_type=op_name,
            in_h=cfg.in_h, in_w=cfg.in_w, in_c=cfg.in_c,
            out_h=cfg.out_h, out_w=cfg.out_w, out_c=cfg.out_c,
            kernel_h=eff_kh, kernel_w=eff_kw,
            stride_h=eff_sh, stride_w=eff_sw,
            dilation_h=cfg.dilation_h, dilation_w=cfg.dilation_w,
            elem_size=elem_size,
            double_buffer=False,
            profile=profile,
        )
        tile = tile_sb
        cfg.sched_ctrl = 0

        # Converged DB re-tiling: shrink oversized tiles for layers > 0 when
        # single-OC-group compute can overlap ping/pong prefetch and background
        # per-tile store. First check if a 3-way pool split already fits
        # (th_sb, tw_sb) in ping/pong halves without shrinking the tile at all.
        if idx_l > 0 and tile_sb['tile_h'] > 0 and cfg.op_type in (OP_CONV2D, OP_DW_CONV, OP_ELTWISE_ADD):
            th_sb, tw_sb = tile_sb['tile_h'], tile_sb['tile_w']
            kh_eff = (eff_kh - 1) * max(1, cfg.dilation_h) + 1
            kw_eff = (eff_kw - 1) * max(1, cfg.dilation_w) + 1
            in_th = (th_sb - 1) * eff_sh + kh_eff
            in_tw = (tw_sb - 1) * eff_sw + kw_eff
            tile_in_bytes = ((in_th * in_tw * cfg.in_c * elem_size + 3) // 4) * 4
            need_in = tile_in_bytes * (2 if cfg.op_type == OP_ELTWISE_ADD else 1)
            tile_out_bytes = th_sb * tw_sb * cfg.out_c * elem_size
            k_depth = cfg.kernel_h * cfg.kernel_w * cfg.in_c
            if cfg.op_type == OP_CONV2D:
                wgt_bytes = cfg.out_c * k_depth * elem_size
            elif cfg.op_type == OP_DW_CONV:
                wgt_bytes = max(cfg.in_c, 64) * k_depth * elem_size
            else:
                wgt_bytes = 0
            sb_wb = tile_sb.get('wgt_banks', 0)
            sb_ifm, sb_ofm, sb_wgt_cap = (
                profile.resolve_pool_banks(tile_sb.get('ifm_banks', 0), sb_wb)
                if hasattr(profile, 'resolve_pool_banks')
                else (*profile.resolve_act_banks(tile_sb.get('ifm_banks', 0)), profile.weight_buf_size)
            )
            group_major = (cfg.op_type == OP_CONV2D and wgt_bytes > sb_wgt_cap)
            ofm_db_worthwhile = (cfg.op_type == OP_CONV2D and k_depth <= 16)
            sb_db_fits = (need_in <= (sb_ifm // 2) and tile_out_bytes <= (sb_ofm // 2))
            if not group_major and not sb_db_fits:
                free_db = None
                wgt_cands = (profile.candidate_wgt_banks(wgt_bytes, op_name)
                             if hasattr(profile, 'candidate_wgt_banks') else [0])
                for cand_wb in wgt_cands:
                    cand_wgt_cap = (profile.resolve_wgt_bytes(cand_wb)
                                    if hasattr(profile, 'resolve_wgt_bytes') else profile.weight_buf_size)
                    if wgt_bytes > cand_wgt_cap:
                        continue
                    splits = profile.act_pool_splits(cand_wb) if hasattr(profile, 'act_pool_splits') else [
                        (0, profile.act_bank_size, profile.ofm_bank_size)
                    ]
                    for cand_b, cand_ifm, cand_ofm in splits:
                        if need_in <= (cand_ifm // 2) and tile_out_bytes <= (cand_ofm // 2):
                            free_db = (cand_b, cand_wb)
                            break
                    if free_db is not None:
                        break
                if free_db is not None:
                    tile = dict(tile_sb)
                    tile['ifm_banks'], tile['wgt_banks'] = free_db
                elif need_in > (sb_ifm // 2) or tile_out_bytes > (sb_ofm // 2):
                    try:
                        tile_db = compute_tiling(
                            op_type=op_name,
                            in_h=cfg.in_h, in_w=cfg.in_w, in_c=cfg.in_c,
                            out_h=cfg.out_h, out_w=cfg.out_w, out_c=cfg.out_c,
                            kernel_h=eff_kh, kernel_w=eff_kw,
                            stride_h=eff_sh, stride_w=eff_sw,
                            dilation_h=cfg.dilation_h, dilation_w=cfg.dilation_w,
                            elem_size=elem_size,
                            double_buffer=True,
                            profile=profile,
                        )
                        if tile_db['tile_h'] > 0:
                            est_sb = estimate_tile_sched_cycles(
                                op_name, cfg.in_h, cfg.in_w, cfg.in_c,
                                cfg.out_h, cfg.out_w, cfg.out_c,
                                eff_kh, eff_kw, kh_eff, kw_eff, eff_sh, eff_sw,
                                elem_size, th_sb, tw_sb,
                                tile_sb['tile_num_h'], tile_sb['tile_num_w'],
                                wgt_bytes, 1, 64, False, profile=profile,
                            )
                            est_db = estimate_tile_sched_cycles(
                                op_name, cfg.in_h, cfg.in_w, cfg.in_c,
                                cfg.out_h, cfg.out_w, cfg.out_c,
                                eff_kh, eff_kw, kh_eff, kw_eff, eff_sh, eff_sw,
                                elem_size, tile_db['tile_h'], tile_db['tile_w'],
                                tile_db['tile_num_h'], tile_db['tile_num_w'],
                                wgt_bytes, 1, 64, True, profile=profile,
                            )
                            tile = (
                                tile_db
                                if (est_db + 192 < int(est_sb * 0.95))
                                else tile_sb
                            )
                    except ValueError:
                        tile = tile_sb

        cfg.tile_h = tile['tile_h']
        cfg.tile_w = tile['tile_w']
        cfg.tile_num_h = tile['tile_num_h']
        cfg.tile_num_w = tile['tile_num_w']
        cfg.ifm_banks = tile.get('ifm_banks', 0)
        cfg.wgt_banks = tile.get('wgt_banks', 0)
        eff_ifm, eff_ofm = profile.resolve_act_banks(cfg.ifm_banks, cfg.wgt_banks)
        # Per-tile store preserves every spatial tile before bank-0 reuse.
        if tile.get('per_tile_store_en', False):
            cfg.sched_ctrl |= SCHED_CTRL_PER_TILE_STORE
            # Stamp DB_EN whenever the chosen tile fits both ping/pong halves
            if idx_l > 0 and cfg.op_type != OP_CONCAT:
                th_c, tw_c = cfg.tile_h, cfg.tile_w
                kh_eff = (eff_kh - 1) * max(1, cfg.dilation_h) + 1
                kw_eff = (eff_kw - 1) * max(1, cfg.dilation_w) + 1
                in_th = (th_c - 1) * eff_sh + kh_eff
                in_tw = (tw_c - 1) * eff_sw + kw_eff
                t_in = ((in_th * in_tw * cfg.in_c * elem_size + 3) // 4) * 4
                need_in = t_in * (2 if cfg.op_type == OP_ELTWISE_ADD else 1)
                t_out = th_c * tw_c * cfg.out_c * elem_size
                if need_in <= (eff_ifm // 2) and t_out <= (eff_ofm // 2):
                    cfg.sched_ctrl |= SCHED_CTRL_DB_EN
        if cfg.sched_ctrl & SCHED_CTRL_DB_EN:
            db_count += 1
        if tile['tile_num_h'] > 0:
            tiled_count += 1
    print(f"\n=== Tiling: {tiled_count}/{len(npu_layers)} layers need tiling ===")
    print(f"=== DMA mode: {db_count} double-buffer, {len(npu_layers)-db_count} single-buffer ===")

    # 4c. General cross-layer fusion passes:
    #   (1) Tiled INT8 Conv1x1 -> DW3x3 -> Conv1x1 Super-Block (SCHED_CTRL_SUPER_BLOCK)
    #   (2) Tiled INT8 Conv -> Pool NHWC Strip Fusion (SCHED_CTRL_FUSE_STRIP)
    #   (3) Arbitrary-length Untiled SRAM Chain Fusion (FUSE_START / FUSE_MID / FUSE_END)
    must_store_indices = set()
    for out_tname in output_names:
        resolved_out = resolve_passthrough(out_tname)
        for cand_name in (out_tname, resolved_out, relu_aliases.get(out_tname), relu_aliases.get(resolved_out)):
            if cand_name and cand_name in tensor_to_layer_idx:
                must_store_indices.add(tensor_to_layer_idx[cand_name])
    if npu_layers:
        must_store_indices.add(len(npu_layers) - 1)

    if no_fuse:
        print("=== Fusion: DISABLED (no_fuse=True) — all layers independent ===")
    else:
        super_marked = apply_super_block_fusion(
            npu_layers, profile=profile, must_store_indices=must_store_indices)
        strip_marked = apply_conv_pool_strip_fusion(
            npu_layers, profile=profile, must_store_indices=must_store_indices,
            stamp_firmware_fields=False)
        sram_chains = apply_untiled_sram_fusion(
            npu_layers, profile=profile, must_store_indices=must_store_indices)
        print(f"=== Fusion: {len(super_marked)} super-blocks, "
              f"{len(strip_marked)} conv-pool strips, "
              f"{len(sram_chains)} untiled SRAM chains ===")
        for (si, th, tw, nh, nw) in super_marked:
            end_si = si + 3 if (si + 3 < len(npu_layers) and npu_layers[si + 3].op_type == OP_ELTWISE_ADD and (npu_layers[si + 3].sched_ctrl & SCHED_CTRL_SUPER_BLOCK)) else si + 2
            print(f"    SUPER L{si}-L{end_si}: tile={th}x{tw} ({nh}x{nw} tiles)")
        for (ci, pi, sc, ph, psh) in strip_marked:
            print(f"    STRIP L{ci}->L{pi}: {sc} strips (prod_h={ph}, pool_h={psh})")
        for ch in sram_chains:
            print(f"    SRAM  L{ch[0]}..L{ch[-1]} ({len(ch)} layers)")

    # 4d. Isolated untiled DB pipeline cost guard:
    #     Untiled layers that did NOT join any cross-layer SRAM chain execute
    #     single-buffer (100% Load + Compute + 100% Store serialized). Re-tile
    #     them for DB_EN=1 whenever pipelined tiles hide enough DDR latency to
    #     beat serialized single-buffer execution.
    fuse_any_mask = (SCHED_CTRL_FUSE_START | SCHED_CTRL_FUSE_MID | SCHED_CTRL_FUSE_END
                     | SCHED_CTRL_SUPER_BLOCK | SCHED_CTRL_FUSE_STRIP)
    iso_retiled = []
    for idx_l, cfg in enumerate(npu_layers):
        if idx_l == 0 or cfg.tile_h > 0 or (cfg.sched_ctrl & fuse_any_mask):
            continue
        if cfg.op_type not in (OP_CONV2D, OP_DW_CONV, OP_ELTWISE_ADD):
            continue
        if cfg.out_h * cfg.out_w <= 1 or cfg.out_c > profile.param_sram_max_ch:
            continue
        if (cfg.op_type == OP_DW_CONV and cfg.out_h == 1 and cfg.out_w == 1
                and cfg.kernel_h == cfg.in_h and cfg.kernel_w == cfg.in_w):
            continue
        op_name = op_type_names.get(cfg.op_type, 'conv')
        eff_kh, eff_kw = max(1, cfg.kernel_h), max(1, cfg.kernel_w)
        eff_sh, eff_sw = max(1, cfg.stride_h), max(1, cfg.stride_w)
        kh_eff = (eff_kh - 1) * max(1, cfg.dilation_h) + 1
        kw_eff = (eff_kw - 1) * max(1, cfg.dilation_w) + 1
        if cfg.op_type == OP_CONV2D:
            raw_wgt_b = cfg.out_c * eff_kh * eff_kw * cfg.in_c * elem_size
        elif cfg.op_type == OP_DW_CONV:
            raw_wgt_b = cfg.in_c * eff_kh * eff_kw * elem_size
        else:
            raw_wgt_b = 0
        cur_wgt_cap = (profile.resolve_wgt_bytes(cfg.wgt_banks)
                       if hasattr(profile, 'resolve_wgt_bytes') else profile.weight_buf_size)
        if raw_wgt_b > cur_wgt_cap:
            continue
        est_untiled = estimate_tile_sched_cycles(
            op_name, cfg.in_h, cfg.in_w, cfg.in_c,
            cfg.out_h, cfg.out_w, cfg.out_c,
            eff_kh, eff_kw, kh_eff, kw_eff, eff_sh, eff_sw,
            elem_size, 0, 0, 0, 0, raw_wgt_b, 1, 64, False, profile=profile,
        )
        try:
            tile_db = compute_tiling(
                op_type=op_name,
                in_h=cfg.in_h, in_w=cfg.in_w, in_c=cfg.in_c,
                out_h=cfg.out_h, out_w=cfg.out_w, out_c=cfg.out_c,
                kernel_h=eff_kh, kernel_w=eff_kw,
                stride_h=eff_sh, stride_w=eff_sw,
                dilation_h=cfg.dilation_h, dilation_w=cfg.dilation_w,
                elem_size=elem_size,
                double_buffer=True,
                profile=profile,
                allow_untiled=False,
            )
        except ValueError:
            continue
        if tile_db['tile_h'] <= 0:
            continue
        db_ifm, db_ofm, db_wgt_cap = (
            profile.resolve_pool_banks(tile_db.get('ifm_banks', 0), tile_db.get('wgt_banks', 0))
            if hasattr(profile, 'resolve_pool_banks')
            else (*profile.resolve_act_banks(tile_db.get('ifm_banks', 0)), profile.weight_buf_size)
        )
        if raw_wgt_b > db_wgt_cap:
            continue
        in_th = (tile_db['tile_h'] - 1) * eff_sh + kh_eff
        in_tw = (tile_db['tile_w'] - 1) * eff_sw + kw_eff
        t_in = ((in_th * in_tw * cfg.in_c * elem_size + 3) // 4) * 4
        need_in = t_in * (2 if cfg.op_type == OP_ELTWISE_ADD else 1)
        t_out = tile_db['tile_h'] * tile_db['tile_w'] * cfg.out_c * elem_size
        if need_in > (db_ifm // 2) or t_out > (db_ofm // 2):
            continue
        est_db = estimate_tile_sched_cycles(
            op_name, cfg.in_h, cfg.in_w, cfg.in_c,
            cfg.out_h, cfg.out_w, cfg.out_c,
            eff_kh, eff_kw, kh_eff, kw_eff, eff_sh, eff_sw,
            elem_size, tile_db['tile_h'], tile_db['tile_w'],
            tile_db['tile_num_h'], tile_db['tile_num_w'],
            raw_wgt_b, 1, 64, True, profile=profile,
        )
        if est_db + 256 < int(est_untiled * 0.94):
            cfg.tile_h = tile_db['tile_h']
            cfg.tile_w = tile_db['tile_w']
            cfg.tile_num_h = tile_db['tile_num_h']
            cfg.tile_num_w = tile_db['tile_num_w']
            cfg.ifm_banks = tile_db.get('ifm_banks', 0)
            cfg.wgt_banks = tile_db.get('wgt_banks', 0)
            cfg.sched_ctrl |= (SCHED_CTRL_PER_TILE_STORE | SCHED_CTRL_DB_EN)
            iso_retiled.append((idx_l, f"{cfg.tile_h}x{cfg.tile_w}@{cfg.tile_num_h}x{cfg.tile_num_w}",
                                f"b={cfg.ifm_banks}/w={cfg.wgt_banks}"))
    if iso_retiled:
        print(f"    DB-RETILE isolated layers: {iso_retiled}")

    # 5. Re-align K-major weight blobs for any layer whose dynamic wgt_banks
    #    changed its resident row_group_channels, then pack model.
    wb_cursor = 0
    w_dtype = np.int16 if bits == 16 else np.int8
    for cfg in npu_layers:
        if cfg.op_type in (OP_CONV2D, OP_DW_CONV, OP_FC):
            if cfg.op_type in (OP_CONV2D, OP_FC) and cfg.wgt_layout == WGT_LAYOUT_K_MAJOR:
                eff_wgt_b = (profile.resolve_wgt_bytes(cfg.wgt_banks)
                             if hasattr(profile, 'resolve_wgt_bytes') else profile.weight_buf_size)
                old_lanes = max(1, row_group_channels(cfg, profile, bits))
                new_lanes = row_group_channels(cfg, profile, bits, wgt_bytes_override=eff_wgt_b)
                if new_lanes > 0 and old_lanes > 0 and new_lanes != old_lanes:
                    kh = cfg.kernel_h if cfg.op_type == OP_CONV2D else 1
                    kw = cfg.kernel_w if cfg.op_type == OP_CONV2D else 1
                    w_arr = conv_weights_from_blob(
                        weight_blobs[wb_cursor], WGT_LAYOUT_K_MAJOR,
                        cfg.out_c, kh, kw, cfg.in_c, w_dtype, lanes=old_lanes)
                    weight_blobs[wb_cursor] = conv_weights_to_blob(
                        w_arr, WGT_LAYOUT_K_MAJOR, lanes=new_lanes)
            wb_cursor += 1

    print(f"\n=== Packing NPU1 model ({len(npu_layers)} layers) ===")
    all_weights_bin = b''.join(weight_blobs)
    pack_model(npu_layers, all_weights_bin, output_path)

    # 6. Prepare input tensor
    print(f"\n=== Preparing input tensor ===")
    if input_path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        # Image file: load, resize, apply post-fold preprocessing (pixel-127.5)/255
        _, c, h, w = input_shape
        if c == 1:
            img = Image.open(input_path).convert('L')
            img = img.resize((w, h), Image.BILINEAR)
            raw = np.array(img, dtype=np.float32)[np.newaxis, np.newaxis, :, :]  # [1,1,H,W]
        else:
            img = Image.open(input_path).convert('RGB')
            img = img.resize((w, h), Image.BILINEAR)
            raw = np.array(img, dtype=np.float32).transpose(2, 0, 1)[np.newaxis, ...]
        float_val = (raw - 127.5) / 255.0
        input_q = np.round(float_val / in_scale).astype(np.int32)
        input_q = np.clip(input_q, qmin, qmax)
        if bits == 16:
            input_q = input_q.astype(np.int16)
        else:
            input_q = input_q.astype(np.int8)
    elif input_format == 'int8-nchw':
        # Canonical debug.bin format: uint8 NCHW (pixel values 0-255)
        # Normalization: float = (pixel_uint8 - 127.5) / 255 → range [-0.5, 0.5]
        raw = np.fromfile(input_path, dtype=np.uint8).reshape(input_shape)
        # Input preprocessing matches calibration: float = (pixel_uint8 - 127.5) / 255
        # input_q = round(float_val / in_scale)
        float_val = (raw.astype(np.float32) - 127.5) / 255.0
        input_q = np.round(float_val / in_scale).astype(np.int32)
        input_q = np.clip(input_q, qmin, qmax)
        if bits == 16:
            input_q = input_q.astype(np.int16)
        else:
            input_q = input_q.astype(np.int8)
    else:
        raise ValueError(f"Unsupported input format: {input_format}")

    # Save as NCHW (npu_sim expects this)
    npu_input_path = output_path.replace('.bin', '_input.bin')
    input_q.reshape(-1).tofile(npu_input_path)
    elem_bytes = 2 if bits == 16 else 1
    print(f"  NPU input saved: {npu_input_path} ({input_q.size * elem_bytes} bytes)")
    print(f"  Input quant range: [{input_q.min()}, {input_q.max()}]")

    # CSIM writes signed integers. Symmetric quant uses zp=0; dequant is q * scale.
    # Do not store zp=128 — that hint was for uint8 readers and breaks signed int8.
    meta_path = output_path.replace('.bin', '_meta.npz')
    np.savez(meta_path,
             input_scale=in_scale,
             input_zp=in_zp,
             output_scale=scale_out,
             output_zp=zp_out,
             input_shape=np.array(input_shape),
             bits=bits,
             output_elements=npu_layers[-1].out_h * npu_layers[-1].out_w * npu_layers[-1].out_c,
             stripped_postproc=np.array([op for _, op, _, _ in stripped_heads], dtype='U16'))

    print(f"  Metadata saved: {meta_path}")
    print(f"\n=== Conversion complete ===")
    print(f"  Model: {output_path}")
    print(f"  Input: {npu_input_path}")
    print(f"  Output scale: {scale_out:.8f} (for dequantization)")

    return npu_input_path, meta_path


# ─── Main ───

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Open-NPU ONNX→NPU1 Converter')
    parser.add_argument('--model', required=True, help='ONNX float32 model path')
    parser.add_argument('--calib', required=True, help='Calibration image directory')
    parser.add_argument('--input', required=True, help='Test input file (debug.bin)')
    parser.add_argument('--output', default='model.npu1.bin', help='Output NPU1 model')
    parser.add_argument('--input-format', default='int8-nchw',
                        choices=['int8-nchw'], help='Input data format')
    parser.add_argument('--num-calib', type=int, default=50,
                        help='Number of calibration images to use')
    parser.add_argument('--bits', type=int, default=8, choices=[8, 16],
                        help='Quantization bit-width (8 or 16)')
    parser.add_argument('--ptq-method', default='default',
                        choices=['default', 'mse', 'admm', 'mse_admm'],
                        help='PTQ clip/weight method (default = current INT8 percentile)')
    parser.add_argument('--mean', type=float, nargs=3, default=None,
                        help='Per-channel input mean (e.g. 0.485 0.456 0.406)')
    parser.add_argument('--std', type=float, nargs=3, default=None,
                        help='Per-channel input std (e.g. 0.229 0.224 0.225)')
    add_hw_args(parser)
    args = parser.parse_args()

    hw_cfg = hw_config_from_args(args)
    # Check INT16 support
    bits = args.bits
    if not hw_cfg.has_int16 and bits == 16:
        print(f"WARNING: Current HW config doesn't support INT16, falling back to INT8")
        bits = 8

    convert_model(args.model, args.calib, args.input, args.output,
                  args.input_format, args.num_calib, bits,
                  mean=args.mean, std=args.std, profile=hw_cfg,
                  ptq_method=args.ptq_method)
