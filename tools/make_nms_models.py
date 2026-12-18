#!/usr/bin/env python3
"""يضيف عقدة NMS داخل نماذج YOLO (ONNX) لتصبح المخرجات صغيرة: [1, K, 6] = x1,y1,x2,y2,score,class.

الفائدة: تسريع المعالجة على الهاتف وتقليل البيانات العابرة بين Java و Python.
"""
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
N = "nms_"


def _init(name, arr):
    return numpy_helper.from_array(np.asarray(arr), N + name)


def add_nms(src, dst, num_classes, imgsz=640, max_boxes=300, score_thr=0.2, iou_thr=0.5):
    m = onnx.load(src)
    g = m.graph
    out_name = g.output[0].name
    dims = g.input[0].type.tensor_type.shape.dim
    dims[0].dim_value = 1
    dims[2].dim_value = imgsz
    dims[3].dim_value = imgsz
    for d in list(g.input[0].type.tensor_type.shape.dim):
        if d.HasField("dim_param"):
            d.ClearField("dim_param")

    nodes = list(g.node)
    inits = list(g.initializer)
    inits += [
        _init("ax2", [2]), _init("s0", [0]), _init("s4", [4]), _init("send", [4 + num_classes]),
        _init("half", np.array([0.5], np.float32)),
        _init("shape_idx", [-1, 3]), _init("shape_boxes", [-1, 4]), _init("shape_scores", [-1, num_classes]),
        _init("shape_col", [-1, 1]), _init("shape_flat", [-1]),
        _init("st_box", [0, 2]), _init("en_box", [np.iinfo(np.int64).max, 3]),
        _init("st_cls", [0, 1]), _init("en_cls", [np.iinfo(np.int64).max, 2]),
        _init("ax01", [0, 1]),
        _init("max_boxes", np.array([max_boxes], np.int64)),
        _init("iou", np.array([iou_thr], np.float32)),
        _init("score_thr", np.array([score_thr], np.float32)),
        _init("unsq_ax", [0]),
    ]
    for i in range(5):
        inits.append(_init(f"i{i}", [i]))

    nodes.append(helper.make_node("Transpose", [out_name], [N + "t"], perm=[0, 2, 1]))
    nodes.append(helper.make_node("Slice", [N + "t", N + "s0", N + "s4", N + "ax2"], [N + "boxes_raw"]))
    nodes.append(helper.make_node("Slice", [N + "t", N + "s4", N + "send", N + "ax2"], [N + "scores"]))
    for i in range(4):
        nodes.append(helper.make_node("Slice", [N + "boxes_raw", N + f"i{i}", N + f"i{i + 1}", N + "ax2"], [N + f"c{i}"]))
    nodes.append(helper.make_node("Mul", [N + "c2", N + "half"], [N + "w2"]))
    nodes.append(helper.make_node("Mul", [N + "c3", N + "half"], [N + "h2"]))
    nodes.append(helper.make_node("Sub", [N + "c0", N + "w2"], [N + "x1"]))
    nodes.append(helper.make_node("Sub", [N + "c1", N + "h2"], [N + "y1"]))
    nodes.append(helper.make_node("Add", [N + "c0", N + "w2"], [N + "x2"]))
    nodes.append(helper.make_node("Add", [N + "c1", N + "h2"], [N + "y2"]))
    nodes.append(helper.make_node("Concat", [N + "x1", N + "y1", N + "x2", N + "y2"], [N + "boxes"], axis=2))
    nodes.append(helper.make_node("Transpose", [N + "scores"], [N + "scores_t"], perm=[0, 2, 1]))
    nodes.append(helper.make_node("NonMaxSuppression",
                                  [N + "boxes", N + "scores_t", N + "max_boxes", N + "iou", N + "score_thr"],
                                  [N + "selected"]))
    nodes.append(helper.make_node("Reshape", [N + "selected", N + "shape_idx"], [N + "idx"]))
    nodes.append(helper.make_node("Slice", [N + "idx", N + "st_box", N + "en_box", N + "ax01"], [N + "box_idx2"]))
    nodes.append(helper.make_node("Reshape", [N + "box_idx2", N + "shape_flat"], [N + "box_idx"]))
    nodes.append(helper.make_node("Slice", [N + "idx", N + "st_cls", N + "en_cls", N + "ax01"], [N + "cls_idx2"]))
    nodes.append(helper.make_node("Reshape", [N + "cls_idx2", N + "shape_flat"], [N + "cls_idx"]))
    nodes.append(helper.make_node("Reshape", [N + "boxes", N + "shape_boxes"], [N + "boxes2d"]))
    nodes.append(helper.make_node("Reshape", [N + "scores", N + "shape_scores"], [N + "scores2d"]))
    nodes.append(helper.make_node("Gather", [N + "boxes2d", N + "box_idx"], [N + "boxes_sel"], axis=0))
    nodes.append(helper.make_node("Gather", [N + "scores2d", N + "box_idx"], [N + "cls_scores"], axis=0))
    nodes.append(helper.make_node("GatherElements", [N + "cls_scores", N + "cls_idx2"], [N + "score_col"], axis=1))
    nodes.append(helper.make_node("Cast", [N + "cls_idx2"], [N + "cls_f"], to=TensorProto.FLOAT))
    nodes.append(helper.make_node("Concat", [N + "boxes_sel", N + "score_col", N + "cls_f"], [N + "out2d"], axis=1))
    opset = max((o.version for o in m.opset_import if o.domain in ("", "ai.onnx")), default=11)
    if opset >= 13:
        nodes.append(helper.make_node("Unsqueeze", [N + "out2d", N + "unsq_ax"], [N + "out"]))
    else:
        nodes.append(helper.make_node("Unsqueeze", [N + "out2d"], [N + "out"], axes=[0]))

    del g.node[:]
    del g.initializer[:]
    g.node.extend(nodes)
    g.initializer.extend(inits)
    del g.output[:]
    g.output.extend([helper.make_tensor_value_info(N + "out", TensorProto.FLOAT, [1, None, 6])])
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    print("saved", dst, os.path.getsize(dst) // 1024, "KB")


if __name__ == "__main__":
    add_nms(os.path.join(MODELS, "yolo11n.onnx"), os.path.join(MODELS, "yolo11n_nms.onnx"), 80)
    add_nms(os.path.join(MODELS, "plate_det.onnx"), os.path.join(MODELS, "plate_det_nms.onnx"), 1)
