#!/usr/bin/env python3
"""Export one METEOR2 checkpoint (Gather form or NPU form) to a plain ONNX file, including the box
front/back head when the checkpoint has one (trained with train_meteorite.py --fb-head 1|2).

The graph is the evaluation path of the network (METEORite.forward_geo, the function the validation
numbers were measured with) wrapped so that every side input is an explicit graph input:

    imgs       uint8   [1, 8, 3, 648, 1152]  RGB 0..255 (normalisation inside the graph)
    K          float32 [1, 8, 3, 3]          intrinsics at 648x1152            (Gather form only)
    T_cam_ego  float32 [1, 8, 4, 4]          ego -> camera transforms          (Gather form only)
    v0         float32 [1]                   ego speed, m/s
    acc        float32 [1, 1]                causal longitudinal acceleration, m/s^2 (zeros = unknown)
    ego_hist   float32 [1, 32]               ego-motion history, 8 rows x 4 (see the model card)
    route      float32 [1, 13]               6 route points (x, y) / 10 + flag (zeros = no route)

Gather form: the exact geometric lift is evaluated from K / T_cam_ego at run time (GridSample), so the graph
is not tied to one rig. NPU form: the lift is the learned block low-rank map (constant MatMul), the geometry
is inside the weights, and K / T_cam_ego are not inputs.

The stop gate of the 6 s head (v0 < 0.3 m/s -> linear extension of the 3 s path) is part of the graph.

Outputs: lane_logit, hm, reg, stationary, risk, traj, ego, ego_path_6s, tl, depth_logit, seg2d_logit, hm2d,
reg2d, occ_logit, and, when the checkpoint has the front/back head (ckpt arg fb_head > 0), two more:

    fb_logit   [1, 1, 400, 250]  front/back logit of the box heading (>= 0: the yaw2 axis direction is the front)
    heading    [1, 2, 400, 250]  (sin, cos) of the FULL box heading = bevlane.meteorite.full_heading(reg, fb)
                                 (export-friendly, no atan2)

For TensorRT fp16 engines, set METEOR_GEO_FP16SAFE=1 when exporting the Gather form (fp16-safe projection).

usage: python3 tools/meteor2/export_onnx_fbhead.py --ckpt X.pt --form gather|npu --out meteor2_gather.onnx
"""
import argparse
import collections
import os
import sys
import time

STOP_GATE = 0.3
os.environ["METEOR_KIN_STOP_GATE"] = str(STOP_GATE)      # read by bevlane.meteorite at import
for _k in ("METEOR_LANE_BIAS", "METEOR_LANE_FAR", "METEOR_LANE_THIN", "METEOR_DEPTH_ABLATE"):
    os.environ.pop(_k, None)                              # inference-only switches of the eval adapter: off

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/meteor2/<this> -> repo root
sys.path.insert(0, REPO)
import bevlane.meteorite as M                             # noqa: E402

_aap_orig = torch.nn.functional.adaptive_avg_pool2d


def _aap_matrix(n_in, n_out):
    """Row-stochastic matrix [n_out, n_in] of torch's adaptive average pooling along one axis."""
    A = np.zeros((n_out, n_in), np.float32)                # numpy: a graph constant, not traced index assignments
    for i in range(n_out):
        s, e = (i * n_in) // n_out, -((-(i + 1) * n_in) // n_out)
        A[i, s:e] = 1.0 / (e - s)
    return torch.from_numpy(A)


def _aap_exportable(x, output_size):
    """adaptive_avg_pool2d that the ONNX exporter accepts when the input size is not a multiple of the output
    size (the 6 s head pools a 200 x 125 map to 16 x 10): the same averages written as two constant MatMuls
    (the window of an output cell is a rectangle, so the mean separates into rows and columns)."""
    oh, ow = (output_size, output_size) if isinstance(output_size, int) else output_size
    H, W = int(x.shape[-2]), int(x.shape[-1])
    if x.dim() != 4 or oh is None or ow is None or (H % oh == 0 and W % ow == 0):
        return _aap_orig(x, output_size)
    Ah, Aw = _aap_matrix(H, oh).to(x.device, x.dtype), _aap_matrix(W, ow).to(x.device, x.dtype)
    return torch.matmul(torch.matmul(Ah, x), Aw.t())


torch.nn.functional.adaptive_avg_pool2d = _aap_exportable   # this process only; bevlane/ is not modified

INPUTS_GATHER = ["imgs", "K", "T_cam_ego", "v0", "acc", "ego_hist", "route"]
INPUTS_NPU = ["imgs", "v0", "acc", "ego_hist", "route"]
OUTPUTS_BASE = ["lane_logit", "hm", "reg", "stationary", "risk", "traj", "ego", "ego_path_6s", "tl",
                "depth_logit", "seg2d_logit", "hm2d", "reg2d", "occ_logit"]
OUTPUTS_FB = ["fb_logit", "heading"]                                 # only when the checkpoint has the front/back head


class Meteor2Onnx(torch.nn.Module):
    """forward_geo with explicit side inputs and named outputs."""

    def __init__(self, net, form):
        super().__init__()
        self.net, self.form = net, form
        self.has_fb = getattr(net, "fb", None) is not None
        self.outputs = OUTPUTS_BASE + (OUTPUTS_FB if self.has_fb else [])
        self.register_buffer("img_mean", torch.tensor(M.IMG_MEAN).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer("img_std", torch.tensor(M.IMG_STD).view(1, 1, 3, 1, 1), persistent=False)
        # NPU form: forward_geo still walks through the geometric lift (the distillation teacher), but its
        # result is not used by any output and is removed from the graph. Any finite K / T will do.
        self.register_buffer("k_dummy", torch.eye(3).repeat(1, M.N_CAM, 1, 1), persistent=False)
        self.register_buffer("t_dummy", torch.eye(4).repeat(1, M.N_CAM, 1, 1), persistent=False)

    def _run(self, imgs, K, T, v0, acc, ego_hist, route):
        n = self.net
        x = (imgs.float() / 255.0 - self.img_mean) / self.img_std
        n._rm_hist, n._rm_ras, n._route = ego_hist, None, route      # same side inputs as the evaluation
        n._nav = n._gprev = n._tl = n._cmd = None
        o = n.forward_geo(x, K, T, v0.view(-1), lidar=None, acc=acc)
        ego = o["ego"]                                               # [1, 42 + 72]
        occ = o["occ"]
        res = (o["lane"], o["hm"], o["reg"], o["stationary"], o["risk"], o["traj"],
               ego[:, :42], ego[:, 42:].reshape(1, 3, 12, 2), o["tl"],
               o["dlog"], o["seg2d"], o["hm2d"], o["reg2d"],
               occ.reshape(1, M.OCC_C, M.OCC_Z, occ.shape[-2], occ.shape[-1]))
        if self.has_fb:
            res = res + (o["fb"], M.full_heading(o["reg"], o["fb"]))
        return res

    def forward(self, imgs, *a):
        if self.form == "gather":
            K, T, v0, acc, ego_hist, route = a
        else:
            v0, acc, ego_hist, route = a
            K, T = self.k_dummy, self.t_dummy
        return self._run(imgs, K, T, v0, acc, ego_hist, route)


def build(ckpt, form):
    w = M.load_mite_eval(ckpt, device="cpu", verbose=True)           # strict load, module constants from the ckpt args
    net = w.net
    net.kin_stop_gate = STOP_GATE
    assert bool(net.lift_lr) == (form == "npu"), f"checkpoint lift_lr={net.lift_lr} does not match --form {form}"
    assert getattr(net, "occ_on", False) and getattr(net, "route_map", False) and getattr(net, "ego_kin_route", 0)
    assert net.dcam is None and net.polar is None and not M.BEV_FRONT
    return Meteor2Onnx(net, form).eval()


def example_inputs(form):
    g = torch.Generator().manual_seed(0)
    imgs = torch.randint(0, 256, (1, M.N_CAM, 3, M.IMG_H, M.IMG_W), generator=g, dtype=torch.uint8)
    side = (torch.tensor([5.0]), torch.zeros(1, 1), torch.zeros(1, 32), torch.zeros(1, 13))
    if form == "npu":
        return (imgs,) + side
    # a plausible rig for tracing only (values do not end up in the graph): cameras looking outwards
    K = torch.tensor([[600.0, 0, M.IMG_W / 2], [0, 600.0, M.IMG_H / 2], [0, 0, 1]]).repeat(1, M.N_CAM, 1, 1)
    T = torch.zeros(1, M.N_CAM, 4, 4)
    for i in range(M.N_CAM):
        yaw = 2 * np.pi * i / M.N_CAM
        fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0]); left = np.array([-np.sin(yaw), np.cos(yaw), 0.0]); up = np.array([0, 0, 1.0])
        R = np.stack([-left, -up, fwd])                               # camera axes (x right, y down, z forward) in ego
        T[0, i, :3, :3] = torch.from_numpy(R).float(); T[0, i, :3, 3] = torch.from_numpy(-R @ np.array([0, 0, 1.5])).float(); T[0, i, 3, 3] = 1
    return (imgs, K, T) + side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--form", required=True, choices=["gather", "npu"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("EXPORT_THREADS", "16")))
    m = build(a.ckpt, a.form)
    ex = example_inputs(a.form)
    names = INPUTS_GATHER if a.form == "gather" else INPUTS_NPU
    OUTPUTS = m.outputs
    print(f"[export] front/back head: {'yes (fb_logit, heading)' if m.has_fb else 'no'}; fp16-safe projection: {M.GEO_FP16SAFE}", flush=True)
    t0 = time.time()
    with torch.no_grad():
        ref = m(*ex)
    print(f"[export] torch forward {time.time() - t0:.1f}s; outputs " + ", ".join(f"{n}{list(o.shape)}" for n, o in zip(OUTPUTS, ref)), flush=True)
    t0 = time.time()
    with torch.no_grad():
        torch.onnx.export(m, ex, a.out, opset_version=a.opset, input_names=names, output_names=OUTPUTS,
                          do_constant_folding=True, dynamo=False, verbose=False)
    import onnx
    g = onnx.load(a.out, load_external_data=False)
    ext = [f for f in os.listdir(os.path.dirname(os.path.abspath(a.out))) if f.startswith(os.path.basename(a.out) + ".")]
    ops = collections.Counter(nd.op_type for nd in g.graph.node)
    print(f"[export] {a.out} {os.path.getsize(a.out) / 1e6:.1f} MB [{time.time() - t0:.0f}s] opset {a.opset}, external data files: {ext}", flush=True)
    print("[export] ops:", dict(sorted(ops.items(), key=lambda kv: -kv[1])), flush=True)
    print("[export] inputs:", [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in g.graph.input], flush=True)
    print("[export] outputs:", [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in g.graph.output], flush=True)
    assert [i.name for i in g.graph.input] == names, "an input was dropped from the graph"
    if a.form == "npu":
        assert not ({"GridSample", "Gather", "GatherND", "GatherElements", "ScatterND"} & set(ops)), "NPU form must not contain resampling / gather ops"
    # quick self-check on the tracing inputs
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 16
    s = ort.InferenceSession(a.out, so, providers=["CPUExecutionProvider"])
    out = s.run(None, {n: v.numpy() for n, v in zip(names, ex)})
    for n, o, r in zip(OUTPUTS, out, ref):
        print(f"[selfcheck] {n:12s} {str(list(o.shape)):24s} max|onnx - torch| {float(np.abs(o - r.numpy()).max()):.3e}", flush=True)
    print("EXPORT_DONE", flush=True)


if __name__ == "__main__":
    main()
