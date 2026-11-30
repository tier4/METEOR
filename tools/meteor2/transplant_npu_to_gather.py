#!/usr/bin/env python3
"""Turn a METEOR2 checkpoint of the NPU form (learned low-rank lift) into the Gather form (exact geometric lift).

The two forms share every tensor except the lift: the NPU form holds the learned block maps `vt_lr.*` (view transform)
and `gvt_lr.*` (ground projection); the Gather form computes the same two projections from the camera geometry and has
no lift parameters. Dropping the lift tensors and switching the lift arguments therefore gives a checkpoint that loads
strictly into the Gather form. The heads were trained on the learned lift, so fine-tune them afterwards
(e.g. METEOR_TRAIN_ONLY=ego_,traj,rm_ for the ego heads, METEOR_TRAIN_ONLY=occ_ for the OCC head).

    python3 tools/meteor2/transplant_npu_to_gather.py --src npu_form.pt --dst gather_form.pt [--gg-half 1]
"""
import argparse

import torch

LIFT_PREFIXES = ("vt_lr.", "gvt_lr.")
# lift arguments of the Gather form (the low-rank ones are reset to their defaults)
GATHER_ARGS = dict(lift_lr=0, lr_blk=50, lr_rank=32, glr_blk=100, glr_rank=16, lr_blk_m=0.0, lr_rect=0, lr_geo_init=0,
                   lr_rows_only=0, glr_half=0, lr_rank_tiers="", glr_rank_tiers="")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="checkpoint of the NPU form")
    ap.add_argument("--dst", required=True, help="output checkpoint of the Gather form")
    ap.add_argument("--gg-half", type=int, default=1, help="1: ground grid of the Gather form at 0.4 m, upsampled x2 (as --gg-half 1 in training)")
    a = ap.parse_args()
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    sd = ck["sd"]
    drop = [k for k in sd if k.replace("module.", "").startswith(LIFT_PREFIXES)]
    assert drop, "no vt_lr.* / gvt_lr.* tensors: the source is not an NPU-form checkpoint"
    for k in drop:
        del sd[k]
    if isinstance(ck.get("ema"), dict):
        for k in [k for k in ck["ema"] if k.replace("module.", "").startswith(LIFT_PREFIXES)]:
            del ck["ema"][k]
    args = ck.setdefault("args", {})
    if not isinstance(args, dict):
        args = ck["args"] = dict(vars(args))
    args.update(GATHER_ARGS); args["gg_half"] = int(a.gg_half)
    torch.save(ck, a.dst)
    print(f"dropped {len(drop)} lift tensors, kept {len(sd)}; wrote {a.dst}")


if __name__ == "__main__":
    main()
