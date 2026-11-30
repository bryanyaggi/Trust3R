#!/usr/bin/env python3
"""Seam statistic of an uncertainty map: the vertical stripe the released Trust3R NIW head draws at the image centre.

For every pair, view 1's uncertainty u is computed as in evaluate_uq.py (extract_method_outputs, per-image Sim(3)
alignment to the LiDAR ground truth, u scaled by the Sim(3) scale squared). Then:
  1. column profile: per-column median of log10 u, detrended by subtracting a 33-px running median;
  2. per-pair seam: peak-to-peak of that profile over the 25 centre columns (100-124 at 224 px), and, as a noise
     reference, the mean peak-to-peak over two control windows of the same width (40-64 and 160-184);
  3. reported seam: the median of the per-pair values over all pairs ("pair_p2p_median"; the control value is
     "pair_ctrl_median").
The s^2 scale is constant per pair, so it does not change the detrended log profile; it is kept for parity with
evaluate_uq.py. The 33-px detrend removes the smooth left-right trend of u, so a seam-free map gives about the
control value (0.003-0.04).

Usage, from the repository root (PYTHONPATH as in eval/README.md):
    python eval/seam_eval.py --ckpt checkpoints/trust3r_niw_mast3r_224.pth --method ours_niw_epi \\
        --benchmark "Waymo(split='test', ROOT='data/rellis_waymo_512/test', resolution=224, aug_crop=0)" \\
        --out_dir eval_out/seam/rellis/trust3r_released
    python eval/seam_eval.py --ckpt checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth --method conf \\
        --benchmark "KITTIDust3RProcessed(split='test', ROOT='data/kitti_val_selection_processed_dust3r', resolution=224, aug_crop=0)" \\
        --out_dir eval_out/seam/kitti/mast3r_conf
Writes <out_dir>/{metrics.json, seam_profile.npy, seam_pair.npy}.
"""
import argparse
import json
import os
import os.path as osp
import sys
import time

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
sys.path[:0] = [osp.dirname(osp.abspath(__file__))]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402

from evaluate_uq import maybe_align_for_error  # noqa: E402
from uq_eval_utils import (batchify_view, build_eval_context, compute_gt_xyz_cam, estimate_sim3,  # noqa: E402
                           eval_from_str, extract_method_outputs, get_valid_mask, load_state_dict, resize_mask_to_hw,
                           resize_to_hw)

WIN = 25        # seam / control window width (px)
DETREND = 33    # running-median width (px) removed from each column profile
BORDER = 8      # px ignored at the left and right edges for the all-window maximum


def windows(n):
    """Seam window and control windows for a profile of length n: at 224, columns 100-124 and 40-64 / 160-184."""
    c = n // 2
    return (c - 12, c + 13), ((c - 72, c - 47), (c + 48, c + 73))


def p2p(x):
    return float(x.max() - x.min())


def pair_seam(prof_pair):
    """Centre-window peak-to-peak, mean control-window peak-to-peak, and the largest peak-to-peak over all WIN-px
    windows away from the borders (catches a seam that is off centre)."""
    (a, b), ctrl = windows(prof_pair.size)
    allwin = max(p2p(prof_pair[k:k + WIN]) for k in range(BORDER, prof_pair.size - BORDER - WIN + 1))
    return p2p(prof_pair[a:b]), float(np.mean([p2p(prof_pair[x:y]) for x, y in ctrl])), allwin


def seam_stats(prof):
    """The same statistics on the profile averaged over pairs (secondary: a seam whose shape varies between frames
    averages away)."""
    cols = np.arange(prof.size)
    (a, b), _ = windows(prof.size)
    noise = (cols >= BORDER) & (cols < prof.size - BORDER) & ~((cols >= a) & (cols < b))
    win = prof[a:b]
    c = prof.size // 2
    return {"p2p_100_124": float(win.max() - win.min()),
            "dip_110_113": float(prof[c - 2:c + 2].mean()),
            "noise_std": float(prof[noise].std()),
            "deepest_col": int(BORDER + np.argmin(prof[BORDER:-BORDER])),
            "deepest_val": float(prof[BORDER:-BORDER].min())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint; the model is rebuilt from its args.model")
    ap.add_argument("--method", default="ours_niw_epi", help="ours_niw_epi | conf (as in evaluate_uq.py)")
    ap.add_argument("--benchmark", required=True, help="dataset expression, e.g. Waymo(split='test', ROOT=..., "
                                                       "resolution=224, aug_crop=0)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_pairs", type=int, default=0, help="debug: only the first N pairs")
    args = ap.parse_args()

    ctx = build_eval_context()
    expr = torch.load(args.ckpt, map_location="cpu", weights_only=False)["args"].model
    model = eval_from_str(expr, ctx).cuda().eval()
    print(model.load_state_dict(load_state_dict(args.ckpt), strict=False))
    ds = eval_from_str(args.benchmark, ctx)
    idx = list(range(len(ds)))[:args.max_pairs or None]
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"{len(idx)} pairs -> {args.out_dir}", flush=True)

    profiles = []
    t0 = time.time()
    with torch.no_grad():
        for i, j in enumerate(idx):
            v1, v2 = ds[j]
            b1, b2 = batchify_view(v1, "cuda"), batchify_view(v2, "cuda")
            H, W = b1["img"].shape[-2:]
            gt = resize_to_hw(compute_gt_xyz_cam(b1), (H, W), "bilinear")
            mask = resize_mask_to_hw(get_valid_mask(b1), (H, W))
            outs = extract_method_outputs(model=model, b1=b1, b2=b2, method=args.method,
                                          ours_unc_variant="total", xyz_reduce="trace")
            _, unc_a = maybe_align_for_error(outs.pred_xyz, outs.unc_map, estimate_sim3(outs.pred_xyz, gt, mask),
                                             "trace")
            lu = np.log10(unc_a[0].clamp_min(1e-30).cpu().numpy())
            p = np.median(lu, axis=0)
            profiles.append(p - median_filter(p, size=DETREND, mode="nearest"))
            if i % 500 == 0:
                print(f"[{i}/{len(idx)}] {time.time() - t0:.0f}s", flush=True)

    ps = np.array([pair_seam(q) for q in profiles])
    prof = np.mean(profiles, axis=0)
    result = {"ckpt": args.ckpt, "method": args.method, "benchmark": args.benchmark, "n_pairs": len(idx),
              "res": f"{H}x{W}",
              "seam": {**seam_stats(prof),
                       "pair_p2p_median": float(np.nanmedian(ps[:, 0])),
                       "pair_ctrl_median": float(np.nanmedian(ps[:, 1])),
                       "pair_p2p_p90": float(np.nanpercentile(ps[:, 0], 90)),
                       "pair_maxwin_median": float(np.nanmedian(ps[:, 2]))}}
    with open(osp.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=1)
    np.save(osp.join(args.out_dir, "seam_profile.npy"), prof)
    np.save(osp.join(args.out_dir, "seam_pair.npy"), ps)
    s = result["seam"]
    print(f"seam per pair {s['pair_p2p_median']:.3f} (control {s['pair_ctrl_median']:.3f}), "
          f"p90 {s['pair_p2p_p90']:.3f}, averaged profile {s['p2p_100_124']:.3f}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
