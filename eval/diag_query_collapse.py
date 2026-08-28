#!/usr/bin/env python3
"""CPU diagnostic: EntitySAM query-point collapse on one LIBERO episode.

Replicates the official 3-frame frame-0 padding, records sampled_point_coords
on the init frame, and writes overlay + metrics.

Example:
  TORCH_HOME=$PWD/.torch_cache python eval/diag_query_collapse.py \\
      --frames_dir datasets/libero10_frames/primary/episode_000000 \\
      --ckpt checkpoints/vit-s/model_0009999.pth \\
      --model_cfg configs/sam2.1_hiera_s.yaml --mask_decoder_depth 4
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import cv2
import numpy as np
import torch

# Local DINOv2 hub: torch.hub still hits github.com to resolve the repo even
# when weights are cached. Prefer a local clone when present.
_HUB_DINOV2 = os.path.join(
    os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch")),
    "hub",
    "facebookresearch_dinov2_main",
)


def _patch_torch_hub_local():
    if not os.path.isdir(_HUB_DINOV2):
        return
    import torch.hub as hub

    orig = hub.load

    def _load(repo_or_dir, *a, **kw):
        if isinstance(repo_or_dir, str) and "facebookresearch/dinov2" in repo_or_dir:
            kw = dict(kw)
            kw["source"] = "local"
            return orig(_HUB_DINOV2, *a, **kw)
        return orig(repo_or_dir, *a, **kw)

    hub.load = _load
    print(f"[hub] using local dinov2 at {_HUB_DINOV2}", flush=True)


def pairwise_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames_dir", required=True)
    ap.add_argument("--ckpt", default="checkpoints/vit-s/model_0009999.pth")
    ap.add_argument("--model_cfg", default="configs/sam2.1_hiera_s.yaml")
    ap.add_argument("--mask_decoder_depth", type=int, default=4)
    ap.add_argument("--out_dir", default="results/libero_cpu_diag")
    ap.add_argument("--n_src", type=int, default=1, help="unique source frames (1 is enough for collapse)")
    ap.add_argument("--cell_px", type=int, default=128, help="grid for unique-cell count (1024 scale)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    src_frames = sorted(
        p for p in os.listdir(args.frames_dir) if p.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    if len(src_frames) < args.n_src:
        raise SystemExit(f"need >= {args.n_src} frames in {args.frames_dir}")

    clip = os.path.join(args.out_dir, "clip")
    if os.path.isdir(clip):
        shutil.rmtree(clip)
    os.makedirs(clip)
    for i, name in enumerate(src_frames[: args.n_src]):
        shutil.copy(os.path.join(args.frames_dir, name), os.path.join(clip, f"{i:05d}.jpg"))

    T = args.n_src
    # Init-frame sampling only needs frame 0. Skip official padding so CPU
    # never enters the maskmem bf16 path.
    progress_order = list(range(T))
    print(f"clip {T} frames, progress_order={progress_order}", flush=True)

    _patch_torch_hub_local()
    from sam2.build_sam import build_sam2_video_query_iou_predictor

    device = "cpu"
    t0 = time.time()
    print(f"loading {args.ckpt} on {device} ...", flush=True)
    predictor = build_sam2_video_query_iou_predictor(
        args.model_cfg,
        args.ckpt,
        device=device,
        mask_decoder_depth=args.mask_decoder_depth,
    )
    predictor.eval()
    print(f"model loaded in {time.time() - t0:.1f}s", flush=True)

    t1 = time.time()
    state = predictor.init_state(
        video_path=clip,
        offload_video_to_cpu=True,
        progress_order=progress_order,
    )
    predictor.reset_state(state)

    first_logits = None
    first_eious = None
    n_yield = 0
    with torch.inference_mode():
        for frame_idx, _ids, logits, eious in predictor.propagate_in_video(
            state, start_frame_idx=0
        ):
            n_yield += 1
            pts = predictor.sampled_point_coords
            print(
                f"  yield#{n_yield} frame_idx={frame_idx} logits={tuple(logits.shape)} "
                f"pts={None if pts is None else tuple(pts.shape)}",
                flush=True,
            )
            first_logits = logits.float().cpu()
            first_eious = eious.float().cpu().numpy()
            init_pts = pts.detach().float().cpu().numpy()[0]  # [K, 2]
            break

    print(f"propagate {n_yield} yields in {time.time() - t1:.1f}s", flush=True)
    if first_logits is None or init_pts is None:
        raise SystemExit("did not collect init-frame outputs")

    K = first_logits.shape[0]
    masks = (first_logits[:, 0] > 0).numpy()  # [K, h, w]
    areas = masks.reshape(K, -1).mean(1)
    cells = np.floor(init_pts / args.cell_px).astype(int)
    uniq, counts = np.unique(cells, axis=0, return_counts=True)
    dmat = np.linalg.norm(init_pts[:, None, :] - init_pts[None, :, :], axis=-1)
    np.fill_diagonal(dmat, np.inf)
    min_d = float(dmat.min())
    n_identical = int((dmat == 0).sum() // 2)

    order = np.argsort(-areas)
    top2 = order[:2]
    iou_top2 = pairwise_iou(masks[top2[0]], masks[top2[1]])
    # pairwise IoU among nonempty
    nonempty = np.where(areas > 0)[0]
    ious = []
    for i in range(len(nonempty)):
        for j in range(i + 1, len(nonempty)):
            ious.append(pairwise_iou(masks[nonempty[i]], masks[nonempty[j]]))
    mean_pair_iou = float(np.mean(ious)) if ious else 0.0

    metrics = {
        "video": args.frames_dir,
        "n_src_frames": T,
        "progress_order": progress_order,
        "K": int(K),
        "mask_hw": [int(masks.shape[1]), int(masks.shape[2])],
        "unique_cells": int(len(uniq)),
        "cell_px": args.cell_px,
        "cell_occupancy": [{"xy": [int(c[0]), int(c[1])], "n": int(n)} for c, n in zip(uniq, counts)],
        "min_pairwise_dist": min_d,
        "n_identical_pairs": n_identical,
        "n_nonempty_masks": int((areas > 0).sum()),
        "n_eious_ge_0.05": int((first_eious >= 0.05).sum()),
        "area_top2": [float(areas[top2[0]]), float(areas[top2[1]])],
        "iou_top2": iou_top2,
        "mean_pairwise_iou_nonempty": mean_pair_iou,
        "eious_mean": float(first_eious.mean()),
        "eious_max": float(first_eious.max()),
        "pts_xy_mean": init_pts.mean(0).tolist(),
        "pts_xy_std": init_pts.std(0).tolist(),
        "collapse": bool(len(uniq) <= 8 and min_d == 0.0),
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    np.save(os.path.join(args.out_dir, "sampled_points.npy"), init_pts)
    print(json.dumps(metrics, indent=2), flush=True)

    # visualization
    orig = cv2.imread(os.path.join(clip, "00000.jpg"))
    H, W = orig.shape[:2]
    sys.path.insert(0, os.path.dirname(__file__))
    from vis_libero_entitysam import PAL_BGR, blend, idmap_from_masks

    order_k = [int(k) for k in order if areas[k] > 0]
    idmap = idmap_from_masks([masks[k] for k in range(K)], order_k) if order_k else np.zeros((H, W), np.int32)
    overlay = blend(orig, idmap)

    pts_vis = orig.copy()
    scale = W / 1024.0
    for i, (x, y) in enumerate(init_pts):
        # stored as (row-ish, col-ish) from meshgrid ij; draw both interpretations
        cx, cy = int(x * scale), int(y * scale)
        color = PAL_BGR[i % len(PAL_BGR)].tolist()
        cv2.circle(pts_vis, (cx, cy), 4, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(pts_vis, (cx, cy), 5, (255, 255, 255), 1, lineType=cv2.LINE_AA)

    canvas = np.concatenate([orig, overlay, pts_vis], axis=1)
    cv2.putText(canvas, "orig", (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(canvas, "entities", (W + 8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(
        canvas,
        f"50 pts  unique_cells={len(uniq)} minD={min_d:.1f}",
        (2 * W + 8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
    )
    out_png = os.path.join(args.out_dir, "frame0_diag.png")
    cv2.imwrite(out_png, canvas)
    print(f"wrote {out_png}", flush=True)


if __name__ == "__main__":
    main()
