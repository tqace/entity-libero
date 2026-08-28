#!/usr/bin/env python3
"""Compare raw EntitySAM entities vs official panoptic post-processing (repo impl)."""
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

sys.path.insert(0, os.path.dirname(__file__))
from eval_libero_entitysam import official_panoptic_numpy
from vis_libero_entitysam import PAL_BGR, NPAL, blend, idmap_from_masks


def run_frame0(predictor, clip_dir):
    state = predictor.init_state(video_path=clip_dir, offload_video_to_cpu=True, progress_order=[0])
    predictor.reset_state(state)
    with torch.inference_mode():
        for _fi, _ids, logits, eious in predictor.propagate_in_video(state, start_frame_idx=0):
            masks = (logits[:, 0].float().cpu().numpy() > 0)  # [K,H,W]
            e = eious.float().cpu().numpy()
            return masks, e
    raise RuntimeError("no output")


def panoptic_blend(frame, panoptic_hw, segments, label_min_area=100, alpha=0.45):
    """Color panoptic id map (0=bg). segments: {pan_id: entity_k}."""
    H, W = panoptic_hw.shape
    idmap = panoptic_hw.astype(np.int32)
    out = frame.copy()
    fg = idmap > 0
    if not fg.any():
        return out
    rgb = PAL_BGR[(idmap - 1) % NPAL]
    f = frame[fg].astype(np.float32)
    out[fg] = (f * (1 - alpha) + rgb[fg].astype(np.float32) * alpha).astype(np.uint8)
    for pid in np.unique(idmap[fg]):
        sel = idmap == pid
        if sel.sum() < label_min_area:
            continue
        ys, xs = np.where(sel)
        cy, cx = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])
        ek = segments.get(int(pid), int(pid) - 1)
        cv2.putText(out, f"p{pid}|e{ek}", (cx, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames_dir", required=True)
    ap.add_argument("--ckpt", default="checkpoints/vit-s/model_0009999.pth")
    ap.add_argument("--model_cfg", default="configs/sam2.1_hiera_s.yaml")
    ap.add_argument("--mask_decoder_depth", type=int, default=4)
    ap.add_argument("--out_dir", default="results/raw_vs_panoptic")
    ap.add_argument("--overlap", default="0.7,0.5,0.3")
    args = ap.parse_args()
    overlaps = [float(x) for x in args.overlap.split(",") if x]

    os.makedirs(args.out_dir, exist_ok=True)
    clip = os.path.join(args.out_dir, "clip")
    if os.path.isdir(clip):
        shutil.rmtree(clip)
    os.makedirs(clip)
    frame_path = sorted(
        p for p in os.listdir(args.frames_dir) if p.lower().endswith((".jpg", ".jpeg", ".png"))
    )[0]
    shutil.copy(os.path.join(args.frames_dir, frame_path), os.path.join(clip, "00000.jpg"))
    orig = cv2.imread(os.path.join(args.frames_dir, frame_path))

    from sam2.build_sam import build_sam2_video_query_iou_predictor

    print("loading model...", flush=True)
    t0 = time.time()
    predictor = build_sam2_video_query_iou_predictor(
        args.model_cfg, args.ckpt, device="cpu", mask_decoder_depth=args.mask_decoder_depth,
    )
    predictor.eval()
    print(f"loaded {time.time()-t0:.1f}s", flush=True)

    masks, eious = run_frame0(predictor, clip)  # [K,H,W], [K]
    K, H, W = masks.shape
    masks2d = [masks[k] for k in range(K)]
    areas = masks.reshape(K, -1).mean(1)
    active = [k for k in range(K) if areas[k] > 0]
    order = sorted(active, key=lambda k: -areas[k])
    raw_panel = blend(orig, idmap_from_masks(masks2d, order))

    # eious for panoptic: single-frame => use frame score as proxy for entity score
    eious_full = eious.astype(np.float32)
    masks_bin = masks[:, None, ...]  # [K, T=1, H, W]

    stats = {
        "K": int(K),
        "n_nonempty_raw": int(len(active)),
        "n_eious_ge_0.05": int((eious_full >= 0.05).sum()),
        "panoptic": {},
    }

    panels = [orig, raw_panel]
    labels = ["orig", f"raw({len(active)})"]

    for ov in overlaps:
        pan, segs = official_panoptic_numpy(
            masks_bin, eious_full, overlap_threshold=ov,
            object_mask_threshold=0.05, test_topk_per_image=100,
        )
        pan0 = pan[0]
        n_inst = len(segs)
        cov = float((pan0 > 0).mean())
        stats["panoptic"][str(ov)] = {
            "n_instances": n_inst,
            "pixel_coverage": round(cov, 4),
            "segments": {str(k): int(v) for k, v in segs.items()},
        }
        p = panoptic_blend(orig, pan0, segs)
        panels.append(p)
        labels.append(f"pan@{ov}({n_inst})")

    # 2-row layout if many panels
    n = len(panels)
    row1 = np.concatenate(panels[: min(3, n)], axis=1)
    if n > 3:
        pad = [np.zeros_like(orig)] * (3 - (n - 3))
        row2 = np.concatenate(list(panels[3:]) + pad[: max(0, 3 - (n - 3))], axis=1)
        canvas = np.concatenate([row1, row2], axis=0)
    else:
        pad = [np.zeros_like(orig)] * (3 - n)
        canvas = np.concatenate(panels + pad, axis=1)

    x = 8
    for i, lab in enumerate(labels):
        col = i % 3
        row = i // 3
        cv2.putText(canvas, lab, (col * W + x, row * H + 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)

    out_png = os.path.join(args.out_dir, "raw_vs_panoptic.png")
    cv2.imwrite(out_png, canvas)
    with open(os.path.join(args.out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2), flush=True)
    print(f"wrote {out_png}", flush=True)


if __name__ == "__main__":
    main()
