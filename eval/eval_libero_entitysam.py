# EntitySAM inference on LIBERO episodes (primary/wrist 256x256, 20fps)
#
# Replicates the official eval/eval_vipseg_entity_seg.py flow exactly
# (3-frame padding of frame 0, propagate_in_video from frame 0, bf16 autocast),
# but streams per-frame masks to CPU at 256x256 to keep GPU memory bounded,
# and saves compact per-entity tensors for offline metric computation.
#
# NOTE on logits: propagate_in_video yields mask LOGITS (official applies
# .sigmoid() after interpolating). Binarization here: logit > 0.
#
# Per-episode output (npz):
#   masks8x8   [K, T, 64] uint8     per-entity 8x8 cell occupancy (block coverage > cell_thresh)
#   area_frac  [K, T]   float32     per-entity mask area / frame area (0 => absent)
#   eious      [K]      float32     EntitySAM entity score (mean pred_eiou over T+3 frames)
#   iou_consec [K, T]   float32     IoU(entity@t, entity@t-1); -1 on first present frame
#   cellj_sub  [K, S, S] float32    Jaccard of 8x8 cell sets over S evenly-sampled frames
#   sub_idx    [S]      int32       sampled frame indices
#   (vis episodes only)
#   iou_sub        [K, S, S] float32  full-res IoU over sampled frames
#   masks_sub_full [K, S, 256, 256] uint8
#   panoptic       [T, 256, 256] uint16  official-style post-processed (numpy re-impl)
#   meta (json sidecar): episode, camera, T, K, timing
#
# Usage (one process per GPU, 1-2 per GPU possible):
#   cd EntitySAM && CUDA_VISIBLE_DEVICES=$gpu TORCH_HOME=... python eval/eval_libero_entitysam.py \
#     --ckpt_dir checkpoints/vit-l --model_cfg configs/sam2.1_hiera_l.yaml --mask_decoder_depth 8 \
#     --frames_root datasets/libero10_frames/primary --out_dir results/libero10_entitysam_vitl/primary \
#     --shard $i --num_shards 16 --vis_episodes 7,8,9,10,12,13,17,20

import os
import json
import time
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from sam2.build_sam import build_sam2_video_query_iou_predictor


def official_panoptic_numpy(masks_bin, eious, overlap_threshold=0.7,
                            object_mask_threshold=0.05,
                            test_topk_per_image=100, seed=0):
    """Numpy CPU re-implementation of eval_vipseg_entity_seg.inference_video_vps_save_results.

    masks_bin: [K, T, H, W] bool (sigmoid > 0.5 at video res)
    Returns panoptic [T, H, W] uint16 (0 = bg) and {panoptic_id: entity_k}.
    """
    rng = np.random.RandomState(seed)
    K, T, H, W = masks_bin.shape
    scores = eious.astype(np.float32)

    keep = scores >= max(object_mask_threshold,
                         np.sort(scores)[-min(K, test_topk_per_image)])
    keep = np.where(keep)[0]
    panoptic = np.zeros((T, H, W), dtype=np.uint16)
    segments = {}
    if len(keep) == 0:
        return panoptic, segments

    # mask quality score (official: calculate_mask_quality_scores on cur_masks[:, ::5]);
    # approximate with temporal area stability
    areas = masks_bin[keep].reshape(len(keep), T, -1).sum(-1).astype(np.float32)
    amean = areas.mean(1, keepdims=True)
    denom = np.maximum(amean, 1.0)
    quality = (1.0 - np.abs(areas - amean).mean(1) / denom.mean(1)).astype(np.float32)

    cur_scores = scores[keep] + 0.5 * quality
    prob_masks = masks_bin[keep].astype(np.float32) * cur_scores[:, None, None, None]
    cur_mask_ids = prob_masks.argmax(0)  # [T, H, W] index into keep
    cur_mask_ids[prob_masks.max(0) == 0] = -1
    del prob_masks

    current_id = 0
    for i, k in enumerate(keep):
        m = (cur_mask_ids == i) & masks_bin[k]
        mask_area = int((cur_mask_ids == i).sum())
        original_area = int(masks_bin[k].sum())
        if mask_area > 0 and original_area > 0 and int(m.sum()) > 0:
            if mask_area / original_area < overlap_threshold:
                continue
            current_id += 1
            panoptic[m] = current_id
            segments[current_id] = int(k)
    return panoptic, segments


@torch.inference_mode()
def run_episode(predictor, epdir, T, out_size, args, ep, keep_all):
    """Run EntitySAM on one episode. Returns (save_dict, meta_dict)."""
    t0 = time.time()
    progress_order = [0, 0, 0] + list(range(T))
    state = predictor.init_state(video_path=epdir, progress_order=progress_order)
    predictor.reset_state(state)

    sub_idx = np.linspace(0, T - 1, min(args.n_sub, T)).astype(int)

    K = None
    masks8 = None
    area_frac = None
    iou_consec = None
    eious_sum = None
    prev_bin = None
    all_bin = None
    n_frames = 0

    for out_idx, _, out_logits, pred_eiou in predictor.propagate_in_video(state, start_frame_idx=0):
        if K is None:
            K = out_logits.shape[0]
            masks8 = np.zeros((K, T, 64), dtype=np.uint8)
            area_frac = np.zeros((K, T), dtype=np.float32)
            iou_consec = np.full((K, T), -1.0, dtype=np.float32)
            eious_sum = np.zeros(K, dtype=np.float32)
            if keep_all:
                all_bin = np.zeros((K, T, 256, 256), dtype=np.uint8)

        # first 3 yielded frames are the official padding copies of frame 0
        eious_sum += pred_eiou.float().cpu().numpy()
        if n_frames < 3:
            n_frames += 1
            continue
        t = n_frames - 3
        with torch.no_grad():
            lo = out_logits.squeeze(1)  # [K, 1, h, w] -> [K, h, w] (official cats the 1-dim into time)
            if lo.shape[-2:] != tuple(out_size):
                lo = F.interpolate(lo, size=out_size, mode='bilinear', align_corners=False)
            mb = (lo > 0).cpu().numpy()           # [K, 256, 256] bool (logits; sigmoid>0.5 <=> logit>0)
        del lo, out_logits
        eious_sum += pred_eiou.float().cpu().numpy()

        cov = mb.reshape(K, 8, 32, 8, 32).astype(np.float32).mean(axis=(2, 4))
        masks8[:, t] = (cov > args.cell_thresh).reshape(K, 64).astype(np.uint8)
        area_frac[:, t] = mb.reshape(K, -1).mean(axis=1).astype(np.float32)

        if t > 0:
            inter = (prev_bin & mb).reshape(K, -1).sum(1)
            union = (prev_bin | mb).reshape(K, -1).sum(1)
            iou_consec[:, t] = np.where(union > 0,
                                        inter / np.maximum(union, 1), 0.0).astype(np.float32)
        prev_bin = mb
        if keep_all:
            all_bin[:, t] = mb.astype(np.uint8)
        n_frames += 1
    del state, prev_bin
    torch.cuda.empty_cache()

    assert n_frames == T + 3, f"{n_frames} != {T + 3}"
    eious = (eious_sum / (T + 3)).astype(np.float32)  # official: mean over all T+3 yielded frames

    # sparse 8x8 Jaccard over sampled frames (from masks8x8, always available)
    S = len(sub_idx)
    cellj_sub = np.zeros((K, S, S), dtype=np.float32)
    for k in range(K):
        Cs = masks8[k, sub_idx].astype(bool)  # [S, 64]
        for a in range(S):
            for b in range(a, S):
                ci = int((Cs[a] & Cs[b]).sum()); cu = int((Cs[a] | Cs[b]).sum())
                v = ci / cu if cu > 0 else 1.0
                cellj_sub[k, a, b] = v
                cellj_sub[k, b, a] = v

    save = dict(
        masks8x8=masks8, area_frac=area_frac, eious=eious,
        iou_consec=iou_consec, cellj_sub=cellj_sub, sub_idx=sub_idx,
    )
    if keep_all:
        iou_sub = np.zeros((K, S, S), dtype=np.float32)
        sub_full = all_bin[:, sub_idx]
        for k in range(K):
            for a in range(S):
                for b in range(a, S):
                    A = sub_full[k, a].astype(bool)
                    B = sub_full[k, b].astype(bool)
                    inter = int((A & B).sum()); union = int((A | B).sum())
                    v = inter / union if union > 0 else 0.0
                    iou_sub[k, a, b] = v
                    iou_sub[k, b, a] = v
        panoptic, _segs = official_panoptic_numpy(all_bin, eious)
        save['iou_sub'] = iou_sub
        save['masks_sub_full'] = sub_full
        save['panoptic'] = panoptic
        if args.save_all:
            # full-res binary masks for EVERY frame (for faithful visualization)
            save['all_bin'] = all_bin
        del all_bin

    meta = dict(episode=ep, camera=args.camera, T=T, K=K,
                cell_thresh=args.cell_thresh,
                infer_sec=round(time.time() - t0, 1))
    return save, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt_dir', default='checkpoints/vit-l')
    ap.add_argument('--model_cfg', default='configs/sam2.1_hiera_l.yaml')
    ap.add_argument('--mask_decoder_depth', type=int, default=8)
    ap.add_argument('--frames_root', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--camera', default='primary')
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num_shards', type=int, default=1)
    ap.add_argument('--episodes', default='', help='comma list; default all in frames_root')
    ap.add_argument('--cell_thresh', type=float, default=0.25)
    ap.add_argument('--n_sub', type=int, default=30, help='sampled frames for sparse IoU/Jaccard')
    ap.add_argument('--vis_episodes', default='', help='comma list; also save full-res sampled masks + panoptic')
    ap.add_argument('--save_all', action='store_true', help='vis episodes: also save full-res binary masks for ALL frames')
    args = ap.parse_args()

    torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ckpt = os.path.join(args.ckpt_dir, 'model_0009999.pth')
    print(f"loading {ckpt} ...", flush=True)
    t0 = time.time()
    predictor = build_sam2_video_query_iou_predictor(
        args.model_cfg, ckpt, mask_decoder_depth=args.mask_decoder_depth)
    print(f"model loaded in {time.time()-t0:.1f}s", flush=True)

    all_eps = sorted(int(d.split('_')[1]) for d in os.listdir(args.frames_root)
                     if d.startswith('episode_'))
    if args.episodes:
        all_eps = [int(e) for e in args.episodes.split(',') if e]
    all_eps = [e for i, e in enumerate(all_eps) if i % args.num_shards == args.shard]
    vis_eps = set(int(e) for e in args.vis_episodes.split(',') if e)

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"shard {args.shard}/{args.num_shards}: {len(all_eps)} episodes "
          f"(vis: {sorted(vis_eps & set(all_eps))})", flush=True)

    n_done = 0
    n_fail = 0
    for ep in tqdm(all_eps, desc=f"episodes gpu{args.shard}"):
        epdir = os.path.join(args.frames_root, f"episode_{ep:06d}")
        frame_names = sorted(p for p in os.listdir(epdir) if p.endswith('.jpg'))
        T = len(frame_names)
        out_size = (256, 256)
        t0 = time.time()
        try:
            save, meta = run_episode(predictor, epdir, T, out_size, args, ep,
                                     keep_all=(ep in vis_eps))
        except torch.cuda.OutOfMemoryError as e:
            n_fail += 1
            tqdm.write(f"ep{ep:06d} OOM: {str(e)[:200]}")
            torch.cuda.empty_cache()
            continue
        except Exception as e:
            n_fail += 1
            import traceback
            traceback.print_exc()
            tqdm.write(f"ep{ep:06d} FAILED: {str(e)[:200]}")
            torch.cuda.empty_cache()
            continue
        np.savez_compressed(os.path.join(args.out_dir, f"traj_{ep:06d}.npz"), **save)
        with open(os.path.join(args.out_dir, f"traj_{ep:06d}.meta.json"), 'w') as f:
            json.dump(meta, f)
        n_done += 1
        tqdm.write(f"ep{ep:06d} T={T} K={meta['K']} {time.time()-t0:.1f}s")

    print(f"SHARD {args.shard} DONE: {n_done} ok, {n_fail} failed", flush=True)


if __name__ == '__main__':
    main()
