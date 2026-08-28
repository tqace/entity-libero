# Visualization: EntitySAM on LIBERO episodes (vectorized overlay)
#
# 4-panel video per episode:
#   [original]
#   [EntitySAM raw entities: all K queries, colored by entity id, label = entity index]
#   [EntitySAM confident entities only (eious >= 0.05), label = entity index]
#   [YOLOE-pf reference (8x8 upscaled), label = ref object index]
#
# Full-res masks at sampled frames (from masks_sub_full), 8x8-upsampled elsewhere.

import os
import json
import argparse
import numpy as np
import cv2

PAL = np.array([
    [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [255, 0, 255],
    [0, 255, 255], [128, 0, 128], [255, 128, 0], [128, 255, 0], [0, 128, 255],
    [200, 100, 200], [100, 200, 200], [255, 200, 100], [200, 255, 100],
    [100, 100, 255], [255, 100, 100], [100, 255, 100], [100, 100, 100],
    [220, 180, 90], [90, 180, 220], [220, 90, 180], [180, 90, 220],
    [90, 220, 180], [180, 220, 90], [255, 255, 255], [0, 0, 128],
    [128, 128, 0], [128, 0, 128], [0, 128, 0], [0, 0, 255],
    [255, 128, 128], [128, 255, 128], [128, 128, 255], [200, 200, 90],
    [90, 200, 200], [220, 90, 90], [90, 90, 200], [160, 220, 160],
    [220, 160, 90], [90, 160, 220], [220, 90, 160], [160, 90, 220],
    [90, 220, 90], [220, 220, 160], [160, 160, 220], [255, 0, 128],
    [0, 255, 128], [128, 0, 255], [0, 128, 255], [255, 128, 0],
], dtype=np.uint8)  # RGB
PAL_BGR = PAL[:, ::-1]
NPAL = len(PAL)


def idmap_from_masks(masks2d, order):
    """idmap value = entity_id + 1 (true index, not rank). Higher-area entities win overlaps."""
    H, W = masks2d[0].shape
    idmap = np.zeros((H, W), dtype=np.int32)
    for k in order:  # order: descending area
        m = masks2d[k]
        if not m.any():
            continue
        sel = m & (idmap == 0)
        if sel.any():
            idmap[sel] = k + 1
    return idmap


def blend(frame, idmap, a=0.45, label_min_area=100):
    out = frame.copy()
    m = idmap > 0
    if not m.any():
        return out
    rgb = PAL_BGR[(idmap - 1) % NPAL]                 # [H,W,3]
    f = frame[m].astype(np.float32)
    out[m] = (f * (1 - a) + rgb[m].astype(np.float32) * a).astype(np.uint8)
    ids, counts = np.unique(idmap[m], return_counts=True)
    for eid, n in zip(ids, counts):
        if n < label_min_area:
            continue
        ys, xs = np.where(idmap == eid)
        cy, cx = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])
        cv2.putText(out, str(eid - 1), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred_dir', required=True)
    ap.add_argument('--ref_dir', required=True)
    ap.add_argument('--frames_root', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--camera', default='primary')
    ap.add_argument('--episodes', default='7,8,9,10,12,13,17,20')
    ap.add_argument('--eious_thresh', type=float, default=0.05)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    eps = [int(e) for e in args.episodes.split(',') if e]
    W = H = 256

    for ep in eps:
        f = os.path.join(args.pred_dir, f"traj_{ep:06d}.npz")
        rf = os.path.join(args.ref_dir, f"traj_{ep:06d}.npz")
        if not os.path.exists(f):
            print(f"skip {ep}: no pred", flush=True)
            continue
        z = np.load(f)
        ref = {k: v for k, v in np.load(rf).items()}
        T = z['area_frac'].shape[1]
        epdir = os.path.join(args.frames_root, f"episode_{ep:06d}")
        frames = sorted(p for p in os.listdir(epdir) if p.endswith('.jpg'))

        K = z['area_frac'].shape[0]
        # EAGER-load (NpzFile re-decompresses per key access)
        eious = z['eious']
        area_frac = z['area_frac']
        m8 = z['masks8x8']
        allbin = z['all_bin'] if 'all_bin' in z.files else None
        subfull = z['masks_sub_full'] if 'masks_sub_full' in z.files else None
        sub_idx = z['sub_idx']
        sub_set = {int(i): p for p, i in enumerate(sub_idx)}
        keep_conf = eious >= args.eious_thresh

        ref_occ = ref[f'{args.camera}'].reshape(T, 10, 64)
        ref_cnt = ref[f'{args.camera}_count']

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        vw = cv2.VideoWriter(os.path.join(args.out_dir, f"ep{ep:06d}_{args.camera}.mp4"),
                             fourcc, 20, (W * 4, H))
        stats = []
        for t in range(T):
            frame = cv2.resize(cv2.imread(os.path.join(epdir, frames[t])), (W, H))

            # ---- masks this frame (full-res: all_bin if saved, else sampled full, else 8x8) ----
            if allbin is not None:
                masks2d = [allbin[k, t].astype(bool) for k in range(K)]
                areas = area_frac[:, t] * (H * W)
            elif subfull is not None and t in sub_set:
                si = sub_set[t]
                masks2d = [subfull[k, si].astype(bool) for k in range(K)]
                areas = area_frac[:, t] * (H * W)
            else:
                e8 = m8[:, t]
                masks2d = [cv2.resize(e8[k].reshape(8, 8).astype(np.uint8), (W, H),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
                           if e8[k].any() else np.zeros((H, W), bool) for k in range(K)]
                areas = (e8 > 0).sum(1) * 32 * 32
            active = [k for k in range(K) if areas[k] > 0]

            # panel 2: all entities
            order2 = sorted(active, key=lambda k: -areas[k])
            idmap2 = idmap_from_masks(masks2d, order2) if order2 else np.zeros((H, W), np.int32)
            p2 = blend(frame, idmap2)

            # panel 3: confident entities only
            active3 = [k for k in active if keep_conf[k]]
            order3 = sorted(active3, key=lambda k: -areas[k])
            idmap3 = idmap_from_masks(masks2d, order3) if order3 else np.zeros((H, W), np.int32)
            p3 = blend(frame, idmap3)

            # panel 4: YOLOE reference
            r_masks = []
            r_areas = []
            for i in range(ref_cnt[t]):
                c8 = ref_occ[t, i] > 0
                m = (cv2.resize(c8.reshape(8, 8).astype(np.uint8), (W, H),
                                interpolation=cv2.INTER_NEAREST) > 0) if c8.any() else np.zeros((H, W), bool)
                r_masks.append(m)
                r_areas.append(int(m.sum()))
            r_order = sorted((i for i in range(len(r_areas)) if r_areas[i] > 0),
                             key=lambda i: -r_areas[i])
            ridmap = idmap_from_masks(r_masks, r_order) if r_order else np.zeros((H, W), np.int32)
            p4 = blend(frame, ridmap, label_min_area=20)

            cv2.putText(p2, f"EntitySAM all (ep{ep} f{t})", (4, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            cv2.putText(p3, f"confident only (eious>={args.eious_thresh:g})", (4, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            cv2.putText(p4, "YOLOE-pf ref", (4, 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

            stats.append(dict(frame=t, n_entities=len(active), n_confident=len(active3),
                              n_ref=int(ref_cnt[t])))
            vw.write(np.hstack([frame, p2, p3, p4]))
        vw.release()
        json.dump(stats, open(os.path.join(args.out_dir, f"ep{ep:06d}_{args.camera}.json"), 'w'))
        print(f"saved ep{ep:06d}", flush=True)

    print("VIS DONE", flush=True)


if __name__ == '__main__':
    main()
