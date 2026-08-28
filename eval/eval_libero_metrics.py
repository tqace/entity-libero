# Metrics: EntitySAM on LIBERO vs YOLOE-pf reference (8x8 occupancy)
#
# Focus: (1) 漏检 missed detection, (2) mask 一致性 consistency.
#
# Inputs:
#   --pred_dir    EntitySAM npz dir (eval_libero_entitysam.py output)
#   --ref_dir     YOLOE-pf raw npz dir (OC-VLA/results/libero10_yoloe_pf)
#   --ep_task     json ep->task map
#   --camera      primary | wrist
#
# Reference semantics: ref npz keys <cam> [T,10,8,8] uint8 + <cam>_count [T]
# (per-mask 8x8 cell occupancy, one-hot-ish per object; a cell may appear in
#  multiple objects). EntitySAM side: union of all entity 8x8 masks.

import os
import json
import argparse
import numpy as np

OBJ_THRESH = 0.5      # object "detected" if >=50% of its cells covered by EntitySAM
OBJ_MISS_THRESH = 0.3 # "hard miss" if <30% covered
MIN_PRESENCE = 3      # entities with <3 present frames are ignored for consistency
EIOUS_KEEP = 0.05     # official-style score threshold for the "filtered" view


def load_pred(d, ep):
    f = os.path.join(d, f"traj_{ep:06d}.npz")
    if not os.path.exists(f):
        return None
    z = np.load(f)
    return z


def episode_metrics(z, ref, cam):
    T = z['area_frac'].shape[1]
    ref_occ = ref[f'{cam}']          # [T,10,64] (10,8,8 reshaped)
    ref_cnt = ref[f'{cam}_count']    # [T]
    if ref_occ.shape[0] != T:
        return None  # frame count mismatch (e.g. re-encoded source video)
    ref_occ = ref_occ.reshape(ref_occ.shape[0], ref_occ.shape[1], 64)
    E = z['masks8x8']                # [K,T,64]
    K = E.shape[0]

    # ---------- union masks ----------
    R = (ref_occ > 0).any(1)         # [T,64] any ref object covers cell
    E_u = (E > 0).any(0)             # [T,64] any entity covers cell
    Rn = R.sum(1); En = E_u.sum(1)
    inter = (R & E_u).sum(1)
    recall_f = np.where(Rn > 0, inter / np.maximum(Rn, 1), np.nan)
    precision_f = np.where(En > 0, inter / np.maximum(En, 1), np.nan)
    union_f = (R | E_u).sum(1)
    iou_f = np.where(union_f > 0, inter / np.maximum(union_f, 1), 0.0)

    # ---------- union masks, official-style filtered entities (eious >= 0.05, top-100) ----------
    keep = z['eious'] >= max(EIOUS_KEEP, np.sort(z['eious'])[-min(K, 100)])
    E_u_f = (E[keep].any(0)) if keep.any() else np.zeros_like(E_u)
    En_f = E_u_f.sum(1)
    inter_f = (R & E_u_f).sum(1)
    recall_f_f = np.where(Rn > 0, inter_f / np.maximum(Rn, 1), np.nan)
    precision_f_f = np.where(En_f > 0, inter_f / np.maximum(En_f, 1), np.nan)
    union_f_f = (R | E_u_f).sum(1)
    iou_f_f = np.where(union_f_f > 0, inter_f / np.maximum(union_f_f, 1), 0.0)

    # ---------- per ref-object coverage (raw union & filtered union) ----------
    covered_fracs = []
    covered_fracs_f = []
    n_ref_objs = 0
    for t in range(T):
        n = ref_cnt[t]
        for i in range(n):
            cells = ref_occ[t, i] > 0
            if not cells.any():
                continue
            n_ref_objs += 1
            cov = (cells & E_u[t]).sum() / cells.sum()
            cov_f = (cells & E_u_f[t]).sum() / cells.sum()
            covered_fracs.append(cov)
            covered_fracs_f.append(cov_f)
    covered_fracs = np.array(covered_fracs)
    covered_fracs_f = np.array(covered_fracs_f)
    obj_recall = float((covered_fracs >= OBJ_THRESH).mean()) if n_ref_objs else float('nan')
    obj_hard_miss = float((covered_fracs < OBJ_MISS_THRESH).mean()) if n_ref_objs else float('nan')
    obj_recall_f = float((covered_fracs_f >= OBJ_THRESH).mean()) if n_ref_objs else float('nan')
    obj_hard_miss_f = float((covered_fracs_f < OBJ_MISS_THRESH).mean()) if n_ref_objs else float('nan')

    # ---------- fragmentation: #distinct entities covering each detected ref object ----------
    frag = []
    for t in range(T):
        n = ref_cnt[t]
        for i in range(n):
            cells = (ref_occ[t, i] > 0).reshape(64)
            if not cells.any():
                continue
            if (cells & E_u[t]).sum() / cells.sum() < OBJ_THRESH:
                continue  # only count covered objects
            cov_k = (E[:, t] > 0) & cells[None, :]          # [K,64]
            n_ent = int((cov_k.sum(1) > 0).sum())
            frag.append(n_ent)
    frag = np.array(frag)
    frag_mean = float(frag.mean()) if len(frag) else float('nan')
    frag_multi = float((frag > 1).mean()) if len(frag) else float('nan')  # >1 entity per object

    # ---------- union-level never-covered cells (persistent misses) ----------
    R_union = R.any(0); E_union = E_u.any(0)
    never = int((R_union & ~E_union).sum())
    union_recall = float((R_union & E_union).sum() / max(R_union.sum(), 1))
    E_union_f = E_u_f.any(0)
    never_f = int((R_union & ~E_union_f).sum())
    union_recall_f = float((R_union & E_union_f).sum() / max(R_union.sum(), 1))

    # ---------- per-entity consistency ----------
    pres = z['area_frac'] > 0                     # [K,T]
    iou_c = z['iou_consec']                        # [K,T]
    eious = z['eious']                             # [K]
    S = len(z['sub_idx'])
    cellj = z['cellj_sub']                         # [K,S,S]
    iou_sub = z.get('iou_sub')                     # [K,S,S] or None

    ent = []
    for k in range(K):
        p = pres[k]
        n_pres = int(p.sum())
        if n_pres < MIN_PRESENCE:
            continue
        first, last = int(np.argmax(p)), T - 1 - int(np.argmax(p[::-1]))
        continuity = n_pres / (last - first + 1)
        # reappearance count: present after a gap (transitions absent->present, t>first)
        d = np.diff(p.astype(int))
        reappear = int(((d == 1) & (np.arange(1, T) > first)).sum())
        ic = iou_c[k][1:T]
        both = pres[k, 1:] & pres[k, :T-1]
        ic = ic[both]
        cj = cellj[k]
        iu = iou_sub[k] if iou_sub is not None else None
        rec = dict(
            k=k, eious=float(eious[k]), n_pres=n_pres, T=T,
            first=first, last=last, continuity=continuity, reappear=reappear,
            mean_iou_consec=float(ic.mean()) if len(ic) else float('nan'),
            min_iou_consec=float(ic.min()) if len(ic) else float('nan'),
            p10_iou_consec=float(np.percentile(ic, 10)) if len(ic) else float('nan'),
            area_cv=float(z['area_frac'][k][p].std() / max(z['area_frac'][k][p].mean(), 1e-6)),
            mean_cellj=float(((cj.sum() - np.trace(cj)) / (S * (S - 1))) if S > 1 else float('nan')),
        )
        if iu is not None:
            rec['mean_iou_sub'] = float((iu.sum() - np.trace(iu)) / (S * (S - 1)))
        ent.append(rec)

    def agg(recs):
        if not recs:
            return None
        g = lambda key: float(np.nanmean([r[key] for r in recs]))
        return dict(
            n=len(recs),
            mean_eious=g('eious'), mean_continuity=g('continuity'),
            mean_reappear=g('reappear'),
            mean_iou_consec=g('mean_iou_consec'),
            min_iou_consec_p25=float(np.nanpercentile([r['min_iou_consec'] for r in recs], 25)),
            mean_cellj=g('mean_cellj'),
            mean_area_cv=g('area_cv'),
            mean_iou_sub=(g('mean_iou_sub') if 'mean_iou_sub' in recs[0] else None),
        )

    return dict(
        T=T, K=K,
        frame_recall=float(np.nanmean(recall_f)),
        frame_precision=float(np.nanmean(precision_f)),
        frame_iou=float(np.nanmean(iou_f)),
        frame_recall_f=float(np.nanmean(recall_f_f)),
        frame_precision_f=float(np.nanmean(precision_f_f)),
        frame_iou_f=float(np.nanmean(iou_f_f)),
        obj_recall=obj_recall, obj_hard_miss=obj_hard_miss,
        obj_recall_f=obj_recall_f, obj_hard_miss_f=obj_hard_miss_f,
        frag_mean=frag_mean, frag_multi=frag_multi,
        n_ref_objs=int(n_ref_objs),
        union_recall=union_recall, never_covered_cells=never,
        union_recall_f=union_recall_f, never_covered_cells_f=never_f,
        n_ref_cells=int(R_union.sum()),
        n_active_entities=len(ent),
        entities_raw=agg(ent),
        entities_filtered=agg([r for r in ent if r['eious'] >= EIOUS_KEEP]),
        n_filtered=sum(1 for r in ent if r['eious'] >= EIOUS_KEEP),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred_dir', required=True)
    ap.add_argument('--ref_dir', required=True)
    ap.add_argument('--ep_task', required=True)
    ap.add_argument('--camera', default='primary')
    ap.add_argument('--out_json', default='')
    args = ap.parse_args()

    ep_task = json.load(open(args.ep_task))
    eps = sorted(int(f.split('_')[1].split('.')[0])
                 for f in os.listdir(args.pred_dir) if f.endswith('.npz'))
    per_ep = {}
    for ep in eps:
        z = load_pred(args.pred_dir, ep)
        rf = os.path.join(args.ref_dir, f"traj_{ep:06d}.npz")
        if z is None or not os.path.exists(rf):
            continue
        ref = {k: v for k, v in np.load(rf).items()}
        m = episode_metrics(z, ref, args.camera)
        if m is None:
            print(f"skip ep{ep:06d}: T mismatch")
            continue
        m['task'] = ep_task.get(str(ep), -1)
        per_ep[ep] = m

    def group(recs):
        if not recs:
            return None
        keys_num = ['T', 'K', 'frame_recall', 'frame_precision', 'frame_iou',
                    'frame_recall_f', 'frame_precision_f', 'frame_iou_f',
                    'obj_recall', 'obj_hard_miss', 'obj_recall_f', 'obj_hard_miss_f',
                    'frag_mean', 'frag_multi',
                    'union_recall', 'union_recall_f',
                    'never_covered_cells', 'never_covered_cells_f',
                    'n_ref_objs', 'n_active_entities', 'n_filtered']
        out = {k: float(np.nanmean([r[k] for r in recs])) for k in keys_num}
        out['n_eps'] = len(recs)
        for view in ['entities_raw', 'entities_filtered']:
            sub = [r[view] for r in recs if r[view] is not None]
            if sub:
                kk = [k for k in sub[0] if k != 'n' and all(s.get(k) is not None for s in sub)]
                out[view] = {k: float(np.nanmean([s[k] for s in sub])) for k in kk}
        return out

    tasks = {}
    for ep, m in per_ep.items():
        tasks.setdefault(m['task'], []).append(m)
    per_task = {t: group(v) for t, v in sorted(tasks.items())}
    multi = group([m for m in per_ep.values() if m['task'] in (4, 5, 6, 7)])
    single = group([m for m in per_ep.values() if m['task'] not in (4, 5, 6, 7)])

    summary = dict(
        camera=args.camera,
        overall=group(list(per_ep.values())),
        multi_object_tasks_4567=multi,
        single_object_tasks=single,
        per_task=per_task,
    )
    if args.out_json:
        json.dump(summary, open(args.out_json, 'w'), indent=1, default=float)
        print(f"saved {args.out_json}")
    print(json.dumps(summary, indent=1, default=float))


if __name__ == '__main__':
    main()
