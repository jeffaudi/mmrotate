# Copyright (c) OpenMMLab. All rights reserved.
"""Eval DOTA-15 mAP (VOC 11-pt) on a val folder using tiled inference.

Sliding-window inference matches ``demo/huge_image_demo.py`` (``inference_detector_by_patches``):
``patch_sizes`` / ``patch_steps`` / ``img_ratios``, then patch predictions are merged on the
full image with rotated NMS (``merge_nms_type``, default IoU **0.5** for the merge step).

mAP is computed on full-image label files; the match IoU for AP is set by ``--iou-metric``
(default 0.1, DOTA test server).

Usage:
    python tools/eval_dota15_val_fullimg.py \\
        configs/rotated_faster_rcnn/rotated-faster-rcnn-le90_r50_fpn_1x_dota.py \\
        ./checkpoints/rotated_faster_rcnn_r50_fpn_1x_dota_le90-0393aa5c.pth \\
        --val-root /path/to/val/ \\
        --device cuda:0
"""
from __future__ import annotations

import argparse
import glob
import os.path as osp
from typing import List, Optional, Tuple

import numpy as np
import torch
from mmdet.apis import init_detector
from mmdet.utils import register_all_modules as register_mmdet_modules

from mmrotate.apis import inference_detector_by_patches
from mmrotate.evaluation import eval_rbbox_map
from mmrotate.structures.bbox import qbox2rbox
from mmrotate.utils import register_all_modules

CLASSES: Tuple[str, ...] = (
    'plane', 'baseball-diamond', 'bridge', 'ground-track-field',
    'small-vehicle', 'large-vehicle', 'ship', 'tennis-court',
    'basketball-court', 'storage-tank', 'soccer-ball-field', 'roundabout',
    'harbor', 'swimming-pool', 'helicopter',
)


def parse_dota_label_txt(
        path: str,
        drop_unknown: bool = True,
        diff_thr: int = 100) -> Tuple[Optional[dict], int]:
    """Build eval annotation dict; skip v1.5+ only classes if ``drop_unknown``.

    Returns:
        ann dict (or None if no valid boxes), and count of dropped lines.
    """
    cls_map = {c: i for i, c in enumerate(CLASSES)}
    labels_list: List[int] = []
    bboxes: List[torch.Tensor] = []
    ignore_labels: List[int] = []
    ignore_bboxes: List[torch.Tensor] = []
    dropped = 0
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            coords = [float(p) for p in parts[:8]]
            name = parts[8]
            diff = int(parts[9]) if len(parts) > 9 else 0
            if name not in cls_map:
                if drop_unknown:
                    dropped += 1
                    continue
                raise KeyError(
                    f'Unknown class {name!r} in {path!r} (set'
                    ' --no-drop-unknown to error instead of skip).')
            q = torch.tensor(coords, dtype=torch.float32).view(1, 8)
            r = qbox2rbox(q)
            r_np = r.numpy()
            if diff > diff_thr:
                ignore_bboxes.append(torch.from_numpy(r_np))
                ignore_labels.append(cls_map[name])
            else:
                bboxes.append(torch.from_numpy(r_np))
                labels_list.append(cls_map[name])
    zr = np.zeros((0, 5), dtype=np.float64)
    if bboxes:
        bboxes_t = torch.cat(bboxes, 0)
        pos_b = bboxes_t.cpu().numpy().astype(np.float64)
        pos_l = np.array(labels_list, dtype=np.int64)
    else:
        pos_b, pos_l = zr, np.empty(0, dtype=np.int64)
    if ignore_bboxes:
        ign_b = (
            torch.cat(ignore_bboxes, 0).cpu().numpy().astype(np.float64))
        ign_l = np.array(ignore_labels, dtype=np.int64)
    else:
        ign_b, ign_l = zr, np.empty(0, dtype=np.int64)
    if pos_b.size == 0 and ign_b.size == 0:
        return None, dropped
    ann = dict(
        labels=pos_l, bboxes=pos_b, bboxes_ignore=ign_b, labels_ignore=ign_l)
    return ann, dropped


def det_sample_to_per_class(pred) -> List[np.ndarray]:
    inst = pred.pred_instances
    b = inst.bboxes
    b_np = b.cpu().numpy() if isinstance(b, torch.Tensor) else b
    score = inst.scores.cpu().numpy() if torch.is_tensor(inst.scores) else (
        np.asarray(inst.scores))
    labels = inst.labels
    if torch.is_tensor(labels):
        labels = labels.cpu().numpy()
    dets: List[np.ndarray] = []
    n_cls = len(CLASSES)
    for c in range(n_cls):
        idx = np.where(labels == c)[0]
        if len(idx) == 0:
            dets.append(np.zeros((0, 6), dtype=np.float32))
        else:
            bb = b_np[idx]
            sc = score[idx].reshape(-1, 1)
            dets.append(np.hstack([bb, sc]).astype(np.float32))
    return dets


def main():
    # CLI mirrors ``demo/huge_image_demo.py`` for sliding-window + merge NMS.
    p = argparse.ArgumentParser()
    p.add_argument('config', help='Test config (same as tools/test.py)')
    p.add_argument('checkpoint', help='Checkpoint .pth')
    p.add_argument(
        '--val-root',
        required=True,
        help='e.g. /data/DOTA-v1.0/val with subdirs images/ and labels/')
    p.add_argument(
        '--patch_sizes',
        type=int,
        nargs='+',
        default=[1024],
        help='Patch window edge length(s), same as huge_image_demo')
    p.add_argument(
        '--patch_steps',
        type=int,
        nargs='+',
        default=[824],
        help='Sliding step(s); 824 with 1024 gives ~200px overlap (DOTA split convention)')
    p.add_argument(
        '--img_ratios',
        type=float,
        nargs='+',
        default=[1.0],
        help='Multi-scale factors for windows (same as huge_image_demo)')
    p.add_argument(
        '--merge_iou_thr',
        type=float,
        default=0.5,
        help='IoU for rotated NMS when merging patch dets (huge_image_demo: tunable; default 0.5)')
    p.add_argument(
        '--merge_nms_type',
        default='nms_rotated',
        choices=['nms', 'nms_rotated', 'nms_quadri'],
        help='NMS op for merging patch results (same as huge_image_demo)',
    )
    p.add_argument(
        '--patch-bs',
        type=int,
        default=4,
        help='Number of patches to forward at once (GPU memory).')
    p.add_argument(
        '--max-images',
        type=int,
        default=0,
        help='If >0, only evaluate the first N images (debug).')
    p.add_argument('--device', default='cuda:0')
    p.add_argument(
        '--no-drop-unknown', action='store_true', help='Error on v2-only classes')
    p.add_argument(
        '--iou-metric',
        type=float,
        default=0.1,
        help='mAP match IoU (DOTA test server: 0.1)')
    args = p.parse_args()
    if len(args.patch_sizes) != len(args.patch_steps):
        p.error('patch_sizes and patch_steps must have the same length')
    if min(args.patch_sizes) <= min(args.patch_steps):
        p.error('each patch size should be > corresponding step (overlap).')

    register_mmdet_modules(init_default_scope=False)
    register_all_modules()

    model = init_detector(
        args.config, args.checkpoint, palette='dota', device=args.device)
    nms_cfg = dict(
        type=args.merge_nms_type, iou_threshold=args.merge_iou_thr)
    if not osp.isdir(args.val_root):
        raise SystemExit(f'--val-root not a directory: {args.val_root}')
    ann_dir = osp.join(args.val_root, 'labels')
    img_dir = osp.join(args.val_root, 'images')
    if not osp.isdir(ann_dir) or not osp.isdir(img_dir):
        raise SystemExit(f'expected {ann_dir!r} and {img_dir!r} to exist')
    label_files = sorted(glob.glob(osp.join(ann_dir, '*.txt')))
    if args.max_images and args.max_images > 0:
        label_files = label_files[:args.max_images]

    det_results: List[List] = []
    annotations: List[dict] = []
    total_drop = 0
    n_skip_empty = 0
    for i, ptxt in enumerate(label_files):
        stem = osp.splitext(osp.basename(ptxt))[0]
        img_path = osp.join(img_dir, stem + '.png')
        if not osp.isfile(img_path):
            print(f'[skip] missing image {img_path!r}')
            n_skip_empty += 1
            continue
        ann, dropped = parse_dota_label_txt(
            ptxt, drop_unknown=not args.no_drop_unknown)
        total_drop += dropped
        if ann is None or (
                ann['bboxes'].size == 0
                and ann['bboxes_ignore'].size == 0):
            n_skip_empty += 1
        if ann is None:
            ann = dict(
                labels=np.empty(0, dtype=np.int64),
                bboxes=np.zeros((0, 5), dtype=np.float64),
                bboxes_ignore=np.zeros((0, 5), dtype=np.float64),
                labels_ignore=np.empty(0, dtype=np.int64),
            )
        if (i + 1) % 20 == 0 or i == 0:
            print(
                f'image {i+1}/{len(label_files)}: {stem}  dropped_unknown='
                f'{dropped}')
        pred = inference_detector_by_patches(
            model,
            img_path,
            list(args.patch_sizes),
            list(args.patch_steps),
            list(args.img_ratios),
            nms_cfg,
            bs=args.patch_bs,
        )
        dets = det_sample_to_per_class(pred)
        det_results.append(dets)
        annotations.append(ann)
    if total_drop:
        print(
            f'Total dropped unknown-class label lines: {total_drop} '
            '(e.g. airport) — use 15 v1.0 names only in metrics.')

    mean_ap, per_cls = eval_rbbox_map(
        det_results,
        annotations,
        scale_ranges=None,
        iou_thr=args.iou_metric,
        use_07_metric=True,
        box_type='rbox',
        dataset=list(CLASSES),
        logger='silent',
        nproc=4,
    )
    print(
        f'\nOverall mAP@{args.iou_metric} (VOC 11-pt, mean of class APs with '
        f'GT>0): {mean_ap:.4f}\n')
    print('Per-class AP' + f'  (IoU {args.iou_metric}):\n')
    for cname, cr in zip(CLASSES, per_cls):
        apv = cr['ap']
        apf = float(apv.item()) if isinstance(apv, np.ndarray) else float(apv)
        print(f'  {cname:22s}  {apf:.4f}')


if __name__ == '__main__':
    main()
