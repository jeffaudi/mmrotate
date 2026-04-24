# Copyright (c) OpenMMLab. All rights reserved.
"""If MMCV's CUDA ``_ext`` has no loadable SASS/PTX for this GPU (*no kernel
image*, often seen on H100 with some prebuilt wheels), we work around the
affected NMS code paths. Axis-aligned NMS uses :func:`torchvision.ops.nms` on
GPU for ``offset=0``, else MMCV's CPU ``ext``; rotated NMS delegates to the CPU
``ext`` when inputs are on CUDA (the CPU op still runs). Use ``use_torchvision``
on RoIAlign in configs to avoid a separate mmcv ``roi_align`` ext."""
from __future__ import annotations

import importlib
from typing import Optional, Tuple, Union

import torch
from torch import Tensor


def maybe_patch_mmcv_nms() -> bool:
    if not torch.cuda.is_available():
        return False
    nms_mod = importlib.import_module('mmcv.ops.nms')
    did = False
    b = torch.zeros((1, 4), device='cuda', dtype=torch.float32)
    s = torch.ones(1, device='cuda', dtype=torch.float32)
    try:
        nms_mod.nms(b, s, 0.5)
    except RuntimeError as e:
        if _is_missing_kernel(e):
            _patch_axis_nms(nms_mod)
            did = True
        else:
            raise
    d = torch.zeros((1, 5), device='cuda', dtype=torch.float32)
    try:
        nms_mod.nms_rotated(d, s, 0.5)
    except RuntimeError as e:
        if _is_missing_kernel(e):
            _patch_nms_rotated(nms_mod)
            did = True
        else:
            raise
    return did


def _is_missing_kernel(e: BaseException) -> bool:
    err = str(e)
    return 'no kernel image' in err or 'CUDA error' in err


def _patch_axis_nms(nms_mod) -> bool:  # noqa: ANN001
    from torchvision.ops import nms as tv_nms

    NMSop = nms_mod.NMSop
    ext = nms_mod.ext_module

    def forward(  # type: ignore[no-untyped-def]
        ctx, bboxes: Tensor, scores: Tensor, iou_threshold: float, offset: int,
        score_threshold: float, max_num: int) -> Tensor:
        is_filtering = score_threshold > 0
        if is_filtering:
            valid_mask = scores > score_threshold
            bboxes, scores = bboxes[valid_mask], scores[valid_mask]
            valid_inds = torch.nonzero(
                valid_mask, as_tuple=False).squeeze(dim=1)
        if bboxes.is_cuda and offset == 0:
            inds = tv_nms(bboxes, scores, float(iou_threshold))
        else:
            b_e = bboxes.cpu() if bboxes.is_cuda else bboxes
            s_e = scores.cpu() if scores.is_cuda else scores
            inds = ext.nms(
                b_e,
                s_e,
                iou_threshold=float(iou_threshold),
                offset=offset)
            if bboxes.is_cuda:
                inds = inds.to(bboxes.device, dtype=torch.int64)
        if max_num > 0:
            inds = inds[:max_num]
        if is_filtering:
            inds = valid_inds[inds]
        return inds

    NMSop.forward = staticmethod(forward)  # type: ignore[assignment]
    return True


def _patch_nms_rotated(nms_mod) -> None:  # noqa: ANN001
    if getattr(nms_mod, '_mmrotate_nms_r_delegate', None):
        return
    orig = nms_mod.nms_rotated

    def nms_rotated(
        dets: Tensor,
        scores: Tensor,
        iou_threshold: float,
        labels: Optional[Tensor] = None,
        clockwise: bool = True,
    ) -> Union[Tuple[Tensor, None], Tuple[Tensor, Tensor]]:
        if dets.is_cuda:
            o = orig(
                dets.cpu(), scores.cpu(), iou_threshold,
                None if labels is None else labels.cpu(), clockwise)
            o_d, o_k = o
            if o_k is None:
                return o_d.to(dets.device), o_k
            return o_d.to(dets.device), o_k.to(dets.device)
        return orig(dets, scores, iou_threshold, labels, clockwise)

    nms_mod.nms_rotated = nms_rotated
    nms_mod._mmrotate_nms_r_delegate = True
