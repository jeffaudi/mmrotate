# Compat

`mmcv_nms_fallback` is used for GPUs (for example H100) where the mmcv prebuilt
`_ext` raises *no kernel image* on CUDA. It patches axis-aligned NMS (GPU path
uses `torchvision.ops.nms` for `offset=0`, else MMCV CPU `ext`) and `nms_rotated`
(compile-friendly CPU `ext` with `.cpu()`/`.to(device)` for CUDA inputs). For
RoI pooling, set `use_torchvision=True` in `RoIAlign` in the model config, or
install a CUDA toolkit and rebuild mmcv with
`TORCH_CUDA_ARCH_LIST` including your device (e.g. 9.0 for Hopper).

To use `mmcv` 2.2.x with MMDetection 3.3, the mmdet package requires
`mmcv < 2.2.0` by default. Pointing the exclusive bound at 2.3.0 in
`mmdet/__init__.py` (or a newer mmdet release) allows 2.2.0. MMRotate in this
repo has been relaxed to `mmdet<3.4.0` and `mmcv<=2.2.0` when needed.
