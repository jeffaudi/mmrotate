# Tools

## `eval_dota15_val_fullimg.py`

Evaluates DOTA-15 mAP on a `val` directory (`images/`, `labels/`) using **sliding-window** inference, same entry point as `demo/huge_image_demo.py` (`inference_detector_by_patches`).

- **Patch grid:** `--patch_sizes` (default `1024`), `--patch_steps` (default `824` for ~200px overlap), `--img_ratios` (default `1.0`).
- **Merge NMS (patch → full image):** `--merge_nms_type` (default `nms_rotated`), `--merge_iou_thr` (default **0.5**).
- **mAP matching IoU** (det vs GT, rotated IoU for AP): `--iou-metric` (default `0.1`, DOTA test server). Use `0.5` for a stricter / VOC-style match.

```bash
python tools/eval_dota15_val_fullimg.py \
  configs/rotated_faster_rcnn/rotated-faster-rcnn-le90_r50_fpn_1x_dota.py \
  /path/to/checkpoint.pth \
  --val-root /path/to/DOTA-v1.0/val \
  --device cuda:0
```

mAP at IoU 0.5 (merge NMS and patch settings unchanged):

```bash
python tools/eval_dota15_val_fullimg.py \
  configs/rotated_faster_rcnn/rotated-faster-rcnn-le90_r50_fpn_1x_dota.py \
  /path/to/checkpoint.pth \
  --val-root /path/to/DOTA-v1.0/val \
  --device cuda:0 \
  --iou-metric 0.5
```

[Oriented R-CNN](https://github.com/open-mmlab/mmrotate/tree/main/configs/oriented_rcnn) (e.g. official mAP 75.69, same le90 ResNet-50 1x DOTA recipe as the model zoo) uses the same command with its config and checkpoint, for example:

```bash
python tools/eval_dota15_val_fullimg.py \
  configs/oriented_rcnn/oriented-rcnn-le90_r50_fpn_1x_dota.py \
  checkpoints/oriented_rcnn_r50_fpn_1x_dota_le90-6d2b2ce0.pth \
  --val-root /path/to/DOTA-v1.0/val \
  --device cuda:0
```

(Weights: see `configs/oriented_rcnn/metafile.yml` on the MMRotate repo.)

## GPU: `no kernel image is available` / `roi_align_rotated`

If inference stops inside **`mmcv.ops.roi_align_rotated`** with *CUDA error: no kernel image is available for execution on the device*, the prebuilt **mmcv** wheel does not include a CUDA kernel for your GPU’s compute capability (e.g. **H100 / sm_90** is often missing in older binary builds).

- **Workaround (slow):** run on CPU, e.g. `--device cpu`.
- **Usual fix:** install **mmcv** (and if needed, matching **mmdet**) [built for your PyTorch and CUDA, from source or a wheel that lists your arch](https://github.com/open-mmlab/mmcv/blob/master/docs/en/get_started/build.md) — e.g. set `TORCH_CUDA_ARCH_LIST` to include your GPU (for sm_90, add `9.0`) when compiling ops.
- **If you have another GPU** that the current wheel supports (e.g. sm_80), select it with `CUDA_VISIBLE_DEVICES=…`.

*Note:* [Rotated Faster R-CNN](../configs/rotated_faster_rcnn/rotated-faster-rcnn-le90_r50_fpn_1x_dota.py) can use **non-rotated** `RoIAlign` with `use_torchvision=True` in the config to avoid the mmcv RoI extension on some devices; **Oriented R-CNN** uses **RoIAlignRotated**, so it always depends on the mmcv rotated-RoI CUDA op.

For reference, `demo/huge_image_demo.py` uses the same patch + merge API on a single huge image for visualization.
