# Eval Rotated Faster R-CNN (DOTA-15) on a local DOTA *val* folder at native
# resolution (no 1024 resize). mAP uses rotated IoU@0.1, VOC11-point per DOTA
# test protocol.
# Override ``data_root`` with ``--cfg-options data_root=...`` if your path
# differs from the default.

_base_ = [
    'rotated-faster-rcnn-le90_r50_fpn_1x_dota.py',
]

data_root = '/home/jeffaudi/data/DOTA-v1.0/val/'
file_client_args = dict(backend='disk')

val_pipeline = [
    dict(type='mmdet.LoadImageFromFile', file_client_args=file_client_args),
    dict(type='mmdet.LoadAnnotations', with_bbox=True, box_type='qbox'),
    # mmdet prediction expects ``scale_factor``; identity resize sets it
    # without changing image scale (full-frame evaluation).
    dict(
        type='mmdet.Resize', scale_factor=1.0, keep_ratio=True),
    dict(type='ConvertBoxType', box_type_mapping=dict(gt_bboxes='rbox')),
    dict(
        type='mmdet.PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor'))
]
test_pipeline = val_pipeline

# Full images, variable H×W; skip label lines for classes not in the 15 v1.0
# names (e.g. airport) if the folder mixes v1.0 / v1.5+ annotations.
val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='DOTADataset',
        data_root=data_root,
        ann_file='labels',
        data_prefix=dict(img_path='images/'),
        read_img_size=True,
        drop_unknown_labels=True,
        test_mode=True,
        pipeline=val_pipeline))
test_dataloader = val_dataloader

# IoU 0.1 matches DOTA test server; per-class keys AP10_<classname> in metrics
val_evaluator = dict(
    type='DOTAMetric',
    metric='mAP',
    iou_thrs=0.1,
    eval_mode='11points',
)
test_evaluator = val_evaluator
