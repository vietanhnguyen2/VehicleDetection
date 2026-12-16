"""Variant names of the local detectors.

Kept free of model, training and inference imports so the predictor can read them
without importing the detectors.
"""

DC5_DETR_VARIANT = "resnet50_dc5"
LOCAL_DETR_VARIANTS = frozenset({"resnet50", DC5_DETR_VARIANT})

FASTER_RCNN_VARIANT = "resnet50_fpn_local"
FASTER_RCNN_SCRATCH_VARIANT = "resnet50_fpn_gn_scratch"
LOCAL_FASTER_RCNN_VARIANTS = frozenset({FASTER_RCNN_VARIANT, FASTER_RCNN_SCRATCH_VARIANT})


def is_local_detector(model_config) -> bool:
    """Return True for from-scratch detectors whose saved weights hold the whole model.

    Restoring such weights must not download ImageNet/COCO backbone weights first.
    """
    architecture, variant = model_config.architecture, model_config.variant.lower()
    return (
        architecture in {"fcos", "retinanet", "yolo26m"}
        or (architecture == "detr" and variant in LOCAL_DETR_VARIANTS)
        or (architecture == "faster_rcnn" and variant in LOCAL_FASTER_RCNN_VARIANTS)
    )
