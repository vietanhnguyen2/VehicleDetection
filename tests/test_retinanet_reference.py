"""Cross-check local RetinaNet components against Torchvision's reference implementation.

Torchvision is used only as a test oracle; the detector itself never imports it.
Image sizes are multiples of 128 so Torchvision's integer stride inference
(image_size // feature_size) equals the nominal P3-P7 strides used locally.
"""

import pytest
import torch

from src.inference.retinanet.postprocess import RetinaNetPostProcessor
from src.ops.anchors import AnchorGenerator, BoxCoder, octave_anchor_sizes
from src.ops.boxes import box_iou
from src.training.retinanet.anchor_matching import AnchorMatcher, match_anchors
from src.training.retinanet.loss import RetinaNetLoss, flatten_predictions

torchvision = pytest.importorskip("torchvision")
from torchvision.models.detection import _utils as tv_utils  # noqa: E402
from torchvision.models.detection.anchor_utils import (  # noqa: E402
    AnchorGenerator as TVAnchorGenerator,
)
from torchvision.models.detection.image_list import ImageList  # noqa: E402
from torchvision.models.detection.retinanet import (  # noqa: E402
    RetinaNet as TVRetinaNet,
)
from torchvision.models.detection.retinanet import (  # noqa: E402
    RetinaNetClassificationHead,
    RetinaNetRegressionHead,
)

LEVELS = ("p3", "p4", "p5", "p6", "p7")
IMAGE_SIZE = (256, 384)
SHAPES = [(32, 48), (16, 24), (8, 12), (4, 6), (2, 3)]
RATIOS = (0.5, 1.0, 2.0)
NUM_CLASSES = 4
NUM_ANCHORS = 9


def _tv_anchor_generator():
    return TVAnchorGenerator(octave_anchor_sizes(), (RATIOS,) * len(SHAPES))


def _local_anchors():
    return AnchorGenerator(octave_anchor_sizes(), RATIOS)(SHAPES)


def _targets(seed=0):
    generator = torch.Generator().manual_seed(seed)
    top_left = torch.rand(6, 2, generator=generator) * torch.tensor([300.0, 200.0])
    size = 6 + torch.rand(6, 2, generator=generator) * 80
    boxes = torch.cat((top_left, (top_left + size).clamp(max=torch.tensor([384.0, 256.0]))), 1)
    labels = torch.randint(0, NUM_CLASSES, (6,), generator=generator)
    return [{"boxes": boxes, "labels": labels}]


def _predictions(seed=1):
    generator = torch.Generator().manual_seed(seed)
    logits = {
        name: torch.randn(1, NUM_ANCHORS * NUM_CLASSES, h, w, generator=generator)
        for name, (h, w) in zip(LEVELS, SHAPES)
    }
    deltas = {
        name: 0.2 * torch.randn(1, NUM_ANCHORS * 4, h, w, generator=generator)
        for name, (h, w) in zip(LEVELS, SHAPES)
    }
    return logits, deltas


def test_anchors_match_torchvision_exactly():
    images = ImageList(torch.zeros(1, 3, *IMAGE_SIZE), [IMAGE_SIZE])
    features = [torch.zeros(1, 1, h, w) for h, w in SHAPES]
    expected = _tv_anchor_generator()(images, features)[0]
    torch.testing.assert_close(torch.cat(_local_anchors()), expected, rtol=0, atol=0)


def test_box_coder_matches_torchvision():
    anchors = torch.cat(_local_anchors())[:500]
    boxes = _targets()[0]["boxes"].repeat(84, 1)[:500]
    reference = tv_utils.BoxCoder(weights=(1.0, 1.0, 1.0, 1.0))
    local = BoxCoder()
    torch.testing.assert_close(local.encode(boxes, anchors), reference.encode_single(boxes, anchors))
    deltas = torch.randn(500, 4, generator=torch.Generator().manual_seed(3))
    torch.testing.assert_close(local.decode(deltas, anchors), reference.decode_single(deltas, anchors))


@pytest.mark.parametrize("low_quality", [True, False])
def test_matcher_matches_torchvision(low_quality):
    anchors = torch.cat(_local_anchors())
    iou = box_iou(_targets()[0]["boxes"], anchors)
    reference = tv_utils.Matcher(0.5, 0.4, allow_low_quality_matches=low_quality)
    torch.testing.assert_close(
        match_anchors(iou.clone(), 0.5, 0.4, low_quality), reference(iou.clone()), rtol=0, atol=0
    )


@pytest.mark.parametrize("box_loss", ["l1", "smooth_l1", "giou"])
def test_losses_match_torchvision_for_one_image(box_loss):
    targets = _targets()
    anchors = _local_anchors()
    flat_anchors = torch.cat(anchors)
    predictions = _predictions()
    coder = BoxCoder()

    assigned = AnchorMatcher(NUM_CLASSES, coder)(flat_anchors, targets)
    # Torchvision's smooth L1 uses beta=1.0; the local default is Detectron's 1/9.
    local = RetinaNetLoss(NUM_CLASSES, coder, box_loss=box_loss, smooth_l1_beta=1.0)(
        predictions, assigned, flat_anchors
    )

    logits, deltas = flatten_predictions(predictions, NUM_CLASSES)
    matched = [
        tv_utils.Matcher(0.5, 0.4, allow_low_quality_matches=True)(
            box_iou(targets[0]["boxes"], flat_anchors)
        )
    ]
    cls_head = RetinaNetClassificationHead(8, NUM_ANCHORS, NUM_CLASSES)
    reg_head = RetinaNetRegressionHead(8, NUM_ANCHORS)
    reg_head._loss_type = box_loss
    head_outputs = {"cls_logits": logits, "bbox_regression": deltas}
    expected_cls = cls_head.compute_loss(targets, head_outputs, matched)
    expected_box = reg_head.compute_loss(targets, head_outputs, [flat_anchors], matched)

    torch.testing.assert_close(local["classification"], expected_cls)
    torch.testing.assert_close(local["regression"], expected_box, rtol=1e-4, atol=1e-5)


def test_postprocess_matches_torchvision():
    anchors = _local_anchors()
    predictions = _predictions(seed=7)
    logits, deltas = flatten_predictions(predictions, NUM_CLASSES)
    counts = [h * w * NUM_ANCHORS for h, w in SHAPES]

    backbone = torch.nn.Identity()
    backbone.out_channels = 8
    reference = TVRetinaNet(
        backbone,
        num_classes=NUM_CLASSES,
        anchor_generator=_tv_anchor_generator(),
        score_thresh=0.3,
        nms_thresh=0.5,
        detections_per_img=100,
        topk_candidates=1000,
    )
    expected = reference.postprocess_detections(
        {
            "cls_logits": list(logits.split(counts, dim=1)),
            "bbox_regression": list(deltas.split(counts, dim=1)),
        },
        [list(anchors)],
        [IMAGE_SIZE],
    )[0]

    local = RetinaNetPostProcessor(
        BoxCoder(), score_threshold=0.3, nms_threshold=0.5, pre_nms_topk=1000, max_detections=100
    )(predictions, anchors, [IMAGE_SIZE])[0]

    assert len(expected["boxes"]) == 100
    torch.testing.assert_close(local["boxes"], expected["boxes"])
    torch.testing.assert_close(local["scores"], expected["scores"])
    torch.testing.assert_close(local["labels"], expected["labels"])
