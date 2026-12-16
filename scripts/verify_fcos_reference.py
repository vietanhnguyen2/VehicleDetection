"""Compare the integrated FCOS with the user's standalone reference on CPU.

Run from the repository root with --reference-root pointing to the original FCOS
directory. The reference is read-only; no weights or datasets are downloaded.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

import torch
from PIL import Image

from src.config import ExperimentConfig, ModelConfig
from src.data.collate import batch_images
from src.data.transform import Normalize, ToTensor
from src.detectors.local.fcos import FCOSDetector
from src.inference.fcos.postprocess import FCOSPostProcessor
from src.training.trainer import Trainer


def assert_exact(actual, expected, context):
    """Compare all tensor values, not just shapes or aggregate statistics."""
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=context)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys(), context
        for key in expected:
            assert_exact(actual[key], expected[key], f"{context}/{key}")
    elif isinstance(expected, (tuple, list)):
        assert len(actual) == len(expected), context
        for index, (left, right) in enumerate(zip(actual, expected)):
            assert_exact(left, right, f"{context}/{index}")
    else:
        assert actual == expected, context


def legacy_targets(targets):
    """Convert canonical XYXY/0-based labels to the reference XYWH/1-based form."""
    result = []
    for target in targets:
        boxes = target["boxes"]
        result.append({
            "boxes": torch.cat((boxes[:, :2], boxes[:, 2:] - boxes[:, :2]), dim=-1),
            "labels": target["labels"] + 1,
        })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference_root = args.reference_root.resolve()
    assert (reference_root / "models" / "fcos.py").is_file()
    # Reference modules use absolute imports such as `import config` and
    # `from utils import batch_images`. Current code uses the separate src package.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(reference_root))
    old_config = importlib.import_module("config")
    old_transforms = importlib.import_module("data.transforms")
    old_utils = importlib.import_module("utils")
    old_model_class = importlib.import_module("models.fcos").FCOS
    old_assigner_class = importlib.import_module("target_assignments").TargetAssigner
    old_loss_class = importlib.import_module("loss").FCOSLoss
    old_post_class = importlib.import_module("post_process").FCOSPostProcessor
    old_trainer_module = importlib.import_module("trainer")

    torch.set_num_threads(1)
    torch.manual_seed(4104)
    if hasattr(old_config, "FREEZE_BACKBONE_STAGES"):
        old_config.FREEZE_BACKBONE_STAGES = 0
    if hasattr(old_config, "FREEZE_BACKBONE_BN"):
        old_config.FREEZE_BACKBONE_BN = False
    detector = FCOSDetector(ModelConfig(
        architecture="fcos", variant="resnet50_fpn", pretrained=False,
        pretrained_backbone=False,
    ))
    reference = old_model_class(num_classes=4, pretrained_backbone=False)
    reference.load_state_dict(detector.network.state_dict(), strict=True)
    checks = []

    def passed(name):
        checks.append(name)
        print(f"PASS {name}", flush=True)

    assert_exact(reference.state_dict(), detector.network.state_dict(), "state_dict")
    passed("architecture: identical state_dict keys, shapes and values")

    # Equivalent inference transforms, including odd and mixed image sizes.
    if hasattr(old_config, "VAL_RESIZE_SIZE"):
        old_config.VAL_RESIZE_SIZE = None
    images = [
        Image.fromarray(torch.randint(256, (h, w, 3), dtype=torch.uint8).numpy())
        for h, w in ((65, 97), (88, 64))
    ]
    raw = [ToTensor()(image) for image in images]
    normalized = [Normalize()(image) for image in raw]
    old_images = [old_transforms.get_transform(False)(image, None)[0] for image in images]
    assert_exact(normalized, old_images, "normalize")
    current_batch, sizes = batch_images(normalized)
    old_batch, old_sizes = old_utils.batch_images(old_images)
    assert_exact(current_batch, old_batch, "padding")
    assert sizes == old_sizes
    passed("preprocessing: tensor conversion, normalization and padding identical")

    detector.eval()
    reference.eval()
    with torch.no_grad():
        predictions, features = detector.network(current_batch)
        old_predictions, old_features = reference(old_batch)
    assert_exact(predictions, old_predictions, "raw_predictions")
    assert_exact(features, old_features, "fpn")
    passed("forward: P3-P7 and all three prediction branches identical")

    # Include empty GT, overlapping boxes, all classes, range boundaries,
    # mixed image sizes, and center sampling both on and off.
    assignment_cases = [
        [{"boxes": torch.tensor([[0., 0., 32., 32.], [0., 0., 64., 64.],
                                  [4., 4., 132., 132.], [8., 8., 192., 160.]]),
          "labels": torch.tensor([0, 1, 2, 3])},
         {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.int64)}],
    ]
    for seed in range(5):
        generator = torch.Generator().manual_seed(seed)
        case = []
        for height, width in ((160, 192), (135, 151)):
            starts = torch.rand((12, 2), generator=generator) * torch.tensor([width-2, height-2])
            ends = starts + 1 + torch.rand((12, 2), generator=generator) * (
                torch.tensor([width, height]) - starts - 1
            )
            case.append({"boxes": torch.cat((starts, ends), dim=-1),
                         "labels": torch.randint(4, (12,), generator=generator)})
        assignment_cases.append(case)
    synthetic_features = {
        name: torch.zeros(2, 1, h, w)
        for name, (h, w) in zip(("p3", "p4", "p5", "p6", "p7"),
                                ((20, 24), (10, 12), (5, 6), (3, 3), (2, 2)))
    }
    for radius in (0., 1.5):
        detector.assigner.center_sampling_radius = radius
        assigner = old_assigner_class(center_sampling_radius=radius, category_ids=(1, 2, 3, 4))
        for index, case in enumerate(assignment_cases):
            actual = detector.assigner(synthetic_features, case, [(160, 192), (135, 151)])
            expected = assigner(synthetic_features, legacy_targets(case), [(160, 192), (135, 151)])
            assert_exact(actual, expected, f"assignment/{radius}/{index}")
    passed("assignment: 12 paired cases identical after XYWH/label conversion")

    targets = [
        {"boxes": torch.tensor([[4., 4., 40., 48.], [25., 10., 88., 62.]]),
         "labels": torch.tensor([0, 3]), "image_id": 1, "original_size": sizes[0]},
        {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.int64),
         "image_id": 2, "original_size": sizes[1]},
    ]
    for radius in (0., 1.5):
        detector.assigner.center_sampling_radius = radius
        assigned = detector.assigner(features, targets, sizes)
        old_assigned = old_assigner_class(radius, category_ids=(1, 2, 3, 4))(
            old_features, legacy_targets(targets), old_sizes)
        assert_exact(detector.criterion(predictions, assigned),
                     old_loss_class()(old_predictions, old_assigned), f"loss/{radius}")
    passed("loss: focal, GIoU and centerness identical for matched settings")

    for threshold in (0., 0.05, 1.):
        settings = dict(score_threshold=threshold, pre_nms_topk=40, max_detections=20)
        actual = FCOSPostProcessor(**settings)(predictions, sizes, sizes)
        expected = old_post_class(**settings)(old_predictions, old_sizes, old_sizes)
        for item in expected:
            item["labels"] -= 1
        assert_exact(actual, expected, f"postprocess/{threshold}")
    passed("postprocess: boxes, scores and NMS identical; labels differ by intentional offset")

    # Force overlapping candidates across all levels so NMS gets nontrivial data.
    generator = torch.Generator().manual_seed(92)
    manual_predictions = tuple({
        name: torch.randn((2, channels, *feature.shape[-2:]), generator=generator)
        for name, feature in synthetic_features.items()
    } for channels in (4, 4, 1))
    for name in synthetic_features:
        manual_predictions[1][name] = manual_predictions[1][name].abs() * 40
    settings = dict(score_threshold=0.1, pre_nms_topk=40, max_detections=20)
    actual = FCOSPostProcessor(**settings)(manual_predictions, [(160, 192), (135, 151)])
    expected = old_post_class(**settings)(manual_predictions, [(160, 192), (135, 151)])
    for item in expected:
        item["labels"] -= 1
    assert_exact(actual, expected, "overlapping_nms")
    passed("postprocess: synthetic overlapping candidates and per-class NMS identical")

    # Exercise both real Trainer implementations with identical data and recipe.
    # Match recipe explicitly (including no-resize preprocessing for mixed test sizes);
    # production YAML intentionally uses other defaults.
    detector.assigner.center_sampling_radius = 0.
    detector.preprocess = Normalize()
    cfg = ExperimentConfig(device="cpu", output_dir=str(args.output.parent / "trainer"))
    cfg.model = detector.model_config
    cfg.training.amp_enabled = False
    cfg.training.optimizer.lr = 0.001
    cfg.training.optimizer.grad_clip_norm = None
    cfg.training.scheduler.name = "none"
    old_config.OPTIMIZER = "sgd"
    old_config.LEARNING_RATE = cfg.training.optimizer.lr
    old_config.MOMENTUM = cfg.training.optimizer.momentum
    old_config.WEIGHT_DECAY = cfg.training.optimizer.weight_decay
    old_config.LR_SCHEDULER = None
    if hasattr(old_config, "GRAD_ACCUM_STEPS"):
        old_config.GRAD_ACCUM_STEPS = 1
    trainer = Trainer(detector, [(raw, targets)], cfg, device="cpu")
    old_trainer = old_trainer_module.Trainer(
        reference, [(old_images, legacy_targets(targets))], device="cpu",
        assigner=old_assigner_class(category_ids=(1, 2, 3, 4)),
    )
    for step in range(2):
        current_losses = trainer.train_one_step()
        old_losses = old_trainer.train_one_step()
        assert_exact(current_losses, old_losses, f"train_loss/{step}")
        assert_exact(detector.network.state_dict(), reference.state_dict(), f"updated_weights/{step}")
        assert_exact(trainer.optimizer.state_dict(), old_trainer.optimizer.state_dict(), f"optimizer/{step}")
    passed("training: two Trainer updates, losses, model/BN and momentum states identical")

    # Verify native UA-DETRAC dimensions under production Resize(540, 960) settings.
    native_detector = FCOSDetector(ModelConfig(
        architecture="fcos", variant="resnet50_fpn", pretrained=False,
        pretrained_backbone=False, min_size=540, max_size=960,
    )).eval()
    with torch.no_grad():
        native_batch, native_sizes, original_sizes, _ = native_detector._prepare_images(
            [torch.full((3, 540, 960), 0.5)])
        assert native_batch.shape == (1, 3, 544, 960)
        assert native_sizes == original_sizes == [(540, 960)]
        native_predictions, native_features = native_detector.network(native_batch)
        assert all(torch.isfinite(value).all() for branch in native_predictions for value in branch.values())
        native_assigned = native_detector.assigner(native_features, [targets[0]], native_sizes)
        assert all(torch.isfinite(loss) for loss in native_detector.criterion(native_predictions, native_assigned).values())
    passed("native resolution: 960x540 input -> 960x544 padded forward and finite losses")

    reference_files = ("models/fcos.py", "models/resnet50.py", "models/fpn.py", "models/head.py",
                       "data/transforms.py", "utils.py", "target_assignments.py", "loss.py",
                       "post_process.py", "trainer.py", "config.py")
    hashes = {name: hashlib.sha256((reference_root / name).read_bytes()).hexdigest()
              for name in reference_files}
    report = {"reference_root": str(reference_root), "reference_sha256": hashes,
              "torch_version": str(torch.__version__),
              "device": "cpu", "checks": checks,
              "scope": "Matched weights and settings; not default recipe or dataset equivalence"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
