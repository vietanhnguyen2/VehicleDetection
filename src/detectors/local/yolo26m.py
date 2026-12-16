import torch
import torch.nn.functional as F

from src.data.contracts import DetectionPrediction, validate_images, validate_targets
from src.detectors.base import BaseDetectorAdapter, TrainStepOutput
from src.detectors.registry import register_detector
from src.models.yolo26m.geometry import decode_boxes, make_points
from src.models.yolo26m.yolo26m import YOLO26m
from src.training.yolo26m.loss import yolo26m_loss


@register_detector('yolo26m')
class YOLO26mAdapter(BaseDetectorAdapter):
    def __init__(self, model_config):
        super().__init__(model_config)
        if model_config.pretrained:
            raise ValueError(
                "Local YOLO26m has no pretrained detector weights; set model.pretrained=false. "
                "Use model.pretrained_backbone for optional COCO backbone weights."
            )
        backbone_weights = None
        if model_config.pretrained_backbone:
            backbone_weights = model_config.weights or "weights/yolo26m.pt"
        self.model = YOLO26m(num_classes=self.num_classes, backbone_weights=backbone_weights)
        self.one_to_many_weight = 0.8
        self.nwd_weight = float(model_config.extra.get("nwd_weight", 0.0))
        self.nwd_constant = float(model_config.extra.get("nwd_constant", 12.8))

    def set_training_progress(self, completed_steps: int, max_iterations: int) -> None:
        """Linearly shift loss weight from O2M to O2O across successful updates."""
        progress = min(completed_steps / max(max_iterations - 1, 1), 1.0)
        self.one_to_many_weight = 0.1 + 0.7 * (1.0 - progress)

    def _prepare_images(self, images):
        """Stack RGB float images after padding on the right and bottom."""
        device = next(self.model.parameters()).device
        height = ((max(image.shape[-2] for image in images) + 31) // 32) * 32
        width = ((max(image.shape[-1] for image in images) + 31) // 32) * 32
        return torch.stack([
            F.pad(image.to(device), (0, width - image.shape[-1],
                                     0, height - image.shape[-2]))
            for image in images
        ])

    def compute_loss(self, images, targets):
        image_list = validate_images(images)
        target_list = validate_targets(targets, num_classes=self.num_classes)
        if len(image_list) != len(target_list):
            raise ValueError("images and targets must have the same batch size")
        batch = self._prepare_images(image_list)
        model_targets = [
            {'boxes': t['boxes'].to(batch.device), 'labels': t['labels'].to(batch.device)}
            for t in target_list
        ]
        total, parts = yolo26m_loss(
            self.model(batch), model_targets, batch.shape[-2:],
            box_gain=7.5, cls_gain=0.5, distance_gain=1.5,
            one_to_many_weight=self.one_to_many_weight,
            nwd_weight=self.nwd_weight,
            nwd_constant=self.nwd_constant,
        )
        losses = {f'{branch}/{name}': value
                  for branch, terms in parts.items() for name, value in terms.items()}
        return TrainStepOutput(
            total_loss=total,
            losses=losses,
            metrics={
                "one2many_weight": self.one_to_many_weight,
                "one2one_weight": 1.0 - self.one_to_many_weight,
            },
        )

    @torch.inference_mode()
    def predict(self, images, *, score_thresh=None):
        if not images:
            return []
        image_list = validate_images(images)
        if score_thresh is None:
            score_thresh = self.model_config.score_thresh
        max_detections = self.model_config.detections_per_img
        sizes = [image.shape[-2:] for image in image_list]
        was_training = self.model.training
        try:
            self.model.eval()
            batch = self._prepare_images(image_list)
            features = self.model.neck(*self.model.backbone(batch))
            branch = self.model.head.one_to_one(features)
            points, strides = make_points(features)
            batch_boxes = decode_boxes(branch['boxes'], points, strides)
            batch_scores = branch['scores'].transpose(1, 2).sigmoid()

            results = []
            for boxes, scores, (height, width) in zip(batch_boxes, batch_scores, sizes):
                count = min(max_detections, scores.shape[0])
                num_classes = scores.shape[1]
                point_indices = scores.amax(dim=1).topk(count).indices
                confidence, flat_indices = scores[point_indices].flatten().topk(count)
                labels = flat_indices % num_classes
                boxes = boxes[point_indices[flat_indices // num_classes]]
                finite = torch.isfinite(boxes).all(dim=1) & torch.isfinite(confidence)
                boxes[:, 0::2].clamp_(0, width)
                boxes[:, 1::2].clamp_(0, height)
                has_area = (boxes[:, 2:] > boxes[:, :2]).all(dim=1)
                keep = finite & has_area & (confidence >= score_thresh)
                results.append(DetectionPrediction(
                    boxes=boxes[keep], scores=confidence[keep], labels=labels[keep],
                ))
            return results
        finally:
            self.model.train(was_training)
