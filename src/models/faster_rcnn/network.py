"""Local ResNet-50-FPN, RPN and RoI head for Faster R-CNN."""

import torch.nn.functional as F
from torch import nn

from src.models.backbones.resnet50 import ResNet50
from src.models.faster_rcnn.roi_head import RoIHead
from src.models.faster_rcnn.rpn import RegionProposalNetwork


class FasterRCNN(nn.Module):
    def __init__(
        self, num_classes: int, sizes: tuple[int, ...], *, pretrained_backbone: bool
    ) -> None:
        super().__init__()
        self.backbone = ResNet50(pretrained=pretrained_backbone, return_c2=True)
        self.lateral = nn.ModuleList(nn.Conv2d(channels, 256, 1) for channels in (256, 512, 1024, 2048))
        self.pyramid = nn.ModuleList(nn.Conv2d(256, 256, 3, padding=1) for _ in self.lateral)
        for layer in (*self.lateral, *self.pyramid):
            nn.init.kaiming_uniform_(layer.weight, a=1)
            nn.init.zeros_(layer.bias)
        self.rpn = RegionProposalNetwork(256, sizes)
        self.roi_head = RoIHead(256, num_classes)

    def features(self, batch):
        maps = self.backbone(batch)
        lateral = [layer(maps[f"c{level}"]) for level, layer in enumerate(self.lateral, start=2)]
        for index in (2, 1, 0):
            lateral[index] = lateral[index] + F.interpolate(
                lateral[index + 1], size=lateral[index].shape[-2:], mode="nearest"
            )
        pyramid = tuple(layer(feature) for layer, feature in zip(self.pyramid, lateral))
        return (*pyramid, F.max_pool2d(pyramid[-1], kernel_size=1, stride=2))
