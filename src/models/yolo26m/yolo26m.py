from torch import nn

from .backbone import Backbone
from .head import Head
from .neck import Neck
from .pretrained_backbone import load_pretrained_backbone


class YOLO26m(nn.Module):
    def __init__(self, num_classes=4, *, backbone_weights=None):
        super().__init__()
        self.backbone = Backbone()
        self.neck = Neck()
        self.head = Head(num_classes)
        if backbone_weights is not None:
            load_pretrained_backbone(self.backbone, backbone_weights)

    def forward(self, images):
        p3, p4, p5 = self.backbone(images)
        features = self.neck(p3, p4, p5)
        return self.head(features)
