from torch import nn

from .backbone import Backbone
from .head import Head
from .neck import Neck


class YOLO26m(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = Backbone()
        self.neck = Neck()
        self.head = Head(num_classes)

    def forward(self, images):
        p3, p4, p5 = self.backbone(images)
        features = self.neck(p3, p4, p5)
        return self.head(features)
