import math
from copy import deepcopy

import torch
from torch import nn

from .blocks import ConV


# Head Architecture
class PredictionBranch(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.box_layers = nn.ModuleList()
        self.class_layers = nn.ModuleList()
        for channels in (256, 512, 512):
            self.box_layers.append(nn.Sequential(
                ConV(channels, 64, 3, 1),
                ConV(64, 64, 3, 1),
                nn.Conv2d(64, 4, 1),
            ))
            self.class_layers.append(nn.Sequential(
                ConV(channels, channels, 3, 1, groups=channels),
                ConV(channels, 256, 1, 1),
                ConV(256, 256, 3, 1, groups=256),
                ConV(256, 256, 1, 1),
                nn.Conv2d(256, num_classes, 1),
            ))

    def forward(self, features):
        boxes = [layer(x).flatten(2) for layer, x in zip(self.box_layers, features)]
        scores = [layer(x).flatten(2) for layer, x in zip(self.class_layers, features)]
        return {"boxes": torch.cat(boxes, dim=2),
                "scores": torch.cat(scores, dim=2), "feats": features}

class Head(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.one_to_many = PredictionBranch(num_classes)
        self.one_to_one = deepcopy(self.one_to_many)

        with torch.no_grad():
            for branch in (self.one_to_many, self.one_to_one):
                for stride, box_tower, class_tower in zip(
                    (8, 16, 32), branch.box_layers, branch.class_layers,
                ):
                    box_tower[-1].bias.fill_(2.0)
                    class_tower[-1].bias.fill_(
                        math.log(5 / num_classes / (640 / stride) ** 2)
                    )

    def forward(self, features):
        return {
            "one2many": self.one_to_many(features),
            "one2one": self.one_to_one([x.detach() for x in features]),
        }
