from torch import nn

from .blocks import C2PSA, SPPF, C3k2, ConV


# Backbone Architecture
class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            ConV(3, 64, 3, 2),
            ConV(64, 128, 3, 2),
            C3k2(128, 256, expansion=0.25),
        )
        self.stage3 = nn.Sequential(
            ConV(256, 256, 3, 2),
            C3k2(256, 512, expansion=0.25),
        )
        self.stage4 = nn.Sequential(
            ConV(512, 512, 3, 2),
            C3k2(512, 512),
        )
        self.stage5 = nn.Sequential(
            ConV(512, 512, 3, 2),
            C3k2(512, 512),
            SPPF(512, 512),
            C2PSA(512),
        )

    def forward(self, x):
        x = self.stem(x)
        p3 = self.stage3(x)
        p4 = self.stage4(p3)
        p5 = self.stage5(p4)
        return p3, p4, p5
