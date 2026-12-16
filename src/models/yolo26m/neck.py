import torch
from torch import nn

from .blocks import C3k2, ConV


# Neck Architecture
class Neck(nn.Module):
    def __init__(self):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.fuse_p4 = C3k2(1024, 512)
        self.fuse_p3 = C3k2(1024, 256)
        self.down_p3 = ConV(256, 256, 3, 2)
        self.refine_p4 = C3k2(768, 512)
        self.down_p4 = ConV(512, 512, 3, 2)
        self.refine_p5 = C3k2(1024, 512, attention=True)

    def forward(self, p3, p4, p5):
        top_p4 = self.fuse_p4(torch.cat((self.upsample(p5), p4), dim=1))
        out_p3 = self.fuse_p3(torch.cat((self.upsample(top_p4), p3), dim=1))
        out_p4 = self.refine_p4(torch.cat((self.down_p3(out_p3), top_p4), dim=1))
        out_p5 = self.refine_p5(torch.cat((self.down_p4(out_p4), p5), dim=1))
        return out_p3, out_p4, out_p5
