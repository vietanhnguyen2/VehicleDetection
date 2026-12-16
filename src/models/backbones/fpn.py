"""Feature pyramid shared by the local FCOS and RetinaNet detectors."""

from __future__ import annotations

from torch import Tensor, nn
from torch.nn import functional as F


class FPN(nn.Module):
    """Combine C3/C4/C5 into P3-P7 (default) or C2-C5 into P2-P6 when `use_p2=True`."""

    def __init__(
        self,
        in_channels: tuple[int, int, int] = (512, 1024, 2048),
        out_channels: int = 256,
        *,
        use_p2: bool = False,
        c2_channels: int = 256,
    ) -> None:
        """Build the lateral, output and extra pyramid convolutions."""
        super().__init__()
        if len(in_channels) != 3:
            raise ValueError("in_channels must contain channel counts for C3, C4, C5")
        self.out_channels = out_channels
        self.use_p2 = bool(use_p2)
        self.level_names = (
            ("p2", "p3", "p4", "p5", "p6") if self.use_p2 else ("p3", "p4", "p5", "p6", "p7")
        )

        lateral_specs = (
            (("c2", c2_channels), ("c3", in_channels[0]), ("c4", in_channels[1]), ("c5", in_channels[2]))
            if self.use_p2
            else (("c3", in_channels[0]), ("c4", in_channels[1]), ("c5", in_channels[2]))
        )
        output_names = ("p2", "p3", "p4", "p5") if self.use_p2 else ("p3", "p4", "p5")

        self.lateral_convs = nn.ModuleDict({
            name: nn.Conv2d(channels, out_channels, kernel_size=1)
            for name, channels in lateral_specs
        })
        self.output_convs = nn.ModuleDict({
            name: nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            for name in output_names
        })
        self.p6 = nn.Conv2d(in_channels[2], out_channels, kernel_size=3, stride=2, padding=1)
        if not self.use_p2:
            self.p7 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_uniform_(module.weight, a=1)
                nn.init.zeros_(module.bias)

    def forward(self, features: dict[str, Tensor]) -> dict[str, Tensor]:
        """Merge features from coarse to fine, returning P2-P6 (use_p2) or P3-P7."""
        c3, c4, c5 = features["c3"], features["c4"], features["c5"]

        # Resize to the exact feature size so odd image dimensions also work.
        m5 = self.lateral_convs["c5"](c5)
        m4 = self.lateral_convs["c4"](c4) + F.interpolate(
            m5, size=c4.shape[-2:], mode="nearest",
        )
        m3 = self.lateral_convs["c3"](c3) + F.interpolate(
            m4, size=c3.shape[-2:], mode="nearest",
        )

        p3 = self.output_convs["p3"](m3)
        p4 = self.output_convs["p4"](m4)
        p5 = self.output_convs["p5"](m5)

        # P6 comes directly from C5, as in the FCOS and RetinaNet papers.
        p6 = self.p6(c5)
        if self.use_p2:
            c2 = features["c2"]
            m2 = self.lateral_convs["c2"](c2) + F.interpolate(
                m3, size=c2.shape[-2:], mode="nearest",
            )
            p2 = self.output_convs["p2"](m2)
            return {"p2": p2, "p3": p3, "p4": p4, "p5": p5, "p6": p6}

        p7 = self.p7(F.relu(p6))
        return {"p3": p3, "p4": p4, "p5": p5, "p6": p6, "p7": p7}
