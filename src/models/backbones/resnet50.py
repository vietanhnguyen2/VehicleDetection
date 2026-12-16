"""ResNet-50 backbone shared by the local FCOS, RetinaNet, DETR and Faster R-CNN detectors."""

from __future__ import annotations

from collections.abc import Callable

from torch import Tensor, nn


class Bottleneck(nn.Module):
    """Refine features with three convolutions and a residual shortcut."""

    expansion = 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        *,
        dilation: int = 1,
        norm_layer: Callable[[int], nn.Module] = nn.BatchNorm2d,
    ) -> None:
        """Build a residual block, with optional shortcut downsampling."""
        super().__init__()
        if out_channels <= 0 or out_channels % self.expansion != 0:
            raise ValueError("out_channels must be positive and divisible by 4")
        mid_channels = out_channels // self.expansion

        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = norm_layer(mid_channels)
        self.conv2 = nn.Conv2d(
            mid_channels, mid_channels, kernel_size=3, stride=stride,
            padding=dilation, dilation=dilation, bias=False,
        )
        self.bn2 = norm_layer(mid_channels)
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = norm_layer(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        """Add the transformed features to the shortcut."""
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        return self.relu(out + identity)


class ResNet50(nn.Module):
    """Extract C3/C4/C5 (and optionally C2) features.

    Options: dilation in the final stage (DETR-DC5), a different normalization layer
    such as GroupNorm for training from scratch, and returning C2 for a P2 pyramid level.
    """

    def __init__(
        self,
        pretrained: bool = False,
        progress: bool = True,
        *,
        dilate_last_stage: bool = False,
        norm_layer: Callable[[int], nn.Module] = nn.BatchNorm2d,
        return_c2: bool = False,
    ) -> None:
        """Build the backbone and optionally load ImageNet V1 weights."""
        super().__init__()
        if pretrained and norm_layer is not nn.BatchNorm2d:
            raise ValueError("ImageNet weights require the original BatchNorm backbone")
        self.in_channels = 64
        self.norm_layer = norm_layer
        self.return_c2 = return_c2

        # The stem reduces image height and width by a factor of four.
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(out_channels=256, blocks=3, stride=1)
        self.layer2 = self._make_layer(out_channels=512, blocks=4, stride=2)
        self.layer3 = self._make_layer(out_channels=1024, blocks=6, stride=2)
        self.layer4 = self._make_layer(
            out_channels=2048, blocks=3, stride=2, dilate=dilate_last_stage,
        )

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        if pretrained:
            self.load_pretrained(progress=progress)

    def _make_layer(
        self, out_channels: int, blocks: int, stride: int, *, dilate: bool = False,
    ) -> nn.Sequential:
        """Build a stage with optional dilation in place of downsampling."""
        dilation = stride if dilate else 1
        if dilate:
            stride = 1
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                self.norm_layer(out_channels),
            )

        layers = [
            Bottleneck(self.in_channels, out_channels, stride, downsample, norm_layer=self.norm_layer)
        ]
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(Bottleneck(
                self.in_channels, out_channels, dilation=dilation, norm_layer=self.norm_layer,
            ))
        return nn.Sequential(*layers)

    def load_pretrained(self, progress: bool = True) -> None:
        """Load ImageNet backbone weights, leaving all layers trainable."""
        from torchvision.models import ResNet50_Weights

        state_dict = ResNet50_Weights.IMAGENET1K_V1.get_state_dict(
            progress=progress, check_hash=True,
        )
        state_dict.pop("fc.weight")
        state_dict.pop("fc.bias")
        self.load_state_dict(state_dict, strict=True)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        """Return C3/C4/C5 with 512/1024/2048 channels, plus the 256-channel C2 if requested."""
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        features = {"c3": c3, "c4": c4, "c5": c5}
        if self.return_c2:
            features["c2"] = c2
        return features
