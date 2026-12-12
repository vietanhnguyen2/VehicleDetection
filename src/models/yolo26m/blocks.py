import torch
from torch import nn


# x = [B:Batch of Images, C:Number of Channels, H:Height, W:Width]
# YOLO Convolution Block
class ConV(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, activation=True, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding=kernel_size // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU() if activation else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

# Bottleneck Block
class Bottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, shortcut=True, expansion=0.5):
        super().__init__()
        hidden_channels = int(out_channels * expansion)
        self.cv1 = ConV(in_channels, hidden_channels, 3, 1)
        self.cv2 = ConV(hidden_channels, out_channels, 3, 1)
        self.add = shortcut  and in_channels == out_channels

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y

# C3k Block
class C3k(nn.Module):
    def __init__(self, in_channels, out_channels, num_bottlenecks=2, shortcut=True, expansion=0.5):
        super().__init__()
        hidden = int(out_channels * expansion)
        self.cv1 = ConV(in_channels, hidden, 1, 1)
        self.cv2 = ConV(in_channels, hidden, 1, 1)
        self.blocks = nn.Sequential(*[Bottleneck(hidden, hidden, shortcut, expansion=1.0) for _ in range(num_bottlenecks)])
        self.cv3 = ConV(2 * hidden, out_channels, 1, 1)

    def forward(self, x):
        a = self.blocks(self.cv1(x))
        b = self.cv2(x)
        return self.cv3(torch.cat((a, b), dim=1))

# C3k2 Block
class C3k2(nn.Module):
    def __init__(self, in_channels, out_channels, num_c3k=1, expansion=0.5, attention=False):
        super().__init__()
        self.hidden_channels = int(out_channels * expansion)
        self.cv1 = ConV(in_channels, 2 * self.hidden_channels, 1, 1)
        self.blocks = nn.ModuleList([nn.Sequential(Bottleneck(self.hidden_channels, self.hidden_channels), PSA(self.hidden_channels, max(self.hidden_channels // 64, 1)),) if attention else C3k(self.hidden_channels, self.hidden_channels, num_bottlenecks=2) for _ in range(num_c3k)])
        self.cv2 = ConV((2 + num_c3k) * self.hidden_channels, out_channels, 1, 1)

    def forward(self, x):
        features = list(self.cv1(x).chunk(2, dim=1))
        for block in self.blocks:
            features.append(block(features[-1]))
        return self.cv2(torch.cat(features, dim=1))

# SPPF Block
class SPPF(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        hidden_channels = in_channels // 2
        self.cv1 = ConV(in_channels, hidden_channels, 1, 1, activation=False)
        self.pool = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)
        self.cv2 = ConV(hidden_channels * 4, out_channels, 1, 1)

    def forward(self, x):
        a = self.cv1(x)
        b = self.pool(a)
        c = self.pool(b)
        d = self.pool(c)
        y = self.cv2(torch.cat((a, b, c, d), dim=1))
        return x + y

# Attention Block
class Attention(nn.Module):
    def __init__(self, channels, num_heads, attention_ratio=0.5):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.key_dim = int(self.head_dim * attention_ratio)
        self.scale = self.key_dim ** -0.5
        qkv_channels = num_heads * (2 * self.key_dim + self.head_dim)
        self.qkv = ConV(channels, qkv_channels, 1, 1, activation=False)
        self.proj = ConV(channels, channels, 1, 1, activation=False)
        self.pe = ConV(channels, channels, 3, 1, activation=False, groups=channels)

    def forward(self, x):
        batch, channels, height, width = x.shape
        num_positions = height * width
        qkv = self.qkv(x).reshape(batch, self.num_heads, -1, num_positions)
        query, key, value = qkv.split([self.key_dim, self.key_dim, self.head_dim], dim=2)
        scores = (query.transpose(-2, -1) @ key) * self.scale
        weights = scores.softmax(dim=-1)
        attended = (value @ weights.transpose(-2, -1)).reshape(x.shape)
        return self.proj(attended + self.pe(value.reshape(x.shape)))

# PAS Block
class PSA(nn.Module):
    def __init__(self, channels, num_heads):
        super().__init__()
        self.attention = Attention(channels, num_heads)
        self.feed_forward = nn.Sequential(ConV(channels, 2 * channels, 1, 1), ConV(2 * channels, channels, 1, 1, activation=False),)

    def forward(self, x):
        x = x + self.attention(x)
        x = x + self.feed_forward(x)
        return x

# C2PSA Block
class C2PSA(nn.Module):
    def __init__(self, channels, num_psa_blocks=1, expansion=0.5):
        super().__init__()
        self.hidden_channels = int(channels * expansion)
        self.cv1 = ConV(channels, 2 * self.hidden_channels, 1, 1)
        self.blocks = nn.Sequential(*[PSA(self.hidden_channels, self.hidden_channels // 64) for _ in range(num_psa_blocks)])
        self.cv2 = ConV(2 * self.hidden_channels, channels, 1, 1)

    def forward(self, x):
        first, second = self.cv1(x).chunk(2, dim=1)
        second = self.blocks(second)
        return self.cv2(torch.cat((first, second), dim=1))
