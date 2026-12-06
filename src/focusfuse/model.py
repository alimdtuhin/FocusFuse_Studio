import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1), nn.ReLU())


class FusionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = block(6, 16)
        self.second = block(16, 32)
        self.deep = block(32, 64)
        self.up2 = block(96, 32)
        self.up1 = block(48, 16)
        self.head = nn.Conv2d(16, 1, 1)

    def forward(self, a, b):
        h, w = a.shape[-2:]
        x = F.pad(torch.cat((a, b), 1), (0, -w % 4, 0, -h % 4), mode="replicate")
        one = self.first(x)
        two = self.second(F.max_pool2d(one, 2))
        deep = self.deep(F.max_pool2d(two, 2))
        mid = self.up2(torch.cat((F.interpolate(deep, scale_factor=2), two), 1))
        high = self.up1(torch.cat((F.interpolate(mid, scale_factor=2), one), 1))
        weight = self.head(high).sigmoid()[..., :h, :w]
        return weight*a + (1-weight)*b, weight
