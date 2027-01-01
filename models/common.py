import torch
import torch.nn as nn
from typing import Tuple
from einops import rearrange

class Reshape(nn.Module):
    """Inline reshape: (batch, C*H*W) -> (batch, C, H, W)."""
    def __init__(self, C: int, H: int, W: int):
        super().__init__()
        self.C, self.H, self.W = C, H, W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            return x
        return rearrange(x, 'b (c h w) -> b c h w', c=self.C, h=self.H, w=self.W)

class NatureCNN(nn.Module):
    """
    Nature-DQN conv stack for image-based observations.
    """
    def __init__(self, C: int, H: int, W: int):
        super().__init__()
        self.net = nn.Sequential(
            Reshape(C, H, W),
            nn.Conv2d(C, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten(),
        )
        self.output_dim = self._get_output_dim(C, H, W)

    def _get_output_dim(self, C, H, W) -> int:
        with torch.no_grad():
            dummy = torch.zeros(1, C, H, W)
            return self.net(dummy).shape[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ImageNet(nn.Module):
    """``NatureCNN`` and one hidden layer, for flattened CHW or HWC images with any leading dimensions.

    ``uint8`` inputs are converted to ``float32`` in ``[0, 1]`` inside the forward pass so buffers
    can store raw bytes. ``HWC`` inputs avoid transposing back and forth before ``channels_last`` convs.
    """
    def __init__(self, image_shape: Tuple[int, int, int], hidden_size: int, out_dim: int):
        super().__init__()
        self.image_shape = tuple(image_shape)
        cnn = NatureCNN(*self.image_shape)
        self.net = nn.Sequential(cnn, nn.Linear(cnn.output_dim, hidden_size), nn.ReLU(), nn.Linear(hidden_size, out_dim))
        self.to(memory_format=torch.channels_last)  # faster convolutions, same results

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c, h, w = self.image_shape
        if x.ndim >= 3 and x.shape[-3:] == (h, w, c):
            lead = x.shape[:-3]
            images = x.reshape(-1, h, w, c).permute(0, 3, 1, 2)
            if images.dtype == torch.uint8:
                images = images.to(dtype=torch.float32, memory_format=torch.channels_last).div_(255.0)
            elif images.dtype != torch.float32:
                images = images.to(dtype=torch.float32, memory_format=torch.channels_last)
            elif not images.is_contiguous(memory_format=torch.channels_last):
                images = images.contiguous(memory_format=torch.channels_last)
        else:
            lead = x.shape[:-1]
            images = x.reshape(-1, c, h, w)
            if images.dtype == torch.uint8:
                images = images.to(dtype=torch.float32, memory_format=torch.channels_last).div_(255.0)
            else:
                if images.dtype != torch.float32:
                    images = images.to(dtype=torch.float32)
                images = images.contiguous(memory_format=torch.channels_last)
        return self.net(images).reshape(*lead, -1)
