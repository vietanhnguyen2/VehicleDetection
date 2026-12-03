"""Export the UA-DETRAC dataset and DataLoader builder."""

from src.data.ua_detrac.dataloader import build_ua_detrac_loaders
from src.data.ua_detrac.dataset import UADetracDataset

__all__ = ["UADetracDataset", "build_ua_detrac_loaders"]
