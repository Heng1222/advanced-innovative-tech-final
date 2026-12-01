from __future__ import annotations

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from memeswap.config import DATA, IMAGES, load_config

MEAN = STD = (0.5, 0.5, 0.5)


def load_memes() -> pd.DataFrame:
    return pd.read_parquet(DATA / "memes.parquet").reset_index(drop=True)


def topic_list() -> list[str]:
    return load_config("labeling.yaml")["topics"]


def eval_transform(size: int = 224):
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])


def train_transform(size: int = 224):
    return T.Compose(
        [
            T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.85, 1.18)),
            T.ColorJitter(0.2, 0.2, 0.2, 0.02),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ]
    )


class MemeDataset(Dataset):
    """Returns image tensor + index; text is tokenized in the collate function."""

    def __init__(self, df: pd.DataFrame, transform):
        self.df, self.transform = df.reset_index(drop=True), transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        im = Image.open(IMAGES / f"{self.df.id[i]}.jpg").convert("RGB")
        return self.transform(im), i


def collate(batch):
    xs, ix = zip(*batch)
    return torch.stack(xs), torch.tensor(ix)
