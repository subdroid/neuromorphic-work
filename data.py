"""Dataset loading utilities for MNIST, Fashion-MNIST, and AT&T Faces."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from sklearn.datasets import fetch_olivetti_faces

DATASET_MAP = {
    "mnist": datasets.MNIST,
    "fashion": datasets.FashionMNIST,
}

ATT_FACES_IMG_SIZE = 64
ATT_FACES_NUM_CLASSES = 40


class OlivettiFacesDataset(Dataset):
    """AT&T (Olivetti) Database of Faces: 40 subjects, 10 images each, 64x64 grayscale."""

    def __init__(self, train: bool = True, transform=None, train_per_subject: int = 8):
        data = fetch_olivetti_faces(data_home="./data", shuffle=False)
        images = data.images  # (400, 64, 64) float64 in [0, 1]
        targets = data.target  # (400,) int

        train_idx, test_idx = [], []
        for subj in range(ATT_FACES_NUM_CLASSES):
            subj_idx = np.where(targets == subj)[0]
            train_idx.extend(subj_idx[:train_per_subject])
            test_idx.extend(subj_idx[train_per_subject:])

        idx = train_idx if train else test_idx
        self.images = torch.from_numpy(images[idx]).float().unsqueeze(1)  # (N, 1, 64, 64)
        self.targets = torch.from_numpy(targets[idx]).long()
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        img, target = self.images[index], self.targets[index]
        if self.transform:
            img = self.transform(img)
        return img, target


def get_loaders(
    dataset_name: str,
    batch_size: int,
    num_workers: int,
    pin_memory: bool = False,
):
    if dataset_name == "att_faces":
        train_transform = transforms.Compose([
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
            transforms.RandomHorizontalFlip(),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
            transforms.Normalize((0.5,), (0.5,)),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)),
        ])
        test_transform = transforms.Compose([
            transforms.Normalize((0.5,), (0.5,)),
        ])
        train_ds = OlivettiFacesDataset(train=True, transform=train_transform)
        test_ds = OlivettiFacesDataset(train=False, transform=test_transform)
    else:
        train_transform = transforms.Compose([
            transforms.RandomCrop(28, padding=2),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)),
        ])
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ])
        ds_cls = DATASET_MAP[dataset_name]
        train_ds = ds_cls(root="./data", train=True, download=True, transform=train_transform)
        test_ds = ds_cls(root="./data", train=False, download=True, transform=test_transform)

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)
    return train_loader, test_loader
