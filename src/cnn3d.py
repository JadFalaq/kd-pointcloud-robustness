"""3D CNN on the raw 28^3 voxel grid: the cross-modal teacher.

Unlike the point clouds (coordinates rescaled to the unit ball, 1024 sampled voxels), the
voxel grid keeps the nodule's absolute size and its full intensity field, so this teacher can
know something the point-cloud student cannot see. `forward` returns (logits, global_feature)
like PointNet, so it plugs into the same train / evaluate / KD code.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


def _block(a, b):
    return nn.Sequential(nn.Conv3d(a, b, 3, padding=1), nn.BatchNorm3d(b), nn.ReLU(inplace=True),
                         nn.Conv3d(b, b, 3, padding=1), nn.BatchNorm3d(b), nn.ReLU(inplace=True))


class CNN3D(nn.Module):
    def __init__(self, n_classes=2, chans=(16, 32, 64), p_drop=0.3):
        super().__init__()
        layers, a = [], 1
        for i, b in enumerate(chans):
            layers.append(_block(a, b))
            if i < len(chans) - 1:
                layers.append(nn.MaxPool3d(2))        # 28 -> 14 -> 7
            a = b
        self.feat = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(a, n_classes))
        self.emb = a

    def forward(self, v):                             # v: (B, 1, 28, 28, 28) in [0, 1]
        g = self.feat(v).mean(dim=(2, 3, 4))          # global average pool -> (B, emb)
        return self.head(g), g


def to_volume_tensor(vols):
    """uint8 (M, 28, 28, 28) -> float32 (M, 1, 28, 28, 28) in [0, 1]."""
    return torch.from_numpy(vols.astype(np.float32) / 255.0)[:, None]


class VolumeDataset(Dataset):
    """Voxel volumes with random flips + 90-degree in-plane rotations when `train`."""
    def __init__(self, vols, labels, train=False, seed=0):
        self.vols = to_volume_tensor(vols)
        self.labels = labels
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        v = self.vols[i]
        if self.train:
            for ax in (1, 2, 3):
                if self.rng.random() < 0.5:
                    v = v.flip(ax)
            v = torch.rot90(v, int(self.rng.integers(4)), dims=(2, 3))
        return v.contiguous(), int(self.labels[i])
