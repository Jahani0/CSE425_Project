import os
import numpy as np
import torch

from torch import nn
from torch.utils.data import Dataset


# ============================================================
# MEL-SPECTROGRAM DATASET
# ============================================================

class MelDataset(Dataset):

    def __init__(
        self,
        manifest,
        folder
    ):

        self.manifest = (
            manifest.reset_index(
                drop=True
            )
        )

        self.folder = folder


    def __len__(self):

        return len(
            self.manifest
        )


    def __getitem__(
        self,
        index
    ):

        row = self.manifest.iloc[
            index
        ]

        path = os.path.join(
            self.folder,
            row["mel_file"]
        )

        mel = np.load(
            path
        )


        # Shape:
        # [1, 128, 256]

        x = torch.tensor(
            mel,
            dtype=torch.float32
        ).unsqueeze(0)


        y = torch.tensor(
            int(row["label"]),
            dtype=torch.long
        )


        return x, y


# ============================================================
# CNN MODEL
# ============================================================

class MelCNN(nn.Module):

    def __init__(
        self,
        num_classes=10
    ):

        super().__init__()


        self.features = nn.Sequential(

            # =================================================
            # BLOCK 1
            # =================================================

            nn.Conv2d(
                1,
                16,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(16),

            nn.ReLU(),

            nn.MaxPool2d(2),


            # =================================================
            # BLOCK 2
            # =================================================

            nn.Conv2d(
                16,
                32,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(),

            nn.MaxPool2d(2),


            # =================================================
            # BLOCK 3
            # =================================================

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(64),

            nn.ReLU(),

            nn.MaxPool2d(2)
        )


        # =====================================================
        # GLOBAL POOLING
        # =====================================================

        self.pool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )


        # =====================================================
        # CLASSIFIER
        # =====================================================

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Dropout(0.40),

            nn.Linear(
                64,
                num_classes
            )
        )


    def forward(
        self,
        x
    ):

        x = self.features(x)

        x = self.pool(x)

        x = self.classifier(x)

        return x