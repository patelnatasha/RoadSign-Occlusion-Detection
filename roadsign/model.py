"""Multi-task CNN: traffic-sign classification + occlusion detection."""
import torch
from torch import nn


class RoadSignMultiTaskCNN(nn.Module):
    def __init__(self, num_classes=43):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.10),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.15),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.20),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
        )
        self.shared = nn.Sequential(
            nn.Linear(128, 128), nn.ReLU(inplace=True), nn.Dropout(0.30)
        )
        self.classifier_head = nn.Linear(128, num_classes)
        self.occlusion_head = nn.Linear(128, 1)

    def forward(self, x):
        shared_features = self.shared(self.features(x))
        class_logits = self.classifier_head(shared_features)
        occlusion_logits = self.occlusion_head(shared_features).squeeze(1)
        return class_logits, occlusion_logits
