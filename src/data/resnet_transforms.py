"""Consistent clip augmentation and the ResNet-50 V2 evaluation transform."""

import torch
from torchvision import transforms
from torchvision.models import ResNet50_Weights
from torchvision.transforms import functional as TF


class ResNetVideoTransform:
    def __init__(self, training=False, image_size=224):
        self.training = training
        self.image_size = image_size
        self.evaluation = ResNet50_Weights.IMAGENET1K_V2.transforms(
            crop_size=image_size,
            resize_size=round(image_size * 232 / 224),
        )

    def __call__(self, frames):
        # frames: float tensor [T, 3, H, W] in [0, 1]. Normalize only once.
        if not self.training:
            return self.evaluation(frames)
        top, left, height, width = transforms.RandomResizedCrop.get_params(
            frames, scale=(0.8, 1.0), ratio=(3 / 4, 4 / 3),
        )
        frames = TF.resized_crop(
            frames, top, left, height, width,
            [self.image_size, self.image_size],
            interpolation=self.evaluation.interpolation, antialias=True,
        )
        if torch.rand(()).item() < 0.5:
            frames = TF.hflip(frames)
        return TF.normalize(frames, self.evaluation.mean, self.evaluation.std)
