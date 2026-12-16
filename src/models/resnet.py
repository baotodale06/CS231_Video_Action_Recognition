"""Frame-wise ResNet-50 embeddings with mean pooling or a temporal GRU."""

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50


class ResNetFrameEncoder(nn.Module):
    """Return [B, T, 2048] features after global average pooling.

    ``backbone_mode`` controls gradients AND BatchNorm statistics:
    frozen: no backbone updates; layer4: update only the last residual stage;
    full: update the complete backbone. Use weights=None for offline tests.
    """

    def __init__(self, weights=ResNet50_Weights.IMAGENET1K_V2,
                 backbone_mode="frozen"):
        super().__init__()
        self.backbone = resnet50(weights=weights)
        self.embedding_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.set_backbone_mode(backbone_mode)

    def set_backbone_mode(self, mode):
        if mode not in {"frozen", "layer4", "full"}:
            raise ValueError(f"Unknown backbone mode: {mode}")
        self.backbone_mode = mode
        self.backbone.requires_grad_(mode == "full")
        if mode == "layer4":
            self.backbone.layer4.requires_grad_(True)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.backbone_mode != "full":
            self.backbone.eval()
            if mode and self.backbone_mode == "layer4":
                self.backbone.layer4.train()
        return self

    def forward(self, videos):
        if videos.ndim != 5 or videos.shape[2] != 3:
            raise ValueError("Expected videos with shape [B, T, 3, H, W]")
        batch, frames, channels, height, width = videos.shape
        if batch == 0 or frames == 0:
            raise ValueError("Videos must contain a nonempty batch and time axis")
        images = videos.reshape(batch * frames, channels, height, width)
        if self.backbone_mode == "frozen":
            with torch.no_grad():
                embeddings = self.backbone(images)
        else:
            embeddings = self.backbone(images)
        return embeddings.reshape(batch, frames, self.embedding_dim)


class _ResNetVideoModel(nn.Module):
    def __init__(self, weights, backbone_mode):
        super().__init__()
        self.encoder = ResNetFrameEncoder(weights, backbone_mode)
        self.embedding_dim = self.encoder.embedding_dim

    def set_backbone_mode(self, mode):
        self.encoder.set_backbone_mode(mode)

    def extract_embeddings(self, videos):
        """Return per-frame embeddings [B, T, 2048], before temporal pooling."""
        return self.encoder(videos)


class ResNetMeanPool(_ResNetVideoModel):
    """ResNet-50 -> temporal mean -> dropout -> class logits [B, C]."""

    def __init__(self, num_classes=51, dropout=0.5,
                 weights=ResNet50_Weights.IMAGENET1K_V2,
                 backbone_mode="frozen"):
        super().__init__(weights, backbone_mode)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(self.embedding_dim, num_classes),
        )

    def forward(self, videos):
        embeddings = self.extract_embeddings(videos)
        return self.head(embeddings.mean(dim=1))


class ResNetGRU(_ResNetVideoModel):
    """ResNet-50 -> optional projection -> GRU -> dropout -> class logits.

    By default the GRU consumes the full 2048-dimensional embeddings.
    Set projection_dim=768 to match the input size of the existing ViT-GRU.
    """

    def __init__(self, num_classes=51, hidden_dim=768, num_layers=1,
                 dropout=0.5, projection_dim=None,
                 weights=ResNet50_Weights.IMAGENET1K_V2,
                 backbone_mode="frozen"):
        super().__init__(weights, backbone_mode)
        if projection_dim is not None and projection_dim < 1:
            raise ValueError("projection_dim must be positive or None")
        self.projection = (nn.Identity() if projection_dim is None else
                           nn.Linear(self.embedding_dim, projection_dim))
        self.rnn = nn.GRU(
            input_size=projection_dim or self.embedding_dim,
            hidden_size=hidden_dim, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, videos):
        embeddings = self.projection(self.extract_embeddings(videos))
        _, hidden = self.rnn(embeddings)
        return self.head(hidden[-1])
