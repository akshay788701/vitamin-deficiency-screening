"""Transfer-learning CNN classifier (timm) with multi-label sigmoid head and MC Dropout.

Supports MobileNetV2, ResNet50, and EfficientNet-B0 out of the box, plus an
embedding extractor and a Phase 2 late-fusion module for combining eye, tongue,
nail, and skin region models.
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

SUPPORTED_BACKBONES = {
    "mobilenetv2": "mobilenetv2_100",
    "mobilenetv2_100": "mobilenetv2_100",
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
}


class VitaminScreeningModel(nn.Module):
    """Per-region CNN producing multi-label logits and reusable embeddings."""

    def __init__(
        self,
        backbone_name: str = "mobilenetv2_100",
        num_classes: int = 6,
        embedding_dim: int = 256,
        dropout_rate: float = 0.3,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        resolved = SUPPORTED_BACKBONES.get(backbone_name, backbone_name)
        self.backbone_name = resolved
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim

        self.backbone = timm.create_model(
            resolved, pretrained=pretrained, num_classes=0, global_pool="avg"
        )
        in_features = self.backbone.num_features

        self.embedding_proj = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, embedding_dim),
            nn.ReLU(inplace=True),
        )
        self.mc_dropout = nn.Dropout(p=dropout_rate)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def freeze_backbone(self, freeze: bool = True) -> None:
        """Freeze or unfreeze backbone weights for staged transfer learning."""
        for param in self.backbone.parameters():
            param.requires_grad = not freeze

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Return region-level embedding vector (used for Phase 2 late fusion)."""
        feats = self.backbone(x)
        return self.embedding_proj(feats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw multi-label logits (apply sigmoid for probabilities)."""
        emb = self.extract_embedding(x)
        emb = self.mc_dropout(emb)
        return self.classifier(emb)

    def get_gradcam_target_layer(self) -> nn.Module:
        """Return the last convolutional block for Grad-CAM attribution."""
        if hasattr(self.backbone, "conv_head"):
            return self.backbone.conv_head
        if hasattr(self.backbone, "layer4"):
            return self.backbone.layer4[-1]
        if hasattr(self.backbone, "blocks"):
            return self.backbone.blocks[-1]
        # Generic fallback: last Conv2d layer in backbone
        last_conv = None
        for module in self.backbone.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        if last_conv is None:
            raise RuntimeError(
                f"No Conv2d layer found in backbone {self.backbone_name}"
            )
        return last_conv


class MultiRegionLateFusion(nn.Module):
    """Phase 2 late-fusion head combining embeddings from eye, tongue, nail, and skin.

    Masks missing regions gracefully so inference works whether a user provides
    1 region (baseline conjunctiva) or all 4 regions.
    """

    def __init__(
        self,
        region_names: list[str] | None = None,
        embedding_dim: int = 256,
        num_classes: int = 6,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()
        self.region_names = region_names or [
            "eye_conjunctiva",
            "tongue",
            "nails",
            "skin",
        ]
        self.attention = nn.Linear(embedding_dim, 1)
        self.head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(embedding_dim // 2, num_classes),
        )

    def forward(
        self,
        region_embeddings: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Attention-weighted fusion over whichever region embeddings are supplied."""
        stacked = torch.stack(list(region_embeddings.values()), dim=1)  # (B, R, D)
        weights = torch.softmax(self.attention(stacked), dim=1)  # (B, R, 1)
        fused = (stacked * weights).sum(dim=1)  # (B, D)
        return self.head(fused)


def masked_bce_with_logits_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multi-label BCE loss that ignores NaN/unlabeled heads via valid_mask."""
    loss_fn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
    raw_loss = loss_fn(logits, targets)
    masked = raw_loss * valid_mask
    denom = valid_mask.sum().clamp_min(1.0)
    return masked.sum() / denom
