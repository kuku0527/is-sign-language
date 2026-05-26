"""3D-CNN + Transformer model for sign language recognition."""

import torch
import torch.nn as nn


class Conv3DBlock(nn.Module):
    """3D Convolution block with batch norm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple = (3, 3, 3),
                 stride: tuple = (1, 1, 1), padding: tuple = (1, 1, 1)):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class SignLanguageModel(nn.Module):
    """3D-CNN backbone + Transformer encoder for sign language classification.

    Input: (B, 1, T, 21, 3) - batch of landmark sequences
    Output: (B, num_classes) - class logits
    """

    def __init__(self, num_classes: int = 330, d_model: int = 256,
                 nhead: int = 8, num_encoder_layers: int = 4,
                 dim_feedforward: int = 512, dropout: float = 0.1):
        super().__init__()

        # 3D-CNN backbone for spatial-temporal feature extraction
        self.backbone = nn.Sequential(
            Conv3DBlock(1, 32, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.MaxPool3d((1, 2, 1)),  # Pool spatial dim
            Conv3DBlock(32, 64, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.MaxPool3d((1, 2, 1)),
            Conv3DBlock(64, 128, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.AdaptiveAvgPool3d((None, 1, 1)),  # Pool spatial to 1x1
        )

        # Project to transformer dimension
        self.projection = nn.Linear(128, d_model)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_len=200)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 1, T, 21, 3) landmark sequence
        Returns:
            (B, num_classes) logits
        """
        # 3D-CNN: (B, 1, T, 21, 3) -> (B, 128, T, 1, 1)
        features = self.backbone(x)

        # Reshape: (B, 128, T, 1, 1) -> (B, T, 128)
        B, C, T, _, _ = features.shape
        features = features.squeeze(-1).squeeze(-1).permute(0, 2, 1)  # (B, T, C)

        # Project to d_model
        features = self.projection(features)  # (B, T, d_model)

        # Add positional encoding
        features = self.pos_encoder(features)

        # Transformer encoding
        features = self.transformer(features)  # (B, T, d_model)

        # Global average pooling over time
        features = features.mean(dim=1)  # (B, d_model)

        # Classification
        logits = self.classifier(features)  # (B, num_classes)
        return logits


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 200):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)
