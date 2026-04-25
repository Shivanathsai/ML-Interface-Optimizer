"""
model.py — Transformer-based text classification model
Designed for quantization-aware training and C++ kernel fusion.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-head self-attention with scaled dot-product attention.
    Structured for kernel fusion and quantization compatibility.
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape

        # Project to Q, K, V in single matmul — efficient for quantization
        qkv = self.qkv_proj(x)                             # (B, T, 3C)
        qkv = qkv.reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)                  # (3, B, H, T, D)
        q, k, v = qkv.unbind(0)                            # each: (B, H, T, D)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale      # (B, H, T, T)
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        # Aggregate values
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)  # (B, T, C)
        return self.out_proj(out)


class FeedForward(nn.Module):
    """
    Position-wise feed-forward network.
    ReLU activation targeted for C++ kernel fusion.
    """

    def __init__(self, embed_dim: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ReLU here is replaced by fused C++ kernel during inference
        return self.fc2(self.dropout(F.relu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Single Transformer encoder block with pre-layer normalization."""

    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.1):
        super().__init__()
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.ff = FeedForward(embed_dim, ff_dim, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Pre-LN architecture — more stable for quantization
        x = x + self.dropout(self.attn(self.norm1(x), mask))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class TransformerClassifier(nn.Module):
    """
    Transformer-based sequence classifier.
    Optimized for:
      - INT8 static quantization (QuantizationAware stubs inserted)
      - DDP distributed training (no custom all-reduce needed)
      - C++ kernel fusion at inference (ReLU + LayerNorm fused)
    """

    def __init__(
        self,
        vocab_size: int = 30522,     # BERT vocab size
        embed_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 6,
        ff_dim: int = 1024,
        num_classes: int = 10,
        max_seq_len: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        # Embedding layers
        self.token_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_embed = nn.Embedding(max_seq_len, embed_dim)
        self.embed_dropout = nn.Dropout(dropout)

        # Transformer encoder stack
        self.layers = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes),
        )

        # Quantization stubs — activated during QAT
        self.quant = torch.quantization.QuantStub()
        self.dequant = torch.quantization.DeQuantStub()

        self._init_weights()

    def _init_weights(self):
        """Xavier initialization for stable training."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=self.embed_dim ** -0.5)

    def forward(self, input_ids: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)

        # Embed + quantize input
        x = self.token_embed(input_ids) + self.pos_embed(positions)
        x = self.embed_dropout(x)
        x = self.quant(x)

        # Transformer layers
        for layer in self.layers:
            x = layer(x, mask)
        x = self.norm(x)

        # [CLS] token pooling + dequantize
        x = self.dequant(x[:, 0, :])

        return self.classifier(x)

    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = TransformerClassifier()
    print(f"Model parameters: {model.get_num_params():,}")

    dummy_ids = torch.randint(0, 30522, (4, 128))
    out = model(dummy_ids)
    print(f"Output shape: {out.shape}")  # (4, 10)
