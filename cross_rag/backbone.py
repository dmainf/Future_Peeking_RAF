import torch
import torch.nn as nn
import torch.nn.functional as F


class ChronosBoltBackbone(nn.Module):
    """
    Frozen Chronos-Bolt encoder used as the TSFM backbone.

    Wraps ChronosBoltModelForForecasting and exposes only the encode step,
    returning a pooled (B, d_model) representation h for each input series.
    """

    def __init__(self, model_name: str = "amazon/chronos-bolt-small"):
        super().__init__()
        try:
            from chronos import ChronosBoltPipeline
        except ImportError:
            raise ImportError("pip3 install chronos-forecasting")

        pipeline = ChronosBoltPipeline.from_pretrained(
            model_name, device_map="cpu", dtype=torch.float32
        )
        self.chronos = pipeline.model
        for p in self.chronos.parameters():
            p.requires_grad = False

        self.out_dim: int = self.chronos.model_dim

    def _apply(self, fn, recurse=True):
        # Chronos-Bolt always runs on CPU; ignore device/dtype moves from model.to(device)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T) — raw normalised time-series values
        Returns:
            h: (B, d_model) on same device as x
        """
        device = x.device
        with torch.no_grad():
            # encode returns (encoder_hs, (loc, scale), patches, mask)
            encoder_hs, *_ = self.chronos.encode(x.cpu())
        return encoder_hs.mean(dim=1).to(device)


class SimpleTransformerBackbone(nn.Module):
    """
    Lightweight patch-based Transformer backbone (no pretrained weights).
    Used as a fast-to-run alternative when Chronos-Bolt is not desired.
    """

    def __init__(
        self,
        seq_len: int = 96,
        patch_size: int = 16,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert seq_len % patch_size == 0, "seq_len must be divisible by patch_size"
        n_patches = seq_len // patch_size
        self.patch_size = patch_size
        self.proj = nn.Linear(patch_size, d_model)
        self.pos_enc = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.out_dim = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        patches = x.reshape(B, T // self.patch_size, self.patch_size)
        emb = self.proj(patches) + self.pos_enc
        h = self.norm(self.encoder(emb)).mean(dim=1)
        return h
