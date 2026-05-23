import torch
import torch.nn as nn


class MLPProjector(nn.Module):
    """Maps a raw sequence of length in_dim to a d-dimensional vector."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossRAG(nn.Module):
    """
    Cross-RAG: Zero-Shot Retrieval-Augmented Forecasting via Cross-Attention.

    Architecture (Section 3):
      1. Frozen backbone encodes query x → h  (B, d)
      2. Trainable proj_x / proj_y map retrieved (R_x, R_y) → (B, k, d)
      3. Query-Retrieval Cross-Attention: c = Attn(h, R_x, R_y) + h  (Eq. 2-3)
      4. Retrieval Self-Attention:        s = Attn(R_y, R_y, R_y)    (Eq. 4-5)
      5. Fusion: z = λ·c̃ + (1-λ)·s̃                               (Eq. 6)
      6. Predictor: ŷ = Linear(z)

    Only the projectors, attention modules, and predictor are trainable (~4 % of params).
    """

    def __init__(
        self,
        backbone: nn.Module,
        seq_len: int = 96,
        pred_len: int = 24,
        nhead: int = 8,
        dropout: float = 0.2,
        lam: float = 0.7,
    ):
        super().__init__()
        self.lam = lam
        d = backbone.out_dim

        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.proj_x = MLPProjector(seq_len, d, dropout)
        self.proj_y = MLPProjector(pred_len, d, dropout)

        self.norm_h = nn.LayerNorm(d)
        self.cross_attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.norm_c = nn.LayerNorm(d)
        self.ffn_cross = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d)
        )

        self.self_attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.norm_s = nn.LayerNorm(d)
        self.ffn_self = nn.Sequential(
            nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d)
        )
        self.norm_pool = nn.LayerNorm(d)

        self.predictor = nn.Linear(d, pred_len)

    def forward(
        self,
        x: torch.Tensor,
        R_x: torch.Tensor,
        R_y: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x  : (B, T)      — query input
            R_x: (B, k, T)   — retrieved inputs
            R_y: (B, k, L)   — retrieved outputs
        Returns:
            y_hat: (B, L)
        """
        with torch.no_grad():
            h = self.backbone(x)  # (B, d)

        r_x = self.proj_x(R_x)  # (B, k, d)
        r_y = self.proj_y(R_y)  # (B, k, d)

        # ── Query-Retrieval Cross-Attention (Eq. 2-3) ────────────────────────
        h_q = self.norm_h(h).unsqueeze(1)        # (B, 1, d)
        c, _ = self.cross_attn(h_q, r_x, r_y)   # (B, 1, d)
        c = c.squeeze(1) + h                      # residual connection
        c_tilde = self.ffn_cross(self.norm_c(c)) + c  # (B, d)

        # ── Retrieval Self-Attention (Eq. 4-5) ───────────────────────────────
        s, _ = self.self_attn(r_y, r_y, r_y)    # (B, k, d)
        s = s + r_y                               # residual connection
        s = self.ffn_self(self.norm_s(s)) + s    # (B, k, d)
        s_tilde = self.norm_pool(s).mean(dim=1)  # (B, d)  — pool over k

        # ── Fusion (Eq. 6) ───────────────────────────────────────────────────
        z = self.lam * c_tilde + (1.0 - self.lam) * s_tilde

        return self.predictor(z)  # (B, L)
