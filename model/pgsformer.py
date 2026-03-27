import torch
import torch.nn as nn
import torch.nn.functional as F


class PGSFormer(nn.Module):
    def __init__(
        self,
        pgs_dim,
        other_dim,
        d_model=64,
        n_heads=4,
        n_layers=1,
        dropout=0.25,
        use_aux=False,
        use_resid=False,
    ):
        super().__init__()
        self.feature_dropout = 0.1
        self.use_aux = use_aux
        self.use_resid = use_resid

        # Treat each PGS value as a token and encode the sequence with self-attention.
        self.pgs_proj = nn.Linear(1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

        # Learn attention weights over PGS tokens after the encoder.
        self.attn_pool = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(d_model, 1),
            nn.Softmax(dim=1),
        )

        self.other_proj = nn.Sequential(
            nn.Linear(other_dim, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Sequential(
            nn.Linear(d_model + d_model // 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

        if self.use_resid:
            self.raw_pgs_proj = nn.Linear(pgs_dim, d_model)
            self._raw_pgs_unconstrained = nn.Parameter(torch.tensor(0.0))
            self.resid_head = nn.Linear(d_model, 1)

        if self.use_aux:
            self.z_scalar_head = nn.Linear(d_model, 1)

    def forward(self, pgs, other):
        if self.training:
            mask = (torch.rand_like(pgs) > self.feature_dropout).float()
            pgs_raw = pgs * mask
        else:
            pgs_raw = pgs

        # Encode the full PGS vector as a token sequence.
        pgs_tokens = self.pgs_proj(pgs_raw.unsqueeze(-1))
        pgs_encoded = self.transformer(pgs_tokens)

        weights = self.attn_pool(pgs_encoded)
        pgs_repr = (pgs_encoded * weights).sum(dim=1)
        pgs_repr = self.norm(pgs_repr)

        if self.use_resid:
            # Add a direct linear path from raw PGS to the pooled representation.
            raw_pgs_resid = self.raw_pgs_proj(pgs_raw)
            raw_pgs_scale = F.softplus(self._raw_pgs_unconstrained)
            pgs_repr = pgs_repr + raw_pgs_scale * raw_pgs_resid
            resid_logits = self.resid_head(raw_pgs_resid).squeeze(1)
        else:
            resid_logits = None

        other_mapped = self.other_proj(other)
        fused = torch.cat([pgs_repr, other_mapped], dim=1)
        logits = self.classifier(fused).squeeze(1)

        if self.use_aux:
            aux_logits = self.z_scalar_head(pgs_repr).squeeze(1)
        else:
            aux_logits = None

        return logits, resid_logits, aux_logits
