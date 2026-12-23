"""Transformer autoencoder for fixed-length or masked motion sequences."""
import torch
import torch.nn as nn


class MotionAutoencoder(nn.Module):

    def __init__(self,
                 input_dim: int,
                 d_model: int = 256,
                 nhead: int = 4,
                 num_layers: int = 3,
                 ff_dim: int = 512,
                 max_seq_len: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.d_model   = d_model

        self.input_proj  = nn.Linear(input_dim, d_model)
        self.output_proj = nn.Linear(d_model, input_dim)

        # Learnable positional embeddings (encoder + decoder share)
        self.pos_emb = nn.Parameter(torch.zeros(1, max_seq_len, d_model))
        nn.init.normal_(self.pos_emb, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, activation='gelu',
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, activation='gelu',
            norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=num_layers, enable_nested_tensor=False)

        self.encoder_norm = nn.LayerNorm(d_model)
        self.decoder_norm = nn.LayerNorm(d_model)

    def encode(self, x: torch.Tensor, padding_mask: torch.Tensor = None) -> torch.Tensor:
        """
        x:            (B, T, D)
        padding_mask: (B, T) bool, True = padded (ignored)
        Returns:      (B, d_model)  bottleneck feature
        """
        B, T, _ = x.shape
        h = self.input_proj(x) + self.pos_emb[:, :T]   # (B, T, d_model)
        h = self.encoder(h, src_key_padding_mask=padding_mask)
        h = self.encoder_norm(h)
        # Masked mean over valid frames
        if padding_mask is not None:
            valid = (~padding_mask).float().unsqueeze(-1)   # (B, T, 1)
            h = (h * valid).sum(dim=1) / (valid.sum(dim=1) + 1e-8)
        else:
            h = h.mean(dim=1)
        return h   # (B, d_model)

    def decode(self, z: torch.Tensor, seq_len: int,
               padding_mask: torch.Tensor = None) -> torch.Tensor:
        """
        z: (B, d_model)
        Returns: (B, seq_len, D)
        """
        B = z.shape[0]
        # Broadcast z over time + add pos_emb
        h = z.unsqueeze(1).expand(-1, seq_len, -1)
        h = h + self.pos_emb[:, :seq_len]
        h = self.decoder(h, src_key_padding_mask=padding_mask)
        h = self.decoder_norm(h)
        return self.output_proj(h)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor = None):
        """
        x: (B, T, D)
        Returns: (recon (B, T, D), z (B, d_model))
        """
        T = x.shape[1]
        z = self.encode(x, padding_mask)
        recon = self.decode(z, T, padding_mask)
        return recon, z


def reconstruction_loss(recon: torch.Tensor, target: torch.Tensor,
                         padding_mask: torch.Tensor = None,
                         alpha_vel: float = 0.5) -> dict:
    """MSE reconstruction + velocity-MSE. padding_mask: (B,T) True=padded."""
    if padding_mask is not None:
        valid = (~padding_mask).float().unsqueeze(-1)  # (B,T,1)
    else:
        valid = torch.ones_like(target[..., :1])

    err  = (recon - target) ** 2
    mse  = (err * valid).sum() / (valid.sum() * target.shape[-1] + 1e-8)

    # Velocity = first-difference; mask requires both t and t-1 valid
    vel_recon  = recon[:, 1:] - recon[:, :-1]
    vel_target = target[:, 1:] - target[:, :-1]
    if padding_mask is not None:
        vel_valid = (~padding_mask[:, 1:]) & (~padding_mask[:, :-1])
        vel_valid = vel_valid.float().unsqueeze(-1)
    else:
        vel_valid = torch.ones_like(vel_target[..., :1])
    vel_err = (vel_recon - vel_target) ** 2
    vel_mse = (vel_err * vel_valid).sum() / (vel_valid.sum() * target.shape[-1] + 1e-8)

    total = mse + alpha_vel * vel_mse
    return {'total': total, 'mse': mse, 'vel_mse': vel_mse}
