import torch.nn as nn

from layers.Embed import PatchEmbedding
from layers.SelfAttention_Family import AttentionLayer, FullAttention
from layers.Transformer_EncDec import Encoder, EncoderLayer


class Model(nn.Module):
    """Forecast each variable with a shared Transformer over temporal patches."""

    def __init__(self, configs):
        super().__init__()
        patch_len = configs.patch_len
        if not 2 <= patch_len <= configs.seq_len:
            raise ValueError('PatchTST requires 2 <= --patch_len <= --seq_len')

        stride = patch_len // 2
        num_patches = (configs.seq_len + stride - patch_len) // stride + 1
        self.use_norm = configs.use_norm
        self.embedding = PatchEmbedding(configs.d_model, patch_len, stride, stride, configs.dropout)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(mask_flag=False, attention_dropout=configs.dropout),
                        configs.d_model,
                        configs.n_heads,
                    ),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                )
                for _ in range(configs.e_layers)
            ],
            norm_layer=nn.LayerNorm(configs.d_model),
        )
        self.head = nn.Sequential(
            nn.Linear(num_patches * configs.d_model, configs.pred_len),
            nn.Dropout(configs.dropout),
        )

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            mean = x_enc.mean(dim=1, keepdim=True).detach()
            centered = x_enc - mean
            scale = (centered.var(dim=1, keepdim=True, unbiased=False) + 1e-5).sqrt()
            x_enc = centered / scale

        patches, num_variables = self.embedding(x_enc.transpose(1, 2))
        encoded, _ = self.encoder(patches)
        features = encoded.transpose(1, 2).reshape(x_enc.size(0), num_variables, -1)
        forecast = self.head(features).transpose(1, 2)

        if self.use_norm:
            forecast = forecast * scale + mean
        return forecast
