import torch.nn as nn

from layers.Embed import DataEmbedding_inverted
from layers.SelfAttention_Family import AttentionLayer, FullAttention
from layers.Transformer_EncDec import Encoder, EncoderLayer


class Model(nn.Module):
    """iTransformer forecaster that applies attention across variables."""

    def __init__(self, configs):
        super().__init__()
        self.use_norm = configs.use_norm
        self.embedding = DataEmbedding_inverted(
            configs.seq_len, configs.d_model, dropout=configs.dropout
        )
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
        self.projection = nn.Linear(configs.d_model, configs.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            mean = x_enc.mean(dim=1, keepdim=True).detach()
            centered = x_enc - mean
            scale = (centered.var(dim=1, keepdim=True, unbiased=False) + 1e-5).sqrt()
            x_enc = centered / scale

        num_variables = x_enc.size(-1)
        tokens = self.embedding(x_enc, x_mark_enc)
        encoded, _ = self.encoder(tokens)
        forecast = self.projection(encoded[:, :num_variables]).transpose(1, 2)

        if self.use_norm:
            forecast = forecast * scale + mean
        return forecast
