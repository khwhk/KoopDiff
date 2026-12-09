import torch.nn as nn


class MixerBlock(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.time_mixer = nn.Sequential(
            nn.Linear(configs.seq_len, configs.d_model),
            nn.ReLU(),
            nn.Linear(configs.d_model, configs.seq_len),
            nn.Dropout(configs.dropout),
        )
        self.channel_mixer = nn.Sequential(
            nn.Linear(configs.enc_in, configs.d_model),
            nn.ReLU(),
            nn.Linear(configs.d_model, configs.enc_in),
            nn.Dropout(configs.dropout),
        )

    def forward(self, x):
        x = x + self.time_mixer(x.transpose(1, 2)).transpose(1, 2)
        return x + self.channel_mixer(x)


class Model(nn.Module):
    """Alternate temporal and channel mixing before projecting the forecast."""

    def __init__(self, configs):
        super().__init__()
        self.mixer = nn.Sequential(*(MixerBlock(configs) for _ in range(configs.e_layers)))
        self.projection = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        features = self.mixer(x_enc).transpose(1, 2)
        return self.projection(features).transpose(1, 2)
