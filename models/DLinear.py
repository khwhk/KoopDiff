import torch.nn as nn

from layers.Autoformer_EncDec import series_decomp


class Model(nn.Module):
    """DLinear forecaster with projections shared across variables."""

    def __init__(self, configs):
        super().__init__()
        if configs.moving_avg < 1 or configs.moving_avg % 2 == 0:
            raise ValueError('DLinear requires a positive odd --moving_avg window')

        self.decompose = series_decomp(configs.moving_avg)
        self.seasonal = nn.Linear(configs.seq_len, configs.pred_len)
        self.trend = nn.Linear(configs.seq_len, configs.pred_len)
        for projection in (self.seasonal, self.trend):
            nn.init.constant_(projection.weight, 1 / configs.seq_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        seasonal, trend = self.decompose(x_enc)
        forecast = self.seasonal(seasonal.transpose(1, 2)) + self.trend(trend.transpose(1, 2))
        return forecast.transpose(1, 2)
