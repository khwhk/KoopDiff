import torch.nn as nn


class Model(nn.Module):
    """Linear forecasting around the last observed value."""

    def __init__(self, configs):
        super().__init__()
        self.projection = nn.Linear(configs.seq_len, configs.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        last = x_enc[:, -1:, :].detach()
        centered = (x_enc - last).transpose(1, 2)
        return self.projection(centered).transpose(1, 2) + last
