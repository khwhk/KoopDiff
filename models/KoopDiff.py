import math
import torch
import torch.nn as nn
from data_provider.data_factory import data_provider
from layers.SelfAttention_Family import TwoStageAttentionLayer
from layers.Embed import PatchEmbedding
from einops import rearrange

class KPLayer(nn.Module):
    def __init__(self): 
        super(KPLayer, self).__init__()
        
        self.K = None 

    def one_step_forward(self, z, return_rec=False, return_K=False):
        B, input_len, E = z.shape
        assert input_len > 1, 'snapshots number should be larger than 1'
        x, y = z[:, :-1], z[:, 1:]

        self.K = torch.linalg.lstsq(x, y).solution 

        if torch.isnan(self.K).any():
            print('Encounter K with nan, replace K by identity matrix')
            self.K = torch.eye(self.K.shape[1]).to(self.K.device).unsqueeze(0).repeat(B, 1, 1)

        z_pred = torch.bmm(z[:, -1:], self.K)
        if return_rec:
            z_rec = torch.cat((z[:, :1], torch.bmm(x, self.K)), dim=1)
            return z_rec, z_pred

        return z_pred
    
    def forward(self, z, pred_len=1):
        assert pred_len >= 1, 'prediction length should not be less than 1'
        z_rec, z_pred= self.one_step_forward(z, return_rec=True)
        z_preds = [z_pred]
        for i in range(1, pred_len):
            z_pred = torch.bmm(z_pred, self.K)
            z_preds.append(z_pred)
        z_preds = torch.cat(z_preds, dim=1)
        return z_rec, z_preds


class KPLayerApprox(nn.Module):

    def __init__(self): 
        super(KPLayerApprox, self).__init__()
        
        self.K = None 
        self.K_step = None 

    def forward(self, z, pred_len=1):

        B, input_len, E = z.shape
        assert input_len > 1, 'snapshots number should be larger than 1'
        x, y = z[:, :-1], z[:, 1:]

        x_t = x.transpose(1, 2) 
        
        xxt = torch.bmm(x, x_t)
        
        xxt_f32 = xxt.float()
        
        reg = 1e-2
        L_x = x.shape[1]  
        eye = torch.eye(L_x, device=x.device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1)
        xxt_f32 = xxt_f32 + reg * eye
        

        xxt_inv = torch.linalg.inv(xxt_f32).to(x.dtype)
        
        pseudo_inv_x = torch.bmm(x_t, xxt_inv) 
        self.K = torch.bmm(pseudo_inv_x, y) 

        if torch.isnan(self.K).any():
            self.K = torch.eye(self.K.shape[1]).to(self.K.device).unsqueeze(0).repeat(B, 1, 1)

        z_rec = torch.cat((z[:, :1], torch.bmm(x, self.K)), dim=1) 
        
        if pred_len <= input_len:
            self.K_step = torch.linalg.matrix_power(self.K, pred_len)
            if torch.isnan(self.K_step).any():
                self.K_step = torch.eye(self.K_step.shape[1]).to(self.K_step.device).unsqueeze(0).repeat(B, 1, 1)
            z_pred = torch.bmm(z[:, -pred_len:, :], self.K_step)
        else:
            self.K_step = torch.linalg.matrix_power(self.K, input_len)
            if torch.isnan(self.K_step).any():
                self.K_step = torch.eye(self.K_step.shape[1]).to(self.K_step.device).unsqueeze(0).repeat(B, 1, 1)
            temp_z_pred, all_pred = z, []
            for _ in range(math.ceil(pred_len / input_len)):
                temp_z_pred = torch.bmm(temp_z_pred, self.K_step)
                all_pred.append(temp_z_pred)
            z_pred = torch.cat(all_pred, dim=1)[:, :pred_len, :]

        return z_rec, z_pred

class Model(nn.Module):
    def __init__(self, configs, patch_len=16, stride=8):
        super(Model, self).__init__()


        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        padding = stride

        self.patch_len = getattr(configs, 'patch_len', 24)
        self.stride = getattr(configs, 'stride', 12)
        self.padding = getattr(configs, 'padding', 12)

        self.d_model = getattr(configs, 'd_model', 128)
        self.P_hist = int((self.seq_len + self.padding - self.patch_len) / self.stride + 1)
        self.P_pred = int((self.pred_len + self.padding - self.patch_len) / self.stride + 1)

        self.patch_embed = PatchEmbedding(
            d_model=configs.d_model,
            patch_len=self.patch_len,
            stride=self.stride,
            padding=self.padding,
            dropout=configs.dropout
        )

        self.encoder_hist = TwoStageAttentionLayer(
            configs=configs,
            seg_num=self.P_hist,  
            factor=configs.factor,
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            d_ff=configs.d_ff,
            dropout=configs.dropout
        )
        self.encoder_future = TwoStageAttentionLayer(
            configs=configs,
            seg_num=self.P_pred,  
            factor=configs.factor,
            d_model=configs.d_model,
            n_heads=configs.n_heads,
            d_ff=configs.d_ff,
            dropout=configs.dropout
        )

        self.koopman_transition = KPLayerApprox()

        self.decoder_projection = nn.Linear(self.P_pred * self.d_model, self.pred_len)

    def encode_manifold(self, x, attention_layer):

        x_t = x.transpose(1, 2)

        z, n_vars = self.patch_embed(x_t)

        z = rearrange(z, '(b c) p d -> b c p d', c=n_vars)

        z_manifold = attention_layer(z)
        
        return z_manifold 
    
    def forward(self, x_enc, x_mark_enc, y_enc, x_mark_dec):

        if self.task_name == 'long_term_forecast':
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc_norm = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc_norm, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc_norm /= stdev

            z_hist = self.encode_manifold(x_enc_norm, self.encoder_hist) # [B, C, P_hist, d_model]
            B, C, P_hist, d_model = z_hist.shape

            z_hist_flat = z_hist.reshape(B * C, P_hist, d_model)
            _, z_pred_flat = self.koopman_transition(z_hist_flat, pred_len=self.P_pred)
            z_pred = z_pred_flat.reshape(B, C, self.P_pred, d_model)
    
            if y_enc is not None:
                y_enc_norm = (y_enc - means) / stdev
                
                z_future_enc = self.encode_manifold(y_enc_norm, self.encoder_future) # [B, C, P_pred, d_model]
                
                z_future = z_future_enc


                B_f, C_f, P_pred_f, d_model_f = z_future.shape
                z_future_flat_dec = z_future.reshape(B_f, C_f, -1)     
                
                x_rec_t = self.decoder_projection(z_future_flat_dec)   
                x_rec_norm = x_rec_t.transpose(1, 2)               
                
                x_rec = x_rec_norm * stdev + means

                
                z_pred_flat_dec = z_pred.reshape(B_f, C_f, -1)
                x_pred_t = self.decoder_projection(z_pred_flat_dec)
                x_pred_norm = x_pred_t.transpose(1, 2)
                x_pred = x_pred_norm * stdev + means
                
                return {
                    'x_rec': x_rec,       
                    'x_pred': x_pred,   
                    'z_future': z_future, 
                    'z_pred': z_pred      
                }
            else:
                return z_pred
        return None
