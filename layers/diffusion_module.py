import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = np.linspace(0, timesteps, steps)
    alphas_cumprod = np.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return np.clip(betas, 0, 0.999)

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb

class LatentDenoiser(nn.Module):
    def __init__(self, d_model, time_dim=64):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.GELU(),
            nn.Linear(time_dim * 2, time_dim)
        )
        self.conv_in = nn.Conv1d(d_model * 2, d_model, kernel_size=1)
        self.res_block1 = nn.Sequential(nn.Conv1d(d_model, d_model, 3, padding=1), nn.GELU())
        self.res_block2 = nn.Sequential(nn.Conv1d(d_model, d_model, 3, padding=1), nn.GELU())
        self.time_proj1 = nn.Linear(time_dim, d_model)
        self.time_proj2 = nn.Linear(time_dim, d_model)
        self.conv_out = nn.Conv1d(d_model, d_model, kernel_size=1)

        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, R_t, z_pred, time):
        t_emb = self.time_mlp(time)
        x = torch.cat([R_t, z_pred], dim=-1).transpose(1, 2)
        x = self.conv_in(x)
        x = x + self.time_proj1(t_emb).unsqueeze(-1)
        x = self.res_block1(x) + x
        x = x + self.time_proj2(t_emb).unsqueeze(-1)
        x = self.res_block2(x) + x
        out = self.conv_out(x)
        return out.transpose(1, 2)

class KoopDiff_Diffusion(nn.Module):
    def __init__(self, d_model, timesteps=20, clamp_min=-3.0, clamp_max=3.0,
                 use_simple_scaling=True,
                 scale_mode='global',     
                 stats_warmup_batches=50, 
                 tau=1.0):          
        super().__init__()

        self.use_simple_scaling = use_simple_scaling
        self.scale_mode = scale_mode
        self.timesteps = timesteps
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.tau = tau
        
        self.denoiser = LatentDenoiser(d_model=d_model)
        
        if use_simple_scaling:
            self.register_buffer('scale_factor', torch.tensor(0.0))
            self.register_buffer('initialized', torch.tensor(False))
            print(f"[Diffusion] Using SIMPLE scaling mode (original design)")
            
        else:
            self.stats_warmup_batches = stats_warmup_batches
            self.mean_threshold = 0.01
            
            self.register_buffer('mean_factor', torch.zeros(1, 1, d_model))
            self.register_buffer('scale_factor', torch.ones(1, 1, d_model))
            
            self.register_buffer('_stats_computed', torch.tensor(0, dtype=torch.uint8))
            
            self.register_buffer('_acc_sum', torch.zeros(1, 1, d_model), persistent=False)
            self.register_buffer('_acc_sq', torch.zeros(1, 1, d_model), persistent=False)
            self.register_buffer('_acc_count', torch.tensor(0, dtype=torch.long), persistent=False)
            self.register_buffer('_batch_count', torch.tensor(0, dtype=torch.long), persistent=False)
            
            print(f"[Diffusion] Using ADVANCED scaling mode (scale_mode={scale_mode})")

        betas = cosine_beta_schedule(timesteps)
        betas = torch.tensor(betas, dtype=torch.float32)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('betas', betas)
        self.register_buffer('sqrt_recip_alphas', torch.sqrt(1.0 / alphas))
        posterior_variance = betas * (1. - torch.cat([torch.tensor([1.0]), alphas_cumprod[:-1]])) / (1. - alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)

    def extract(self, a, t, x_shape):
        batch_size = t.shape[0]
        out = a.gather(-1, t.to(a.device))
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

    @property
    def stats_computed(self):
        return self._stats_computed.item() == 1

    def _accumulate_stats(self, R_0):
        with torch.no_grad():
            if self.scale_mode == 'channel':
                sum_val = R_0.sum(dim=(0, 1), keepdim=True)
                sq_sum = (R_0 ** 2).sum(dim=(0, 1), keepdim=True)
            else: 
                sum_val = R_0.sum().view(1, 1, 1).expand(1, 1, self.mean_factor.shape[-1])
                sq_sum = (R_0 ** 2).sum().view(1, 1, 1).expand(1, 1, self.mean_factor.shape[-1])
            
            self._acc_sum += sum_val
            self._acc_sq += sq_sum
            self._acc_count += R_0.shape[0] * R_0.shape[1]
            self._batch_count += 1

    def _finalize_stats(self):
        with torch.no_grad():
            mean_val = self._acc_sum / self._acc_count.float()
            mean_sq = self._acc_sq / self._acc_count.float()
            var = mean_sq - mean_val ** 2
            var = torch.clamp(var, min=1e-8)
            std = torch.sqrt(var)
            
            mean_abs_max = mean_val.abs().max().item()
            if mean_abs_max < self.mean_threshold:
                self.mean_factor.fill_(0.0)
            else:
                self.mean_factor.copy_(mean_val)
            
            self.scale_factor.copy_(torch.clamp(1.0 / std, max=50.0))
            self._stats_computed.fill_(1)
            
            self._acc_sum.zero_()
            self._acc_sq.zero_()
            self._acc_count.zero_()

    def forward(self, z_future, z_pred):

        R_0 = z_future - z_pred

        if self.use_simple_scaling:
            if self.training and not self.initialized:
                std = R_0.std().detach()
                calculated_scale = 1.0 / (std + 1e-5)
                self.scale_factor.fill_(torch.clamp(calculated_scale, max=20.0))
                self.initialized.fill_(True)
            

            R_0 = R_0 * self.scale_factor.item()
            

        else:
            if self.training and not self.stats_computed:
                self._accumulate_stats(R_0)
                if self._batch_count.item() >= self.stats_warmup_batches:
                    self._finalize_stats()
            

            if self.stats_computed:
                R_0 = (R_0 - self.mean_factor) * self.scale_factor



        t = torch.randint(0, self.timesteps, (R_0.shape[0],), device=R_0.device).long()
        noise = torch.randn_like(R_0)
        
        sqrt_alpha_bar = self.extract(self.sqrt_alphas_cumprod, t, R_0.shape)
        sqrt_one_minus_alpha_bar = self.extract(self.sqrt_one_minus_alphas_cumprod, t, R_0.shape)
        R_t = sqrt_alpha_bar * R_0 + sqrt_one_minus_alpha_bar * noise
        
        predicted_noise = self.denoiser(R_t, z_pred, t)
        return nn.MSELoss()(predicted_noise, noise)


    @torch.no_grad()
    def sample(self, z_pred, n_samples=1):
        if self.use_simple_scaling:
            if self.scale_factor == 0:
                raise RuntimeError("scale_factor not initialized!")
        else:
            if not self.stats_computed:
                raise RuntimeError("Statistics not computed!")

        B_flat, P, D = z_pred.shape
        device = z_pred.device
        
        z_pred_expanded = z_pred.repeat_interleave(n_samples, dim=0)
        R_t = torch.randn_like(z_pred_expanded)
        
        for i in reversed(range(0, self.timesteps)):
            t = torch.full((B_flat * n_samples,), i, device=device, dtype=torch.long)
            pred_noise = self.denoiser(R_t, z_pred_expanded, t)
            
            betas_t = self.extract(self.betas, t, R_t.shape)
            sqrt_one_minus_alphas_cumprod_t = self.extract(self.sqrt_one_minus_alphas_cumprod, t, R_t.shape)
            sqrt_recip_alphas_t = self.extract(self.sqrt_recip_alphas, t, R_t.shape)
            
            R_mean = sqrt_recip_alphas_t * (R_t - betas_t / sqrt_one_minus_alphas_cumprod_t * pred_noise)
            
            if i > 0:
                posterior_var_t = self.extract(self.posterior_variance, t, R_t.shape)
                R_t = R_mean + self.tau * torch.sqrt(posterior_var_t) * torch.randn_like(R_t)
            else:
                R_t = R_mean
            
            R_t = torch.clamp(R_t, min=self.clamp_min, max=self.clamp_max)


        if self.use_simple_scaling:
            R_t = R_t / (self.scale_factor.item() + 1e-8)
        else:
            R_t = R_t / (self.scale_factor + 1e-8) + self.mean_factor
        

        z_future_gen = R_t + z_pred_expanded
        return z_future_gen.reshape(B_flat, n_samples, P, D)