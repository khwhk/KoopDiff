import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from utils.tools import adjust_learning_rate, EarlyStopping
from utils.metrics import metric
from utils.prob_metrics import CRPS, QICE, calc_quantile_CRPS, calc_quantile_CRPS_sum
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt

from exp.exp_basic import Exp_Basic
from layers.diffusion_module import KoopDiff_Diffusion
from models.KoopDiff import Model as Phase1Model 
from data_provider.data_factory import data_provider
from utils.logger import setup_logger
from torch.cuda.amp import autocast, GradScaler
torch.backends.cudnn.benchmark = True

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

class LatentDataset(Dataset):
    def __init__(self, latent_dir, flag):
        self.z_pred_np = np.load(os.path.join(latent_dir, f'{flag}_condition.npy'), mmap_mode='r')
        self.z_future_np = np.load(os.path.join(latent_dir, f'{flag}_target.npy'), mmap_mode='r')
        
        if len(self.z_pred_np.shape) == 4:
            self.b_len = self.z_pred_np.shape[0]
            self.c_len = self.z_pred_np.shape[1]
            self.total_samples = self.b_len * self.c_len
            self.is_4d = True
        else:
            self.total_samples = self.z_pred_np.shape[0]
            self.is_4d = False
        
    def __len__(self):
        return self.total_samples
        
    def __getitem__(self, idx):
        if self.is_4d:
            b_idx = idx // self.c_len
            c_idx = idx % self.c_len
            pred = torch.from_numpy(self.z_pred_np[b_idx, c_idx].copy()).float()
            future = torch.from_numpy(self.z_future_np[b_idx, c_idx].copy()).float()
        else:
            pred = torch.from_numpy(self.z_pred_np[idx].copy()).float()
            future = torch.from_numpy(self.z_future_np[idx].copy()).float()

        return future, pred

class Exp_Diffusion(Exp_Basic):
    def __init__(self, args):
        super(Exp_Diffusion, self).__init__(args)
        self.n_samples_inference = 100

    def _build_model(self):
        scale_mode = getattr(self.args, 'scale_mode', 'global')
        use_simple_scaling = getattr(self.args, 'use_simple_scaling', True)
        stats_warmup_batches = getattr(self.args, 'stats_warmup_batches', 50)
        diffusion = KoopDiff_Diffusion(d_model=self.args.d_model,
                                   scale_mode=scale_mode,
                                   use_simple_scaling=use_simple_scaling,
                                   stats_warmup_batches=stats_warmup_batches,
                                   tau=self.args.tau).float()
        return diffusion.to(self.device)
    
    def _precompute_stats(self, train_loader):
        
        if getattr(self.model, 'use_simple_scaling', True):
            self.logger.info("[Precompute] Simple scaling mode, skipping statistics precomputation")
            return
        self.logger.info(f"[Precompute] Target: {self.model.stats_warmup_batches} batches")
        
        self.model.train()
        n_batches = 0
        
        with torch.no_grad():
            for batch_z_future, batch_z_pred in train_loader:
                batch_z_future = batch_z_future.to(self.device)
                batch_z_pred = batch_z_pred.to(self.device)
                
                _ = self.model(batch_z_future, batch_z_pred)
                n_batches += 1
                
                if self.model.stats_computed:
                    self.logger.info(f"[Precompute] Success after {n_batches} batches")
                    return
            
            if not self.model.stats_computed:
                collected = self.model._batch_count.item()
                if collected > 0:
                    self.logger.warning(f"[Precompute] Data exhausted ({n_batches} batches, {collected} effective). Forcing finalize...")
                    self.model._finalize_stats()
                    self.logger.info(f"[Precompute] Forced success with {collected} batches")
                else:
                    self.logger.error("[Precompute] No data collected!")
                    raise RuntimeError("Cannot compute statistics: no training data")
        
        if not self.model.stats_computed:
            raise RuntimeError("Failed to compute statistics after precompute")

    def _get_latent_data(self, flag, setting):
        latent_dir = os.path.join('./latent_dataset/', self.args.koopdiff_setting)

        dataset = LatentDataset(latent_dir, flag)
        
        batch_size = self.args.batch_size * self.args.enc_in
        loader = DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=(flag == 'train'), 
            num_workers=self.args.num_workers, 
            pin_memory=True 
        )
        return dataset, loader
    
    def _fast_eval(self, raw_loader, phase1_model):
        self.model.eval()
        is_simple = getattr(self.model, 'use_simple_scaling', not hasattr(self.model, 'stats_computed'))
        if is_simple and self.model.scale_factor == 0:
            raise RuntimeError("scale_factor not initialized in simple mode!")
        preds_mean_all, preds_samples_all, trues_all = [], [], []
        preds_native_all = []

        eval_samples = 20 
        chunk_size = 512 
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(raw_loader):
                batch_x, batch_y = batch_x.float().to(self.device), batch_y.float().to(self.device)
                
                means = batch_x.mean(1, keepdim=True).detach()
                x_enc_norm = batch_x - means
                stdev = torch.sqrt(torch.var(x_enc_norm, dim=1, keepdim=True, unbiased=False) + 1e-5)
                x_enc_norm /= stdev
                
                
                z_hist = phase1_model.encode_manifold(x_enc_norm, phase1_model.encoder_hist)
                B, C, P_hist, d_model = z_hist.shape
                z_hist_flat = z_hist.reshape(B * C, P_hist, d_model)
                _, z_pred_flat = phase1_model.koopman_transition(z_hist_flat, pred_len=phase1_model.P_pred)
                
                z_gen_flat_list = []
                for start_idx in range(0, z_pred_flat.size(0), chunk_size):
                    end_idx = min(start_idx + chunk_size, z_pred_flat.size(0))
                    chunk = z_pred_flat[start_idx:end_idx]
                    
                    
                    chunk_gen = self.model.sample(chunk, n_samples=eval_samples)
                    z_gen_flat_list.append(chunk_gen)
                
                z_gen_flat = torch.cat(z_gen_flat_list, dim=0) 
                
                
                z_gen = z_gen_flat.view(B, C, eval_samples, phase1_model.P_pred, d_model)
                z_gen = z_gen.permute(0, 2, 1, 3, 4).reshape(B * eval_samples, C, -1)
                
                x_pred_norm_t = phase1_model.decoder_projection(z_gen)
                x_pred_norm = x_pred_norm_t.transpose(1, 2).view(B, eval_samples, self.args.pred_len, C)
                
                final_samples = x_pred_norm * stdev.unsqueeze(1) + means.unsqueeze(1)
                
                f_dim = -1 if self.args.features == 'MS' else 0
                real_y = batch_y[:, -self.args.pred_len:, f_dim:]
                
                preds_samples_all.append(final_samples.cpu().numpy())
                preds_mean_all.append(final_samples.cpu().numpy().mean(axis=1))
                trues_all.append(real_y.cpu().numpy())
                
                if i >= 1: 
                    break 

        preds_mean_all = np.concatenate(preds_mean_all, axis=0)       
        preds_samples_all = np.concatenate(preds_samples_all, axis=0) 

        trues_all = np.concatenate(trues_all, axis=0)                 
        
        mae, mse, _, _, _ = metric(preds_mean_all, trues_all)
  
        crps_score = CRPS(preds_samples_all, trues_all)
        qice_score = QICE(preds_samples_all, trues_all, num_quantiles=10)
        
        return mse, mae, crps_score, qice_score

    def train(self, setting):
        train_data, train_loader = self._get_latent_data('train', setting)
        vali_data, vali_loader = self._get_latent_data('val', setting)

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        self.logger = setup_logger(os.path.join(path, 'phase2_diffusion.log'))
        self.logger.info(f"🚀 [Phase 2] Start Diffusion Training: {setting}")

        self._precompute_stats(train_loader)

        raw_vali_data, raw_vali_loader = data_provider(self.args, flag='val')
        phase1_model = Phase1Model(self.args).float().to(self.device)
        phase1_model.load_state_dict(torch.load(os.path.join(self.args.checkpoints, self.args.koopdiff_setting, 'checkpoint.pth')))
        phase1_model.eval()
        
        

        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        
        for epoch in range(self.args.train_epochs):
            self.model.train()
            train_loss = []
            epoch_time = time.time()
            
            for i, (batch_z_future, batch_z_pred) in enumerate(train_loader):
                model_optim.zero_grad()
                batch_z_future = batch_z_future.to(self.device)
                batch_z_pred = batch_z_pred.to(self.device)
                
                loss = self.model(batch_z_future, batch_z_pred)
                train_loss.append(loss.item())
                
                loss.backward()
                model_optim.step()
                
                if (i + 1) % 100 == 0:
                    self.logger.info(f"\tIt: {i+1}, Epoch: {epoch+1} | Diff Loss: {loss.item():.7f}")

            train_loss = np.average(train_loss)
            
            self.model.eval()
            vali_loss = []
            with torch.no_grad():
                for batch_z_future, batch_z_pred in vali_loader:
                    loss = self.model(batch_z_future.to(self.device), batch_z_pred.to(self.device))
                    vali_loss.append(loss.item())
            vali_loss = np.average(vali_loss)

            g_mse, g_mae, crps, qice = self._fast_eval(raw_vali_loader, phase1_model)
            
            self.logger.info(f"Epoch: {epoch+1} | Train Loss: {train_loss:.5f} | Vali Loss: {vali_loss:.5f} | Validation CRPS (up to 2 batches): {crps:.5f}")
            self.logger.info(f"    --> Time: {time.time()-epoch_time:.2f}s")

            early_stopping(crps, self.model, path)
            if early_stopping.early_stop:
                self.logger.info("Early stopping Triggered based on CRPS!")
                break
            
            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_path = os.path.join(path, 'checkpoint.pth')
        self.model.load_state_dict(torch.load(best_path, map_location=self.device))

        return self.model

    def test(self, setting):

        path = os.path.join(self.args.checkpoints, setting)
        self.logger = setup_logger(os.path.join(path, 'phase2_diffusion.log'))
        
        self.logger.info(f">>>>> Start Inference (Generating {self.n_samples_inference} samples) >>>>>")

        self.model.load_state_dict(torch.load(os.path.join(self.args.checkpoints, setting, 'checkpoint.pth')))
        self.model.eval()


        if hasattr(self.model, 'stats_computed'):
            if not self.model.stats_computed:
                self.logger.error(f"[ERROR] Model statistics not computed!")
                raise RuntimeError("Cannot run inference: model statistics not initialized")
            else:
                self.logger.info(f"[Stats Check] OK: scale_factor range [{self.model.scale_factor.min():.2f}, {self.model.scale_factor.max():.2f}], "
                            f"mean_factor abs mean {self.model.mean_factor.abs().mean():.4f}")
        else:
            if self.model.scale_factor == 0:
                self.logger.error("[ERROR] scale_factor not initialized!")
                raise RuntimeError("Cannot run inference: scale_factor not initialized")
            else:
                self.logger.info(f"[Stats Check] OK: scale_factor = {self.model.scale_factor.item():.4f}")
        
        phase1_model = Phase1Model(self.args).float().to(self.device)
        phase1_model.load_state_dict(torch.load(os.path.join(self.args.checkpoints, self.args.koopdiff_setting, 'checkpoint.pth')))
        phase1_model.eval()

        phase1_params = count_parameters(phase1_model)
        phase2_params = count_parameters(self.model)
        total_params = phase1_params + phase2_params

        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        inference_times = [] 

        saved_history = []

        test_data, test_loader = data_provider(self.args, flag='test')
        
        preds_mean_all, preds_samples_all, trues_all = [], [], []
        preds_native_all = []
        chunk_size = 128 

        total_crps = 0.0
        total_qice = 0.0
        total_crps_sum = 0.0 
        total_samples_count = 0
        global_valid_counts = np.zeros(10)  
        global_total_elements = 0
        saved_samples = [] 
        self.logger.info(f">>>>> Start Inference (Generating {self.n_samples_inference} samples) >>>>>")
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):

                batch_x, batch_y = batch_x.float().to(self.device), batch_y.float().to(self.device)

                if len(saved_history) * self.args.batch_size < 250:
                    saved_history.append(batch_x.cpu().numpy()) 

                torch.cuda.synchronize()
                starter.record()
                
                means = batch_x.mean(1, keepdim=True).detach()
                x_enc_norm = batch_x - means
                stdev = torch.sqrt(torch.var(x_enc_norm, dim=1, keepdim=True, unbiased=False) + 1e-5)
                x_enc_norm /= stdev

                z_hist = phase1_model.encode_manifold(x_enc_norm, phase1_model.encoder_hist)
                B, C, P_hist, d_model = z_hist.shape
                z_hist_flat = z_hist.reshape(B * C, P_hist, d_model)
                _, z_pred_flat = phase1_model.koopman_transition(z_hist_flat, pred_len=phase1_model.P_pred)
                P_pred = phase1_model.P_pred
                    
                z_pred_native = z_pred_flat.reshape(B, C, -1) # [B, C, P_pred * d_model]
                x_native_norm_t = phase1_model.decoder_projection(z_pred_native)
                x_native_norm = x_native_norm_t.transpose(1, 2) # [B, pred_len, C]
                final_native_pred = x_native_norm * stdev + means
                
                z_gen_flat_list = []
                for start_idx in range(0, z_pred_flat.size(0), chunk_size):
                    end_idx = min(start_idx + chunk_size, z_pred_flat.size(0))
                    chunk = z_pred_flat[start_idx:end_idx]
                    
                    chunk_gen = self.model.sample(chunk, n_samples=self.n_samples_inference)
                    z_gen_flat_list.append(chunk_gen.cpu())


                z_gen_flat = torch.cat(z_gen_flat_list, dim=0)
                

                z_gen = z_gen_flat.view(B, C, self.n_samples_inference, P_pred, d_model)
                z_gen = z_gen.permute(0, 2, 1, 3, 4).reshape(B * self.n_samples_inference, C, -1)
                

                x_pred_norm_list = []
                decoder_chunk = 512 
                for start_idx in range(0, z_gen.size(0), decoder_chunk):
                    end_idx = min(start_idx + decoder_chunk, z_gen.size(0))
                    chunk_z = z_gen[start_idx:end_idx].to(self.device)
                    chunk_pred = phase1_model.decoder_projection(chunk_z)
                    x_pred_norm_list.append(chunk_pred.cpu())
                
                x_pred_norm_t = torch.cat(x_pred_norm_list, dim=0)
                x_pred_norm = x_pred_norm_t.transpose(1, 2).view(B, self.n_samples_inference, self.args.pred_len, C)
                
                final_samples = x_pred_norm * stdev.cpu().unsqueeze(1) + means.cpu().unsqueeze(1)


                ender.record()
                torch.cuda.synchronize() 

  
                curr_time_ms = starter.elapsed_time(ender)
                

                if i >= 3: 
                    inference_times.append(curr_time_ms)
                
                f_dim = -1 if self.args.features == 'MS' else 0
                real_y = batch_y[:, -self.args.pred_len:, f_dim:]
                

                final_samples_np = final_samples.cpu().numpy()
                real_y_np = real_y.cpu().numpy()

                
                batch_crps = CRPS(final_samples_np, real_y_np)

                actual_batch_size = batch_x.size(0)
                total_crps += batch_crps * actual_batch_size
                total_samples_count += actual_batch_size

                batch_crps_sum = calc_quantile_CRPS_sum(final_samples_np, real_y_np)
                total_crps_sum += batch_crps_sum * actual_batch_size

                batch_counts, batch_elements = QICE(final_samples_np, real_y_np, num_quantiles=10, return_counts=True)
                global_valid_counts += batch_counts
                global_total_elements += batch_elements

                preds_mean_all.append(final_samples_np.mean(axis=1))
                trues_all.append(real_y_np)
                preds_native_all.append(final_native_pred.cpu().numpy())

  
                if len(saved_samples) * self.args.batch_size < 250:
                    saved_samples.append(final_samples_np)

                if (i+1) % 50 == 0:
                    self.logger.info(f"\tInference Iter: {i+1} / {len(test_loader)}")
   
        preds_mean_all = np.concatenate(preds_mean_all, axis=0)       
        preds_native_all = np.concatenate(preds_native_all, axis=0)
        trues_all = np.concatenate(trues_all, axis=0)

        crps_score = total_crps / total_samples_count
        crps_sum_score = total_crps_sum / total_samples_count


        empirical_coverage = global_valid_counts.astype(float) / global_total_elements
        expected_coverage = 1.0 / 10.0
        qice_score = np.mean(np.abs(empirical_coverage - expected_coverage))
        
        mae_n, mse_n, _, _, _ = metric(preds_native_all, trues_all)
        
        mae_d, mse_d, rmse_d, mape_d, mspe_d = metric(preds_mean_all, trues_all)
        
        self.logger.info(f"=== Model Parameters ===")
        self.logger.info(f"Phase 1 (Koopa AE): {phase1_params / 1e6:.2f}M")
        self.logger.info(f"Phase 2 (Diffusion): {phase2_params / 1e6:.2f}M")
        self.logger.info(f"Total Trainable Params: {total_params / 1e6:.2f}M")
        self.logger.info(f"========================")

        avg_inference_time_ms = np.mean(inference_times)
        self.logger.info(f"======================================================")
        self.logger.info(f"[Efficiency] Average Inference Time per Batch: {avg_inference_time_ms:.2f} ms")
        self.logger.info(f"(Batch Size: {self.args.batch_size}, Samples N: {self.n_samples_inference}, Horizon H: {self.args.pred_len})")
        self.logger.info(f"======================================================")
        
        self.logger.info(f'\n======================================================')
        self.logger.info(f' KoopDiff Final Evaluation (Samples N={self.n_samples_inference})')
        self.logger.info(f' MSE: {mse_d:.4f}, MAE: {mae_d:.4f}')
        self.logger.info(f' ----------------------------------------------------')
        self.logger.info(f' [Prob]  CRPS: {crps_score:.4f}')
        self.logger.info(f' [Prob]  QICE: {qice_score * 100:.4f}')
        self.logger.info(f'======================================================\n')
        
        folder_path = './results/' + setting + '/'
        if not os.path.exists(folder_path): os.makedirs(folder_path)

        saved_samples_np = np.concatenate(saved_samples, axis=0)

        saved_history_np = np.concatenate(saved_history, axis=0)
        np.save(folder_path + 'input_history.npy', saved_history_np[:500]) 

        np.save(folder_path + 'pred_samples.npy', saved_samples_np[:500])
        np.save(folder_path + 'native_point_pred.npy', preds_native_all[:100])
        np.save(folder_path + 'true_target.npy', trues_all[:500])
        
        return self.model
