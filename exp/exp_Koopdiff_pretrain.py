from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
from utils.dtw_metric import dtw, accelerated_dtw
from utils.augmentation import run_augmentation, run_augmentation_single
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from utils.logger import setup_logger

warnings.filterwarnings('ignore')

class Exp_KoopDiff_Pretrain(Exp_Long_Term_Forecast):
    def __init__(self, args):
        super(Exp_KoopDiff_Pretrain, self).__init__(args)

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test') 

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)
        
        self.logger = setup_logger(os.path.join(path, 'phase1_pretrain.log'))
        self.logger.info(f"[Phase 1] Start Training: {setting}")

        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        is_traffic = 'traffic' in self.args.data_path.lower() or 'traffic' in self.args.root_path.lower()
        accumulation_steps = 4 if is_traffic else 1

        model_optim = self._select_optimizer()
        criterion = self._select_criterion() 
        criterion_mae = nn.L1Loss()          

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()

            model_optim.zero_grad()
            
            avg_loss_ae = []
            avg_loss_koopman = []
            avg_loss_pred_origin = []
            avg_mae_pred_origin = []
            
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)
                
                f_dim = -1 if self.args.features == 'MS' else 0
                real_y = batch_y[:, -self.args.pred_len:, f_dim:]

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        results = self.model(batch_x, batch_x_mark, real_y, batch_y_mark)
                        x_rec = results['x_rec']
                        z_future = results['z_future']
                        z_pred = results['z_pred']
                        
                        loss_ae = criterion(x_rec, real_y)
                        
                        loss_koopman = criterion(z_pred, z_future.detach())
                        
                        total_loss = 10.0 * loss_ae + 1.0 * loss_koopman
                else:
                    results = self.model(batch_x, batch_x_mark, real_y, batch_y_mark)
                    x_rec = results['x_rec']
                    z_future = results['z_future']
                    x_pred = results['x_pred'] 
                    z_pred = results['z_pred']

                    loss_ae = criterion(x_rec, real_y)
                    loss_pred_origin = criterion(x_pred, real_y) 
                    loss_pred_origin_mae = criterion_mae(x_pred, real_y) 
                  
                    loss_koopman = criterion(z_pred, z_future.detach())
                    total_loss = 10.0 * loss_ae + 2.5 * loss_koopman + 2.5 * loss_pred_origin


                loss = total_loss / accumulation_steps

                train_loss.append(total_loss.item())
                avg_loss_ae.append(loss_ae.item())
                avg_loss_koopman.append(loss_koopman.item())
                avg_loss_pred_origin.append(loss_pred_origin.item()) 
                avg_mae_pred_origin.append(loss_pred_origin_mae.item())

                if (i + 1) % 100 == 0:
                    self.logger.info(
                        "\titers: {0}, epoch: {1} | Total: {2:.7f} | AE_Rec: {3:.7f} | Koopman: {4:.7f} | Pred_MSE: {5:.7f} | Pred_MAE: {6:.7f}".format(
                        i + 1, epoch + 1, total_loss.item(), loss_ae.item(), loss_koopman.item(), loss_pred_origin.item(), loss_pred_origin_mae.item()
                    ))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    self.logger.info('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(total_loss).backward()
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()

                if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_loader):
                    if self.args.use_amp:
                        scaler.step(model_optim)
                        scaler.update()
                        model_optim.zero_grad() 
                    else:
                        model_optim.step()
                        model_optim.zero_grad()

            self.logger.info("Epoch: {} cost time: {:.2f}s".format(epoch + 1, time.time() - epoch_time))
            

            train_loss = np.average(train_loss)
            m_ae = np.average(avg_loss_ae)
            m_koopman = np.average(avg_loss_koopman)
            m_pred_origin = np.average(avg_loss_pred_origin) 
            m_pred_origin_mae = np.average(avg_mae_pred_origin)
            
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            self.logger.info("Epoch: {0}, Steps: {1} | Train Total: {2:.7f} (AE:{3:.5f}, K:{4:.5f}, Pred_MSE:{5:.5f}, Pred_MAE:{6:.5f}) | Vali: {7:.7f} Test: {8:.7f}".format(
                epoch + 1, train_steps, train_loss, m_ae, m_koopman, m_pred_origin, m_pred_origin_mae, vali_loss, test_loss))
            
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                self.logger.info("Early stopping Triggered!")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model


    def vali(self, vali_data, vali_loader, criterion):
        
        total_loss = []
        avg_loss_ae = []
        avg_loss_koopman = []
        avg_loss_pred_origin = []
        avg_loss_pred_mae = [] 
        criterion_mae = nn.L1Loss() 
        
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                f_dim = -1 if self.args.features == 'MS' else 0
                real_y = batch_y[:, -self.args.pred_len:, f_dim:]

                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        results = self.model(batch_x, batch_x_mark, real_y, batch_y_mark)
                else:
                    results = self.model(batch_x, batch_x_mark, real_y, batch_y_mark)

                x_rec = results['x_rec']
                z_future = results['z_future']
                z_pred = results['z_pred']
                x_pred = results['x_pred'] 
                loss_ae = criterion(x_rec, real_y)

                loss_pred_origin = criterion(x_pred, real_y) 
                loss_mae = criterion_mae(x_pred, real_y)

               
                loss_koopman = criterion(z_pred, z_future.detach())
                loss = 10.0 * loss_ae + 2.5 * loss_koopman + 2.5 * loss_pred_origin

                total_loss.append(loss.item())
                avg_loss_ae.append(loss_ae.item())
                avg_loss_koopman.append(loss_koopman.item())
                avg_loss_pred_origin.append(loss_pred_origin.item()) 
                avg_loss_pred_mae.append(loss_mae.item())

        total_loss = np.average(total_loss)
        avg_loss_ae = np.average(avg_loss_ae)
        avg_loss_koopman = np.average(avg_loss_koopman)
        avg_loss_pred_origin = np.average(avg_loss_pred_origin)
        avg_loss_pred_mae = np.average(avg_loss_pred_mae)
        self.model.train()
        
        self.logger.info(f"\tVali Results -> Total: {total_loss:.5f} | AE_Rec: {avg_loss_ae:.5f} | Koopman: {avg_loss_koopman:.5f} | Pred_MSE: {avg_loss_pred_origin:.5f} | Pred_MAE: {avg_loss_pred_mae:.5f}")
        return total_loss


    def generate_latents(self, setting):
        
        path = os.path.join(self.args.checkpoints, setting)
        self.logger = setup_logger(os.path.join(path, 'phase1_pretrain.log'))
        self.logger.info('>>>>>>> Start Generating Latents for Diffusion >>>>>>>')

        best_model_path = path + '/' + 'checkpoint.pth'
        if os.path.exists(best_model_path):
            self.model.load_state_dict(torch.load(best_model_path))
            print(f"Loaded best Phase 1 model from {best_model_path}")
        else:
            print("Checkpoint not found! Using current model weights.")

        self.model.eval()
        
        save_root = './latent_dataset/' + setting + '/'
        if not os.path.exists(save_root):
            os.makedirs(save_root)
        
        for flag in ['train', 'val', 'test']:
            self.logger.info(f"Processing {flag} dataset...")
            
            dataset, loader = data_provider(self.args, flag) 
            
            collect_z_pred = []
            collect_z_future = []
            
            with torch.no_grad():
                for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(loader):
                    batch_x = batch_x.float().to(self.device)
                    batch_y = batch_y.float().to(self.device)
                    batch_x_mark = batch_x_mark.float().to(self.device)
                    batch_y_mark = batch_y_mark.float().to(self.device)
                    
                    f_dim = -1 if self.args.features == 'MS' else 0
                    real_y = batch_y[:, -self.args.pred_len:, f_dim:]

                    if self.args.use_amp:
                        with torch.cuda.amp.autocast():
                            results = self.model(batch_x, batch_x_mark, real_y, batch_y_mark)
                    else:
                        results = self.model(batch_x, batch_x_mark, real_y, batch_y_mark)

                    z_pred = results['z_pred']     # [B, C, P_pred, d_model]
                    z_future = results['z_future'] # [B, C, P_pred, d_model]
                    
                    collect_z_pred.append(z_pred.cpu().numpy())
                    collect_z_future.append(z_future.cpu().numpy())

            final_z_pred = np.concatenate(collect_z_pred, axis=0)
            final_z_future = np.concatenate(collect_z_future, axis=0)
            
            self.logger.info(f"  Saved {flag} shape: Pred={final_z_pred.shape}, Target={final_z_future.shape}")
            
            np.save(os.path.join(save_root, f'{flag}_condition.npy'), final_z_pred)
            np.save(os.path.join(save_root, f'{flag}_target.npy'), final_z_future)

        self.logger.info(f"All KoopDiff latents saved to {save_root}")
        return

    def extract_phase1_x_pred(self, setting):
        
        path = os.path.join(self.args.checkpoints, setting)
        best_model_path = path + '/' + 'checkpoint.pth'
        if os.path.exists(best_model_path):
            self.model.load_state_dict(torch.load(best_model_path))
            print(f"Loaded Phase 1 model from {best_model_path}")
        else:
            print("Checkpoint not found! Extraction failed.")
            return

        self.model.eval()
        

        _, test_loader = self._get_data(flag='test')
        
        collect_x_pred = []
        
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                f_dim = -1 if self.args.features == 'MS' else 0
                real_y = batch_y[:, -self.args.pred_len:, f_dim:]


                if self.args.use_amp:
                    with torch.cuda.amp.autocast():
                        results = self.model(batch_x, batch_x_mark, real_y, batch_y_mark)
                else:
                    results = self.model(batch_x, batch_x_mark, real_y, batch_y_mark)

                x_pred = results['x_pred'] 
                collect_x_pred.append(x_pred.cpu().numpy())

        final_x_pred = np.concatenate(collect_x_pred, axis=0)
        
        save_root = './results/' + setting + '/'
        if not os.path.exists(save_root):
            os.makedirs(save_root)
            
        save_path = os.path.join(save_root, 'phase1_x_pred.npy')
        np.save(save_path, final_x_pred)
        print(f"KoopDiff Phase 1 Prior saved to: {save_path}")
        print(f"[*] Shape: {final_x_pred.shape}")