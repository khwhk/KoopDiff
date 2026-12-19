import argparse
import os
import torch
from exp.exp_Koopdiff_pretrain import Exp_KoopDiff_Pretrain
from exp.exp_diffusion import Exp_Diffusion
import random
import numpy as np

def main():
    parser = argparse.ArgumentParser(description='KoopDiff')
    parser.add_argument('--seed', type=int, default=2023, help='Random seed')
    parser.add_argument('--clamp_min', type=float, default=-5.0, help='Min value for latent clamping')
    parser.add_argument('--clamp_max', type=float, default=5.0, help='Max value for latent clamping')

    parser.add_argument('--is_pretraining', type=int, default=1, help='Whether to run KoopDiff Pre-training')
    parser.add_argument('--is_diffusion', type=int, default=1, help='Whether to run Diffusion')
    parser.add_argument('--des', type=str, default='Exp', help='Experiment description')

    # Basic Config
    parser.add_argument('--task_name', type=str, default='long_term_forecast')
    parser.add_argument('--is_training', type=int, default=1)
    parser.add_argument('--model_id', type=str, default='ETTh1_KoopDiff')
    parser.add_argument('--model', type=str, default='KoopDiff')
    
    # Data Config
    parser.add_argument('--data', type=str, default='ETTh1')
    parser.add_argument('--root_path', type=str, default='./data/ETT/')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv')
    parser.add_argument('--features', type=str, default='M')
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--freq', type=str, default='h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/')

    # Forecasting Config
    parser.add_argument('--seq_len', type=int, default=96)
    parser.add_argument('--label_len', type=int, default=48)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--patch_len', type=int, default=16)
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--padding', type=int, default=8)
    
    # Koopa Specific Config
    parser.add_argument('--seg_len', type=int, default=48)
    parser.add_argument('--dynamic_dim', type=int, default=128, help='Latent dimension')
    parser.add_argument('--enc_in', type=int, default=321)
    parser.add_argument('--dec_in', type=int, default=321)
    parser.add_argument('--c_out', type=int, default=321)
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--d_ff', type=int, default=2048)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--e_layers', type=int, default=2)
    parser.add_argument('--d_layers', type=int, default=1)
    parser.add_argument('--moving_avg', type=int, default=25)
    parser.add_argument('--factor', type=int, default=1)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--embed', type=str, default='timeF')
    parser.add_argument('--activation', type=str, default='gelu')
    parser.add_argument('--use_norm', type=int, default=1)
    parser.add_argument('--inverse', action='store_true', default=False)

    # Optimization
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--itr', type=int, default=1)
    parser.add_argument('--train_epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--learning_rate', type=float, default=0.0005)
    parser.add_argument('--loss', type=str, default='MSE')
    parser.add_argument('--lradj', type=str, default='type1')
    parser.add_argument('--use_amp', action='store_true', default=False)
    parser.add_argument('--use_gpu', type=bool, default=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type')
    parser.add_argument('--use_multi_gpu', action='store_true', default=False)
    parser.add_argument('--devices', type=str, default='0')

    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    

    parser.add_argument('--scale_mode', type=str, default='global', choices=['global', 'channel'], 
                        help='Diffusion latent scaling strategy')
    parser.add_argument('--koopdiff_setting', type=str, default='')
    

    parser.add_argument('--stats_warmup_batches', type=int, default=32,
                        help='Number of batches to collect for computing normalization statistics')
    parser.add_argument('--stats_precompute', action='store_true',
                        help='Precompute statistics before training starts (more stable)')
    
    parser.add_argument('--use_simple_scaling', type=int, default=1)
    
    parser.add_argument('--tau', type=float, default=1.0)

    parser.add_argument('--skip_test', action='store_true', help='Skip final testing during tuning')
    args = parser.parse_args()

    fix_seed = args.seed
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(fix_seed)
    
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False
    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]
        args.device = torch.device(f'cuda:{args.gpu}')
    else:
        args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("\n" + "="*20 + " Phase 1: KoopDiff Pre-training " + "="*20)
    
    if args.koopdiff_setting != '':
        koopdiff_setting = args.koopdiff_setting
        print(f"\n[*] Ablation/Test Mode: Using manually provided koopdiff_setting: \n    {koopdiff_setting}")
    else:
        koopdiff_setting = '{}_{}_sl{}_pl{}_patch{}_stride{}_dmodel{}_dff{}_elayers{}_dlayers{}'.format(
            args.model_id,
            args.data,
            args.seq_len,
            args.pred_len,
            args.patch_len,
            args.stride,
            args.d_model,
            args.d_ff,
            args.e_layers,
            args.d_layers
        )
        args.koopdiff_setting = koopdiff_setting
    
    if args.is_pretraining == 1:
        print("\n" + "="*20 + " Phase 1: KoopDiff Pre-training " + "="*20)
        exp_koopa = Exp_KoopDiff_Pretrain(args)
        
        if args.is_training:
            print(f">>> Train KoopDiff: {koopdiff_setting}")
            exp_koopa.train(koopdiff_setting)
        
        print(f">>> Generate Latents for Diffusion")
        exp_koopa.generate_latents(koopdiff_setting)
        
        torch.cuda.empty_cache()
    else:
        print("\n" + "="*20 + " Skip Phase 1 (KoopDiff Pre-training) " + "="*20)

    torch.cuda.empty_cache()


    if args.is_diffusion == 1:
        print("\n" + "="*20 + " Phase 2: Diffusion Stage " + "="*20)
        args.koopdiff_setting = koopdiff_setting
        diffusion_setting = koopdiff_setting + '_Diffusion'
        
        exp_diff = Exp_Diffusion(args)
        
        if args.is_training:
            print(f">>> Train Diffusion: {diffusion_setting}")
            exp_diff.train(diffusion_setting)
        
        if not args.skip_test:
            print(">>> Test Integrated Model (Probabilistic Inference)")
            exp_diff.test(diffusion_setting)
    else:
        print("\n" + "="*20 + " Skip Phase 2 (Diffusion) " + "="*20)

if __name__ == '__main__':
    main()