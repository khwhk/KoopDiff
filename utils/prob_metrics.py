import numpy as np
import properscoring as ps

def CRPS(pred_samples, true_target, chunk_size=32):

    total_samples = pred_samples.shape[0]
    crps_values_list = []
    

    N = pred_samples.shape[1]
    
    weights = np.arange(N) * 2.0 - N + 1.0
    weights = weights.reshape(1, N, 1, 1) 
    
    for i in range(0, total_samples, chunk_size):
        end_idx = min(i + chunk_size, total_samples)
        chunk_pred = pred_samples[i:end_idx]
        chunk_true = true_target[i:end_idx]   
        

        chunk_true_expanded = np.expand_dims(chunk_true, axis=1) 
        mae_term = np.mean(np.abs(chunk_pred - chunk_true_expanded), axis=1) 

        sorted_samples = np.sort(chunk_pred, axis=1)
        pairwise_term = np.sum(sorted_samples * weights, axis=1) / (N * N)
        
        chunk_crps = mae_term - pairwise_term
        crps_values_list.append(chunk_crps)
        
    all_crps_values = np.concatenate(crps_values_list, axis=0)
    final_crps = np.mean(all_crps_values)
    
    return final_crps

def quantile_loss(target, forecast, q: float) -> float:

    return 2 * np.sum(
        np.abs((forecast - target) * ((target <= forecast) * 1.0 - q))
    )

def calc_quantile_CRPS(pred_samples, true_target):
   
    quantiles = np.arange(0.05, 1.0, 0.05)
    

    denom = np.sum(np.abs(true_target))
    

    if denom == 0:
        return 0.0

    CRPS = 0
    for q in quantiles:

        q_pred = np.quantile(pred_samples, q, axis=1)
        

        q_loss = quantile_loss(true_target, q_pred, q)
        

        CRPS += q_loss / denom
        
    return CRPS / len(quantiles)


def calc_quantile_CRPS_sum(pred_samples, true_target):
    
    target_sum = true_target.sum(axis=-1)   
    pred_sum = pred_samples.sum(axis=-1)    

    quantiles = np.arange(0.05, 1.0, 0.05)
    

    denom = np.sum(np.abs(target_sum))
    
    if denom == 0:
        return 0.0

    CRPS_sum = 0
    for q in quantiles:

        q_pred = np.quantile(pred_sum, q, axis=1)
        

        q_loss = quantile_loss(target_sum, q_pred, q)
        
        CRPS_sum += q_loss / denom
        
    return CRPS_sum / len(quantiles)


def QICE(pred_samples, true_target, num_quantiles=10, return_counts=False):
    
    preds_transposed = np.transpose(pred_samples, (0, 2, 3, 1))
    N_samples = pred_samples.shape[1]
    preds_np = preds_transposed.reshape(-1, N_samples) 
    
    targets_np = true_target.reshape(-1) 
    targets_np_row = targets_np[np.newaxis, :] 
    N_total = targets_np.shape[0]
    

    quantile_list = np.arange(num_quantiles + 1) * (100.0 / num_quantiles)
    

    y_pred_quantiles = np.percentile(preds_np, q=quantile_list, axis=1)
    

    quantile_membership_array = ((targets_np_row - y_pred_quantiles) > 0).astype(int)
    y_true_quantile_membership = quantile_membership_array.sum(axis=0) 
    

    y_true_quantile_bin_count = np.array([
        np.sum(y_true_quantile_membership == v) for v in range(num_quantiles + 2)
    ])
    

    y_true_quantile_bin_count[1] += y_true_quantile_bin_count[0]
    y_true_quantile_bin_count[-2] += y_true_quantile_bin_count[-1]
    valid_bin_counts = y_true_quantile_bin_count[1:-1]
    

    if return_counts:
        return valid_bin_counts, N_total

    

    empirical_coverage = valid_bin_counts.astype(float) / N_total
    assert np.abs(np.sum(empirical_coverage) - 1.0) < 1e-5, "error"
    expected_coverage = 1.0 / num_quantiles
    qice = np.mean(np.abs(empirical_coverage - expected_coverage))
    
    return qice

