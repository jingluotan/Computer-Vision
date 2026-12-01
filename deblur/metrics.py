"""Metrics of the GoPro / HIDE protocol. `psnr_ssim_np` uses exactly the settings of evaluate_baseline.py
(RGB in [0,1], no crop, skimage PSNR, SSIM per channel with a uniform 7x7 window and sample covariance).

Model outputs are quantized to 8-bit (round, clip) before scoring, as if saved to PNG.
"""
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def quantize(t):
    """float CHW/BCHW tensor in ~[0,1] -> uint8 HWC numpy (first item if batched)."""
    if t.dim() == 4:
        t = t[0]
    return (t.clamp(0, 1) * 255.0).round().byte().permute(1, 2, 0).cpu().numpy()


def psnr_ssim_np(pred_u8, gt_u8):
    p = pred_u8.astype(np.float32) / 255.0
    g = gt_u8.astype(np.float32) / 255.0
    psnr = peak_signal_noise_ratio(g, p, data_range=1.0)
    ssim = structural_similarity(g, p, data_range=1.0, channel_axis=-1, win_size=7,
                                 gaussian_weights=False, use_sample_covariance=True)
    return float(psnr), float(ssim)


def psnr_torch(pred, gt):
    """Fast PSNR on 8-bit-quantized prediction (for periodic validation)."""
    p = (pred.clamp(0, 1) * 255.0).round() / 255.0
    mse = (p - gt).pow(2).flatten(1).mean(1)
    return (-10.0 * torch.log10(mse.clamp_min(1e-12))).tolist()
