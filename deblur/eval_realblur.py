"""RealBlur evaluation protocol (and the Gaussian-window "MATLAB-style" SSIM used for all datasets).

The RealBlur ground truth is not pixel-aligned with the blurry input (two-camera rig), so the standard protocol
(Rim et al., ECCV 2020; evaluate_RealBlur.py of MPRNet / Restormer / NAFNet, based on the Koehler et al. code)
first aligns the prediction to the GT and then scores only the valid (overlapping) region:

  1. global intensity scale  zs = <x, z> / <z, z> * z            (x = GT, z = prediction, float32 in [0,1])
  2. cv2.findTransformECC(gray(x), gray(zs), MOTION_HOMOGRAPHY, 100 iterations, eps 0, gaussFiltSize 5)
  3. warp zs (INTER_CUBIC, BORDER_REFLECT) and an all-ones mask (INTER_NEAREST, border 0) with WARP_INVERSE_MAP;
     zr = warped * mask, xr = x * mask
  4. PSNR = 10 log10(1 / (sum (xr - zr)^2 / sum mask))           (sum over pixels and channels)
  5. SSIM: skimage Gaussian-window SSIM map (sigma 1.5, population covariance, data_range 1) * mask, cropped by
     the 5-px window radius, per-channel masked mean, averaged over channels.

`image_align`, `compute_psnr` and `compute_ssim` below are the reference functions of
https://github.com/swz30/Restormer/blob/main/Motion_Deblurring/evaluate_realblur.py (identical to MPRNet's
Deblurring/evaluate_RealBlur.py), kept line-for-line; the only changes are `channel_axis=-1` instead of the
removed `multichannel=True` (same computation in current skimage) and an identity-warp fallback when ECC fails
to converge (cv2.error), which is reported in the per-image output (`ecc_ok`) instead of crashing the run.
"""
import numpy as np
from skimage.metrics import structural_similarity

try:
    import cv2
except ImportError as e:  # pragma: no cover
    raise ImportError("RealBlur evaluation needs OpenCV: pip install opencv-python-headless") from e


def ssim_matlab_np(pred_u8, gt_u8):
    """MATLAB-style SSIM (Wang et al. 2004 defaults): Gaussian 11x11 window, sigma 1.5, population covariance,
    data_range 1, RGB in [0,1] per channel and averaged, no alignment. Reported next to the repo SSIM (7x7
    uniform window, sample covariance) for comparison with papers that use the MATLAB / Gaussian variant."""
    p = pred_u8.astype(np.float32) / 255.0
    g = gt_u8.astype(np.float32) / 255.0
    return float(structural_similarity(g, p, data_range=1.0, channel_axis=-1, gaussian_weights=True, sigma=1.5,
                                       use_sample_covariance=False))


def image_align(deblurred, gt):
    """Reference alignment. deblurred, gt: float32 HWC RGB in [0,1].
    Returns (aligned prediction * mask, gt * mask, mask, 3x3 warp, ecc_ok, ecc_cc)."""
    # this function is based on kohler evaluation code
    z = deblurred
    c = np.ones_like(z)  # noqa: F841  (unused, as in the reference)
    x = gt

    zs = (np.sum(x * z) / np.sum(z * z)) * z  # simple intensity matching

    warp_mode = cv2.MOTION_HOMOGRAPHY
    warp_matrix = np.eye(3, 3, dtype=np.float32)

    # Specify the number of iterations.
    number_of_iterations = 100

    termination_eps = 0

    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                number_of_iterations, termination_eps)

    # Run the ECC algorithm. The results are stored in warp_matrix.
    try:
        (cc, warp_matrix) = cv2.findTransformECC(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY), cv2.cvtColor(zs, cv2.COLOR_RGB2GRAY),
                                                 warp_matrix, warp_mode, criteria, inputMask=None, gaussFiltSize=5)
        ok = True
    except cv2.error:  # ECC did not converge (e.g. flat / degenerate prediction): fall back to no warp
        cc, warp_matrix, ok = float("nan"), np.eye(3, 3, dtype=np.float32), False

    target_shape = x.shape
    shift = warp_matrix

    zr = cv2.warpPerspective(
        zs,
        warp_matrix,
        (target_shape[1], target_shape[0]),
        flags=cv2.INTER_CUBIC + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT)

    cr = cv2.warpPerspective(
        np.ones_like(zs, dtype='float32'),
        warp_matrix,
        (target_shape[1], target_shape[0]),
        flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0)

    zr = zr * cr
    xr = x * cr

    return zr, xr, cr, shift, ok, float(cc)


def compute_psnr(image_true, image_test, image_mask, data_range=None):
    # this function is based on skimage.metrics.peak_signal_noise_ratio
    err = np.sum((image_true - image_test) ** 2, dtype=np.float64) / np.sum(image_mask)
    return 10 * np.log10((data_range ** 2) / err)


def compute_ssim(tar_img, prd_img, cr1):
    ssim_pre, ssim_map = structural_similarity(tar_img, prd_img, channel_axis=-1, gaussian_weights=True,
                                               use_sample_covariance=False, data_range=1.0, full=True)
    ssim_map = ssim_map * cr1
    r = int(3.5 * 1.5 + 0.5)  # radius as in ndimage
    win_size = 2 * r + 1
    pad = (win_size - 1) // 2
    ssim = ssim_map[pad:-pad, pad:-pad, :]
    crop_cr1 = cr1[pad:-pad, pad:-pad, :]
    ssim = ssim.sum(axis=0).sum(axis=0) / crop_cr1.sum(axis=0).sum(axis=0)
    ssim = np.mean(ssim)
    return ssim


def realblur_metrics(pred_u8, gt_u8):
    """Official RealBlur PSNR / SSIM of an 8-bit prediction (HWC RGB uint8, as if read back from PNG).
    Returns {'psnr', 'ssim', 'ecc_ok' (1/0), 'ecc_cc', 'valid_frac'}."""
    tar_img = gt_u8.astype(np.float32) / 255.0
    prd_img = pred_u8.astype(np.float32) / 255.0
    prd_img, tar_img, cr1, _, ok, cc = image_align(prd_img, tar_img)
    return {"psnr": float(compute_psnr(tar_img, prd_img, cr1, data_range=1)),
            "ssim": float(compute_ssim(tar_img, prd_img, cr1)),
            "ecc_ok": float(ok), "ecc_cc": cc, "valid_frac": float(cr1.mean())}
