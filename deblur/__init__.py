"""Single-image motion deblurring: NAFNet baseline and the D4-equivariant NAFNet.

  deblur.nafnet_arch    NAFNet and its TLC (test-time local converter) variant, vendored from megvii-research/NAFNet
  deblur.equi           D4-equivariant NAFNet (arch 'nafnet32_d4')
  deblur.models         architecture registry: build(), checkpoint_dict()
  deblur.datasets       GoPro / HIDE / RealBlur-J / RealBlur-R pairs, caches, training crops
  deblur.metrics        PSNR / SSIM of 8-bit outputs (GoPro / HIDE protocol)
  deblur.eval_realblur  RealBlur protocol (ECC alignment, masked PSNR / SSIM)
"""
