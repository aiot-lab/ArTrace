import torch
import mitsuba as mi


gpus = torch.cuda.device_count()

if gpus > 0:
    # Use LLVM variant for non-CUDA platforms
    try:
        mi.set_variant('cuda_ad_rgb')
    except (AttributeError, ImportError) as e:
        print("No CUDA device found; using CPU as fallback.")
        mi.set_variant('llvm_ad_rgb')
else:
    mi.set_variant('llvm_ad_rgb')