"""
Check if GPU is available for PyTorch
"""

import torch

print("="*60)
print("GPU CHECK")
print("="*60)

print(f"\nCUDA Available: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print("\n✅ GPU is ready for SDXL!")
else:
    print("\n❌ NO GPU DETECTED")
    print("\nThis means PyTorch is using CPU only.")
    print("\nTo fix this:")
    print("1. Make sure you have an NVIDIA GPU")
    print("2. Install CUDA-enabled PyTorch:")
    print("   pip uninstall torch torchvision torchaudio")
    print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")

print("="*60)