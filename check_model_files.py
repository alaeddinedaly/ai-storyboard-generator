"""
Check which SDXL-Turbo files are present and which are missing
"""

from pathlib import Path
import json

# Required files for SDXL-Turbo
REQUIRED_FILES = {
    # Core config files
    "model_index.json": "Main pipeline configuration (CRITICAL)",
    "scheduler/scheduler_config.json": "Scheduler configuration",
    
    # Text encoders
    "text_encoder/config.json": "Text encoder 1 config",
    "text_encoder/model.fp16.safetensors": "Text encoder 1 weights",
    "text_encoder_2/config.json": "Text encoder 2 config", 
    "text_encoder_2/model.fp16.safetensors": "Text encoder 2 weights",
    
    # Tokenizers
    "tokenizer/tokenizer_config.json": "Tokenizer 1 config",
    "tokenizer/vocab.json": "Tokenizer 1 vocabulary",
    "tokenizer/merges.txt": "Tokenizer 1 merges",
    "tokenizer_2/tokenizer_config.json": "Tokenizer 2 config",
    "tokenizer_2/vocab.json": "Tokenizer 2 vocabulary", 
    "tokenizer_2/merges.txt": "Tokenizer 2 merges",
    
    # UNet (the main model - largest file)
    "unet/config.json": "UNet configuration",
    "unet/diffusion_pytorch_model.fp16.safetensors": "UNet weights (~5GB)",
    
    # VAE (decoder)
    "vae/config.json": "VAE configuration",
    "vae/diffusion_pytorch_model.fp16.safetensors": "VAE weights",
    
    # Feature extractor (optional but recommended)
    "feature_extractor/preprocessor_config.json": "Feature extractor config",
}

def check_model_files(model_dir="./models/sdxl-turbo"):
    """Check which files are present and missing"""
    model_path = Path(model_dir)
    
    print("=" * 70)
    print(f"🔍 Checking SDXL-Turbo files in: {model_path.absolute()}")
    print("=" * 70)
    print()
    
    if not model_path.exists():
        print(f"❌ Directory does not exist: {model_path}")
        print(f"   Create it with: mkdir -p {model_path}")
        return
    
    # Check each required file
    present = []
    missing = []
    
    for file_path, description in REQUIRED_FILES.items():
        full_path = model_path / file_path
        
        if full_path.exists():
            # Get file size
            size_mb = full_path.stat().st_size / (1024 * 1024)
            present.append((file_path, description, size_mb))
        else:
            missing.append((file_path, description))
    
    # Show present files
    print(f"✅ PRESENT FILES ({len(present)}/{len(REQUIRED_FILES)}):")
    print("-" * 70)
    for file_path, description, size_mb in present:
        print(f"  ✓ {file_path}")
        print(f"    {description} ({size_mb:.1f} MB)")
        print()
    
    # Show missing files
    if missing:
        print()
        print(f"❌ MISSING FILES ({len(missing)}/{len(REQUIRED_FILES)}):")
        print("-" * 70)
        for file_path, description in missing:
            print(f"  ✗ {file_path}")
            print(f"    {description}")
            print()
        
        # Check if model_index.json is missing (critical)
        if any(f[0] == "model_index.json" for f in missing):
            print("⚠️  CRITICAL: model_index.json is missing!")
            print("   This is the main configuration file.")
            print()
    else:
        print()
        print("🎉 ALL REQUIRED FILES PRESENT!")
        print()
    
    # Show total size
    total_size = sum(size for _, _, size in present)
    print("=" * 70)
    print(f"📊 Total size of present files: {total_size:.1f} MB ({total_size/1024:.2f} GB)")
    print("=" * 70)
    
    # Additional checks
    print()
    print("🔍 ADDITIONAL CHECKS:")
    print("-" * 70)
    
    # Check if model_index.json is valid
    model_index_path = model_path / "model_index.json"
    if model_index_path.exists():
        try:
            with open(model_index_path) as f:
                config = json.load(f)
            print("  ✓ model_index.json is valid JSON")
            print(f"    Pipeline class: {config.get('_class_name', 'Unknown')}")
        except json.JSONDecodeError:
            print("  ✗ model_index.json is corrupted (invalid JSON)")
    else:
        print("  ✗ model_index.json not found")
    
    # Check subdirectories
    subdirs = ['unet', 'vae', 'text_encoder', 'text_encoder_2', 
               'tokenizer', 'tokenizer_2', 'scheduler']
    print()
    print("  Subdirectories:")
    for subdir in subdirs:
        subdir_path = model_path / subdir
        if subdir_path.exists() and subdir_path.is_dir():
            file_count = len(list(subdir_path.iterdir()))
            print(f"    ✓ {subdir}/ ({file_count} files)")
        else:
            print(f"    ✗ {subdir}/ (missing)")
    
    print()
    print("=" * 70)
    
    # Provide download instructions if files are missing
    if missing:
        print()
        print("📥 HOW TO DOWNLOAD MISSING FILES:")
        print("-" * 70)
        print("Visit: https://huggingface.co/stabilityai/sdxl-turbo/tree/main")
        print()
        print("Download these missing files:")
        for file_path, _ in missing:
            print(f"  - {file_path}")
        print()
        print("Or use this Python script to auto-download:")
        print()
        print("  from diffusers import AutoPipelineForText2Image")
        print("  pipe = AutoPipelineForText2Image.from_pretrained(")
        print("      'stabilityai/sdxl-turbo',")
        print("      torch_dtype=torch.float16,")
        print("      variant='fp16'")
        print("  )")
        print("  pipe.save_pretrained('./models/sdxl-turbo')")
        print()

if __name__ == "__main__":
    check_model_files()