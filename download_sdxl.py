"""
Download SDXL Turbo Model (Essential Files Only)
Run this instead of the command line to avoid PowerShell issues
"""

from huggingface_hub import snapshot_download

print("🔽 Downloading SDXL Turbo Model (Essential Files Only)")
print("=" * 60)
print("This will download approximately 7–10 GB")
print("=" * 60)

snapshot_download(
    repo_id="stabilityai/sdxl-turbo",
    local_dir="./models/sdxl-turbo",
    allow_patterns=[
        "*.safetensors",
        "*.json",
        "*.txt",
        "*.md"
    ],
    ignore_patterns=[
        "*flax*",
        "*onnx*",
        "*openvino*",
        "*fp16*",
        "*vae*"
    ]
)

print("\n✅ Download complete!")
print("Files saved to: ./models/sdxl-turbo")
