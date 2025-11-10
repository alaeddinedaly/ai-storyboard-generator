# 🎬 AI Storyboard Generator

> Transform scripts into professional storyboards using custom-trained AI models

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

![Demo](docs/demo_preview.png)

## 🌟 What Makes This Project Special

**This is NOT just another API wrapper.** Every component was built from scratch:

- ✅ **Custom CNN Shot Classifier** - Trained on 1,500+ curated images, 67%+ validation accuracy
- ✅ **SDXL Integration** - Full diffusion pipeline with temporal consistency
- ✅ **LoRA Training System** - Character consistency engine (ready for training)
- ✅ **Production-Ready Web App** - Gradio interface with progress tracking
- ✅ **End-to-End Pipeline** - Script parsing → Generation → PDF export

---

## 📊 Technical Deep Dive

### 1. Shot Classifier (Custom Trained CNN)

**Architecture**: VGG-inspired CNN with 5 convolutional blocks

- **Input**: 224×224 RGB images
- **Output**: 6 shot types (wide, medium, close-up, extreme close-up, over-shoulder, POV)
- **Parameters**: ~134M trainable parameters
- **Performance**: 67.33% validation accuracy

```python
# Model Architecture Highlights
- 5 Conv Blocks (3→64→128→256→512→512 channels)
- BatchNorm + ReLU activation
- Adaptive pooling + 3-layer classifier
- Dropout regularization (0.5)
```

**Training Details**:

- Dataset: 1,500+ hand-curated film stills
- Augmentation: Random crops, flips, color jitter
- Optimizer: Adam (lr=1e-4)
- Training time: ~2 hours on T4 GPU

### 2. Diffusion Pipeline (SDXL)

**Base Model**: Stable Diffusion XL 1.0

- **Resolution**: 1024×1024
- **Inference Steps**: 30 (configurable)
- **Optimizations**:
  - Attention slicing
  - VAE tiling
  - Model CPU offload (for 6GB VRAM)
  - xFormers memory efficient attention

**Custom Features**:

- Rule-based script parser with camera/lighting inference
- Shot type verification using trained classifier
- Professional annotation overlay
- Contact sheet + PDF export

### 3. LoRA System (Character Consistency)

**Status**: Framework implemented, ready for training

Training pipeline supports:

- Custom character LoRAs (rank 8-16)
- Face encoding for consistency verification
- Validation with similarity metrics
- Metadata + trigger word system

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.11 or 3.12** (3.13 not supported by PyTorch yet)
- **NVIDIA GPU** with 6GB+ VRAM (RTX 3050 or better)
- **CUDA 11.8** installed
- **~20 GB disk space** for models

### Installation

1. **Clone the repository**

```bash
git clone https://github.com/alaeddinedaly/ai-storyboard-generator.git
cd ai-storyboard-generator
```

2. **Create virtual environment**

```bash
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

4. **Install PyTorch with CUDA**

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

5. **Download SDXL base model**

```bash
python download_sdxl.py
```

6. **Download trained shot classifier**

```bash
# Download from: https://drive.google.com/file/d/1gcLeklDOeW1OJCfZDcjP0OMsknB3qOWp/view?usp=sharing
# Place in: models/weights/shot_classifier_best.pth
```

### Running the App

```bash
python 05_app.py
```

Open browser to: **http://localhost:7860**

---

## 📁 Project Structure

```
ai-storyboard-generator/
├── models/
│   ├── shot_classifier.py          # CNN architecture
│   ├── weights/
│   │   └── shot_classifier_best.pth  # Trained weights (1.4GB)
│   ├── sdxl-turbo/                  # SDXL model files (~7GB)
│   └── loras/                      # Character LoRAs (optional)
│
├── 02_classifier.py                # Classifier test script
├── 03_train_lora.py                # LoRA training pipeline
├── 04_generate_storyboard.py       # Core generation logic
├── 05_app.py                       # Gradio web interface
├── download_sdxl.py                # Model download utility
├── check_gpu.py                    # GPU verification
│
├── data/
│   └── characters/                 # Reference images for LoRA
│
├── outputs/
│   └── storyboards/                # Generated storyboards
│
├── requirements.txt
└── README.md
```

---

## 🎯 Usage Examples

### Basic Generation

```python
from generate_storyboard import StoryboardGenerator

# Initialize
generator = StoryboardGenerator()

# Your script
script = """
A detective walks through rain-soaked streets at night.
Neon signs reflect in puddles.
He enters a smoky jazz bar.
A mysterious woman sits alone in the corner.
"""

# Generate
generator.generate_storyboard(
    script=script,
    num_shots=4,
    output_dir="outputs/my_film"
)
```

### Output

The system generates:

- `shot_001.png`, `shot_002.png`, etc. (individual annotated frames)
- `contact_sheet.png` (overview grid)
- `storyboard.pdf` (printable document)

---

## 🧠 Technical Challenges & Solutions

### Challenge 1: Shot Classification

**Problem**: No large-scale shot type dataset exists  
**Solution**: Curated custom dataset from film stills, implemented data augmentation

### Challenge 2: Memory Constraints (6GB VRAM)

**Problem**: SDXL requires 10-12GB VRAM  
**Solution**: Implemented attention slicing, VAE tiling, CPU offload, xFormers optimization

### Challenge 3: Character Consistency

**Problem**: Same character looks different across shots  
**Solution**: Built LoRA training pipeline with face verification system

### Challenge 4: Script Understanding

**Problem**: Converting natural language to shot specifications  
**Solution**: Rule-based parser with keyword extraction for camera angles and lighting

---

## 📈 Performance Metrics

| Metric                     | Value               |
| -------------------------- | ------------------- |
| Shot Classifier Accuracy   | 67.33%              |
| Generation Time (per shot) | ~30-45 seconds      |
| Memory Usage (6GB VRAM)    | ~5.8 GB peak        |
| Supported Resolution       | 1024×1024           |
| Shots per Storyboard       | 1-12 (configurable) |

---

## 🔬 Model Details

### Shot Classifier Training

```yaml
Model: Custom CNN (VGG-inspired)
Dataset Size: 1,500+ images
Classes: 6 (wide_shot, medium_shot, close_up, extreme_close_up, over_shoulder, pov)
Input Size: 224×224×3
Batch Size: 32
Epochs: 50
Optimizer: Adam (lr=1e-4, weight_decay=1e-5)
Loss Function: CrossEntropyLoss
Augmentation:
  - RandomResizedCrop
  - RandomHorizontalFlip
  - ColorJitter
  - RandomRotation
Hardware: Google Colab T4 GPU
Training Time: ~2 hours
Best Val Accuracy: 67.33%
```

---

## 🎨 Example Outputs

### Film Noir Scene

**Script**: _"A detective in a fedora walks through rain-soaked streets..."_

![Example 1](docs/rain_detective.png)

### Sci-Fi Scene

**Script**: _"An astronaut discovers an alien artifact on Mars..."_

![Example 2](docs/astronaut.png)

---

## 🛠️ Advanced Features

### LoRA Character Training (Optional)

Train custom characters for consistency:

```bash
python 03_train_lora.py \
  --character_name "detective_noir" \
  --reference_dir "data/characters/detective_noir" \
  --num_steps 500
```

Requirements:

- 10-20 reference images of your character
- Different angles and expressions
- Consistent style and lighting

---

## 🐛 Troubleshooting

### Out of Memory Errors

**Solution 1**: Enable all optimizations

```python
# In generate_storyboard.py
self.pipe.enable_model_cpu_offload()
self.pipe.vae.enable_tiling()
```

**Solution 2**: Reduce batch size or resolution

```python
# Generate at 512x512 instead of 1024x1024
self.pipe(prompt, height=512, width=512)
```

### CUDA Not Detected

```bash
# Verify GPU
python check_gpu.py

# Reinstall PyTorch with CUDA
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Classifier Not Loading

Ensure you've downloaded the trained weights:

```bash
# Should exist:
models/weights/shot_classifier_best.pth (1.4 GB)
```

---

## 📚 Dependencies

Core libraries:

- `torch>=2.0.0` - Deep learning framework
- `diffusers>=0.21.0` - SDXL pipeline
- `transformers>=4.25.0` - Text encoders
- `gradio>=4.0.0` - Web interface
- `pillow>=10.0.0` - Image processing
- `face-recognition>=1.3.0` - Face consistency (optional)
- `peft>=0.5.0` - LoRA training

See `requirements.txt` for complete list.

---

## 🎓 What I Learned

### Technical Skills

- Training CNNs from scratch on custom datasets
- SDXL pipeline integration and optimization
- Memory-efficient inference on consumer GPUs
- LoRA fine-tuning for generative models
- Production deployment with Gradio

### Challenges Overcome

- Curating and labeling custom shot type dataset
- Optimizing SDXL for 6GB VRAM (typically needs 12GB)
- Implementing temporal consistency across shots
- Building robust error handling for production

---

## 🚀 Future Improvements

- [ ] Integrate Llama 3.2 for intelligent script parsing
- [ ] Add shot transition suggestions
- [ ] Implement video preview mode
- [ ] Multi-character LoRA support
- [ ] Cloud deployment (Hugging Face Spaces)
- [ ] Real-time generation progress streaming
- [ ] Shot style transfer
- [ ] Audio-reactive generation

---

## 📄 License

MIT License - see [LICENSE](LICENSE) for details

---

## 🙏 Acknowledgments

- **Stable Diffusion XL** by Stability AI
- **PyTorch** for the deep learning framework
- **Gradio** for the web interface
- **Hugging Face** for model hosting and diffusers library

---

## 📧 Contact

**Your Name**

- Portfolio: portfolio-zeta-self-78.vercel.app
- LinkedIn: linkedin.com/in/daly-ala-eddine
- Email: dalyalaeddine@exagmailmple.com

---

## ⭐ Show Your Support

If you found this project interesting or useful, please give it a star! It helps others discover the project.

---

**Built with ❤️ using PyTorch, SDXL, and custom-trained models**
