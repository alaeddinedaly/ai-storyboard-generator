"""
Complete AI Storyboard Generator Pipeline
SDXL-Turbo Version - Working with RTX 3050 (6GB VRAM)
"""

import torch
import torch.nn as nn
from diffusers import AutoPipelineForText2Image
from transformers import pipeline
from PIL import Image, ImageDraw, ImageFont
import json
from pathlib import Path
from tqdm import tqdm
import face_recognition
import numpy as np
from torchvision import transforms
import gc

# Import your custom model
from models.shot_classifier import ShotClassifierCNN
try:
    from peft import PeftModel
except ImportError:
    PeftModel = None
    print("⚠️  peft not installed. Character LoRAs will not work.")

class StoryboardGenerator:
    """Complete end-to-end storyboard generation system"""
    
    def __init__(
        self,
        shot_classifier_path="models/weights/shot_classifier_best.pth",
        lora_dir="models/loras",
        device="cuda"
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        print(f"🔧 Initializing on {self.device}")
        
        # Check VRAM
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            print(f"📊 Detected {vram_gb:.1f}GB VRAM")
            self.low_vram_mode = vram_gb < 8
        else:
            self.low_vram_mode = False
        
        # Load shot classifier
        print("📥 Loading shot classifier...")
        self.shot_classifier = self.load_shot_classifier(shot_classifier_path)
        
        # Load SDXL-Turbo
        print("📥 Loading diffusion model...")
        self.load_pipeline()
        
        # Load available LoRAs
        self.lora_dir = Path(lora_dir)
        self.available_characters = self.load_character_loras()
        
        # Script parser
        self.setup_script_parser()
        
        print("✅ Pipeline ready!\n")
    
    def load_pipeline(self):
        """Load SDXL-Turbo - optimized for 6GB VRAM"""
        print("   🚀 Loading SDXL-Turbo (6GB compatible)")
        
        # Clear memory
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        
        # Load SDXL-Turbo from local files
        self.pipe = AutoPipelineForText2Image.from_pretrained(
            "./models/sdxl-turbo",
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
            local_files_only=True
        )
        
        # Apply optimizations
        print("⚡ Optimizing for 6GB VRAM...")
        self.pipe.enable_attention_slicing("max")
        self.pipe.vae.enable_slicing()
        self.pipe.vae.enable_tiling()
        
        # Move to GPU
        self.pipe.to(self.device)
        
        try:
            self.pipe.enable_xformers_memory_efficient_attention()
            print("  ✅ xFormers enabled")
        except:
            pass
        
        torch.cuda.empty_cache()
        gc.collect()
        
        print("  ✅ SDXL-Turbo loaded!")
        print("  ⚡ Generation: ~5-10s per image")
    
    def load_shot_classifier(self, checkpoint_path):
        """Load trained shot classifier"""
        checkpoint_path = Path(checkpoint_path)
        
        if not checkpoint_path.exists():
            print(f"⚠️  Classifier not found at {checkpoint_path}")
            print("   Continuing without shot classification")
            return None
        
        classifier = ShotClassifierCNN(num_classes=6, dropout_rate=0.5)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        classifier.load_state_dict(checkpoint['model_state_dict'])
        
        self.shot_classes = checkpoint.get('classes', [
            'close_up', 'extreme_close_up', 'medium_shot',
            'over_shoulder', 'pov', 'wide_shot'
        ])
        
        classifier.to(self.device)
        classifier.eval()
        
        print(f"✅ Shot classifier loaded")
        print(f"   Validation accuracy: {checkpoint.get('val_acc', 0):.2f}%")
        
        return classifier
    
    def classify_shot(self, image):
        """Classify shot type"""
        if self.shot_classifier is None:
            return "unknown", 0.0
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        
        img_tensor = transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.shot_classifier(img_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        shot_type = self.shot_classes[predicted.item()]
        confidence_score = confidence.item()
        
        return shot_type, confidence_score
    
    def load_character_loras(self):
        """Load available character LoRAs"""
        characters = {}
        
        if not self.lora_dir.exists():
            return characters
        
        for lora_path in self.lora_dir.iterdir():
            if lora_path.is_dir():
                metadata_path = lora_path / 'metadata.json'
                if metadata_path.exists():
                    with open(metadata_path) as f:
                        metadata = json.load(f)
                    
                    characters[metadata['character_name']] = {
                        'path': lora_path,
                        'trigger': metadata['trigger_word'],
                        'metadata': metadata
                    }
                    print(f"  Loaded: {metadata['character_name']}")
        
        return characters
    
    def setup_script_parser(self):
        """Setup script parser"""
        try:
            self.llm = pipeline(
                "text-generation",
                model="meta-llama/Llama-3.2-3B-Instruct",
                device=self.device,
                torch_dtype=torch.float16
            )
            print("✅ Using Llama 3.2 for script parsing")
        except:
            self.llm = None
    
    def parse_script(self, script_text, num_shots=6):
        """Parse script into structured shots"""
        if self.llm:
            return self.parse_with_llm(script_text, num_shots)
        else:
            return self.parse_with_rules(script_text, num_shots)
    
    def parse_with_llm(self, script, num_shots):
        """Parse using Llama"""
        prompt = f"""Break this script into {num_shots} cinematic shots. Return JSON:

Script: {script}

Format:
{{
  "shots": [
    {{
      "number": 1,
      "type": "wide_shot",
      "description": "detailed visual",
      "camera": "eye level",
      "lighting": "natural",
      "characters": [],
      "prompt": "cinematic shot..."
    }}
  ]
}}"""
        
        response = self.llm(
            prompt,
            max_length=2000,
            num_return_sequences=1,
            temperature=0.7
        )[0]['generated_text']
        
        try:
            start = response.find('{')
            end = response.rfind('}') + 1
            json_str = response[start:end]
            return json.loads(json_str)
        except:
            return self.parse_with_rules(script, num_shots)
    
    def parse_with_rules(self, script, num_shots):
        """Simple rule-based parser"""
        sentences = [s.strip() for s in script.split('.') if s.strip()]
        
        shots = []
        shot_types_cycle = ['wide_shot', 'medium_shot', 'close_up', 
                           'medium_shot', 'over_shoulder', 'close_up']
        
        for i in range(min(num_shots, len(sentences))):
            sentence = sentences[i] if i < len(sentences) else "cinematic shot"
            
            shot = {
                'number': i + 1,
                'type': shot_types_cycle[i % len(shot_types_cycle)],
                'description': sentence,
                'camera': 'eye level',
                'lighting': 'natural, balanced',
                'characters': [],
                'prompt': f"cinematic {shot_types_cycle[i % len(shot_types_cycle)]}, {sentence}, professional cinematography, 8k"
            }
            shots.append(shot)
        
        return {'shots': shots}
    
    def generate_shot(
        self,
        shot_data,
        previous_latent=None,
        characters=None,
        temporal_consistency=0.2
    ):
        """Generate a single shot"""
        torch.cuda.empty_cache()
        gc.collect()
        
        prompt = shot_data['prompt']
        
        if characters:
            for char_name in characters:
                if char_name in self.available_characters:
                    trigger = self.available_characters[char_name]['trigger']
                    prompt = f"{trigger} {prompt}"
        
        # Generate with SDXL-Turbo settings
        print(f"   Generating: {shot_data['type']}")
        output = self.pipe(
            prompt=prompt,
            num_inference_steps=4,      # Turbo uses 1-4 steps!
            guidance_scale=0.0           # Turbo doesn't use guidance
        )
        
        image = output.images[0]
        
        if self.shot_classifier:
            predicted_type, confidence = self.classify_shot(image)
            if predicted_type != shot_data['type'] and confidence > 0.7:
                print(f"    ⚠️  Generated {predicted_type} instead of {shot_data['type']}")
        
        return image, None
    
    def annotate_shot(self, image, shot_data):
        """Add annotations to shot"""
        canvas = Image.new('RGB', (image.width, image.height + 150), 'white')
        canvas.paste(image, (0, 0))
        
        draw = ImageDraw.Draw(canvas)
        
        try:
            title_font = ImageFont.truetype("arial.ttf", 24)
            info_font = ImageFont.truetype("arial.ttf", 16)
        except:
            title_font = ImageFont.load_default()
            info_font = ImageFont.load_default()
        
        y = image.height + 10
        
        # Shot number and type
        draw.text(
            (10, y),
            f"Shot {shot_data['number']}: {shot_data['type'].replace('_', ' ').title()}",
            fill='black',
            font=title_font
        )
        
        y += 35
        
        # Details
        details = f"Camera: {shot_data.get('camera', 'N/A')} | Lighting: {shot_data.get('lighting', 'N/A')}"
        draw.text((10, y), details, fill='gray', font=info_font)
        
        y += 25
        
        # Description
        desc = shot_data['description'][:80] + "..." if len(shot_data['description']) > 80 else shot_data['description']
        draw.text((10, y), desc, fill='black', font=info_font)
        
        return canvas
    
    def generate_storyboard(
        self,
        script,
        num_shots=6,
        characters=None,
        output_dir="outputs/storyboards"
    ):
        """MAIN FUNCTION: Generate complete storyboard"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'='*60}")
        print("🎬 GENERATING STORYBOARD")
        print(f"{'='*60}\n")
        
        # Parse script
        print("📝 Parsing script...")
        parsed = self.parse_script(script, num_shots)
        shots_data = parsed['shots']
        print(f"✅ Parsed into {len(shots_data)} shots\n")
        
        # Generate shots
        generated_shots = []
        previous_latent = None
        
        for shot_data in tqdm(shots_data, desc="Generating shots"):
            print(f"\n🎥 Shot {shot_data['number']}: {shot_data['type']}")
            
            # Generate
            image, latent = self.generate_shot(
                shot_data,
                previous_latent=previous_latent,
                characters=characters,
                temporal_consistency=0.2
            )
            
            # Annotate
            annotated = self.annotate_shot(image, shot_data)
            
            # Save
            filename = f"shot_{shot_data['number']:03d}.png"
            annotated.save(output_dir / filename)
            
            generated_shots.append({
                'image': annotated,
                'data': shot_data,
                'path': str(output_dir / filename)
            })
            
            previous_latent = latent
            
            print(f"   ✅ Saved: {filename}")
        
        # Create contact sheet
        self.create_contact_sheet(generated_shots, output_dir)
        
        # Export to PDF
        self.export_to_pdf(generated_shots, output_dir)
        
        print(f"\n{'='*60}")
        print("✅ STORYBOARD COMPLETE!")
        print(f"{'='*60}")
        print(f"\nOutput: {output_dir}")
        
        return generated_shots
    
    def create_contact_sheet(self, shots, output_dir):
        """Create a single-page overview"""
        num_shots = len(shots)
        cols = 3
        rows = (num_shots + cols - 1) // cols
        
        thumb_width = 400
        thumb_height = 300
        
        canvas_width = cols * thumb_width + (cols + 1) * 20
        canvas_height = rows * thumb_height + (rows + 1) * 20 + 50
        
        canvas = Image.new('RGB', (canvas_width, canvas_height), 'white')
        
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("arial.ttf", 32)
        except:
            font = ImageFont.load_default()
        
        draw.text((20, 10), "STORYBOARD", fill='black', font=font)
        
        for idx, shot in enumerate(shots):
            row = idx // cols
            col = idx % cols
            
            x = col * (thumb_width + 20) + 20
            y = row * (thumb_height + 20) + 70
            
            img = shot['image'].copy()
            img.thumbnail((thumb_width, thumb_height))
            canvas.paste(img, (x, y))
        
        canvas.save(output_dir / "contact_sheet.png")
        print("✅ Contact sheet created")
    
    def export_to_pdf(self, shots, output_dir):
        """Export storyboard to PDF with Unicode handling"""
        try:
            from fpdf import FPDF
            
            # Helper to clean Unicode for fpdf
            def clean_text(text):
                """Remove characters that fpdf can't handle"""
                # Replace common Unicode chars with ASCII equivalents
                replacements = {
                    '\u2014': '-',   # em dash
                    '\u2013': '-',   # en dash
                    '\u2018': "'",   # left single quote
                    '\u2019': "'",   # right single quote
                    '\u201c': '"',   # left double quote
                    '\u201d': '"',   # right double quote
                    '\u2026': '...', # ellipsis
                }
                for unicode_char, ascii_char in replacements.items():
                    text = text.replace(unicode_char, ascii_char)
                # Remove any remaining non-latin1 characters
                return text.encode('latin-1', errors='ignore').decode('latin-1')
            
            pdf = FPDF()
            pdf.set_auto_page_break(auto=True, margin=15)
            
            for shot in shots:
                pdf.add_page()
                pdf.image(shot['path'], x=10, y=10, w=190)
                pdf.set_y(160)
                pdf.set_font("Arial", size=12, style='B')
                
                # Clean the text before adding to PDF
                title = clean_text(f"Shot {shot['data']['number']}: {shot['data']['type']}")
                description = clean_text(shot['data']['description'])
                
                pdf.cell(0, 10, title, ln=True)
                pdf.set_font("Arial", size=10)
                pdf.multi_cell(0, 5, description)
            
            pdf.output(str(output_dir / "storyboard.pdf"))
            print("✅ PDF exported")
        except ImportError:
            print("⚠️  fpdf not installed. Skipping PDF export.")
        except Exception as e:
            print(f"⚠️  PDF export failed: {e}")
            print("   Images are still saved successfully!")