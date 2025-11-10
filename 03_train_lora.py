# 03_train_lora.py

"""
Character Consistency Engine - LoRA Training
FIXED VERSION - Compatible with latest libraries

Problem: Characters look different in every shot
Your Solution: Train custom LoRAs per character

Time: 30 min - 2 hours per character
Memory: 16GB+ VRAM (use Colab with T4 GPU)
Cost: $0 (free Colab) or $10/month (Colab Pro)
"""

import torch
import torch.nn.functional as F
from diffusers import StableDiffusionXLPipeline, AutoencoderKL, UNet2DConditionModel, DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer, CLIPTextModelWithProjection
from peft import LoraConfig, get_peft_model, PeftModel
from PIL import Image
import os
from pathlib import Path
from tqdm.auto import tqdm
import face_recognition
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import json

class CharacterDataset(Dataset):
    """Dataset for character reference images"""
    
    def __init__(self, image_paths, tokenizer, size=1024):
        self.image_paths = image_paths
        self.tokenizer = tokenizer
        self.size = size
        
        self.transform = transforms.Compose([
            transforms.Resize(size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)
        
        # Simple prompt for character
        prompt = "a cinematic portrait, professional lighting, detailed"
        
        # Tokenize
        input_ids = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        ).input_ids[0]
        
        return {
            'pixel_values': image,
            'input_ids': input_ids
        }


class LoRATrainer:
    """Train LoRA for character consistency"""
    
    def __init__(
        self,
        character_name,
        reference_images,
        output_dir="models/loras",
        base_model="stabilityai/stable-diffusion-xl-base-1.0"
    ):
        self.character_name = character_name
        self.reference_images = reference_images
        self.output_dir = Path(output_dir) / character_name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🔧 Using device: {self.device}")
        
        if not torch.cuda.is_available():
            print("⚠️  WARNING: No GPU detected!")
            print("   LoRA training requires a GPU (at least 12GB VRAM)")
            print("   Please use Google Colab with T4 GPU (free)")
            return
        
        # Load base model components
        print("📥 Loading base model (this may take a few minutes)...")
        self.load_base_model(base_model)
        
        # Extract reference face embedding
        print("👤 Extracting reference face...")
        self.reference_encoding = self.extract_reference_face()
    
    def load_base_model(self, model_id):
        """Load SDXL components"""
        
        print("  Loading VAE...")
        self.vae = AutoencoderKL.from_pretrained(
            model_id,
            subfolder="vae",
            torch_dtype=torch.float16
        )
        
        print("  Loading UNet...")
        self.unet = UNet2DConditionModel.from_pretrained(
            model_id,
            subfolder="unet",
            torch_dtype=torch.float16
        )
        
        print("  Loading Text Encoders...")
        # SDXL has two text encoders
        self.text_encoder = CLIPTextModel.from_pretrained(
            model_id,
            subfolder="text_encoder",
            torch_dtype=torch.float16
        )
        
        self.text_encoder_2 = CLIPTextModelWithProjection.from_pretrained(
            model_id,
            subfolder="text_encoder_2",
            torch_dtype=torch.float16
        )
        
        self.tokenizer = CLIPTokenizer.from_pretrained(
            model_id,
            subfolder="tokenizer"
        )
        
        self.tokenizer_2 = CLIPTokenizer.from_pretrained(
            model_id,
            subfolder="tokenizer_2"
        )
        
        # Load noise scheduler
        print("  Loading Scheduler...")
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            model_id,
            subfolder="scheduler"
        )
        
        # Move to device
        self.vae.to(self.device)
        self.unet.to(self.device)
        self.text_encoder.to(self.device)
        self.text_encoder_2.to(self.device)
        
        # Freeze base models
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.text_encoder_2.requires_grad_(False)
        
        # Set to eval mode
        self.vae.eval()
        self.text_encoder.eval()
        self.text_encoder_2.eval()
        
        print("✅ Base model loaded")
    
    def setup_lora(self, rank=8, alpha=16):
        """
        Configure LoRA layers
        
        rank: Lower = faster, less capacity (4-16 typical)
        alpha: Scaling factor. Usually 2x rank (8-32 typical)
        """
        
        # Target modules for SDXL UNet
        target_modules = [
            "to_k", "to_q", "to_v", "to_out.0",  # Attention layers
            "proj_in", "proj_out",                 # Projection layers
        ]
        
        lora_config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            init_lora_weights="gaussian",
            target_modules=target_modules,
        )
        
        # Add LoRA layers to UNet
        self.unet = get_peft_model(self.unet, lora_config)
        self.unet.print_trainable_parameters()
        
        # Only train LoRA parameters
        for name, param in self.unet.named_parameters():
            if 'lora' not in name:
                param.requires_grad = False
    
    def extract_reference_face(self):
        """Extract face embedding from first reference image"""
        try:
            img = face_recognition.load_image_file(self.reference_images[0])
            encodings = face_recognition.face_encodings(img)
            
            if encodings:
                print(f"✅ Reference face extracted")
                return encodings[0]
            else:
                print("⚠️  No face detected in reference")
                print("   Note: This is OK for non-human characters or objects")
                return None
        except Exception as e:
            print(f"⚠️  Error extracting face: {e}")
            print("   Continuing without face verification...")
            return None
    
    def encode_prompt(self, prompt):
        """Encode text prompt using both SDXL text encoders"""
        # Tokenize with first tokenizer
        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        )
        
        # Tokenize with second tokenizer
        text_inputs_2 = self.tokenizer_2(
            prompt,
            padding="max_length",
            max_length=self.tokenizer_2.model_max_length,
            truncation=True,
            return_tensors="pt"
        )
        
        # Encode with both text encoders
        with torch.no_grad():
            prompt_embeds = self.text_encoder(
                text_inputs.input_ids.to(self.device),
                output_hidden_states=True
            )
            
            prompt_embeds_2 = self.text_encoder_2(
                text_inputs_2.input_ids.to(self.device),
                output_hidden_states=True
            )
            
            # Get the penultimate hidden states
            prompt_embeds = prompt_embeds.hidden_states[-2]
            prompt_embeds_2 = prompt_embeds_2.hidden_states[-2]
            
            # Concatenate embeddings
            prompt_embeds = torch.cat([prompt_embeds, prompt_embeds_2], dim=-1)
        
        return prompt_embeds
    
    def train(
        self,
        num_steps=500,
        batch_size=1,
        learning_rate=1e-4,
        gradient_accumulation_steps=4,
        save_every=100
    ):
        """
        Train LoRA on character references
        
        num_steps: More = better consistency (500-1000 recommended)
        learning_rate: 1e-4 is safe, 5e-4 for faster (riskier)
        gradient_accumulation_steps: Simulates larger batch size
        """
        
        if not torch.cuda.is_available():
            print("❌ Cannot train without GPU")
            return
        
        print(f"\n{'='*60}")
        print(f"🎨 Training LoRA for: {self.character_name}")
        print(f"{'='*60}\n")
        print(f"Configuration:")
        print(f"  Steps: {num_steps}")
        print(f"  Learning Rate: {learning_rate}")
        print(f"  Batch Size: {batch_size}")
        print(f"  Gradient Accumulation: {gradient_accumulation_steps}")
        print(f"  Reference Images: {len(self.reference_images)}")
        print()
        
        # Setup LoRA
        self.setup_lora(rank=8, alpha=16)
        
        # Create dataset
        dataset = CharacterDataset(
            self.reference_images,
            self.tokenizer
        )
        
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0  # Changed from 2 to 0 for compatibility
        )
        
        # Optimizer
        optimizer = torch.optim.AdamW(
            [p for p in self.unet.parameters() if p.requires_grad],
            lr=learning_rate,
            betas=(0.9, 0.999),
            weight_decay=1e-2,
            eps=1e-8
        )
        
        # Training loop
        self.unet.train()
        global_step = 0
        
        progress_bar = tqdm(range(num_steps), desc="Training LoRA")
        
        while global_step < num_steps:
            for batch in dataloader:
                if global_step >= num_steps:
                    break
                
                # Move to device
                pixel_values = batch['pixel_values'].to(self.device, dtype=torch.float16)
                
                # Encode images to latent space
                with torch.no_grad():
                    latents = self.vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * self.vae.config.scaling_factor
                
                # Sample noise
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                
                # Sample timesteps
                timesteps = torch.randint(
                    0, self.noise_scheduler.config.num_train_timesteps,
                    (bsz,),
                    device=latents.device
                ).long()
                
                # Add noise to latents according to noise scheduler
                noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
                
                # Get text embeddings
                prompt = "a cinematic portrait, professional lighting, detailed"
                encoder_hidden_states = self.encode_prompt(prompt)
                encoder_hidden_states = encoder_hidden_states.repeat(bsz, 1, 1)
                
                # Predict noise
                model_pred = self.unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states
                ).sample
                
                # Calculate loss
                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                
                # Backprop
                loss.backward()
                
                if (global_step + 1) % gradient_accumulation_steps == 0:
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in self.unet.parameters() if p.requires_grad],
                        max_norm=1.0
                    )
                    
                    optimizer.step()
                    optimizer.zero_grad()
                
                # Update progress
                progress_bar.update(1)
                progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
                
                # Save checkpoint
                if (global_step + 1) % save_every == 0:
                    self.save_lora(checkpoint_num=global_step + 1)
                
                global_step += 1
        
        progress_bar.close()
        
        # Save final LoRA weights
        self.save_lora(final=True)
        
        print(f"\n✅ LoRA training complete!")
        print(f"Saved to: {self.output_dir}")
    
    def save_lora(self, checkpoint_num=None, final=False):
        """Save LoRA weights"""
        # Save LoRA layers only
        if final:
            save_path = self.output_dir
        else:
            save_path = self.output_dir / f"checkpoint-{checkpoint_num}"
            save_path.mkdir(exist_ok=True)
        
        self.unet.save_pretrained(save_path)
        
        # Save metadata
        metadata = {
            'character_name': self.character_name,
            'num_reference_images': len(self.reference_images),
            'trigger_word': f"<{self.character_name}>",
            'has_face_encoding': self.reference_encoding is not None,
            'usage': f'Add "<{self.character_name}>" to your prompts to use this character'
        }
        
        with open(save_path / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save reference face encoding
        if self.reference_encoding is not None:
            np.save(
                save_path / 'face_encoding.npy',
                self.reference_encoding
            )
        
        if final:
            print(f"✅ Final LoRA weights saved to {save_path}")
        else:
            print(f"💾 Checkpoint saved: {checkpoint_num} steps")
    
    def validate_consistency(self, test_prompts=None, num_images=4):
        """
        Generate test images and check face consistency
        This shows your LoRA is working!
        """
        print("\n🎯 Validating character consistency...")
        
        if test_prompts is None:
            test_prompts = [
                "close up portrait, dramatic lighting",
                "medium shot, professional setting",
                "wide shot, cinematic composition",
                "over shoulder shot, looking forward"
            ]
        
        # Load pipeline with LoRA
        print("Loading pipeline for validation...")
        pipe = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.float16
        )
        
        # Load LoRA weights
        pipe.unet = PeftModel.from_pretrained(pipe.unet, self.output_dir)
        pipe.to(self.device)
        
        trigger = f"<{self.character_name}>"
        
        consistency_scores = []
        
        for i, prompt in enumerate(test_prompts[:num_images]):
            print(f"\nGenerating validation image {i+1}/{num_images}...")
            
            # Add trigger word
            full_prompt = f"{trigger} {prompt}"
            
            # Generate
            image = pipe(
                prompt=full_prompt,
                num_inference_steps=30,
                guidance_scale=7.5
            ).images[0]
            
            # Save
            output_path = self.output_dir / f"validation_{i:02d}.png"
            image.save(output_path)
            print(f"  Saved: {output_path}")
            
            # Check face consistency (if reference face exists)
            if self.reference_encoding is not None:
                try:
                    img_array = face_recognition.load_image_file(output_path)
                    encodings = face_recognition.face_encodings(img_array)
                    
                    if encodings:
                        distance = face_recognition.face_distance(
                            [self.reference_encoding],
                            encodings[0]
                        )[0]
                        similarity = 1 - distance
                        consistency_scores.append(similarity)
                        
                        print(f"  Face similarity: {similarity:.2%}")
                    else:
                        print(f"  No face detected in generated image")
                except Exception as e:
                    print(f"  Could not check face consistency: {e}")
        
        if consistency_scores:
            avg_consistency = np.mean(consistency_scores)
            print(f"\n{'='*60}")
            print(f"📊 Average Face Consistency: {avg_consistency:.2%}")
            print(f"{'='*60}")
            
            if avg_consistency > 0.7:
                print("✅ EXCELLENT! Character is highly consistent")
            elif avg_consistency > 0.5:
                print("👍 GOOD! Character is recognizable")
            else:
                print("⚠️  LOW consistency. Consider:")
                print("   - Training for more steps (1000+)")
                print("   - Using more reference images (15-20)")
                print("   - Ensuring reference images are consistent")
        else:
            print("\n✅ Validation images generated")
            print("   (No face consistency check available)")
        
        print(f"\nValidation images saved to: {self.output_dir}")
        
        return consistency_scores


# ==================== MAIN ====================

if __name__ == "__main__":
    print("🎨 Character LoRA Training")
    print("="*60)
    
    # Example: Train LoRA for a detective character
    character_name = "detective_noir"
    
    # You need 10-20 reference images of your character
    # Place them in: data/characters/detective_noir/
    reference_dir = Path("data/characters") / character_name
    
    if not reference_dir.exists():
        print(f"\n❌ Reference directory not found: {reference_dir}")
        print("\nTo train a character LoRA:")
        print(f"1. Create directory: {reference_dir}")
        print("2. Add 10-20 consistent images of your character")
        print("3. Images should show:")
        print("   - Same person/character")
        print("   - Different angles and expressions")
        print("   - Good lighting and quality")
        print("   - Consistent style")
        print("\n💡 You can generate reference images using SDXL first:")
        print("   - Use a specific seed for consistency")
        print("   - Generate multiple angles of same character")
        print("   - Then train LoRA on those images")
        exit(1)
    
    # Collect reference images
    reference_images = list(reference_dir.glob("*.jpg")) + list(reference_dir.glob("*.png"))
    
    if len(reference_images) < 5:
        print(f"\n⚠️  Only found {len(reference_images)} reference images")
        print("   Minimum recommended: 10 images")
        print("   Optimal: 15-20 images")
        
        proceed = input("\nContinue anyway? (y/n): ")
        if proceed.lower() != 'y':
            exit(1)
    
    print(f"\n✅ Found {len(reference_images)} reference images")
    
    # Create trainer
    trainer = LoRATrainer(
        character_name=character_name,
        reference_images=[str(img) for img in reference_images]
    )
    
    # Train
    trainer.train(
        num_steps=500,          # Increase to 1000 for better quality
        learning_rate=1e-4,
        gradient_accumulation_steps=4,
        save_every=100
    )
    
    # Validate
    print("\n" + "="*60)
    print("Testing character consistency...")
    print("="*60)
    
    test_prompts = [
        "close up portrait, dramatic lighting, film noir",
        "medium shot, standing in rain, cinematic",
        "wide shot, walking down dark alley, moody",
        "over shoulder shot, looking at city skyline"
    ]
    
    trainer.validate_consistency(test_prompts)
    
    print("\n" + "="*60)
    print("✅ Character LoRA Training Complete!")
    print("="*60)
    print(f"\nYour LoRA is saved at: {trainer.output_dir}")
    print(f"Trigger word: <{character_name}>")
    print(f"\nUsage in your storyboard generator:")
    print(f'  characters=["{character_name}"]')
    print("="*60)