"""
Gradio Web Interface - DEBUG VERSION
This will show you exactly what's crashing
"""

import gradio as gr
import torch
from pathlib import Path
import json
from PIL import Image
import traceback
import sys

# Import your pipeline
from generate_storyboard import StoryboardGenerator

# Global variable to cache the generator
_generator_cache = None

def load_generator():
    """Load generator once and cache it"""
    global _generator_cache
    
    if _generator_cache is None:
        try:
            print("🔧 Loading StoryboardGenerator for the first time...")
            print(f"   CUDA available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                print(f"   GPU: {torch.cuda.get_device_name(0)}")
            
            _generator_cache = StoryboardGenerator()
            print("✅ StoryboardGenerator loaded and cached")
        except Exception as e:
            print(f"❌ Failed to load generator: {e}")
            traceback.print_exc()
            raise
    
    return _generator_cache

# Main generation function
def generate_storyboard_ui(
    script,
    num_shots,
    character_name,
    temporal_consistency,
    progress=gr.Progress()
):
    """
    Gradio-compatible generation function with better error handling
    """
    if not script.strip():
        return "Please enter a script", [], None, None
    
    try:
        progress(0, desc="Initializing...")
        
        # Check if generator loaded successfully
        try:
            generator = load_generator()
        except Exception as e:
            error_msg = f"❌ Failed to load models:\n\n{str(e)}\n\n"
            error_msg += "Common issues:\n"
            error_msg += "1. No GPU detected - SDXL requires GPU\n"
            error_msg += "2. Out of memory - Need 12GB+ VRAM\n"
            error_msg += "3. Model files corrupted - Try re-downloading\n"
            return error_msg, [], None, None
        
        progress(0.1, desc="Parsing script...")
        
        # Parse characters
        characters = [character_name] if character_name != "None" else None
        
        # Generate
        output_dir = Path("temp_outputs")
        output_dir.mkdir(exist_ok=True)
        
        progress(0.2, desc="Generating shots...")
        
        result = generator.generate_storyboard(
            script=script,
            num_shots=int(num_shots),
            characters=characters,
            output_dir=output_dir
        )
        
        progress(0.9, desc="Finalizing...")
        
        # Prepare outputs
        shot_images = [shot['image'] for shot in result]
        
        # Create summary
        summary = f"✅ Generated {len(result)} shots\n\n"
        for shot in result:
            data = shot['data']
            summary += f"**Shot {data['number']}** ({data['type']})\n"
            summary += f"{data['description']}\n\n"
        
        # Get contact sheet and PDF
        contact_sheet_path = output_dir / "contact_sheet.png"
        pdf_path = output_dir / "storyboard.pdf"
        
        contact_sheet = str(contact_sheet_path) if contact_sheet_path.exists() else None
        pdf_file = str(pdf_path) if pdf_path.exists() else None
        
        progress(1.0, desc="Complete!")
        
        return summary, shot_images, contact_sheet, pdf_file
        
    except Exception as e:
        error_msg = f"❌ Error during generation:\n\n{str(e)}\n\n"
        error_msg += "Full traceback:\n"
        error_msg += traceback.format_exc()
        print(error_msg)
        return error_msg, [], None, None

# Get available characters
def get_available_characters():
    """List trained character LoRAs"""
    lora_dir = Path("models/loras")
    
    if not lora_dir.exists():
        return ["None"]
    
    characters = ["None"]
    for lora_path in lora_dir.iterdir():
        if lora_path.is_dir():
            metadata_path = lora_path / 'metadata.json'
            if metadata_path.exists():
                with open(metadata_path) as f:
                    metadata = json.load(f)
                characters.append(metadata['character_name'])
    
    return characters

# Build interface
with gr.Blocks(
    title="AI Storyboard Generator",
    theme=gr.themes.Soft()
) as demo:
    
    gr.Markdown("""
    # 🎬 AI Storyboard Generator (DEBUG MODE)
    
    **System Info:**
    """)
    
    # Show system info
    cuda_info = f"- CUDA Available: {torch.cuda.is_available()}"
    if torch.cuda.is_available():
        cuda_info += f"\n- GPU: {torch.cuda.get_device_name(0)}"
        cuda_info += f"\n- VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB"
    else:
        cuda_info += "\n- ⚠️ **NO GPU DETECTED** - SDXL requires GPU with 12GB+ VRAM"
    
    gr.Markdown(cuda_info)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📝 Input")
            
            script_input = gr.Textbox(
                label="Script / Scene Description",
                placeholder="A detective stands in a rain-soaked alley at night...",
                lines=10
            )
            
            with gr.Row():
                num_shots_slider = gr.Slider(
                    minimum=1,
                    maximum=6,
                    value=3,
                    step=1,
                    label="Number of Shots (Start with 1-3 for testing)"
                )
                
                character_dropdown = gr.Dropdown(
                    choices=get_available_characters(),
                    value="None",
                    label="Character (optional)"
                )
            
            temporal_slider = gr.Slider(
                minimum=0.0,
                maximum=0.5,
                value=0.2,
                step=0.05,
                label="Temporal Consistency"
            )
            
            generate_btn = gr.Button(
                "🎬 Generate Storyboard",
                variant="primary",
                size="lg"
            )
        
        with gr.Column(scale=2):
            gr.Markdown("### 🎨 Output")
            
            summary_output = gr.Markdown(
                value="*Your storyboard will appear here...*"
            )
            
            gallery_output = gr.Gallery(
                label="Generated Shots",
                columns=2,
                rows=2,
                height=600
            )
            
            with gr.Row():
                contact_sheet_output = gr.Image(
                    label="Contact Sheet",
                    type="filepath"
                )
                
                pdf_output = gr.File(
                    label="PDF Storyboard"
                )
    
    # Connect button
    generate_btn.click(
        fn=generate_storyboard_ui,
        inputs=[
            script_input,
            num_shots_slider,
            character_dropdown,
            temporal_slider
        ],
        outputs=[
            summary_output,
            gallery_output,
            contact_sheet_output,
            pdf_output
        ]
    )

# Launch
if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 Starting AI Storyboard Generator (Debug Mode)")
    print("="*60)
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️  WARNING: No GPU detected!")
        print("   SDXL requires a GPU with at least 12GB VRAM")
        print("   The app may crash or be extremely slow")
    print("="*60 + "\n")
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )