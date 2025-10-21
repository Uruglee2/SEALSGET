#!/usr/bin/env python3
"""
Point-E Web UI for Jetson Orin AGX
Author: Uruglee2
Date: 2025-10-20
"""

import sys, os
sys.path.insert(0, os.path.expanduser('~/point-e'))

import torch
import gradio as gr
import time
import numpy as np
from PIL import Image
from point_e.models.configs import MODEL_CONFIGS, model_from_config
from point_e.diffusion.configs import DIFFUSION_CONFIGS, diffusion_from_config
from point_e.diffusion.sampler import PointCloudSampler
from point_e.util.plotting import plot_point_cloud
from point_e.util.point_cloud import PointCloud

# Global variables for models
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
sampler = None
model_loaded = False

def load_models(quality_preset="balanced"):
    """Load models based on quality preset"""
    global sampler, model_loaded
    
    if model_loaded and quality_preset == "balanced":
        return "Models already loaded"
    
    print(f"Loading models for {quality_preset} quality...")
    
    # Quality settings
    quality_settings = {
        "fast": {"points": [1024, 2048], "model": "base40M"},
        "balanced": {"points": [2048, 8192], "model": "base40M"},
        "high": {"points": [4096, 16384], "model": "base1B"}
    }
    
    settings = quality_settings[quality_preset]
    
    try:
        # Load base model
        base_model = model_from_config(MODEL_CONFIGS[settings["model"]], device)
        base_model.eval()
        
        # Load upsampler
        upsampler = model_from_config(MODEL_CONFIGS['upsample'], device)
        upsampler.eval()
        
        # Create diffusions
        base_diff = diffusion_from_config(DIFFUSION_CONFIGS[settings["model"]])
        up_diff = diffusion_from_config(DIFFUSION_CONFIGS['upsample'])
        
        # Create sampler
        sampler = PointCloudSampler(
            device=device,
            models=[base_model, upsampler],
            diffusions=[base_diff, up_diff],
            num_points=settings["points"],
            aux_channels=['R', 'G', 'B'],
            guidance_scale=[3.0, 3.0],
        )
        
        model_loaded = True
        return f"✅ Models loaded for {quality_preset} quality"
        
    except Exception as e:
        return f"❌ Error loading models: {e}"

def generate_3d(prompt, quality, guidance_scale, seed):
    """Generate 3D point cloud from text prompt"""
    global sampler
    
    # Load models if needed
    if not model_loaded:
        status = load_models(quality)
        if "Error" in status:
            return None, None, status
    
    # Set seed for reproducibility
    if seed > 0:
        torch.manual_seed(seed)
        np.random.seed(seed)
    
    # Generate
    try:
        start_time = time.time()
        status_msg = f"Generating '{prompt}' on {device.type.upper()}..."
        
        # Generate point cloud
        samples = None
        
        # Try with text if model supports it
        try:
            for x in sampler.sample_batch_progressive(
                batch_size=1,
                model_kwargs=dict(texts=[prompt])
            ):
                samples = x
        except:
            # Fall back to generation without text
            status_msg += "\n(Using random generation - text not supported by model)"
            for x in sampler.sample_batch_progressive(batch_size=1):
                samples = x
        
        # Convert to point cloud
        pc = sampler.output_to_point_clouds(samples)[0]
        
        # Save PLY file
        os.makedirs('outputs', exist_ok=True)
        ply_path = f'outputs/{prompt.replace(" ", "_")}_{int(time.time())}.ply'
        pc.save_ply(ply_path)
        
        # Create visualization
        fig = plot_point_cloud(pc, grid_size=3)
        
        # Convert figure to image
        import io
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        img = Image.open(buf)
        
        elapsed = time.time() - start_time
        status_msg = f"✅ Generated in {elapsed:.1f}s\n"
        status_msg += f"Points: {pc.coords.shape[0]:,}\n"
        status_msg += f"File: {ply_path}"
        
        return img, ply_path, status_msg
        
    except Exception as e:
        return None, None, f"❌ Error: {e}"

def create_ui():
    """Create Gradio UI"""
    
    with gr.Blocks(title="Point-E 3D Generator", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🎨 Point-E 3D Generator - Jetson Orin AGX
        Generate 3D point clouds from text descriptions
        """)
        
        # Show device info
        device_info = f"**Device:** {'GPU - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}"
        if torch.cuda.is_available():
            device_info += f" ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB)"
        gr.Markdown(device_info)
        
        with gr.Row():
            with gr.Column(scale=1):
                # Input controls
                prompt = gr.Textbox(
                    label="Text Prompt",
                    placeholder="Enter description (e.g., 'a red car', 'a golden crown')",
                    value="a golden crown"
                )
                
                quality = gr.Radio(
                    label="Quality",
                    choices=["fast", "balanced", "high"],
                    value="balanced"
                )
                
                guidance_scale = gr.Slider(
                    label="Guidance Scale",
                    minimum=1.0,
                    maximum=10.0,
                    value=3.0,
                    step=0.5
                )
                
                seed = gr.Number(
                    label="Seed (0 for random)",
                    value=0,
                    precision=0
                )
                
                generate_btn = gr.Button("🚀 Generate 3D", variant="primary")
                
                # Status output
                status = gr.Textbox(label="Status", lines=3)
            
            with gr.Column(scale=2):
                # Output displays
                output_image = gr.Image(label="3D Visualization", type="pil")
                output_file = gr.File(label="Download PLY File")
        
        # Examples
        gr.Examples(
            examples=[
                ["a red sports car", "balanced", 3.0, 42],
                ["a golden crown", "high", 5.0, 123],
                ["a wooden chair", "fast", 3.0, 0],
                ["a ceramic vase", "balanced", 4.0, 99],
                ["a robot", "high", 3.0, 7],
            ],
            inputs=[prompt, quality, guidance_scale, seed],
        )
        
        # Connect the generation function
        generate_btn.click(
            fn=generate_3d,
            inputs=[prompt, quality, guidance_scale, seed],
            outputs=[output_image, output_file, status]
        )
        
        # Load models on startup
        demo.load(
            fn=lambda: load_models("balanced"),
            outputs=[status]
        )
    
    return demo

if __name__ == "__main__":
    print("Starting Point-E Web UI...")
    print(f"User: Uruglee2")
    print(f"Device: {device}")
    
    # Create and launch the UI
    demo = create_ui()
    
    # Launch with settings optimized for Jetson
    demo.launch(
        server_name="0.0.0.0",  # Allow external access
        server_port=7860,        # Default Gradio port
        share=False,             # Set to True for public URL
        show_error=True,
        quiet=False
    )
