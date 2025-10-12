"""
Gradio Web Interface for CU-1 UI Element Detector

This module provides a web interface for interactive UI element detection.
For API usage, see api.py
"""

import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import gradio as gr
import torch
from PIL import Image
from typing import Tuple
from cu1_detector import CU1Detector


def detect_ui_elements(
    image: Image.Image,
    confidence_threshold: float,
    line_thickness: int,
    enable_clip: bool,
    enable_ocr: bool,
    enable_blip: bool,
) -> Tuple[Image.Image, str, dict]:
    """
    Detect UI elements in the uploaded image for Gradio UI
    
    Args:
        image: Input PIL Image
        confidence_threshold: Minimum confidence score for detections
        line_thickness: Thickness of bounding box lines
        enable_clip: Enable CLIP classification
        enable_ocr: Enable OCR text extraction
        
    Returns:
        Annotated image, detection summary text, and raw detections JSON
    """
    try:
        if image is None:
            return None, "Please upload an image first."
        
        # Create detector with requested settings (BLIP controlled by UI)
        detector = CU1Detector(
            enable_clip=enable_clip,
            enable_ocr=enable_ocr,
            enable_blip=enable_blip
        )
        
        # Get annotated image
        annotated_image = detector.get_prediction_image(
            image,
            confidence_threshold=confidence_threshold,
            extract_content=enable_ocr,
            thickness=line_thickness,
            return_format="pil"
        )
        
        # Get detections (for summary) and full JSON payload
        results = detector.predict(image, confidence_threshold, extract_content=False)
        json_payload = detector.get_predictions_json(
            image,
            confidence_threshold=confidence_threshold,
            extract_content=enable_ocr
        )
        # Enrich JSON with parameters for transparency in UI mode
        json_payload["parameters"] = {
            "confidence_threshold": confidence_threshold,
            "enable_clip": enable_clip,
            "enable_ocr": enable_ocr,
            "enable_blip": enable_blip,
        }
        
        # Create summary with settings
        summary_lines = [
            f"**Total detections:** {len(results)}",
            "",
            "**Settings:**",
            f"- Confidence threshold: {confidence_threshold:.2f}",
            f"- CLIP classification: {'✅ Enabled' if enable_clip else '❌ Disabled'}",
            f"- OCR text extraction: {'✅ Enabled' if enable_ocr else '❌ Disabled'}"
        ]
        
        # Add type distribution if CLIP enabled
        if enable_clip and len(results) > 0:
            type_counts = {}
            for r in results:
                t = r.get('class_name', 'unknown')
                type_counts[t] = type_counts.get(t, 0) + 1
            
            summary_lines.append("")
            summary_lines.append("**Element types:**")
            for typ, count in sorted(type_counts.items(), key=lambda x: -x[1]):
                summary_lines.append(f"- {typ}: {count}")
        
        summary_text = "\n".join(summary_lines)
        
        return annotated_image, summary_text, json_payload
        
    except Exception as e:
        import traceback
        error_msg = f"**Error during detection:**\n\n```\n{str(e)}\n\n{traceback.format_exc()}\n```"
        print(error_msg)
        return None, error_msg, None


def create_gradio_interface():
    """Create and return the Gradio interface"""
    
    with gr.Blocks(title="CU-1 UI Element Detector", theme=gr.themes.Soft()) as interface:
        
        gr.Markdown("""
        # 🎯 CU-1 UI Element Detector
        
        Detect interactive elements in screenshots and UI mockups.
        
        **Features:**
        - 🔍 **RF-DETR** detects all interactive elements
        - 🏷️ **CLIP** classifies element types (button, input, text, etc.)
        - 📝 **OCR** extracts text content from elements
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(
                    type="pil",
                    label="Upload Screenshot",
                    height=400,
                    sources=["upload"]
                )
                
                with gr.Accordion("Detection Settings", open=True):
                    confidence_slider = gr.Slider(
                        minimum=0.1,
                        maximum=0.9,
                        value=0.35,
                        step=0.05,
                        label="Confidence Threshold",
                        info="Lower = more elements detected"
                    )
                    
                    thickness_slider = gr.Slider(
                        minimum=1,
                        maximum=6,
                        value=2,
                        step=1,
                        label="Box Line Thickness"
                    )
                
                with gr.Accordion("Feature Settings", open=True):
                    clip_checkbox = gr.Checkbox(
                        value=False,
                        label="Enable CLIP Classification",
                        info="Classify elements into types (slower but more informative)"
                    )
                    
                    ocr_checkbox = gr.Checkbox(
                        value=True,
                        label="Enable OCR Text Extraction",
                        info="Extract text content from elements"
                    )
                    blip_checkbox = gr.Checkbox(
                        value=False,
                        label="Enable BLIP Description",
                        info="Generate visual descriptions for icons (slower)"
                    )
                
                detect_button = gr.Button("🔍 Detect Elements", variant="primary", size="lg")
            
            with gr.Column(scale=1):
                output_image = gr.Image(
                    type="pil",
                    label="Detected Elements",
                    height=400
                )
                
                summary_output = gr.Markdown(label="Detection Summary")
                with gr.Accordion("Raw Results (JSON)", open=False):
                    json_output = gr.JSON(label="Detections JSON")
        
        # Connect button
        detect_button.click(
            fn=detect_ui_elements,
            inputs=[
                input_image,
                confidence_slider,
                thickness_slider,
                clip_checkbox,
                ocr_checkbox,
                blip_checkbox
            ],
            outputs=[output_image, summary_output, json_output]
        )
        
        # Performance tips
        gr.Markdown("""
        ---
        ### ⚡ Performance Tips
        
        - **Fast mode** (CLIP ❌, OCR ✅): ~30-40s - Good for text extraction
        - **Balanced mode** (CLIP ✅, OCR ✅): ~50-60s - Full classification + text
        - **Ultra-fast mode** (CLIP ❌, OCR ❌): ~25-35s - Just bounding boxes
        
        ### 📡 API Access
        
        For programmatic access, use the REST API:
        ```bash
        python api.py
        ```
        
        See `api.py` for API documentation and usage examples.
        """)
    
    return interface


if __name__ == "__main__":
    demo = create_gradio_interface()
    # Read configuration from environment with sensible defaults
    server_name = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")
    port_env = os.getenv("GRADIO_SERVER_PORT") or os.getenv("PORT")
    server_port = int(port_env) if port_env and port_env.isdigit() else None  # None => auto-pick free port
    share_env = os.getenv("GRADIO_SHARE", "false").lower()
    share = share_env in {"1", "true", "yes", "y"}

    try:
        demo.queue().launch(
            server_name=server_name,
            server_port=server_port,
            share=share
        )
    except OSError as e:
        # If a fixed port is requested but unavailable, retry with auto-selected free port
        if "Cannot find empty port" in str(e):
            demo.queue().launch(
                server_name=server_name,
                server_port=None,
                share=share
            )
        else:
            raise

