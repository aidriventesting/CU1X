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
import numpy as np
import cv2
import easyocr
import base64


def detect_ui_elements(
    image: Image.Image,
    confidence_threshold: float,
    line_thickness: int,
    enable_clip: bool,
    enable_ocr: bool,
    enable_blip: bool,
    ocr_only: bool,
    blip_scope_choice: str,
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
            return None, "Please upload an image first.", None

        # OCR-only branch mirrors API behavior
        if ocr_only:
            img_np = np.array(image)  # RGB
            reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
            ocr_results = reader.readtext(img_np, detail=1)

            detections = []
            for entry in ocr_results:
                if not isinstance(entry, (list, tuple)) or len(entry) < 3:
                    continue
                quad, text, conf = entry[0], entry[1], entry[2]
                if not isinstance(text, str) or not text.strip():
                    continue
                xs = [p[0] for p in quad]
                ys = [p[1] for p in quad]
                box = {
                    "x1": float(int(min(xs))),
                    "y1": float(int(min(ys))),
                    "x2": float(int(max(xs))),
                    "y2": float(int(max(ys)))
                }
                detections.append({
                    "box": box,
                    "confidence": float(conf) if conf is not None else 1.0,
                    "class_id": None,
                    "class_name": "",
                    "text": text.strip(),
                    "description": ""
                })

            # Annotate
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
            for det in detections:
                x1 = int(det["box"]["x1"]) ; y1 = int(det["box"]["y1"]) ; x2 = int(det["box"]["x2"]) ; y2 = int(det["box"]["y2"]) 
                cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), line_thickness)
                txt = det.get("text", "")
                if txt:
                    (tw, th), bl = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    ty = max(y1 - 10, th + 10)
                    cv2.rectangle(img_bgr, (x1, ty - th - bl - 4), (x1 + tw + 6, ty + bl - 4), (0, 180, 0), -1)
                    cv2.putText(img_bgr, txt, (x1 + 3, ty - bl - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

            annotated_pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))

            json_payload = {
                "success": True,
                "detections": detections,
                "total_detections": len(detections),
                "image_size": {"width": image.width, "height": image.height},
                "annotated_image": None,
                "parameters": {
                    "confidence_threshold": confidence_threshold,
                    "enable_clip": False,
                    "enable_ocr": False,
                    "enable_blip": False,
                    "blip_scope": None,
                    "ocr_only": True
                },
                "type_distribution": None
            }

            summary_lines = [
                f"**OCR-only mode**",
                f"**Total OCR texts:** {len(detections)}",
                "",
                "**Settings:**",
                f"- Confidence threshold: {confidence_threshold:.2f}",
                f"- CLIP classification: ❌ Disabled",
                f"- OCR text extraction: ✅ Enabled",
                f"- BLIP description: ❌ Disabled",
            ]
            summary_text = "\n".join(summary_lines)
            return annotated_pil, summary_text, json_payload

        # Map BLIP scope choice to internal value
        scope_value = "all" if (blip_scope_choice or "").lower().startswith("all") else "icons"

        # Detector path
        detector = CU1Detector(
            enable_clip=enable_clip,
            enable_ocr=enable_ocr,
            enable_blip=enable_blip
        )

        analysis = detector.analyze(
            image,
            confidence_threshold=confidence_threshold,
            extract_text=enable_ocr,
            use_clip=enable_clip,
            use_blip=enable_blip,
            merge_global_ocr=True,
            blip_scope=scope_value
        )

        # Annotated image using single-pass analysis
        annotated_image = detector.get_prediction_image(
            image,
            confidence_threshold=confidence_threshold,
            extract_content=True,
            thickness=line_thickness,
            return_format="pil",
            analysis=analysis
        )

        # Prepare detections JSON and type distribution
        detections = []
        type_counts = {}
        for det in analysis["detections"]:
            class_id = det.get("class_id") if enable_clip else None
            class_name = det.get("class_name") if enable_clip else ""
            if enable_clip and class_name:
                type_counts[class_name] = type_counts.get(class_name, 0) + 1
            detections.append({
                "box": det["box"],
                "confidence": det["confidence"],
                "class_id": class_id,
                "class_name": class_name,
                "text": det.get("text", "") if enable_ocr else "",
                "description": det.get("description", "") if enable_blip else "",
            })

        size = analysis["image_size"]
        json_payload = {
            "success": True,
            "detections": detections,
            "total_detections": len(detections),
            "image_size": size,
            "annotated_image": None,
            "parameters": {
                "confidence_threshold": confidence_threshold,
                "enable_clip": enable_clip,
                "enable_ocr": enable_ocr,
                "enable_blip": enable_blip,
                "blip_scope": (scope_value if enable_blip else None),
                "ocr_only": False,
            },
            "type_distribution": (type_counts if enable_clip else None)
        }

        # Create summary with settings
        summary_lines = [
            f"**Total detections:** {len(detections)}",
            "",
            "**Settings:**",
            f"- Confidence threshold: {confidence_threshold:.2f}",
            f"- CLIP classification: {'✅ Enabled' if enable_clip else '❌ Disabled'}",
            f"- OCR text extraction: {'✅ Enabled' if enable_ocr else '❌ Disabled'}",
            f"- BLIP description: {'✅ Enabled' if enable_blip else '❌ Disabled'}" + (f" (scope: {'All elements' if scope_value=='all' else 'Only image & button'})" if enable_blip else ""),
        ]

        # Add type distribution if CLIP enabled
        if enable_clip and len(detections) > 0:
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
                    ocr_only_checkbox = gr.Checkbox(
                        value=False,
                        label="OCR-only (skip detection/classification)",
                        info="Run OCR across the whole image and return OCR boxes only"
                    )
                    blip_scope_radio = gr.Radio(
                        choices=["Only image & button", "All elements"],
                        value="Only image & button",
                        label="BLIP Scope",
                        info="When CLIP is off, choose 'All elements' to force BLIP on all",
                        visible=False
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
        
        # Toggle BLIP scope visibility when BLIP is enabled/disabled
        blip_checkbox.change(
            fn=lambda v: gr.update(visible=v),
            inputs=blip_checkbox,
            outputs=blip_scope_radio
        )

        # Connect button
        detect_button.click(
            fn=detect_ui_elements,
            inputs=[
                input_image,
                confidence_slider,
                thickness_slider,
                clip_checkbox,
                ocr_checkbox,
                blip_checkbox,
                ocr_only_checkbox,
                blip_scope_radio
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

