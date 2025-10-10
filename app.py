import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'
os.environ['GRADIO_DEFAULT_LANG'] = 'en'

import gradio as gr
import torch
import cv2
import numpy as np
from PIL import Image
from typing import Tuple, List
from rfdetr.detr import RFDETRMedium
import easyocr
from transformers import BlipProcessor, BlipForConditionalGeneration

# UI Element classes
CLASSES = ['button', 'field', 'heading', 'iframe', 'image', 'label', 'link', 'text']

# Single color for all boxes (BGR format for OpenCV)
BOX_COLOR = (0, 255, 0)  # Green

# Global model variables
model = None
ocr_reader = None
blip_processor = None
blip_model = None

def load_model(model_path: str = "model.pth"):
    """Load RF-DETR model"""
    global model
    if model is None:
        print("Loading RF-DETR model...")
        model = RFDETRMedium(pretrain_weights=model_path, resolution=1600)
        print("Model loaded successfully!")
    return model

def load_ocr():
    """Load EasyOCR reader"""
    global ocr_reader
    if ocr_reader is None:
        print("Loading OCR reader...")
        ocr_reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
        print("OCR reader loaded successfully!")
    return ocr_reader

def load_blip():
    """Load BLIP model for image captioning"""
    global blip_processor, blip_model
    if blip_processor is None or blip_model is None:
        print("Loading BLIP model for icon description...")
        blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        if torch.cuda.is_available():
            blip_model = blip_model.to("cuda")
        print("BLIP model loaded successfully!")
    return blip_processor, blip_model

def draw_detections(
    image: np.ndarray,
    boxes: List[Tuple[int, int, int, int]],
    scores: List[float],
    classes: List[int],
    contents: List[str] = None,
    thickness: int = 3,
    font_scale: float = 0.5
) -> np.ndarray:
    """Draw detection boxes and labels on image"""
    img_with_boxes = image.copy()

    for idx, (box, score, cls_id) in enumerate(zip(boxes, scores, classes)):
        x1, y1, x2, y2 = map(int, box)

        # Draw rectangle
        cv2.rectangle(img_with_boxes, (x1, y1), (x2, y2), BOX_COLOR, thickness)

        # Prepare label with confidence score
        label = f"{score:.2f}"
        
        # Add content if available
        content = ""
        if contents and idx < len(contents) and contents[idx]:
            content = contents[idx]
            # Truncate long content for display
            if len(content) > 40:
                content = content[:37] + "..."

        # Calculate label size and position
        (label_width, label_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness=2
        )

        # Draw label background
        label_y = max(y1 - 10, label_height + 10)
        cv2.rectangle(
            img_with_boxes,
            (x1, label_y - label_height - baseline - 5),
            (x1 + label_width + 5, label_y + baseline - 5),
            BOX_COLOR,
            -1
        )

        # Draw label text (confidence score)
        cv2.putText(
            img_with_boxes,
            label,
            (x1 + 2, label_y - baseline - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness=2
        )
        
        # Draw content text below the box if available
        if content:
            content_font_scale = font_scale * 0.8
            (content_width, content_height), content_baseline = cv2.getTextSize(
                content, cv2.FONT_HERSHEY_SIMPLEX, content_font_scale, thickness=1
            )
            
            # Position content below the bottom of the box
            content_y = min(y2 + content_height + 15, img_with_boxes.shape[0] - 5)
            
            # Draw content background
            cv2.rectangle(
                img_with_boxes,
                (x1, content_y - content_height - content_baseline - 3),
                (x1 + content_width + 5, content_y + content_baseline),
                (0, 180, 0),  # Slightly darker green
                -1
            )
            
            # Draw content text
            cv2.putText(
                img_with_boxes,
                content,
                (x1 + 2, content_y - content_baseline - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                content_font_scale,
                (255, 255, 255),
                thickness=1
            )

    return img_with_boxes

def extract_content(cropped_img: np.ndarray, class_name: str, ocr_reader, blip_processor, blip_model) -> str:
    """
    Extract content from a cropped box region
    
    Args:
        cropped_img: Cropped numpy array of the box region
        class_name: Class name of the detected element
        ocr_reader: EasyOCR reader instance
        blip_processor: BLIP processor
        blip_model: BLIP model
        
    Returns:
        Extracted text content or icon description
    """
    if cropped_img.size == 0:
        return ""
    
    content = ""
    
    # Try OCR first for all elements
    try:
        ocr_results = ocr_reader.readtext(cropped_img, detail=0)
        content = " ".join(ocr_results).strip()
    except Exception as ocr_error:
        print(f"OCR error: {ocr_error}")
        content = ""
    
    # If no text found and it's an image or button (might be icon), use BLIP
    if not content and class_name in ['image', 'button', 'link']:
        try:
            # Convert numpy array to PIL Image for BLIP
            pil_img = Image.fromarray(cropped_img)
            
            # Process with BLIP
            inputs = blip_processor(pil_img, return_tensors="pt")
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
            # Generate caption
            out = blip_model.generate(**inputs, max_length=50)
            caption = blip_processor.decode(out[0], skip_special_tokens=True)
            content = f"[Icon: {caption}]"
        except Exception as blip_error:
            print(f"BLIP error: {blip_error}")
            content = ""
    
    return content

@torch.inference_mode()
def detect_ui_elements_api(
    image: Image.Image,
    confidence_threshold: float = 0.35
) -> dict:
    """
    Detect UI elements and return box data with text content or icon descriptions
    
    Args:
        image: Input PIL Image
        confidence_threshold: Minimum confidence score for detections
        
    Returns:
        Dictionary with detection boxes, scores, classes, and content
    """
    try:
        if image is None:
            return {"error": "Please upload an image first.", "detections": []}
        
        # Load models
        model = load_model()
        ocr = load_ocr()
        blip_proc, blip_mdl = load_blip()
        
        # Convert PIL to numpy array (RGB)
        img_array = np.array(image)
        
        # Run detection (returns supervision Detections object)
        detections = model.predict(img_array, threshold=confidence_threshold)
        
        # Extract detection data
        filtered_boxes = detections.xyxy  # Bounding boxes in xyxy format
        filtered_scores = detections.confidence  # Confidence scores
        filtered_classes = detections.class_id  # Class IDs
        
        # Format results as list of detection objects with content extraction
        results = []
        for box, score, cls_id in zip(filtered_boxes.tolist(), filtered_scores.tolist(), filtered_classes.tolist()):
            x1, y1, x2, y2 = box
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Get class name
            class_name = CLASSES[int(cls_id)] if int(cls_id) < len(CLASSES) else "unknown"
            
            # Crop the box region from the image
            cropped_box = img_array[y1:y2, x1:x2]
            
            # Extract content (text or icon description)
            content = extract_content(cropped_box, class_name, ocr, blip_proc, blip_mdl)
            
            results.append({
                "box": {
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2)
                },
                "confidence": float(score),
                "class_id": int(cls_id),
                "class_name": class_name,
                "content": content
            })
        
        return {
            "detections": results,
            "total_detections": len(results)
        }
        
    except Exception as e:
        import traceback
        error_msg = f"Error during detection: {str(e)}\n{traceback.format_exc()}"
        print(error_msg)  # Also print to logs
        return {"error": error_msg, "detections": []}

@torch.inference_mode()
def detect_ui_elements(
    image: Image.Image,
    confidence_threshold: float,
    line_thickness: int
) -> Tuple[Image.Image, str]:
    """
    Detect UI elements in the uploaded image

    Args:
        image: Input PIL Image
        confidence_threshold: Minimum confidence score for detections
        line_thickness: Thickness of bounding box lines

    Returns:
        Annotated image and detection summary text
    """
    try:
        if image is None:
            return None, "Please upload an image first."

        # Load models
        model = load_model()
        ocr = load_ocr()
        blip_proc, blip_mdl = load_blip()

        # Convert PIL to numpy array (RGB)
        img_array = np.array(image)

        # Convert RGB to BGR for OpenCV
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        # Run detection (returns supervision Detections object)
        detections = model.predict(img_array, threshold=confidence_threshold)

        # Extract detection data
        filtered_boxes = detections.xyxy  # Bounding boxes in xyxy format
        filtered_scores = detections.confidence  # Confidence scores
        filtered_classes = detections.class_id  # Class IDs

        # Extract content for each detection
        contents = []
        for box, cls_id in zip(filtered_boxes.tolist(), filtered_classes.tolist()):
            x1, y1, x2, y2 = map(int, box)
            class_name = CLASSES[int(cls_id)] if int(cls_id) < len(CLASSES) else "unknown"
            
            # Crop the box region from the image
            cropped_box = img_array[y1:y2, x1:x2]
            
            # Extract content (text or icon description)
            content = extract_content(cropped_box, class_name, ocr, blip_proc, blip_mdl)
            contents.append(content)

        # Draw detections with content
        annotated_img = draw_detections(
            img_bgr,
            filtered_boxes.tolist(),
            filtered_scores.tolist(),
            filtered_classes.tolist(),
            contents=contents,
            thickness=line_thickness
        )

        # Convert back to RGB for display
        annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
        annotated_pil = Image.fromarray(annotated_img_rgb)

        # Create summary text
        summary_text = f"**Total detections:** {len(filtered_boxes)}"

        return annotated_pil, summary_text

    except Exception as e:
        import traceback
        error_msg = f"**Error during detection:**\n\n```\n{str(e)}\n\n{traceback.format_exc()}\n```"
        print(error_msg)  # Also print to logs
        return None, error_msg

# Gradio interface
with gr.Blocks(title="CU-1 UI Element Detector", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # CU-1 UI Element Detector

    Upload a screenshot or UI mockup to automatically detect elements.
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
                    info="Higher values = fewer but more confident detections"
                )

                thickness_slider = gr.Slider(
                    minimum=1,
                    maximum=6,
                    value=2,
                    step=1,
                    label="Box Line Thickness"
                )

            detect_button = gr.Button("Detect Elements", variant="primary", size="lg")

        with gr.Column(scale=1):
            output_image = gr.Image(
                type="pil",
                label="Detected Elements",
                height=400
            )

            summary_output = gr.Markdown(label="Detection Summary")


    # Connect button
    detect_button.click(
        fn=detect_ui_elements,
        inputs=[input_image, confidence_slider, thickness_slider],
        outputs=[output_image, summary_output]
    )
    
    # Add API endpoint for returning boxes as JSON
    gr.Markdown("---")
    gr.Markdown("### API Endpoint")
    gr.Markdown("Access the API at `/api/detect_boxes` to get box coordinates with text content or icon descriptions.")
    
    with gr.Row(visible=False):  # Hidden component for API access
        api_image_input = gr.Image(type="pil", label="API Image Input")
        api_confidence = gr.Number(value=0.35, label="Confidence Threshold")
        api_output = gr.JSON(label="Detection Results")
        
        # Create API endpoint
        api_image_input.change(
            fn=detect_ui_elements_api,
            inputs=[api_image_input, api_confidence],
            outputs=api_output,
            api_name="detect_boxes"
        )

# Launch
if __name__ == "__main__":
    demo.queue().launch(share=False)