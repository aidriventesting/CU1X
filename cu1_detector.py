"""
CU-1 UI Element Detector Library

This module provides a clean API for detecting UI elements in screenshots.
Can be used as a library by importing into other projects.

Usage:
    from cu1_detector import CU1Detector
    
    detector = CU1Detector()
    results = detector.predict(image_path)
    annotated_image = detector.get_prediction_image(image_path)
    json_results = detector.get_predictions_json(image_path)
"""

import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import torch
import cv2
import numpy as np
from PIL import Image
from typing import Union, List, Dict, Tuple, Optional
from pathlib import Path
from rfdetr.detr import RFDETRMedium
import easyocr
from transformers import BlipProcessor, BlipForConditionalGeneration, CLIPProcessor, CLIPModel


class CU1Detector:
    """
    CU-1 UI Element Detector
    
    Detects UI elements in screenshots and provides their bounding boxes,
    confidence scores, classes, and content (text or icon descriptions).
    """
    
    # UI Element classes - Optimized for Mobile Apps
    # Minimal set that covers all common mobile UI elements
    CLASSES = [
        'button',      # Boutons, FAB, chips, switches
        'input',       # Champs de texte, search bars
        'text',        # Labels, titres, paragraphes, descriptions
        'image',       # Images, icônes, avatars, illustrations
        'list_item',   # Items de liste, cards, tiles
        'navigation'   # Bottom nav, tabs, app bars, menus
    ]
    
    # Default box color (BGR format for OpenCV)
    BOX_COLOR = (0, 255, 0)  # Green
    
    def __init__(self, model_path: str = "model.pth", enable_ocr: bool = True, enable_blip: bool = True, enable_clip: bool = True):
        """
        Initialize the CU-1 Detector
        
        Args:
            model_path: Path to the RF-DETR model weights
            enable_ocr: Whether to enable OCR for text extraction
            enable_blip: Whether to enable BLIP for icon description
            enable_clip: Whether to enable CLIP for UI element classification
        """
        self.model_path = model_path
        self.enable_ocr = enable_ocr
        self.enable_blip = enable_blip
        self.enable_clip = enable_clip
        
        self.model = None
        self.ocr_reader = None
        self.blip_processor = None
        self.blip_model = None
        self.clip_processor = None
        self.clip_model = None
        
        # Load the detection model immediately
        self._load_detection_model()
    
    def _load_detection_model(self):
        """Load RF-DETR model"""
        if self.model is None:
            print("Loading RF-DETR model...")
            self.model = RFDETRMedium(pretrain_weights=self.model_path, resolution=1600)
            print("RF-DETR model loaded successfully!")
    
    def _load_ocr(self):
        """Load EasyOCR reader"""
        if self.enable_ocr and self.ocr_reader is None:
            print("Loading OCR reader...")
            self.ocr_reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available())
            print("OCR reader loaded successfully!")
    
    def _load_blip(self):
        """Load BLIP model for image captioning"""
        if self.enable_blip and (self.blip_processor is None or self.blip_model is None):
            print("Loading BLIP model for icon description...")
            self.blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
            # Use safetensors format to avoid torch.load vulnerability (CVE-2025-32434)
            self.blip_model = BlipForConditionalGeneration.from_pretrained(
                "Salesforce/blip-image-captioning-base",
                use_safetensors=True
            )
            if torch.cuda.is_available():
                self.blip_model = self.blip_model.to("cuda")
            print("BLIP model loaded successfully!")
    
    def _load_clip(self):
        """Load CLIP model for UI element classification"""
        if self.enable_clip and (self.clip_processor is None or self.clip_model is None):
            print("Loading CLIP model for UI element classification...")
            self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            # Use safetensors format to avoid torch.load vulnerability (CVE-2025-32434)
            self.clip_model = CLIPModel.from_pretrained(
                "openai/clip-vit-base-patch32",
                use_safetensors=True
            )
            if torch.cuda.is_available():
                self.clip_model = self.clip_model.to("cuda")
            print("CLIP model loaded successfully!")
    
    def _classify_with_clip(self, cropped_img: np.ndarray) -> int:
        """
        Classify UI element using CLIP
        
        Args:
            cropped_img: Cropped numpy array of the UI element
            
        Returns:
            Predicted class_id (0-7)
        """
        if cropped_img.size == 0:
            return 0  # Default to first class
        
        if not self.enable_clip:
            return 0  # No classification, return default
        
        self._load_clip()
        
        try:
            # Convert numpy array to PIL Image
            pil_img = Image.fromarray(cropped_img)
            
            # Create text prompts for each class - Optimized for mobile UI
            text_prompts = [
                "a mobile app button or interactive element",
                "a text input field or search bar in a mobile app",
                "text label, heading, or paragraph in a mobile app",
                "an image, icon, or avatar in a mobile app",
                "a list item, card, or tile in a mobile app",
                "a navigation bar, tab, or menu in a mobile app"
            ]
            
            # Process with CLIP
            inputs = self.clip_processor(
                text=text_prompts,
                images=pil_img,
                return_tensors="pt",
                padding=True
            )
            
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
            
            # Get predictions
            outputs = self.clip_model(**inputs)
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=1)
            
            # Get the class with highest probability
            predicted_class_id = probs.argmax().item()
            
            return predicted_class_id
            
        except Exception as clip_error:
            print(f"CLIP classification error: {clip_error}")
            return 0  # Fallback to default class
    
    def _extract_content(self, cropped_img: np.ndarray, class_name: str) -> str:
        """
        Extract content from a cropped box region
        
        Args:
            cropped_img: Cropped numpy array of the box region
            class_name: Class name of the detected element
            
        Returns:
            Extracted text content or icon description
        """
        if cropped_img.size == 0:
            return ""
        
        content = ""
        
        # Try OCR first for all elements
        if self.enable_ocr:
            self._load_ocr()
            try:
                ocr_results = self.ocr_reader.readtext(cropped_img, detail=0)
                content = " ".join(ocr_results).strip()
            except Exception as ocr_error:
                print(f"OCR error: {ocr_error}")
                content = ""
        
        # If no text found and it's an image or button (might be icon), use BLIP
        if not content and self.enable_blip and class_name in ['image', 'button', 'link']:
            self._load_blip()
            try:
                # Convert numpy array to PIL Image for BLIP
                pil_img = Image.fromarray(cropped_img)
                
                # Process with BLIP
                inputs = self.blip_processor(pil_img, return_tensors="pt")
                if torch.cuda.is_available():
                    inputs = {k: v.to("cuda") for k, v in inputs.items()}
                
                # Generate caption
                out = self.blip_model.generate(**inputs, max_length=50)
                caption = self.blip_processor.decode(out[0], skip_special_tokens=True)
                content = f"[Icon: {caption}]"
            except Exception as blip_error:
                print(f"BLIP error: {blip_error}")
                content = ""
        
        return content
    
    def _load_image(self, image: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
        """
        Load image from various formats
        
        Args:
            image: Image path, PIL Image, or numpy array
            
        Returns:
            Numpy array in RGB format
        """
        if isinstance(image, (str, Path)):
            # Load from file path
            pil_image = Image.open(image).convert('RGB')
            return np.array(pil_image)
        elif isinstance(image, Image.Image):
            # Convert PIL to numpy
            return np.array(image.convert('RGB'))
        elif isinstance(image, np.ndarray):
            # Already numpy array
            if len(image.shape) == 2:
                # Grayscale, convert to RGB
                return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 4:
                # RGBA, convert to RGB
                return cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            elif image.shape[2] == 3:
                # Check if BGR and convert to RGB if needed
                # Assume it's RGB if already 3 channels
                return image
        else:
            raise ValueError(f"Unsupported image type: {type(image)}")
    
    @torch.inference_mode()
    def predict(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        confidence_threshold: float = 0.35,
        extract_content: bool = True
    ) -> List[Dict]:
        """
        Detect UI elements and return detection results
        
        Args:
            image: Input image (path, PIL Image, or numpy array)
            confidence_threshold: Minimum confidence score for detections (0.0-1.0)
            extract_content: Whether to extract text content or icon descriptions
            
        Returns:
            List of detection dictionaries with keys:
                - box: Dict with x1, y1, x2, y2 coordinates
                - confidence: Confidence score (float)
                - class_id: Class ID (int)
                - class_name: Class name (str)
                - content: Extracted text or icon description (str, if extract_content=True)
        """
        # Load image
        img_array = self._load_image(image)
        
        # Run detection
        detections = self.model.predict(img_array, threshold=confidence_threshold)
        
        # Extract detection data
        boxes = detections.xyxy
        scores = detections.confidence
        class_ids = detections.class_id
        
        # Format results
        results = []
        for box, score, cls_id in zip(boxes.tolist(), scores.tolist(), class_ids.tolist()):
            x1, y1, x2, y2 = box
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Crop the box region for classification
            cropped_box = img_array[y1:y2, x1:x2]
            
            # Use CLIP to classify the UI element (if enabled)
            if self.enable_clip:
                predicted_class_id = self._classify_with_clip(cropped_box)
            else:
                # Fallback to RF-DETR's class_id (which is always 0 for CU-1)
                predicted_class_id = int(cls_id)
            
            # Get class name from predicted class_id
            class_name = self.CLASSES[predicted_class_id] if predicted_class_id < len(self.CLASSES) else "unknown"
            
            detection_dict = {
                "box": {
                    "x1": float(x1),
                    "y1": float(y1),
                    "x2": float(x2),
                    "y2": float(y2)
                },
                "confidence": float(score),
                "class_id": predicted_class_id,  # Use CLIP's classification
                "class_name": class_name
            }
            
            # Extract content if requested
            if extract_content:
                content = self._extract_content(cropped_box, class_name)
                detection_dict["content"] = content
            
            results.append(detection_dict)
        
        return results
    
    @torch.inference_mode()
    def get_predictions_json(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        confidence_threshold: float = 0.35,
        extract_content: bool = True
    ) -> Dict:
        """
        Get predictions in JSON-serializable format
        
        Args:
            image: Input image (path, PIL Image, or numpy array)
            confidence_threshold: Minimum confidence score for detections (0.0-1.0)
            extract_content: Whether to extract text content or icon descriptions
            
        Returns:
            Dictionary with:
                - detections: List of detection dictionaries
                - total_detections: Total number of detections
                - image_size: Dict with width and height
        """
        # Load image to get dimensions
        img_array = self._load_image(image)
        height, width = img_array.shape[:2]
        
        # Get predictions
        detections = self.predict(image, confidence_threshold, extract_content)
        
        return {
            "detections": detections,
            "total_detections": len(detections),
            "image_size": {
                "width": int(width),
                "height": int(height)
            }
        }
    
    @torch.inference_mode()
    def get_prediction_image(
        self,
        image: Union[str, Path, np.ndarray, Image.Image],
        confidence_threshold: float = 0.35,
        extract_content: bool = True,
        thickness: int = 3,
        font_scale: float = 0.5,
        return_format: str = "pil"
    ) -> Union[Image.Image, np.ndarray]:
        """
        Get annotated image with detection boxes drawn
        
        Args:
            image: Input image (path, PIL Image, or numpy array)
            confidence_threshold: Minimum confidence score for detections (0.0-1.0)
            extract_content: Whether to extract and display text content or icon descriptions
            thickness: Thickness of bounding box lines
            font_scale: Font scale for labels
            return_format: Return format - "pil" for PIL Image or "numpy" for numpy array
            
        Returns:
            Annotated image as PIL Image or numpy array (RGB)
        """
        # Load image
        img_array = self._load_image(image)
        
        # Run detection
        detections = self.model.predict(img_array, threshold=confidence_threshold)
        
        # Extract detection data
        boxes = detections.xyxy.tolist()
        scores = detections.confidence.tolist()
        class_ids = detections.class_id.tolist()
        
        # Classify and extract content if requested
        contents = []
        classified_class_ids = []
        
        for box, cls_id in zip(boxes, class_ids):
            x1, y1, x2, y2 = map(int, box)
            cropped_box = img_array[y1:y2, x1:x2]
            
            # Use CLIP to classify
            if self.enable_clip:
                predicted_class_id = self._classify_with_clip(cropped_box)
            else:
                predicted_class_id = int(cls_id)
            
            classified_class_ids.append(predicted_class_id)
            
            if extract_content:
                class_name = self.CLASSES[predicted_class_id] if predicted_class_id < len(self.CLASSES) else "unknown"
                content = self._extract_content(cropped_box, class_name)
                contents.append(content)
        
        # Use classified class_ids for drawing
        class_ids = classified_class_ids
        
        # Convert to BGR for OpenCV
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # Draw detections
        annotated_img = self._draw_detections(
            img_bgr, boxes, scores, class_ids,
            contents if extract_content else None,
            thickness, font_scale
        )
        
        # Convert back to RGB
        annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
        
        # Return in requested format
        if return_format.lower() == "pil":
            return Image.fromarray(annotated_img_rgb)
        else:
            return annotated_img_rgb
    
    def _draw_detections(
        self,
        image: np.ndarray,
        boxes: List[List[float]],
        scores: List[float],
        classes: List[int],
        contents: Optional[List[str]] = None,
        thickness: int = 3,
        font_scale: float = 0.5
    ) -> np.ndarray:
        """Draw detection boxes and labels on image"""
        img_with_boxes = image.copy()

        for idx, (box, score, cls_id) in enumerate(zip(boxes, scores, classes)):
            x1, y1, x2, y2 = map(int, box)

            # Draw rectangle
            cv2.rectangle(img_with_boxes, (x1, y1), (x2, y2), self.BOX_COLOR, thickness)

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
                self.BOX_COLOR,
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


# Convenience functions for quick usage
_global_detector = None

def get_detector(model_path: str = "model.pth", enable_ocr: bool = True, enable_blip: bool = True) -> CU1Detector:
    """
    Get or create a global detector instance
    
    Args:
        model_path: Path to the RF-DETR model weights
        enable_ocr: Whether to enable OCR for text extraction
        enable_blip: Whether to enable BLIP for icon description
        
    Returns:
        CU1Detector instance
    """
    global _global_detector
    if _global_detector is None:
        _global_detector = CU1Detector(model_path, enable_ocr, enable_blip)
    return _global_detector


def predict(image: Union[str, Path, np.ndarray, Image.Image], 
            confidence_threshold: float = 0.35,
            extract_content: bool = True) -> List[Dict]:
    """
    Quick prediction function using global detector
    
    Args:
        image: Input image (path, PIL Image, or numpy array)
        confidence_threshold: Minimum confidence score for detections
        extract_content: Whether to extract text content or icon descriptions
        
    Returns:
        List of detection dictionaries
    """
    detector = get_detector()
    return detector.predict(image, confidence_threshold, extract_content)


def get_predictions_json(image: Union[str, Path, np.ndarray, Image.Image],
                         confidence_threshold: float = 0.35,
                         extract_content: bool = True) -> Dict:
    """
    Quick JSON prediction function using global detector
    
    Args:
        image: Input image (path, PIL Image, or numpy array)
        confidence_threshold: Minimum confidence score for detections
        extract_content: Whether to extract text content or icon descriptions
        
    Returns:
        Dictionary with detections and metadata
    """
    detector = get_detector()
    return detector.get_predictions_json(image, confidence_threshold, extract_content)


def get_prediction_image(image: Union[str, Path, np.ndarray, Image.Image],
                         confidence_threshold: float = 0.35,
                         extract_content: bool = True,
                         thickness: int = 3,
                         return_format: str = "pil") -> Union[Image.Image, np.ndarray]:
    """
    Quick annotated image function using global detector
    
    Args:
        image: Input image (path, PIL Image, or numpy array)
        confidence_threshold: Minimum confidence score for detections
        extract_content: Whether to extract and display content
        thickness: Thickness of bounding box lines
        return_format: Return format - "pil" or "numpy"
        
    Returns:
        Annotated image
    """
    detector = get_detector()
    return detector.get_prediction_image(image, confidence_threshold, extract_content, thickness, return_format=return_format)

