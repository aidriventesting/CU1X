"""
Hugging Face Spaces API Usage Examples

This script demonstrates how to access a CU-1 detector deployed on Hugging Face Spaces
using both the Gradio Client and direct REST API calls.

Prerequisites:
    pip install gradio_client requests pillow
"""

import os
from pathlib import Path
from typing import Dict, List
import json

# ============================================================================
# METHOD 1: Gradio Client (Recommended - Easiest)
# ============================================================================

def use_gradio_client(space_name: str, image_path: str):
    """
    Access HF Space using Gradio Client (recommended method)
    
    Args:
        space_name: Your HF Space name (e.g., "username/cu1-detector")
        image_path: Path to image file
    """
    from gradio_client import Client
    
    print(f"Connecting to Hugging Face Space: {space_name}")
    client = Client(space_name)
    
    # Call the detect_ui_elements function with parameters
    # Order matches the Gradio interface inputs
    result = client.predict(
        image_path,           # input_image
        0.35,                 # confidence_threshold
        2,                    # line_thickness
        True,                 # enable_clip
        True,                 # enable_ocr
        False,                # enable_blip
        False,                # ocr_only
        "Only image & button" # blip_scope_choice
    )
    
    # Result is a tuple: (annotated_image_path, summary_text, json_data)
    annotated_image, summary, json_data = result
    
    print(f"\nAnnotated image saved at: {annotated_image}")
    print(f"\nSummary:\n{summary}")
    print(f"\nDetections: {len(json_data['detections'])} elements found")
    
    return annotated_image, summary, json_data


# ============================================================================
# METHOD 2: Direct REST API Call
# ============================================================================

def use_rest_api(space_name: str, image_path: str):
    """
    Access HF Space using direct REST API calls
    
    Args:
        space_name: Your HF Space name (e.g., "username/cu1-detector")
        image_path: Path to image file
    """
    import requests
    from PIL import Image
    import io
    import base64
    
    # HF Spaces API endpoint format
    api_url = f"https://{space_name.replace('/', '-')}.hf.space/api/predict"
    
    print(f"Calling API: {api_url}")
    
    # Read and encode image
    with open(image_path, "rb") as f:
        image_data = f.read()
    image_b64 = base64.b64encode(image_data).decode()
    
    # Prepare payload (matches Gradio inputs)
    payload = {
        "data": [
            f"data:image/png;base64,{image_b64}",  # image
            0.35,                                    # confidence_threshold
            2,                                       # line_thickness
            True,                                    # enable_clip
            True,                                    # enable_ocr
            False,                                   # enable_blip
            False,                                   # ocr_only
            "Only image & button"                    # blip_scope_choice
        ]
    }
    
    # Make request
    response = requests.post(api_url, json=payload)
    response.raise_for_status()
    
    result = response.json()
    
    # Extract results
    data = result["data"]
    annotated_image_b64 = data[0]  # Base64 image
    summary = data[1]               # Summary text
    json_data = data[2]             # JSON detections
    
    print(f"\nSummary:\n{summary}")
    print(f"\nDetections: {len(json_data['detections'])} elements found")
    
    # Decode annotated image
    if annotated_image_b64.startswith("data:image"):
        image_data = base64.b64decode(annotated_image_b64.split(",")[1])
        annotated_image = Image.open(io.BytesIO(image_data))
        annotated_image.save("output_annotated.png")
        print("\nAnnotated image saved as: output_annotated.png")
    
    return annotated_image_b64, summary, json_data


# ============================================================================
# METHOD 3: Using Hugging Face Inference API
# ============================================================================

def use_hf_inference_api(space_name: str, image_path: str, hf_token: str = None):
    """
    Access HF Space using Hugging Face Inference API
    
    Args:
        space_name: Your HF Space name (e.g., "username/cu1-detector")
        image_path: Path to image file
        hf_token: Optional HF API token for private spaces
    """
    import requests
    
    # Inference API endpoint
    api_url = f"https://api-inference.huggingface.co/models/{space_name}"
    
    headers = {}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    
    with open(image_path, "rb") as f:
        data = f.read()
    
    response = requests.post(api_url, headers=headers, data=data)
    response.raise_for_status()
    
    return response.json()


# ============================================================================
# Batch Processing Example
# ============================================================================

def batch_process_images(space_name: str, image_folder: str, output_folder: str):
    """
    Process multiple images using HF Space API
    
    Args:
        space_name: Your HF Space name
        image_folder: Folder containing images
        output_folder: Folder to save results
    """
    from gradio_client import Client
    import json
    
    client = Client(space_name)
    
    # Create output folder
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # Process all images
    image_files = list(Path(image_folder).glob("*.png")) + \
                  list(Path(image_folder).glob("*.jpg")) + \
                  list(Path(image_folder).glob("*.jpeg"))
    
    results = []
    
    for img_path in image_files:
        print(f"Processing: {img_path.name}")
        
        try:
            annotated, summary, json_data = client.predict(
                str(img_path),
                0.35,  # confidence_threshold
                2,     # line_thickness
                True,  # enable_clip
                True,  # enable_ocr
                False, # enable_blip
                False, # ocr_only
                "Only image & button"
            )
            
            # Save results
            result_file = Path(output_folder) / f"{img_path.stem}_results.json"
            with open(result_file, "w") as f:
                json.dump(json_data, f, indent=2)
            
            results.append({
                "image": img_path.name,
                "detections": len(json_data.get("detections", [])),
                "status": "success"
            })
            
            print(f"  ✓ Found {len(json_data.get('detections', []))} elements")
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
            results.append({
                "image": img_path.name,
                "status": "error",
                "error": str(e)
            })
    
    # Save batch summary
    summary_file = Path(output_folder) / "batch_summary.json"
    with open(summary_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nBatch processing complete! Results saved to: {output_folder}")
    return results


# ============================================================================
# Async Processing Example
# ============================================================================

async def async_process_image(space_name: str, image_path: str):
    """
    Async processing using aiohttp (for parallel processing)
    """
    import aiohttp
    import asyncio
    import base64
    
    api_url = f"https://{space_name.replace('/', '-')}.hf.space/api/predict"
    
    with open(image_path, "rb") as f:
        image_data = f.read()
    image_b64 = base64.b64encode(image_data).decode()
    
    payload = {
        "data": [
            f"data:image/png;base64,{image_b64}",
            0.35, 2, True, True, False, False, "Only image & button"
        ]
    }
    
    async with aiohttp.ClientSession() as session:
        async with session.post(api_url, json=payload) as response:
            result = await response.json()
            return result["data"]


# ============================================================================
# Main Usage Examples
# ============================================================================

if __name__ == "__main__":
    # Configuration
    SPACE_NAME = "YOUR_USERNAME/cu1-detector"  # Change this!
    IMAGE_PATH = "screenshot.png"              # Your test image
    
    print("=" * 70)
    print("CU-1 Detector - Hugging Face Spaces API Usage")
    print("=" * 70)
    
    # Example 1: Using Gradio Client (Easiest)
    print("\n📦 Method 1: Gradio Client")
    print("-" * 70)
    try:
        annotated, summary, json_data = use_gradio_client(SPACE_NAME, IMAGE_PATH)
        print("✓ Success!")
    except Exception as e:
        print(f"✗ Error: {e}")
    
    # Example 2: Using Direct REST API
    print("\n🌐 Method 2: Direct REST API")
    print("-" * 70)
    try:
        annotated, summary, json_data = use_rest_api(SPACE_NAME, IMAGE_PATH)
        print("✓ Success!")
    except Exception as e:
        print(f"✗ Error: {e}")
    
    # Example 3: Batch Processing
    print("\n📚 Method 3: Batch Processing")
    print("-" * 70)
    # Uncomment to run batch processing
    # batch_process_images(SPACE_NAME, "images/", "results/")
    
    print("\n" + "=" * 70)
    print("Examples complete! Check the output files.")
    print("=" * 70)

