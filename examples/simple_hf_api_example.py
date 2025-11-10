"""
Simple Hugging Face Spaces API Example

Quick start guide for accessing your deployed CU-1 detector on HF Spaces.
"""

from gradio_client import Client

# 1. Replace with your HF Space name
SPACE_NAME = "YOUR_USERNAME/cu1-detector"

# 2. Create client
client = Client(SPACE_NAME)

# 3. Predict (single image)
result = client.predict(
    "screenshot.png",     # Your image path
    0.35,                 # Confidence threshold
    2,                    # Line thickness
    True,                 # Enable CLIP
    True,                 # Enable OCR
    False,                # Enable BLIP
    False,                # OCR only
    "Only image & button" # BLIP scope
)

# 4. Get results
annotated_image, summary, detections = result

print(f"Found {detections['total_detections']} elements!")
print(f"Annotated image: {annotated_image}")

# 5. Access detection details
for det in detections['detections']:
    print(f"- {det['class_name']}: {det.get('text', 'N/A')}")

