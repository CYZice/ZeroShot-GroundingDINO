import os
import torch
import requests
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from huggingface_hub import snapshot_download

# Force disable symlinks for the session
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
local_model_path = "./local_model"

model_id = "IDEA-Research/grounding-dino-tiny"
device = "cuda" if torch.cuda.is_available() else "cpu"

def plot_results(image, scores, labels, boxes, save_path="prediction.jpg"):
    """
    Draws bounding boxes and labels on the image and saves it.
    """
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except IOError:
        font = ImageFont.load_default()

    for score, label, box in zip(scores, labels, boxes):
        box = [round(i, 2) for i in box.tolist()]
        x0, y0, x1, y1 = box
        draw.rectangle([x0, y0, x1, y1], outline="red", width=3)
        text = f"{label}: {round(score.item(), 3)}"
        
        # Calculate text size using getbbox (left, top, right, bottom)
        text_bbox = draw.textbbox((x0, y0), text, font=font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        
        draw.rectangle([x0, y0, x0 + text_width, y0 + text_height], fill="red")
        draw.text((x0, y0), text, fill="white", font=font)
    
    image.save(save_path)
    print(f"Visualization saved to {save_path}")

def run_baseline():
    print(f"Checking model at {local_model_path}...")
    if not os.path.exists(local_model_path) or not os.listdir(local_model_path):
        print(f"Downloading model to {local_model_path} (this may take a while)...")
        try:
            # Explicitly download with symlinks disabled
            snapshot_download(repo_id=model_id, local_dir=local_model_path, local_dir_use_symlinks=False)
            print("Download complete.")
        except Exception as e:
            print(f"Error downloading model: {e}")
            return
    else:
        print("Model found locally.")

    print(f"Loading model from local path: {local_model_path} on {device}...")
    try:
        processor = AutoProcessor.from_pretrained(local_model_path)
        model = AutoModelForZeroShotObjectDetection.from_pretrained(local_model_path).to(device)
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Download a sample image
    image_url = "http://images.cocodataset.org/val2017/000000039769.jpg" 
    try:
        print(f"Downloading image from {image_url}...")
        image = Image.open(requests.get(image_url, stream=True).raw).convert("RGB")
    except Exception as e:
        print(f"Error downloading image: {e}")
        return
    
    text_prompt = "cat. remote control."
    print(f"Prompt: '{text_prompt}'")
    
    print("Running inference...")
    inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=0.35,
        text_threshold=0.25,
        target_sizes=[image.size[::-1]]
    )

    print("\nDetections:")
    if len(results[0]["scores"]) == 0:
        print("No objects detected.")
    
    for score, label, box in zip(results[0]["scores"], results[0]["labels"], results[0]["boxes"]):
        box = [round(i, 2) for i in box.tolist()]
        print(f"Detected {label} with confidence {round(score.item(), 3)} at location {box}")

    # Visualize results
    if len(results[0]["scores"]) > 0:
        plot_results(image, results[0]["scores"], results[0]["labels"], results[0]["boxes"])


if __name__ == "__main__":
    run_baseline()
