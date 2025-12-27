# cv_inference.py
import os
from typing import Tuple
from PIL import Image

import torch
import torch.nn as nn
from torchvision import models, transforms

# Path to checkpoint (relative to project root)
MODEL_CHECKPOINT_PATH = os.environ.get("NAVA_MODEL_PATH", "./Model/EfficientNet-B0.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- CRITICAL: The exact alphabetical order from the training folder ---
CLASS_NAMES = [
    'banana_healthy', 'banana_sigatoka', 
    'cassava_blight', 'cassava_healthy', 'cassava_mosaic', 
    'corn_cercospora_leaf_spot', 'corn_common_rust', 'corn_healthy', 'corn_northern_leaf_blight', 'corn_smut', 
    'cucumber_angular_leaf_spot', 'cucumber_healthy', 'cucumber_powdery_mildew', 
    'rice_bacterial_leaf_blight', 'rice_bacterial_leaf_streak', 'rice_bacterial_panicle_blight', 'rice_blast', 'rice_brown_spot', 'rice_dead_heart', 'rice_downy_mildew', 'rice_healthy', 'rice_hispa', 'rice_tungro', 
    'soybean_bacterial_blight', 'soybean_downy_mildew', 'soybean_healthy', 
    'tomato_bacterial_leaf_spot', 'tomato_early_blight', 'tomato_healthy', 'tomato_late_blight', 'tomato_leaf_mold', 'tomato_mosaic_virus', 'tomato_septoria_leaf_spot', 'tomato_yellow_leaf_curl_virus'
]

def create_efficientnet_b0(num_classes: int):
    """
    Create EfficientNet-B0 with final linear layer adjusted for num_classes.
    """
    # Weights=None because we are loading our own trained weights
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model

def get_transforms():
    # Standard ImageNet normalization
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    
    # Matches the validation/test transforms from training
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)), # Explicitly 224x224 for B0
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])
    return eval_transform

# Load model
def load_model(checkpoint_path: str = MODEL_CHECKPOINT_PATH):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Initialize model architecture
    num_classes = len(CLASS_NAMES)
    model = create_efficientnet_b0(num_classes).to(device)
    
    try:
        # Load weights
        # Note: If you saved the model using torch.save(model.state_dict()), this works directly.
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
    except Exception as e:
        raise RuntimeError(f"Failed to load weights. Ensure the .pth file matches EfficientNet-B0 architecture. Error: {e}")

    model.eval()
    eval_tf = get_transforms()
    
    # Create index to class mapping from the list
    idx_to_class = {i: name for i, name in enumerate(CLASS_NAMES)}
    
    return model, eval_tf, idx_to_class

# Single-image inference function
def predict_image(img, model, eval_transform, idx_to_class, device=device) -> Tuple[str, float, str]:
    """
    img: PIL.Image.Image or str (path)
    returns: (predicted_class, confidence, health_status)
    """
    # Open if path
    if isinstance(img, str):
        if not os.path.exists(img):
            return "Error", 0.0, "File not found"
        try:
            image = Image.open(img).convert("RGB")
        except Exception as e:
            return "Error", 0.0, f"Cannot open image: {e}"
    else:
        image = img.convert("RGB")

    x = eval_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)
        conf, pred_idx = torch.max(probs, 1)

    predicted_class = idx_to_class[pred_idx.item()]
    confidence = conf.item()

    # Determine status
    # 0.85 is a reasonable threshold for a 34-class model
    CONFIDENCE_THRESHOLD = 0.85
    
    if confidence < CONFIDENCE_THRESHOLD:
        status = "UNRELIABLE (Low Confidence)"
    elif "healthy" in predicted_class.lower():
        status = "HEALTHY"
    else:
        status = "DISEASE DETECTED"

    return predicted_class, confidence, status

# Quick test
if __name__ == "__main__":
    print(f"Initializing CV Module on {device}...")
    try:
        model, eval_tf, idx_to_class = load_model()
        print(f"✅ Model loaded successfully. Total Classes: {len(idx_to_class)}")
        print(f"Class mapping: {idx_to_class}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")