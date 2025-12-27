# app.py
import os
from PIL import Image
import gradio as gr

# Import the updated modules
from cv import load_model, predict_image  # Ensure your file is named cv_inference.py or change this import
from nlp import get_prescriptions

# --- 1. Load Model at Startup ---
print("🚀 Initializing NAVA System...")
try:
    # Load the new EfficientNet-B0 model trained on 34 classes
    model, eval_tf, idx_to_class = load_model()
    print(f"✅ Model loaded successfully. Ready to detect {len(idx_to_class)} diseases.")
except Exception as e:
    print(f"❌ CRITICAL ERROR: Failed to load model: {e}")
    model = None
    idx_to_class = {}

# --- 2. Define the Pipeline ---
def inference_pipeline(image: Image.Image):
    """
    Orchestrates the CV -> NLP flow.
    1. Check inputs.
    2. Get Visual Prediction (Label + Status) from CV module.
    3. Get Text Prescription (Short + Detailed) from NLP module.
    """
    # Safety Checks
    if image is None:
        return None, "No Image", 0.0, "Waiting...", "", ""
    
    if model is None:
        return image, "System Error", 0.0, "Model Not Loaded", "Please check server logs.", ""

    # Step A: Computer Vision Inference
    # predict_image returns: (class_name, confidence_score, status_string)
    # status_string will be "HEALTHY", "DISEASE DETECTED", or "UNRELIABLE (Low Confidence)"
    predicted_class, confidence, status = predict_image(image, model, eval_tf, idx_to_class)

    # Step B: NLP Prescription Generation
    # We pass the status directly so NLP knows if it should give advice or a warning
    short_presc, detailed_presc = get_prescriptions(predicted_class, status)

    # Optional: Format the class name for cleaner display (e.g., "corn_common_rust" -> "Corn Common Rust")
    # We keep the raw 'predicted_class' for debugging in the first box if you prefer, 
    # but here is a cleaner version for display:
    if "UNRELIABLE" in status:
        display_label = f"Model Uncertain, Cannot Determine Condition"
    else:
        display_label = predicted_class.replace("_", " ").title()

    return image, display_label, confidence, status, short_presc, detailed_presc

# --- 3. Define the Interface ---
title = "NAVA — AI Agricultural Assistant (Prototype)"
description = """
**Next-Gen Agricultural Virtual Assistant**
Upload a leaf photo of **Rice, Corn, Tomato, Banana, Cassava, Cucumber, or Soybean**.

1. **CV Module:** Detects the specific disease from 34 supported classes.
2. **NLP Module:** Provides a rule-based summary and generates a detailed treatment plan using an LLM.
"""

# Custom CSS for a cleaner look
css = """
.gradio-container {background-color: #f0fdf4}
h1 {color: #2e7d32}
"""

demo = gr.Interface(
    fn=inference_pipeline,
    inputs=gr.Image(type="pil", label="Upload Leaf Photo"),
    outputs=[
        gr.Image(type="pil", label="Analyzed Image", height=300),
        gr.Textbox(label="Detected Condition", interactive=False, lines=2),
        gr.Number(label="AI Confidence (0-1)", interactive=False, precision=3),
        gr.Textbox(label="Diagnosis Status", interactive=False, lines=2),
        gr.Textbox(label="Short Rule-Based Prescription", interactive=False, lines=3),
        gr.Markdown(label="Detailed Treatment Plan (AI Generated)")
    ],
    title=title,
    description=description,
    # theme=gr.themes.Soft(),
    # allow_flagging="never"
)

if __name__ == "__main__":
    # Launch on all interfaces (0.0.0.0) so you can access it from your local machine
    # if running on a remote server.
    demo.launch(server_name="0.0.0.0", server_port=7880, share=False)