# nlp.py
"""
NLP service using Hugging Face Router Chat Completions.
Handles 7-crop disease dataset with EXACT class matching.

Requires:
  export HF_API_KEY="hf_xxx..."
  (optional) export HF_MODEL="meta-llama/Llama-3.1-8B-Instruct:novita"
"""

import os
import requests
import time
from typing import Tuple, Optional

# --- Configuration ---
HF_API_KEY = os.environ.get("HF_API_KEY")
HF_MODEL = os.environ.get("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct:novita")
ROUTER_CHAT_URL = "https://router.huggingface.co/v1/chat/completions"
REQUEST_TIMEOUT = 30
RETRY_DELAY = 1.0

# --- EXACT CLASS MATCHING DATABASE ---
# Keys match the 34 classes from the CV model exactly.
# Healthy classes are handled via logic, but included here for completeness/fallback.
DISEASE_TO_SHORT_PRESCRIPTION = {
    # BANANA
    "banana_sigatoka": "Apply fungicides like Propiconazole or Mancozeb. Remove and burn heavily infected leaves to reduce spread.",
    
    # CASSAVA
    "cassava_blight": "Use resistant varieties. Prune infected parts and disinfect tools. No direct chemical cure exists.",
    "cassava_mosaic": "Viral disease spread by whiteflies. Remove and destroy infected plants immediately. Control whiteflies with Neem oil.",
    
    # CORN
    "corn_cercospora_leaf_spot": "Apply fungicides containing Azoxystrobin or Mancozeb. Rotate crops and plow under infected debris.",
    "corn_common_rust": "Plant resistant hybrids. Apply fungicides like Propiconazole early if infection is severe.",
    "corn_northern_leaf_blight": "Use resistant hybrids. Apply foliar fungicides (e.g., Pyraclostrobin) at disease onset. Rotate crops.",
    "corn_smut": "Remove white galls before they turn black and rupture. Avoid injury to plants. Rotate crops for 2-3 years.",
    
    # CUCUMBER
    "cucumber_angular_leaf_spot": "Apply Copper-based sprays. Avoid overhead irrigation to keep leaves dry. Remove infected debris.",
    "cucumber_powdery_mildew": "Apply Sulfur-based fungicides or Neem oil. Improve air circulation. Remove severely infected leaves.",
    
    # RICE
    "rice_bacterial_leaf_blight": "Drain the field immediately. Apply Copper Oxychloride. Avoid excess Nitrogen fertilizer.",
    "rice_bacterial_leaf_streak": "No effective chemical cure. Use resistant varieties. Plow stubble after harvest. Avoid high nitrogen.",
    "rice_bacterial_panicle_blight": "Treat seeds with hot water (52°C) before planting. Remove infected crop residue. Use clean seeds.",
    "rice_blast": "Apply Tricyclazole or Isoprothiolane. Maintain water level in the field. Avoid late planting.",
    "rice_brown_spot": "Correction of soil nutrient deficiency (Potassium/Silicon) is key. Treat seeds with fungicides before planting.",
    "rice_dead_heart": "Caused by Stem Borer. Apply Cartap Hydrochloride or Fipronil granules. Use light traps to catch moths.",
    "rice_downy_mildew": "Drain excess water. Spray Metalaxyl or Mancozeb. destroy infected plants.",
    "rice_hispa": "Insect pest. Spray Chlorpyrifos or Quinalphos. Clip leaf tips of seedlings before transplanting.",
    "rice_tungro": "Viral disease spread by Green Leafhopper. Apply insecticides (Imidacloprid) to control the hopper. Remove infected plants.",
    
    # SOYBEAN
    "soybean_bacterial_blight": "Avoid cultivating when foliage is wet. Rotate crops. Copper fungicides may help if applied early.",
    "soybean_downy_mildew": "Plant resistant varieties. Rotate crops. Fungicides are rarely needed unless infection is severe.",
    
    # TOMATO
    "tomato_bacterial_leaf_spot": "Apply Copper-based bactericides + Mancozeb. Remove infected plants. Avoid overhead watering.",
    "tomato_early_blight": "Apply Chlorothalonil or Copper fungicides. Remove lower infected leaves. Stake plants to improve airflow.",
    "tomato_late_blight": "Very destructive. Remove infected plants immediately. Spray preventative fungicides (Mancozeb) regularly.",
    "tomato_leaf_mold": "Improve ventilation (stake/prune plants). Reduce humidity. Apply fungicides like Chlorothalonil.",
    "tomato_mosaic_virus": "Viral infection. Remove infected plants. Wash hands (tobacco users carry it). Control aphids.",
    "tomato_septoria_leaf_spot": "Remove lower leaves. Apply fungicides (Chlorothalonil/Copper). Mulch soil to prevent spore splash.",
    "tomato_yellow_leaf_curl_virus": "Spread by Whiteflies. Use reflective mulches. Remove infected plants. Use resistant varieties.",
}

def _parse_label(label: str) -> Tuple[str, str]:
    """
    Splits 'corn_common_rust' into ('Corn', 'Common Rust').
    """
    if not label: return ("Unknown Crop", "Unknown Condition")
    parts = label.split('_')
    if len(parts) >= 2:
        crop = parts[0].capitalize()
        condition = " ".join(parts[1:]).title()
        return crop, condition
    return ("Unknown Crop", label)

def get_short_prescription(predicted_label: str, status: str) -> str:
    """
    Strict Rule-Based Logic:
    1. Unreliable -> Warning
    2. Healthy -> Generic Advice
    3. Disease -> Database Lookup
    """
    # RULE 1: Low Confidence / Unreliable
    if 'UNRELIABLE' in status:
        return "⚠️ Confidence Low: The image is unclear or the disease is not recognized. We cannot provide a safe prescription."

    key = (predicted_label or "").lower()

    # RULE 2: Healthy Labels
    if "healthy" in key:
        return "✅ Plant is Healthy. No treatment needed. Maintain regular watering and monitoring."

    # RULE 3: Exact Disease Match
    # We look for the exact class key in our database
    if key in DISEASE_TO_SHORT_PRESCRIPTION:
        return DISEASE_TO_SHORT_PRESCRIPTION[key]

    # Fallback (Should rarely happen if CV classes match NLP keys)
    return "Disease detected, but no specific rule found. Please consult the detailed AI advice below."

# --- Prompt builder (LLM) ---
def _build_chat_messages(predicted_label: str, status: str) -> list:
    """
    Builds context-aware prompt for the LLM.
    """
    if 'UNRELIABLE' in status:
        return [
            {"role": "system", "content": "Respond strictly with: 'Unreliable image. Please upload a clearer photo.'"},
            {"role": "user", "content": "Image was unclear."}
        ]

    crop, disease = _parse_label(predicted_label)

    # Healthy Case
    if 'healthy' in disease.lower():
        return [
            {"role": "system", "content": "You are an agricultural expert. Respond concisely."},
            {"role": "user", "content": f"The {crop} leaf is healthy. Explicitly tell me 'Your crop is healthy' and suggest 1 general maintenance tip for {crop}."}
        ]

    # Disease Case
    system_msg = {
        "role": "system",
        "content": (
            "You are an expert agricultural extension officer. "
            f"The user is a farmer growing {crop}. "
            "Provide a clear, practical, numbered treatment plan. "
            "Include: 1. Immediate Action (Chemical/Organic), 2. Frequency/Timing, 3. Prevention for next season. "
            "Keep it concise and easy to read."
        )
    }
    user_msg = {
        "role": "user",
        "content": (
            f"My {crop} crop has {disease} (Technical name: {predicted_label}).\n"
            "What should I do? Give me a step-by-step plan in Markdown."
        )
    }
    return [system_msg, user_msg]

# --- API Interaction ---
def _extract_assistant_content(resp_json: dict) -> Optional[str]:
    try:
        choices = resp_json.get("choices", [])
        if not choices: return None
        content = choices[0].get("message", {}).get("content", "")
        return content if content else None
    except Exception:
        return None

def _call_router_chat(messages: list) -> Tuple[Optional[str], Optional[str]]:
    if not HF_API_KEY:
        return None, "HF_API_KEY not set"

    payload = {
        "model": HF_MODEL,
        "messages": messages,
        "temperature": 0.4,
        "max_new_tokens": 400,
    }
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}

    try:
        resp = requests.post(ROUTER_CHAT_URL, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
        if resp.status_code != 200:
            return None, f"HTTP {resp.status_code}: {resp.text}"
        
        content = _extract_assistant_content(resp.json())
        return content, None
    except Exception as e:
        return None, f"Network Error: {e}"

def generate_detailed_prescription_router(predicted_label: str, status: str) -> str:
    messages = _build_chat_messages(predicted_label, status)
    text, err = _call_router_chat(messages)
    
    if err:
        return f"**Error generating prescription:** {err}\n\n*Please rely on the short prescription above.*"
    return text

def get_prescriptions(predicted_label: str, status: str) -> Tuple[str, str]:
    """
    Main entry point.
    Returns (short_prescription, detailed_prescription)
    """
    # 1. Get Static Short Prescription (Instant)
    short = get_short_prescription(predicted_label, status)
    
    # 2. Get Dynamic Detailed Prescription (LLM)
    detailed = generate_detailed_prescription_router(predicted_label, status)
    
    return short, detailed

# Quick Test
if __name__ == "__main__":
    test_label = "rice_blast"
    print(f"--- Testing for {test_label} ---")
    s, d = get_prescriptions(test_label, "DISEASE DETECTED")
    print(f"SHORT: {s}")
    print(f"DETAILED:\n{d}")