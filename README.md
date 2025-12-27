# 🍃 NAVA: Next-Gen Agricultural Virtual Assistant

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-UI-orange?logo=gradio&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-LLM-yellow?logo=huggingface&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Hardware](https://img.shields.io/badge/Training-NVIDIA%20A100-76b900?logo=nvidia&logoColor=white)

**NAVA** is an end-to-end AI system designed to assist farmers in diagnosing and treating plant diseases. It combines state-of-the-art **Computer Vision** for precise disease detection with **Generative AI** for providing actionable, context-aware treatment prescriptions.

---

## 🚀 Features

* **Multi-Crop Support:** Detects diseases in **7 major crops**: Rice, Corn, Tomato, Banana, Cassava, Cucumber, and Soybean.
* **Precision Computer Vision:** Uses a fine-tuned **EfficientNet-B0** model trained on a curated superset of **34 distinct disease classes**.
* **Hybrid NLP Pipeline:**
    * **Rule-Based:** Instant, safety-checked advice for common conditions.
    * **Generative AI:** Uses **Meta-Llama-3.1-8B-Instruct** to generate detailed, step-by-step treatment plans specific to the crop and disease.
* **Confidence Guardrails:** Automatically flags predictions with confidence **< 70%** as "Unreliable" to prevent misinformation.
* **User-Friendly UI:** Built with **Gradio** for accessible, browser-based interaction.

---

## 🛠️ Tech Stack

* **Deep Learning:** PyTorch, Torchvision
* **Model Architecture:** EfficientNet-B0 (Selected over ResNet50 & MobileNetV2)
* **Image Processing:** Albumentations, PIL, OpenCV
* **NLP/LLM:** Hugging Face Inference API (Llama-3.1-8B-Instruct)
* **Interface:** Gradio
* **Data Handling:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn

---

## 📊 Dataset & Methodology

### 1. Data Collection ("The Superset")
We constructed a robust dataset by aggregating multiple open-source repositories to ensure diversity in lighting, background noise, and field conditions.
* **Sources:** PlantVillage (Baseline), PlantWild V1 & V2 (Field data), PaddyDoctor (Rice), ASDID (Soybean), PlantDoc & FPDR.
* **Scope:** 7 Crops, 34 Classes.

### 2. Preprocessing
* **Class Balancing:** Applied a strict "300–700" rule. Classes with <300 images were pruned to ensure data quality; classes with >700 were undersampled to prevent bias.
* **Augmentation:** Applied geometric (Rotate, Flip) and environmental (Brightness, Gaussian Blur) augmentations via **Albumentations** to simulate real-world mobile photography.

### 3. Model Training & Infrastructure
We conducted a comparative study of three architectures: **ResNet50**, **EfficientNet-B0**, and **MobileNetV2**.

#### ⚡ Hardware Acceleration (NVIDIA A100)
All models were trained on a high-performance **NVIDIA A100 80GB GPU**.
* **Compute Precision:** Leveraged **Mixed Precision Training (AMP)** to reduce memory usage and accelerate throughput.
* **Batch Size:** The massive VRAM allowed for large batch sizes (64+), stabilizing batch normalization statistics.
* **Training Time:** The A100 significantly reduced training time per epoch, allowing for rapid hyperparameter tuning and extensive validation within limited time constraints.

---

## 💻 Installation & Usage

### Prerequisites
* Python 3.8+
* Git
* Hugging Face API Key (for NLP features)

### Setup Guide

1.  **Clone the Repository**
    ```bash
    git clone [https://github.com/SReigovind/NAVA-1.git](https://github.com/SReigovind/NAVA-1.git)
    cd NAVA-1
    ```

2.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Set Up API Key**
    You need a Hugging Face API key to run the Generative AI module.
    * **Linux/Mac:** `export HF_API_KEY="your_hf_token_here"`
    * **Windows (Powershell):** `$env:HF_API_KEY="your_hf_token_here"`

4.  **Run the Application**
    ```bash
    python app.py
    ```
    The interface will launch in your browser at `http://localhost:7860`.

---

## 📈 Model Performance

After extensive testing (10 Epochs), **EfficientNet-B0** was selected for production due to its superior balance of accuracy and computational efficiency.

| Model | Optimizer | Parameters | Selection Status |
| :--- | :--- | :--- | :--- |
| **EfficientNet-B0** | Adam | **5.3M** | ✅ **Selected** (Best Accuracy/Size ratio) |
| **ResNet50** | SGD | 25.6M | ❌ Baseline (High accuracy but heavy) |
| **MobileNetV2** | SGD | 3.4M | ❌ Lightweight (Lower stability) |

### Key Metrics
* **Overall Accuracy:** > 92% (Test Set)
* **Inference Speed:** < 10s per image (CPU)

---

## 📂 Project Structure

```bash
NAVA-Project/
├── app.py             # Main entry point (Gradio UI & orchestration)
├── cv.py              # Computer Vision inference logic & model loading
├── nlp.py             # NLP pipeline (Rule-based + Llama API integration)
├── requirements.txt   # Project dependencies
├── README.md          # Project documentation
├── Model/
│   └── EfficientNet-B0_history.json  # Model history
│   └── EfficientNet-B0_predictions.json  # Model prediction details
│   └── EfficientNet-B0.pth  # Trained model weights
```

---

## 📜 License
This project is open-source and available under the MIT License.

---

Built as part of the MSc AI/ML Final Project.