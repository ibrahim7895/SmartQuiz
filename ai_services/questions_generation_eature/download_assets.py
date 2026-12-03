"""
Script to download FLAN-T5, LearningQ dataset, and Sentence Transformer locally.
Run this script ONCE on your local machine.
"""

import os
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

BASE_ASSETS_DIR = Path(os.getenv("QUESTION_ASSETS_DIR", str(Path(__file__).resolve().parent / "local_assets")))

DATASET_DIR = BASE_ASSETS_DIR / "dataset"


# Create directories if they don't exist

DATASET_DIR.mkdir(parents=True, exist_ok=True)


print("🚀 Starting local downloads... This may take a few minutes depending on your internet speed.\n")



# 2. Download LearningQ Dataset
print("2️⃣ Downloading LearningQ Dataset...")
# Using the working dataset ID from your previous Colab runs
dataset_id = "sidovic/LearningQ-qg"
dataset = load_dataset(dataset_id)
dataset.save_to_disk(str(DATASET_DIR))
print(f"✅ Dataset saved to: {DATASET_DIR}\n")

print("🎉 All assets downloaded and saved locally successfully!")
