# download_model.py
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import os
from pathlib import Path

MODEL_DIR = Path(os.getenv("QUESTION_MODEL_DIR", str(Path(__file__).resolve().parent / "local_assets" / "t5-model")))
MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("🚀 Downloading google/flan-t5-small to local folder...")
print("This may take a few minutes depending on your internet speed.")

# Download from Hugging Face
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

# Save locally
tokenizer.save_pretrained(str(MODEL_DIR))
model.save_pretrained(str(MODEL_DIR))

print(f"✅ Model and tokenizer successfully saved to: {MODEL_DIR}")
print("Please verify that 'spiece.model' is inside this folder.")
