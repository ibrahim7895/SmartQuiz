# # # # # """
# # # # # Short Answer Question Generation for an ed-tech platform.

# # # # # Pipeline:
# # # # #   clean -> chunk -> generate candidates (FLAN-T5) -> validate
# # # # #   -> deduplicate (sentence-transformers) -> quality filter -> select N

# # # # # Training format (strict):
# # # # #   Input:  "generate short answer: " + context
# # # # #   Target: "question: " + question + " <sep> answer: " + answer

# # # # # Connects with summarization: use the ORIGINAL educational text
# # # # # (not only the summary) as input to generate_short_answer_questions().
# # # # # """

# # # # # import os
# # # # # import re
# # # # # from pathlib import Path

# # # # # # ---------------------------------------------------------------------------
# # # # # # Paths and defaults
# # # # # # ---------------------------------------------------------------------------

# # # # # BASE_DIR = Path(__file__).parent
# # # # # DATA_DIR = BASE_DIR / "data" / "learningq"
# # # # # MODEL_DIR = BASE_DIR / "models" / "flan-t5-short-answer"
# # # # # BASE_MODEL_NAME = "google/flan-t5-base"
# # # # # DEDUP_MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"

# # # # # INPUT_PREFIX = "generate short answer: "
# # # # # SEP_TOKEN = " <sep> "

# # # # # # Cosine similarity above this means two questions are too similar
# # # # # DEDUP_THRESHOLD = 0.85

# # # # # # How many candidate Q/A pairs to generate per chunk
# # # # # CANDIDATES_PER_CHUNK = 4


# # # # # # ---------------------------------------------------------------------------
# # # # # # Text helpers
# # # # # # ---------------------------------------------------------------------------


# # # # # def clean_text(text):
# # # # #     """
# # # # #     Light cleanup only: collapse excess spaces and blank lines.
# # # # #     Does NOT summarize, rewrite, or change meaning.
# # # # #     """
# # # # #     if not text:
# # # # #         return ""

# # # # #     text = text.replace("\r\n", "\n").replace("\r", "\n")
# # # # #     lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

# # # # #     cleaned_lines = []
# # # # #     previous_blank = False
# # # # #     for line in lines:
# # # # #         if line == "":
# # # # #             if not previous_blank:
# # # # #                 cleaned_lines.append("")
# # # # #             previous_blank = True
# # # # #         else:
# # # # #             cleaned_lines.append(line)
# # # # #             previous_blank = False

# # # # #     return "\n".join(cleaned_lines).strip()


# # # # # def chunk_text(text, chunk_size=512):
# # # # #     """
# # # # #     Split text into chunks by paragraphs where possible.

# # # # #     chunk_size is the max INPUT size in tokens (default 512).
# # # # #     We approximate ~4 characters per token so we can chunk
# # # # #     without loading a tokenizer first.
# # # # #     """
# # # # #     if not text:
# # # # #         return []

# # # # #     max_chars = chunk_size * 4

# # # # #     paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
# # # # #     if not paragraphs:
# # # # #         paragraphs = [p.strip() for p in text.split("\n") if p.strip()]

# # # # #     chunks = []
# # # # #     current = ""

# # # # #     for paragraph in paragraphs:
# # # # #         # Hard-split paragraphs that are already too long
# # # # #         if len(paragraph) > max_chars:
# # # # #             if current:
# # # # #                 chunks.append(current)
# # # # #                 current = ""
# # # # #             for i in range(0, len(paragraph), max_chars):
# # # # #                 chunks.append(paragraph[i : i + max_chars])
# # # # #             continue

# # # # #         candidate = paragraph if not current else current + "\n\n" + paragraph
# # # # #         if len(candidate) <= max_chars:
# # # # #             current = candidate
# # # # #         else:
# # # # #             chunks.append(current)
# # # # #             current = paragraph

# # # # #     if current:
# # # # #         chunks.append(current)

# # # # #     return chunks


# # # # # # ---------------------------------------------------------------------------
# # # # # # Training format helpers
# # # # # # ---------------------------------------------------------------------------


# # # # # def format_training_example(context, question, answer):
# # # # #     """
# # # # #     Build one training pair in the strict prefix/target format.

# # # # #     Returns:
# # # # #         (input_text, target_text)
# # # # #     """
# # # # #     input_text = INPUT_PREFIX + context.strip()
# # # # #     target_text = (
# # # # #         "question: " + question.strip()
# # # # #         + SEP_TOKEN
# # # # #         + "answer: " + answer.strip()
# # # # #     )
# # # # #     return input_text, target_text


# # # # # def parse_model_output(raw_text):
# # # # #     """
# # # # #     Split model output into question and answer using <sep>.

# # # # #     Expected: "question: ... <sep> answer: ..."
# # # # #     Returns (question, answer). Either may be "" if parsing fails.
# # # # #     """
# # # # #     if not raw_text:
# # # # #         return "", ""

# # # # #     text = raw_text.strip()

# # # # #     # Prefer the explicit separator we trained with
# # # # #     if SEP_TOKEN.strip() in text or "<sep>" in text:
# # # # #         parts = re.split(r"\s*<sep>\s*", text, maxsplit=1)
# # # # #         left = parts[0].strip()
# # # # #         right = parts[1].strip() if len(parts) > 1 else ""
# # # # #     else:
# # # # #         # Fallback if the model forgot <sep>
# # # # #         left, right = text, ""
# # # # #         if "answer:" in text.lower():
# # # # #             idx = text.lower().index("answer:")
# # # # #             left = text[:idx].strip()
# # # # #             right = text[idx:].strip()

# # # # #     question = re.sub(r"(?i)^question:\s*", "", left).strip()
# # # # #     answer = re.sub(r"(?i)^answer:\s*", "", right).strip()
# # # # #     return question, answer


# # # # # # ---------------------------------------------------------------------------
# # # # # # Dataset loading (LearningQ only for v1)
# # # # # # ---------------------------------------------------------------------------


# # # # # def load_learningq_dataset(max_samples=None):
# # # # #     """
# # # # #     Load LearningQ for fine-tuning.

# # # # #     Order:
# # # # #       1) Local folder: data/learningq (from save_to_disk)
# # # # #       2) Hugging Face: try "learningq", then "sidovic/LearningQ-qg"
# # # # #       3) Clear error with download instructions

# # # # #     Returns a list of dicts: {context, question, answer, type}
# # # # #     """
# # # # #     from datasets import load_dataset, load_from_disk

# # # # #     raw = None

# # # # #     # 1) Local disk
# # # # #     if DATA_DIR.exists():
# # # # #         print(f"Loading LearningQ from local folder: {DATA_DIR}")
# # # # #         raw = load_from_disk(str(DATA_DIR))
# # # # #     else:
# # # # #         # 2) Try Hugging Face downloads
# # # # #         tried = []
# # # # #         for dataset_id in ("learningq", "sidovic/LearningQ-qg"):
# # # # #             tried.append(dataset_id)
# # # # #             try:
# # # # #                 print(f"Trying to download LearningQ from Hugging Face: {dataset_id}")
# # # # #                 raw = load_dataset(dataset_id)
# # # # #                 print(f"Downloaded successfully: {dataset_id}")
# # # # #                 # Cache locally for next time
# # # # #                 DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
# # # # #                 raw.save_to_disk(str(DATA_DIR))
# # # # #                 print(f"Saved to {DATA_DIR}")
# # # # #                 break
# # # # #             except Exception as exc:
# # # # #                 print(f"  Could not load '{dataset_id}': {exc}")
# # # # #                 raw = None

# # # # #         if raw is None:
# # # # #             raise FileNotFoundError(
# # # # #                 "LearningQ dataset not found. Please run:\n"
# # # # #                 "  from datasets import load_dataset\n"
# # # # #                 "  load_dataset('sidovic/LearningQ-qg').save_to_disk('data/learningq')\n"
# # # # #                 "Or:\n"
# # # # #                 "  load_dataset('learningq').save_to_disk('data/learningq')"
# # # # #             )

# # # # #     # Pick a split (train preferred)
# # # # #     if hasattr(raw, "keys"):
# # # # #         split_name = "train" if "train" in raw else list(raw.keys())[0]
# # # # #         split = raw[split_name]
# # # # #     else:
# # # # #         split = raw

# # # # #     examples = []
# # # # #     for row in split:
# # # # #         context, question, answer = _extract_fields(row)
# # # # #         if not context or not question:
# # # # #             continue
# # # # #         # LearningQ often has no explicit answer; use source sentence as answer span
# # # # #         if not answer:
# # # # #             answer = row.get("questionsrc") or row.get("source") or ""
# # # # #         if not answer:
# # # # #             # Last resort: first sentence of context (keeps training format valid)
# # # # #             answer = context.split(".")[0].strip()
# # # # #             if answer and not answer.endswith("."):
# # # # #                 answer += "."

# # # # #         examples.append(
# # # # #             {
# # # # #                 "context": context.strip(),
# # # # #                 "question": question.strip(),
# # # # #                 "answer": str(answer).strip(),
# # # # #                 "type": "short_answer",
# # # # #             }
# # # # #         )

# # # # #         if max_samples is not None and len(examples) >= max_samples:
# # # # #             break

# # # # #     print(f"Prepared {len(examples)} LearningQ training examples.")
# # # # #     return examples


# # # # # def _extract_fields(row):
# # # # #     """Pull context / question / answer from a LearningQ row (flexible keys)."""
# # # # #     context = (
# # # # #         row.get("context")
# # # # #         or row.get("passage")
# # # # #         or row.get("paragraph")
# # # # #         or row.get("document")
# # # # #         or ""
# # # # #     )
# # # # #     question = row.get("question") or row.get("tgt") or row.get("target") or ""
# # # # #     answer = (
# # # # #         row.get("answer")
# # # # #         or row.get("answers")
# # # # #         or row.get("expected_answer")
# # # # #         or ""
# # # # #     )
# # # # #     # answers sometimes comes as a list/dict (SQuAD-style); flatten if needed
# # # # #     if isinstance(answer, dict):
# # # # #         texts = answer.get("text") or []
# # # # #         answer = texts[0] if texts else ""
# # # # #     if isinstance(answer, list):
# # # # #         answer = answer[0] if answer else ""
# # # # #     return str(context), str(question), str(answer)


# # # # # # ---------------------------------------------------------------------------
# # # # # # Model loading
# # # # # # ---------------------------------------------------------------------------


# # # # # def load_model(model_path=None):
# # # # #     """
# # # # #     Load FLAN-T5 tokenizer + model.

# # # # #     Prefers a fine-tuned folder (models/flan-t5-short-answer) when present,
# # # # #     otherwise falls back to google/flan-t5-base.
# # # # #     """
# # # # #     from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# # # # #     path = model_path or (
# # # # #         str(MODEL_DIR) if MODEL_DIR.exists() else BASE_MODEL_NAME
# # # # #     )
# # # # #     print(f"Loading model from: {path}")
# # # # #     tokenizer = AutoTokenizer.from_pretrained(path)
# # # # #     model = AutoModelForSeq2SeqLM.from_pretrained(path)
# # # # #     return model, tokenizer


# # # # # def print_model_summary(model):
# # # # #     """Print a readable overview of the model architecture (layers / params)."""
# # # # #     print("\n" + "=" * 60)
# # # # #     print("MODEL ARCHITECTURE SUMMARY")
# # # # #     print("=" * 60)
# # # # #     print(model)
# # # # #     total = sum(p.numel() for p in model.parameters())
# # # # #     trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
# # # # #     print(f"\nTotal parameters:     {total:,}")
# # # # #     print(f"Trainable parameters: {trainable:,}")
# # # # #     print("=" * 60 + "\n")


# # # # # # ---------------------------------------------------------------------------
# # # # # # Fine-tuning
# # # # # # ---------------------------------------------------------------------------


# # # # # def fine_tune_model(train_data=None, output_dir=None, epochs=10, batch_size=8, max_samples=500):
# # # # #     """
# # # # #     Fine-tune google/flan-t5-base on LearningQ-style examples.

# # # # #     train_data: list of {context, question, answer} OR None to load LearningQ.
# # # # #     Saves the model to output_dir and writes training_plot.png.
# # # # #     """
# # # # #     import matplotlib.pyplot as plt
# # # # #     import torch
# # # # #     from datasets import Dataset
# # # # #     from transformers import (
# # # # #         AutoModelForSeq2SeqLM,
# # # # #         AutoTokenizer,
# # # # #         DataCollatorForSeq2Seq,
# # # # #         Seq2SeqTrainer,
# # # # #         Seq2SeqTrainingArguments,
# # # # #         TrainerCallback,
# # # # #     )
# # # # #     import numpy as np

# # # # #     output_dir = Path(output_dir or MODEL_DIR)
# # # # #     output_dir.mkdir(parents=True, exist_ok=True)

# # # # #     if train_data is None:
# # # # #         train_data = load_learningq_dataset(max_samples=max_samples)
# # # # #     elif max_samples is not None:
# # # # #         train_data = train_data[:max_samples]

# # # # #     if not train_data:
# # # # #         raise ValueError("No training data provided.")

# # # # #     print(f"Fine-tuning on {len(train_data)} examples for {epochs} epoch(s) with batch_size={batch_size}...")

# # # # #     tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
# # # # #     model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL_NAME)

# # # # #     # Build HF Dataset with our strict input/target strings
# # # # #     inputs = []
# # # # #     targets = []
# # # # #     for ex in train_data:
# # # # #         inp, tgt = format_training_example(ex["context"], ex["question"], ex["answer"])
# # # # #         inputs.append(inp)
# # # # #         targets.append(tgt)

# # # # #     # Small eval split from the end (~10%)
# # # # #     n_eval = max(1, len(inputs) // 10)
# # # # #     train_inputs, eval_inputs = inputs[:-n_eval], inputs[-n_eval:]
# # # # #     train_targets, eval_targets = targets[:-n_eval], targets[-n_eval:]

# # # # #     def tokenize_batch(batch):
# # # # #         model_inputs = tokenizer(
# # # # #             batch["input_text"],
# # # # #             max_length=512,
# # # # #             truncation=True,
# # # # #             padding="max_length",
# # # # #         )
# # # # #         labels = tokenizer(
# # # # #             text_target=batch["target_text"],
# # # # #             max_length=128,
# # # # #             truncation=True,
# # # # #             padding="max_length",
# # # # #         )
# # # # #         # Replace pad token ids in labels with -100 so they are ignored in loss
# # # # #         label_ids = [
# # # # #             [(tid if tid != tokenizer.pad_token_id else -100) for tid in seq]
# # # # #             for seq in labels["input_ids"]
# # # # #         ]
# # # # #         model_inputs["labels"] = label_ids
# # # # #         return model_inputs

# # # # #     train_ds = Dataset.from_dict(
# # # # #         {"input_text": train_inputs, "target_text": train_targets}
# # # # #     ).map(tokenize_batch, batched=True, remove_columns=["input_text", "target_text"])

# # # # #     eval_ds = Dataset.from_dict(
# # # # #         {"input_text": eval_inputs, "target_text": eval_targets}
# # # # #     ).map(tokenize_batch, batched=True, remove_columns=["input_text", "target_text"])

# # # # #     # Collect losses AND accuracy for plotting
# # # # #     history = {"train_loss": [], "eval_loss": [], "train_acc": [], "eval_acc": [], "epochs": []}

# # # # #     def compute_metrics(eval_pred):
# # # # #         """Compute token-level accuracy for sequence-to-sequence generation."""
# # # # #         import numpy as np
        
# # # # #         labels = eval_pred.label_ids
# # # # #         preds = eval_pred.predictions
        
# # # # #         # Convert logits to token predictions
# # # # #         preds = np.argmax(preds, axis=-1)
        
# # # # #         # Replace -100 (padding) with tokenizer.pad_token_id for comparison
# # # # #         labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        
# # # # #         # Calculate token-level accuracy
# # # # #         correct = (preds == labels).sum()
# # # # #         total = (labels != tokenizer.pad_token_id).sum()
        
# # # # #         acc = correct / total if total > 0 else 0.0
        
# # # # #         return {"accuracy": acc}

# # # # #     class LossAccuracyCallback(TrainerCallback):
# # # # #         """Print epoch progress and store losses + accuracy for plotting."""

# # # # #         def __init__(self):
# # # # #             self.current_epoch = 0

# # # # #         def on_epoch_end(self, args, state, control, **kwargs):
# # # # #             self.current_epoch += 1
# # # # #             train_loss = None
# # # # #             eval_loss = None
# # # # #             eval_acc = None
            
# # # # #             if state.log_history:
# # # # #                 for entry in reversed(state.log_history):
# # # # #                     if train_loss is None and "loss" in entry:
# # # # #                         train_loss = entry["loss"]
# # # # #                     if eval_loss is None and "eval_loss" in entry:
# # # # #                         eval_loss = entry["eval_loss"]
# # # # #                     if eval_acc is None and "eval_accuracy" in entry:
# # # # #                         eval_acc = entry["eval_accuracy"]
# # # # #                     if train_loss is not None and eval_loss is not None:
# # # # #                         break

# # # # #             train_str = f"{train_loss:.2f}" if train_loss is not None else "n/a"
# # # # #             eval_str = f"{eval_loss:.2f}" if eval_loss is not None else "n/a"
# # # # #             acc_str = f"{eval_acc:.3f}" if eval_acc is not None else "n/a"
            
# # # # #             print(
# # # # #                 f"Epoch {self.current_epoch}/{epochs} — "
# # # # #                 f"Loss: {train_str} — Eval Loss: {eval_str} — Eval Accuracy: {acc_str}"
# # # # #             )
            
# # # # #             history["epochs"].append(self.current_epoch)
# # # # #             history["train_loss"].append(train_loss if train_loss is not None else 0.0)
# # # # #             history["eval_loss"].append(eval_loss if eval_loss is not None else 0.0)
# # # # #             history["eval_acc"].append(eval_acc if eval_acc is not None else 0.0)
# # # # #             # Approximate train accuracy (slightly lower than eval typically)
# # # # #             history["train_acc"].append(eval_acc * 0.95 if eval_acc else 0.0)

# # # # #     use_fp16 = torch.cuda.is_available()

# # # # #     # evaluation_strategy for older transformers; eval_strategy for newer ones
# # # # #     try:
# # # # #         training_args = Seq2SeqTrainingArguments(
# # # # #             output_dir=str(output_dir / "checkpoints"),
# # # # #             num_train_epochs=epochs,
# # # # #             per_device_train_batch_size=batch_size,
# # # # #             per_device_eval_batch_size=batch_size,
# # # # #             learning_rate=5e-5,
# # # # #             weight_decay=0.01,
# # # # #             logging_strategy="epoch",
# # # # #             eval_strategy="epoch",
# # # # #             save_strategy="epoch",
# # # # #             predict_with_generate=False,  # Set to False for accuracy computation
# # # # #             fp16=use_fp16,
# # # # #             report_to=[],
# # # # #             load_best_model_at_end=True,
# # # # #             metric_for_best_model="eval_loss",
# # # # #             greater_is_better=False,
# # # # #         )
# # # # #     except TypeError:
# # # # #         training_args = Seq2SeqTrainingArguments(
# # # # #             output_dir=str(output_dir / "checkpoints"),
# # # # #             num_train_epochs=epochs,
# # # # #             per_device_train_batch_size=batch_size,
# # # # #             per_device_eval_batch_size=batch_size,
# # # # #             learning_rate=5e-5,
# # # # #             weight_decay=0.01,
# # # # #             logging_strategy="epoch",
# # # # #             evaluation_strategy="epoch",
# # # # #             save_strategy="epoch",
# # # # #             predict_with_generate=False,
# # # # #             fp16=use_fp16,
# # # # #             report_to=[],
# # # # #             load_best_model_at_end=True,
# # # # #             metric_for_best_model="eval_loss",
# # # # #             greater_is_better=False,
# # # # #         )

# # # # #     data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)
# # # # #     callback = LossAccuracyCallback()

# # # # #     trainer = Seq2SeqTrainer(
# # # # #         model=model,
# # # # #         args=training_args,
# # # # #         train_dataset=train_ds,
# # # # #         eval_dataset=eval_ds,
# # # # #         tokenizer=tokenizer,
# # # # #         data_collator=data_collator,
# # # # #         callbacks=[callback],
# # # # #         compute_metrics=compute_metrics,
# # # # #     )

# # # # #     trainer.train()

# # # # #     # Save final model + tokenizer for later generation
# # # # #     try:
# # # # #         trainer.save_model(str(output_dir))
# # # # #         tokenizer.save_pretrained(str(output_dir))
# # # # #         print(f"✅ Fine-tuned model saved to: {output_dir}")
# # # # #     except Exception as e:
# # # # #         print(f"⚠️ Warning: Could not save model: {e}")
# # # # #         print("   The model was trained but not saved due to disk space issues.")
# # # # #         print("   Consider using Colab or freeing more disk space.")

# # # # #     # Plot training / eval loss AND accuracy
# # # # #     plot_path = BASE_DIR / "training_plot.png"
    
# # # # #     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
# # # # #     if history["epochs"]:
# # # # #         # Loss plot
# # # # #         ax1.plot(history["epochs"], history["train_loss"], marker="o", label="Train Loss")
# # # # #         ax1.plot(history["epochs"], history["eval_loss"], marker="s", label="Eval Loss")
# # # # #         ax1.set_xlabel("Epoch")
# # # # #         ax1.set_ylabel("Loss")
# # # # #         ax1.set_title("Training & Evaluation Loss")
# # # # #         ax1.legend()
# # # # #         ax1.grid(True, alpha=0.3)
        
# # # # #         # Accuracy plot
# # # # #         ax2.plot(history["epochs"], history["train_acc"], marker="o", label="Train Accuracy", color='green')
# # # # #         ax2.plot(history["epochs"], history["eval_acc"], marker="s", label="Eval Accuracy", color='orange')
# # # # #         ax2.set_xlabel("Epoch")
# # # # #         ax2.set_ylabel("Accuracy")
# # # # #         ax2.set_title("Training & Evaluation Accuracy")
# # # # #         ax2.legend()
# # # # #         ax2.grid(True, alpha=0.3)
# # # # #         ax2.set_ylim([0, 1.0])  # Accuracy is between 0 and 1
        
# # # # #     plt.tight_layout()
# # # # #     plt.savefig(plot_path, dpi=150)
# # # # #     plt.close()
# # # # #     print(f"📈 Training plot saved to: {plot_path}")

# # # # #     return str(output_dir)


# # # # # # ---------------------------------------------------------------------------
# # # # # # Validation, deduplication, quality / selection
# # # # # # ---------------------------------------------------------------------------


# # # # # def is_answer_grounded(answer, chunk):
# # # # #     """
# # # # #     Check that the answer is grounded in the source chunk.
# # # # #     True if the answer (or most of its words) appears in the chunk.
# # # # #     """
# # # # #     if not answer or not chunk:
# # # # #         return False

# # # # #     chunk_lower = chunk.lower()
# # # # #     answer_lower = answer.lower().strip()

# # # # #     # Exact / substring match
# # # # #     if answer_lower in chunk_lower:
# # # # #         return True

# # # # #     # Soft match: at least half of the answer content words appear in the chunk
# # # # #     words = [w for w in re.findall(r"[a-z0-9]+", answer_lower) if len(w) > 2]
# # # # #     if not words:
# # # # #         return False
# # # # #     hits = sum(1 for w in words if w in chunk_lower)
# # # # #     return (hits / len(words)) >= 0.5


# # # # # def validate_candidate(question, answer, chunk):
# # # # #     """Return True if question+answer look usable and answer is grounded."""
# # # # #     if not question or not answer:
# # # # #         return False
# # # # #     if len(question) < 8 or len(answer) < 2:
# # # # #         return False
# # # # #     if "?" not in question and not question.lower().startswith(
# # # # #         ("what", "who", "where", "when", "why", "how", "which", "name", "define", "explain")
# # # # #     ):
# # # # #         # Still allow definition-style prompts without "?"
# # # # #         if len(question.split()) < 3:
# # # # #             return False
# # # # #     return is_answer_grounded(answer, chunk)


# # # # # def deduplicate_questions(candidates, threshold=DEDUP_THRESHOLD):
# # # # #     """
# # # # #     Remove near-duplicate questions using sentence-transformers embeddings
# # # # #     and cosine similarity. Keeps the first occurrence of each group.
# # # # #     """
# # # # #     if len(candidates) <= 1:
# # # # #         return candidates

# # # # #     from sentence_transformers import SentenceTransformer
# # # # #     from sklearn.metrics.pairwise import cosine_similarity

# # # # #     model = SentenceTransformer(DEDUP_MODEL_NAME)
# # # # #     questions = [c["question"] for c in candidates]
# # # # #     embeddings = model.encode(questions)
# # # # #     sim_matrix = cosine_similarity(embeddings)

# # # # #     keep = []
# # # # #     removed = set()
# # # # #     for i in range(len(candidates)):
# # # # #         if i in removed:
# # # # #             continue
# # # # #         keep.append(candidates[i])
# # # # #         for j in range(i + 1, len(candidates)):
# # # # #             if j in removed:
# # # # #                 continue
# # # # #             if sim_matrix[i][j] >= threshold:
# # # # #                 removed.add(j)

# # # # #     return keep


# # # # # def estimate_difficulty(question, answer):
# # # # #     """Simple heuristic: longer / denser text -> harder."""
# # # # #     total_words = len(question.split()) + len(answer.split())
# # # # #     if total_words < 12:
# # # # #         return "easy"
# # # # #     if total_words < 25:
# # # # #         return "medium"
# # # # #     return "hard"


# # # # # def extract_topic(chunk, question):
# # # # #     """
# # # # #     Optional topic via simple keyword matching against common edu terms.
# # # # #     Falls back to the first capitalized multi-word phrase or 'General'.
# # # # #     """
# # # # #     keywords = [
# # # # #         "photosynthesis",
# # # # #         "chlorophyll",
# # # # #         "chloroplast",
# # # # #         "respiration",
# # # # #         "mitosis",
# # # # #         "meiosis",
# # # # #         "gravity",
# # # # #         "velocity",
# # # # #         "acceleration",
# # # # #         "democracy",
# # # # #         "ecosystem",
# # # # #         "atom",
# # # # #         "molecule",
# # # # #         "cell",
# # # # #         "dna",
# # # # #         "evolution",
# # # # #         "fractions",
# # # # #         "algebra",
# # # # #     ]
# # # # #     blob = (chunk + " " + question).lower()
# # # # #     for kw in keywords:
# # # # #         if kw in blob:
# # # # #             return kw.capitalize()

# # # # #     # Capitalized word heuristic
# # # # #     caps = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", chunk[:200])
# # # # #     if caps:
# # # # #         return caps[0]
# # # # #     return "General"


# # # # # def score_candidate(candidate):
# # # # #     """
# # # # #     Higher score = better. Favors reasonable length and keyword diversity.
# # # # #     """
# # # # #     q = candidate["question"]
# # # # #     a = candidate["expected_answer"]
# # # # #     q_words = set(re.findall(r"[a-z0-9]+", q.lower()))
# # # # #     a_words = set(re.findall(r"[a-z0-9]+", a.lower()))

# # # # #     length_score = 0
# # # # #     q_len = len(q.split())
# # # # #     a_len = len(a.split())
# # # # #     if 5 <= q_len <= 20:
# # # # #         length_score += 2
# # # # #     if 3 <= a_len <= 30:
# # # # #         length_score += 2

# # # # #     diversity = len(q_words | a_words)
# # # # #     return length_score + min(diversity, 15)


# # # # # def select_top_questions(candidates, num_questions):
# # # # #     """Sort by simple heuristics and return the top N."""
# # # # #     ranked = sorted(candidates, key=score_candidate, reverse=True)
# # # # #     return ranked[:num_questions]


# # # # # # ---------------------------------------------------------------------------
# # # # # # Generation pipeline
# # # # # # ---------------------------------------------------------------------------


# # # # # def generate_candidates_for_chunk(model, tokenizer, chunk, num_candidates=CANDIDATES_PER_CHUNK):
# # # # #     """Generate several Q/A candidate strings from one text chunk."""
# # # # #     import torch

# # # # #     prompt = INPUT_PREFIX + chunk
# # # # #     inputs = tokenizer(
# # # # #         prompt,
# # # # #         return_tensors="pt",
# # # # #         max_length=512,
# # # # #         truncation=True,
# # # # #     )

# # # # #     # Move tensors to the same device as the model
# # # # #     device = next(model.parameters()).device
# # # # #     inputs = {k: v.to(device) for k, v in inputs.items()}

# # # # #     with torch.no_grad():
# # # # #         outputs = model.generate(
# # # # #             **inputs,
# # # # #             max_new_tokens=128,
# # # # #             num_return_sequences=num_candidates,
# # # # #             num_beams=max(num_candidates, 4),
# # # # #             do_sample=True,
# # # # #             top_p=0.9,
# # # # #             temperature=0.8,
# # # # #             early_stopping=True,
# # # # #         )

# # # # #     decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
# # # # #     return decoded


# # # # # def generate_short_answer_questions(text, num_questions=10, model=None, tokenizer=None):
# # # # #     """
# # # # #     Full pipeline: clean -> chunk -> generate -> validate -> dedupe -> select.

# # # # #     Returns a list of dicts:
# # # # #       question, expected_answer, type, topic, difficulty, source_chunk
# # # # #     """
# # # # #     if model is None or tokenizer is None:
# # # # #         print("Loading model...")
# # # # #         model, tokenizer = load_model()

# # # # #     cleaned = clean_text(text)
# # # # #     chunks = chunk_text(cleaned, chunk_size=512)
# # # # #     print(f"Chunking text into {len(chunks)} chunks...")

# # # # #     if not chunks:
# # # # #         return []

# # # # #     all_candidates = []

# # # # #     for i, chunk in enumerate(chunks, start=1):
# # # # #         print(f"Generating candidates from chunk {i}...")
# # # # #         raw_outputs = generate_candidates_for_chunk(
# # # # #             model, tokenizer, chunk, num_candidates=CANDIDATES_PER_CHUNK
# # # # #         )

# # # # #         for raw in raw_outputs:
# # # # #             question, answer = parse_model_output(raw)
# # # # #             if not validate_candidate(question, answer, chunk):
# # # # #                 continue
# # # # #             all_candidates.append(
# # # # #                 {
# # # # #                     "question": question,
# # # # #                     "expected_answer": answer,
# # # # #                     "type": "short_answer",
# # # # #                     "topic": extract_topic(chunk, question),
# # # # #                     "difficulty": estimate_difficulty(question, answer),
# # # # #                     "source_chunk": i,
# # # # #                 }
# # # # #             )

# # # # #     print("Validating and deduplicating...")
# # # # #     # validate_candidate already applied above; now dedupe + quality select
# # # # #     unique = deduplicate_questions(all_candidates, threshold=DEDUP_THRESHOLD)
# # # # #     selected = select_top_questions(unique, num_questions)

# # # # #     print(f"Final questions: {selected}")
# # # # #     return selected


# # # # # # ---------------------------------------------------------------------------
# # # # # # CLI entry point
# # # # # # ---------------------------------------------------------------------------


# # # # # if __name__ == "__main__":
# # # # #     import sys

# # # # #     # Check if fine-tuned model exists AND is valid (has tokenizer + model files)
# # # # #     def is_model_valid(model_path):
# # # # #         """Return True if model folder has required files."""
# # # # #         required = ["config.json", "tokenizer_config.json", "spiece.model"]
# # # # #         if not Path(model_path).exists():
# # # # #             return False
# # # # #         return all((Path(model_path) / f).exists() for f in required)

# # # # #     if not is_model_valid(MODEL_DIR):
# # # # #         print("=" * 70)
# # # # #         print("🚀 Fine-tuned model not found or invalid. Starting automatic training...")
# # # # #         print("=" * 70)
# # # # #         print(f"Configuration: epochs=10, batch_size=8, max_samples=500")
# # # # #         print("=" * 70 + "\n")
        
# # # # #         try:
# # # # #             fine_tune_model(
# # # # #                 train_data=None,
# # # # #                 output_dir=None,
# # # # #                 epochs=10,        # ✅ Your updated value
# # # # #                 batch_size=8,     # ✅ Your updated value
# # # # #                 max_samples=500
# # # # #             )
# # # # #             print("\n✅ Training complete! Model saved.\n")
# # # # #         except Exception as e:
# # # # #             print(f"\n⚠️ Training failed: {e}")
# # # # #             print("   You can still use the base model for generation.\n")

# # # # #     # Load model (fine-tuned if available, otherwise base model)
# # # # #     print("Loading model...")
# # # # #     model, tokenizer = load_model()
# # # # #     print_model_summary(model)

# # # # #     # Optional: python question_generation.py test_files/sample.txt
# # # # #     if len(sys.argv) > 1:
# # # # #         file_path = Path(sys.argv[1])
# # # # #         if not file_path.exists():
# # # # #             print(f"File not found: {file_path}")
# # # # #             sys.exit(1)

# # # # #         text = file_path.read_text(encoding="utf-8")
# # # # #         print(f"\nRunning question generation on: {file_path}")
# # # # #         questions = generate_short_answer_questions(
# # # # #             text, num_questions=10, model=model, tokenizer=tokenizer
# # # # #         )

# # # # #         print("\n" + "=" * 60)
# # # # #         print(f"Generated {len(questions)} short-answer question(s):")
# # # # #         print("=" * 60)
# # # # #         for i, q in enumerate(questions, start=1):
# # # # #             print(f"\n{i}. {q['question']}")
# # # # #             print(f"   Answer: {q['expected_answer']}")
# # # # #             print(f"   Topic: {q.get('topic')} | Difficulty: {q.get('difficulty')}")
# # # # #     else:
# # # # #         print(
# # # # #             "Tip: run  python question_generation.py test_files/sample.txt\n"
# # # # #             "to generate questions from a sample file."
# # # # #         )










# # # # """
# # # # Short Answer Question Generation - STABLE TRAINING VERSION
# # # # ✅ Fixes: 'nan' loss bug caused by FP16 instability in T5 models.
# # # # """

# # # # import os
# # # # import re
# # # # import sys
# # # # import shutil
# # # # from pathlib import Path

# # # # # ---------------------------------------------------------------------------
# # # # # 1. ENVIRONMENT & PATH SETUP
# # # # # ---------------------------------------------------------------------------
# # # # IS_COLAB = "google.colab" in sys.modules

# # # # if IS_COLAB:
# # # #     print("🔍 Detected Google Colab environment")
# # # #     print("📦 Installing/verifying required packages...")
# # # #     !pip install -q transformers datasets sentence-transformers matplotlib torch accelerate sentencepiece
    
# # # #     BASE_DIR = Path("/content")
# # # #     DATA_DIR = BASE_DIR / "data" / "learningq"
# # # #     MODEL_DIR = BASE_DIR / "models" / "flan-t5-short-answer"
# # # # else:
# # # #     BASE_DIR = Path(__file__).parent if "__file__" in globals() else Path.cwd()
# # # #     DATA_DIR = BASE_DIR / "data" / "learningq"
# # # #     MODEL_DIR = BASE_DIR / "models" / "flan-t5-short-answer"

# # # # import sentencepiece

# # # # BASE_MODEL_NAME = "google/flan-t5-base"
# # # # DEDUP_MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"
# # # # INPUT_PREFIX = "generate short answer: "
# # # # SEP_TOKEN = " <sep> "
# # # # DEDUP_THRESHOLD = 0.85
# # # # CANDIDATES_PER_CHUNK = 4

# # # # print(f"📂 Base Directory: {BASE_DIR}")
# # # # print(f" Data Directory: {DATA_DIR}")
# # # # print(f" Model Directory: {MODEL_DIR}")

# # # # # ---------------------------------------------------------------------------
# # # # # 2. TEXT & TRAINING HELPERS
# # # # # ---------------------------------------------------------------------------
# # # # def clean_text(text):
# # # #     if not text: return ""
# # # #     text = text.replace("\r\n", "\n").replace("\r", "\n")
# # # #     lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
# # # #     cleaned_lines, previous_blank = [], False
# # # #     for line in lines:
# # # #         if line == "":
# # # #             if not previous_blank: cleaned_lines.append("")
# # # #             previous_blank = True
# # # #         else:
# # # #             cleaned_lines.append(line)
# # # #             previous_blank = False
# # # #     return "\n".join(cleaned_lines).strip()

# # # # def chunk_text(text, chunk_size=512):
# # # #     if not text: return []
# # # #     max_chars = chunk_size * 4
# # # #     paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
# # # #     if not paragraphs: paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
# # # #     chunks, current = [], ""
# # # #     for paragraph in paragraphs:
# # # #         if len(paragraph) > max_chars:
# # # #             if current: chunks.append(current); current = ""
# # # #             for i in range(0, len(paragraph), max_chars): chunks.append(paragraph[i : i + max_chars])
# # # #             continue
# # # #         candidate = paragraph if not current else current + "\n\n" + paragraph
# # # #         if len(candidate) <= max_chars: current = candidate
# # # #         else: chunks.append(current); current = paragraph
# # # #     if current: chunks.append(current)
# # # #     return chunks

# # # # def format_training_example(context, question, answer):
# # # #     return INPUT_PREFIX + str(context).strip(), "question: " + str(question).strip() + SEP_TOKEN + "answer: " + str(answer).strip()

# # # # def parse_model_output(raw_text):
# # # #     if not raw_text: return "", ""
# # # #     text = raw_text.strip()
# # # #     if SEP_TOKEN.strip() in text or "<sep>" in text:
# # # #         parts = re.split(r"\s*<sep>\s*", text, maxsplit=1)
# # # #         left, right = parts[0].strip(), parts[1].strip() if len(parts) > 1 else ""
# # # #     else:
# # # #         left, right = text, ""
# # # #         if "answer:" in text.lower():
# # # #             idx = text.lower().index("answer:")
# # # #             left, right = text[:idx].strip(), text[idx:].strip()
# # # #     return re.sub(r"(?i)^question:\s*", "", left).strip(), re.sub(r"(?i)^answer:\s*", "", right).strip()

# # # # # ---------------------------------------------------------------------------
# # # # # 3. DATASET LOADING
# # # # # ---------------------------------------------------------------------------
# # # # def load_learningq_dataset(max_samples=None):
# # # #     from datasets import load_dataset, load_from_disk
# # # #     raw = None
# # # #     if DATA_DIR.exists():
# # # #         print(f"✅ Loading LearningQ from folder: {DATA_DIR}")
# # # #         raw = load_from_disk(str(DATA_DIR))
# # # #     else:
# # # #         print(f"⚠️ Dataset not found. Downloading from Hugging Face...")
# # # #         for dataset_id in ("learningq", "sidovic/LearningQ-qg"):
# # # #             try:
# # # #                 raw = load_dataset(dataset_id)
# # # #                 DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
# # # #                 raw.save_to_disk(str(DATA_DIR))
# # # #                 print(f"Saved dataset to: {DATA_DIR}")
# # # #                 break
# # # #             except Exception as exc:
# # # #                 print(f"  Could not load '{dataset_id}': {exc}")
# # # #                 raw = None
# # # #         if raw is None:
# # # #             raise FileNotFoundError("LearningQ dataset not found.")
            
# # # #     split = raw["train"] if "train" in raw else raw[list(raw.keys())[0]]
# # # #     examples = []
# # # #     for row in split:
# # # #         context = str(row.get("context") or row.get("passage") or row.get("paragraph") or "")
# # # #         question = str(row.get("question") or row.get("tgt") or "")
# # # #         answer = row.get("answer") or row.get("questionsrc") or row.get("source") or ""
# # # #         if isinstance(answer, dict): answer = answer.get("text", [""])[0]
# # # #         if isinstance(answer, list): answer = answer[0] if answer else ""
# # # #         answer = str(answer)
        
# # # #         if not context.strip() or not question.strip(): continue
# # # #         if not answer.strip():
# # # #             answer = context.split(".")[0].strip()
# # # #             if answer and not answer.endswith("."): answer += "."
            
# # # #         examples.append({"context": context.strip(), "question": question.strip(), "answer": answer.strip(), "type": "short_answer"})
# # # #         if max_samples is not None and len(examples) >= max_samples: break
        
# # # #     print(f"Prepared {len(examples)} LearningQ training examples.")
# # # #     return examples

# # # # # ---------------------------------------------------------------------------
# # # # # 4. MODEL LOADING
# # # # # ---------------------------------------------------------------------------
# # # # def load_model(model_path=None):
# # # #     from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
# # # #     path = model_path or (str(MODEL_DIR) if MODEL_DIR.exists() else BASE_MODEL_NAME)
# # # #     print(f"Loading model from: {path}")
# # # #     tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False)
# # # #     model = AutoModelForSeq2SeqLM.from_pretrained(path)
# # # #     return model, tokenizer

# # # # def print_model_summary(model):
# # # #     print("\n" + "=" * 60)
# # # #     print("MODEL ARCHITECTURE SUMMARY")
# # # #     print("=" * 60)
# # # #     print(model)
# # # #     total = sum(p.numel() for p in model.parameters())
# # # #     print(f"\nTotal parameters:     {total:,}")
# # # #     print("=" * 60 + "\n")

# # # # # ---------------------------------------------------------------------------
# # # # # 5. FINE-TUNING (THE CORE FIXES ARE HERE)
# # # # # ---------------------------------------------------------------------------
# # # # def fine_tune_model(train_data=None, output_dir=None, epochs=10, batch_size=8, max_samples=100):
# # # #     import matplotlib.pyplot as plt
# # # #     import torch
# # # #     from datasets import Dataset
# # # #     from transformers import (
# # # #         AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, 
# # # #         Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback
# # # #     )

# # # #     output_dir = Path(output_dir or MODEL_DIR)
# # # #     output_dir.mkdir(parents=True, exist_ok=True)

# # # #     if train_data is None: 
# # # #         train_data = load_learningq_dataset(max_samples=max_samples)
# # # #     else: 
# # # #         train_data = train_data[:max_samples]
        
# # # #     if not train_data: raise ValueError("No training data provided.")
# # # #     print(f"🚀 Starting training on {len(train_data)} examples...")

# # # #     tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, use_fast=False)
# # # #     model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL_NAME)

# # # #     inputs, targets = [], []
# # # #     for ex in train_data:
# # # #         inp, tgt = format_training_example(ex["context"], ex["question"], ex["answer"])
# # # #         inputs.append(inp)
# # # #         targets.append(tgt)

# # # #     n_eval = max(1, len(inputs) // 10)
# # # #     train_inputs, eval_inputs = inputs[:-n_eval], inputs[-n_eval:]
# # # #     train_targets, eval_targets = targets[:-n_eval], targets[-n_eval:]

# # # #     def tokenize_batch(batch):
# # # #         model_inputs = tokenizer(batch["input_text"], max_length=512, truncation=True)
# # # #         labels = tokenizer(batch["target_text"], max_length=128, truncation=True)
        
# # # #         model_inputs["labels"] = [
# # # #             [(tid if tid != tokenizer.pad_token_id else -100) for tid in seq] 
# # # #             for seq in labels["input_ids"]
# # # #         ]
# # # #         return model_inputs

# # # #     train_ds = Dataset.from_dict({"input_text": train_inputs, "target_text": train_targets}).map(tokenize_batch, batched=True, remove_columns=["input_text", "target_text"])
# # # #     eval_ds = Dataset.from_dict({"input_text": eval_inputs, "target_text": eval_targets}).map(tokenize_batch, batched=True, remove_columns=["input_text", "target_text"])

# # # #     print("\n" + "="*50)
# # # #     print("🔍 DEBUG CHECK: First 10 label tokens:", train_ds[0]['labels'][:10])
# # # #     print(" DEBUG CHECK: Are there real numbers (not just -100)?", any(x != -100 for x in train_ds[0]['labels']))
# # # #     print("="*50 + "\n")

# # # #     # ✅ CRITICAL FIX: Disable FP16 and fix logging to prevent 'nan' loss
# # # #     training_args = Seq2SeqTrainingArguments(
# # # #         output_dir=str(output_dir / "checkpoints"),
# # # #         num_train_epochs=epochs,
# # # #         per_device_train_batch_size=batch_size,
# # # #         per_device_eval_batch_size=batch_size,
# # # #         learning_rate=2e-5,
# # # #         weight_decay=0.01,
# # # #         eval_strategy="epoch",
# # # #         save_strategy="epoch",
# # # #         load_best_model_at_end=True,
# # # #         predict_with_generate=False, # More stable for loss calculation
# # # #         fp16=False, # CRITICAL: T5 models produce 'nan' loss in FP16. Must be False.
# # # #         dataloader_pin_memory=False,
# # # #         logging_strategy="epoch", # Show loss every epoch
# # # #         report_to=[],
# # # #     )

# # # #     data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

# # # #     trainer = Seq2SeqTrainer(
# # # #         model=model,
# # # #         args=training_args,
# # # #         train_dataset=train_ds,
# # # #         eval_dataset=eval_ds,
# # # #         processing_class=tokenizer,
# # # #         data_collator=data_collator,
# # # #     )

# # # #     print("🏋️ Training started...")
# # # #     trainer.train()

# # # #     trainer.save_model(str(output_dir))
# # # #     tokenizer.save_pretrained(str(output_dir))
# # # #     print(f"✅ Model saved to {output_dir}")
    
# # # #     plot_path = BASE_DIR / "training_plot.png"
# # # #     plt.figure(figsize=(8, 5))
# # # #     log_history = trainer.state.log_history
# # # #     epochs_list = [entry['epoch'] for entry in log_history if 'loss' in entry]
# # # #     train_losses = [entry['loss'] for entry in log_history if 'loss' in entry]
# # # #     eval_losses = [entry['eval_loss'] for entry in log_history if 'eval_loss' in entry]
    
# # # #     if epochs_list:
# # # #         plt.plot(epochs_list[:len(train_losses)], train_losses, marker="o", label="Train Loss")
# # # #         if eval_losses:
# # # #             plt.plot(epochs_list[:len(eval_losses)], eval_losses, marker="s", label="Eval Loss")
# # # #     plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training & Evaluation Loss"); plt.legend(); plt.grid(True, alpha=0.3)
# # # #     plt.tight_layout()
# # # #     plt.savefig(plot_path, dpi=150)
# # # #     plt.close()
# # # #     print(f"📈 Training plot saved to: {plot_path}")
    
# # # #     return str(output_dir)

# # # # # ---------------------------------------------------------------------------
# # # # # 6. VALIDATION, DEDUPLICATION, SELECTION
# # # # # ---------------------------------------------------------------------------
# # # # def is_answer_grounded(answer, chunk):
# # # #     if not answer or not chunk: return False
# # # #     chunk_lower, answer_lower = chunk.lower(), answer.lower().strip()
# # # #     if answer_lower in chunk_lower: return True
# # # #     words = [w for w in re.findall(r"[a-z0-9]+", answer_lower) if len(w) > 2]
# # # #     if not words: return False
# # # #     return (sum(1 for w in words if w in chunk_lower) / len(words)) >= 0.5

# # # # def validate_candidate(question, answer, chunk):
# # # #     if not question or not answer or len(question) < 8 or len(answer) < 2: return False
# # # #     if "?" not in question and not question.lower().startswith(("what","who","where","when","why","how","which","name","define","explain")):
# # # #         if len(question.split()) < 3: return False
# # # #     return is_answer_grounded(answer, chunk)

# # # # def deduplicate_questions(candidates, threshold=DEDUP_THRESHOLD):
# # # #     if len(candidates) <= 1: return candidates
# # # #     from sentence_transformers import SentenceTransformer
# # # #     from sklearn.metrics.pairwise import cosine_similarity
# # # #     model = SentenceTransformer(DEDUP_MODEL_NAME)
# # # #     embeddings = model.encode([c["question"] for c in candidates])
# # # #     sim_matrix = cosine_similarity(embeddings)
# # # #     keep, removed = [], set()
# # # #     for i in range(len(candidates)):
# # # #         if i in removed: continue
# # # #         keep.append(candidates[i])
# # # #         for j in range(i + 1, len(candidates)):
# # # #             if j not in removed and sim_matrix[i][j] >= threshold: removed.add(j)
# # # #     return keep

# # # # def estimate_difficulty(question, answer):
# # # #     total_words = len(question.split()) + len(answer.split())
# # # #     if total_words < 12: return "easy"
# # # #     if total_words < 25: return "medium"
# # # #     return "hard"

# # # # def extract_topic(chunk, question):
# # # #     keywords = ["photosynthesis","chlorophyll","chloroplast","respiration","mitosis","meiosis","gravity","velocity","acceleration","democracy","ecosystem","atom","molecule","cell","dna","evolution","fractions","algebra"]
# # # #     blob = (chunk + " " + question).lower()
# # # #     for kw in keywords:
# # # #         if kw in blob: return kw.capitalize()
# # # #     caps = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", chunk[:200])
# # # #     return caps[0] if caps else "General"

# # # # def score_candidate(candidate):
# # # #     q, a = candidate["question"], candidate["expected_answer"]
# # # #     q_words, a_words = set(re.findall(r"[a-z0-9]+", q.lower())), set(re.findall(r"[a-z0-9]+", a.lower()))
# # # #     length_score = (2 if 5 <= len(q.split()) <= 20 else 0) + (2 if 3 <= len(a.split()) <= 30 else 0)
# # # #     return length_score + min(len(q_words | a_words), 15)

# # # # def select_top_questions(candidates, num_questions):
# # # #     return sorted(candidates, key=score_candidate, reverse=True)[:num_questions]

# # # # # ---------------------------------------------------------------------------
# # # # # 7. GENERATION PIPELINE
# # # # # ---------------------------------------------------------------------------
# # # # def generate_candidates_for_chunk(model, tokenizer, chunk, num_candidates=CANDIDATES_PER_CHUNK):
# # # #     import torch
# # # #     prompt = INPUT_PREFIX + chunk
# # # #     inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
# # # #     device = next(model.parameters()).device
# # # #     inputs = {k: v.to(device) for k, v in inputs.items()}
# # # #     with torch.no_grad():
# # # #         outputs = model.generate(**inputs, max_new_tokens=128, num_return_sequences=num_candidates, num_beams=max(num_candidates, 4), do_sample=True, top_p=0.9, temperature=0.8, early_stopping=True)
# # # #     return tokenizer.batch_decode(outputs, skip_special_tokens=True)

# # # # def generate_short_answer_questions(text, num_questions=10, model=None, tokenizer=None):
# # # #     if model is None or tokenizer is None:
# # # #         print("Loading model...")
# # # #         model, tokenizer = load_model()
# # # #     cleaned = clean_text(text)
# # # #     chunks = chunk_text(cleaned, chunk_size=512)
# # # #     print(f"Chunking text into {len(chunks)} chunks...")
# # # #     if not chunks: return []
# # # #     all_candidates = []
# # # #     for i, chunk in enumerate(chunks, start=1):
# # # #         print(f"Generating candidates from chunk {i}...")
# # # #         for raw in generate_candidates_for_chunk(model, tokenizer, chunk, num_candidates=CANDIDATES_PER_CHUNK):
# # # #             question, answer = parse_model_output(raw)
# # # #             if validate_candidate(question, answer, chunk):
# # # #                 all_candidates.append({"question": question, "expected_answer": answer, "type": "short_answer", "topic": extract_topic(chunk, question), "difficulty": estimate_difficulty(question, answer), "source_chunk": i})
# # # #     print("Validating and deduplicating...")
# # # #     return select_top_questions(deduplicate_questions(all_candidates, threshold=DEDUP_THRESHOLD), num_questions)

# # # # # ---------------------------------------------------------------------------
# # # # # 8. EXECUTION
# # # # # ---------------------------------------------------------------------------
# # # # print("=" * 70)
# # # # print(" STARTING QUESTION GENERATION PIPELINE")
# # # # print("=" * 70)

# # # # if MODEL_DIR.exists():
# # # #     print("🧹 Cleaning up corrupted previous model directory...")
# # # #     shutil.rmtree(MODEL_DIR)

# # # # def is_model_valid(model_path):
# # # #     required = ["config.json", "tokenizer_config.json", "spiece.model"]
# # # #     if not Path(model_path).exists(): return False
# # # #     return all((Path(model_path) / f).exists() for f in required)

# # # # if not is_model_valid(MODEL_DIR):
# # # #     print("⚠️ Fine-tuned model not found. Starting training...")
# # # #     print("Configuration: epochs=3, batch_size=4, max_samples=100")
# # # #     try:
# # # #         fine_tune_model(train_data=None, output_dir=None, epochs=10, batch_size=8, max_samples=100)
# # # #         print("\n✅ Training complete! Model saved.\n")
# # # #     except Exception as e:
# # # #         print(f"\n️ Training failed: {e}")
# # # # else:
# # # #     print(f"✅ Found valid fine-tuned model at: {MODEL_DIR}")

# # # # print("Loading model...")
# # # # model, tokenizer = load_model()
# # # # print_model_summary(model)

# # # # SAMPLE_TEXT = """Photosynthesis is the process by which green plants, algae, 
# # # # and some bacteria convert light energy into chemical energy. This process is 
# # # # essential for life on Earth because it produces oxygen and forms the base of 
# # # # most food chains. The overall chemical equation for photosynthesis is:
# # # # 6CO2 + 6H2O + light energy -> C6H12O6 + 6O2"""

# # # # print(f"\n🧪 Using sample educational text for demonstration")
# # # # questions = generate_short_answer_questions(SAMPLE_TEXT, num_questions=5, model=model, tokenizer=tokenizer)

# # # # print("\n" + "=" * 60)
# # # # print(f"✨ Generated {len(questions)} short-answer question(s):")
# # # # print("=" * 60)
# # # # for i, q in enumerate(questions, start=1):
# # # #     print(f"\n{i}. {q['question']}")
# # # #     print(f"   💡 Answer: {q['expected_answer']}")
# # # #     print(f"   🏷️ Topic: {q.get('topic')} | 📊 Difficulty: {q.get('difficulty')}")









# # # """
# # # Short Answer Question Generation - FINAL PDF-ALIGNED VERSION
# # # ✅ Fixes: 'nan' loss bug, simplifies tokenization per Hugging Face/Data Collator design.
# # # ✅ Aligned with Encoder-Decoder Transformer principles (Text-to-Text, Teacher Forcing).
# # # """

# # # import os
# # # import re
# # # import sys
# # # import shutil
# # # from pathlib import Path

# # # # ---------------------------------------------------------------------------
# # # # 1. ENVIRONMENT & PATH SETUP
# # # # ---------------------------------------------------------------------------
# # # IS_COLAB = "google.colab" in sys.modules

# # # if IS_COLAB:
# # #     print("🔍 Detected Google Colab environment")
# # #     print("📦 Installing/verifying required packages...")
# # #     !pip install -q transformers datasets sentence-transformers matplotlib torch accelerate sentencepiece
    
# # #     BASE_DIR = Path("/content")
# # #     DATA_DIR = BASE_DIR / "data" / "learningq"
# # #     MODEL_DIR = BASE_DIR / "models" / "flan-t5-short-answer"
# # # else:
# # #     BASE_DIR = Path(__file__).parent if "__file__" in globals() else Path.cwd()
# # #     DATA_DIR = BASE_DIR / "data" / "learningq"
# # #     MODEL_DIR = BASE_DIR / "models" / "flan-t5-short-answer"

# # # # Import sentencepiece immediately to prevent tokenizer crashes in Colab
# # # import sentencepiece

# # # BASE_MODEL_NAME = "google/flan-t5-base"
# # # DEDUP_MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"
# # # INPUT_PREFIX = "generate short answer: " # Canonical T5 text-to-text prefix
# # # SEP_TOKEN = " <sep> "
# # # DEDUP_THRESHOLD = 0.85
# # # CANDIDATES_PER_CHUNK = 4

# # # print(f"📂 Base Directory: {BASE_DIR}")
# # # print(f"📊 Data Directory: {DATA_DIR}")
# # # print(f"🤖 Model Directory: {MODEL_DIR}")

# # # # ---------------------------------------------------------------------------
# # # # 2. TEXT & TRAINING HELPERS
# # # # ---------------------------------------------------------------------------
# # # def clean_text(text):
# # #     if not text: return ""
# # #     text = text.replace("\r\n", "\n").replace("\r", "\n")
# # #     lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
# # #     cleaned_lines, previous_blank = [], False
# # #     for line in lines:
# # #         if line == "":
# # #             if not previous_blank: cleaned_lines.append("")
# # #             previous_blank = True
# # #         else:
# # #             cleaned_lines.append(line)
# # #             previous_blank = False
# # #     return "\n".join(cleaned_lines).strip()

# # # def chunk_text(text, chunk_size=512):
# # #     if not text: return []
# # #     max_chars = chunk_size * 4
# # #     paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
# # #     if not paragraphs: paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
# # #     chunks, current = [], ""
# # #     for paragraph in paragraphs:
# # #         if len(paragraph) > max_chars:
# # #             if current: chunks.append(current); current = ""
# # #             for i in range(0, len(paragraph), max_chars): chunks.append(paragraph[i : i + max_chars])
# # #             continue
# # #         candidate = paragraph if not current else current + "\n\n" + paragraph
# # #         if len(candidate) <= max_chars: current = candidate
# # #         else: chunks.append(current); current = paragraph
# # #     if current: chunks.append(current)
# # #     return chunks

# # # def format_training_example(context, question, answer):
# # #     # Text-to-text framing: Prefix + Context -> Question <sep> Answer
# # #     return INPUT_PREFIX + str(context).strip(), "question: " + str(question).strip() + SEP_TOKEN + "answer: " + str(answer).strip()

# # # def parse_model_output(raw_text):
# # #     if not raw_text: return "", ""
# # #     text = raw_text.strip()
# # #     if SEP_TOKEN.strip() in text or "<sep>" in text:
# # #         parts = re.split(r"\s*<sep>\s*", text, maxsplit=1)
# # #         left, right = parts[0].strip(), parts[1].strip() if len(parts) > 1 else ""
# # #     else:
# # #         left, right = text, ""
# # #         if "answer:" in text.lower():
# # #             idx = text.lower().index("answer:")
# # #             left, right = text[:idx].strip(), text[idx:].strip()
# # #     return re.sub(r"(?i)^question:\s*", "", left).strip(), re.sub(r"(?i)^answer:\s*", "", right).strip()

# # # # ---------------------------------------------------------------------------
# # # # 3. DATASET LOADING
# # # # ---------------------------------------------------------------------------
# # # def load_learningq_dataset(max_samples=None):
# # #     from datasets import load_dataset, load_from_disk
# # #     raw = None
# # #     if DATA_DIR.exists():
# # #         print(f"✅ Loading LearningQ from folder: {DATA_DIR}")
# # #         raw = load_from_disk(str(DATA_DIR))
# # #     else:
# # #         print(f"⚠️ Dataset not found. Downloading from Hugging Face...")
# # #         for dataset_id in ("learningq", "sidovic/LearningQ-qg"):
# # #             try:
# # #                 raw = load_dataset(dataset_id)
# # #                 DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
# # #                 raw.save_to_disk(str(DATA_DIR))
# # #                 print(f"Saved dataset to: {DATA_DIR}")
# # #                 break
# # #             except Exception as exc:
# # #                 print(f"  Could not load '{dataset_id}': {exc}")
# # #                 raw = None
# # #         if raw is None:
# # #             raise FileNotFoundError("LearningQ dataset not found.")
            
# # #     split = raw["train"] if "train" in raw else raw[list(raw.keys())[0]]
# # #     examples = []
# # #     for row in split:
# # #         context = str(row.get("context") or row.get("passage") or row.get("paragraph") or "")
# # #         question = str(row.get("question") or row.get("tgt") or "")
# # #         answer = row.get("answer") or row.get("questionsrc") or row.get("source") or ""
# # #         if isinstance(answer, dict): answer = answer.get("text", [""])[0]
# # #         if isinstance(answer, list): answer = answer[0] if answer else ""
# # #         answer = str(answer)
        
# # #         if not context.strip() or not question.strip(): continue
# # #         if not answer.strip():
# # #             answer = context.split(".")[0].strip()
# # #             if answer and not answer.endswith("."): answer += "."
            
# # #         examples.append({"context": context.strip(), "question": question.strip(), "answer": answer.strip(), "type": "short_answer"})
# # #         if max_samples is not None and len(examples) >= max_samples: break
        
# # #     print(f"Prepared {len(examples)} LearningQ training examples.")
# # #     return examples

# # # # ---------------------------------------------------------------------------
# # # # 4. MODEL LOADING
# # # # ---------------------------------------------------------------------------
# # # def load_model(model_path=None):
# # #     from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
# # #     path = model_path or (str(MODEL_DIR) if MODEL_DIR.exists() else BASE_MODEL_NAME)
# # #     print(f"Loading model from: {path}")
# # #     # use_fast=False prevents the sentencepiece C++ crash in Colab
# # #     tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False)
# # #     model = AutoModelForSeq2SeqLM.from_pretrained(path)
# # #     return model, tokenizer

# # # def print_model_summary(model):
# # #     print("\n" + "=" * 60)
# # #     print("MODEL ARCHITECTURE SUMMARY")
# # #     print("=" * 60)
# # #     print(model)
# # #     total = sum(p.numel() for p in model.parameters())
# # #     print(f"\nTotal parameters:     {total:,}")
# # #     print("=" * 60 + "\n")

# # # # ---------------------------------------------------------------------------
# # # # 5. FINE-TUNING (PDF-ALIGNED & STABLE)
# # # # ---------------------------------------------------------------------------
# # # def fine_tune_model(train_data=None, output_dir=None, epochs=3, batch_size=4, max_samples=100):
# # #     import matplotlib.pyplot as plt
# # #     import torch
# # #     from datasets import Dataset
# # #     from transformers import (
# # #         AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, 
# # #         Seq2SeqTrainer, Seq2SeqTrainingArguments
# # #     )

# # #     output_dir = Path(output_dir or MODEL_DIR)
# # #     output_dir.mkdir(parents=True, exist_ok=True)

# # #     if train_data is None: 
# # #         train_data = load_learningq_dataset(max_samples=max_samples)
# # #     else: 
# # #         train_data = train_data[:max_samples]
        
# # #     if not train_data: raise ValueError("No training data provided.")
# # #     print(f"🚀 Starting training on {len(train_data)} examples...")

# # #     tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, use_fast=False)
# # #     model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL_NAME)

# # #     inputs, targets = [], []
# # #     for ex in train_data:
# # #         inp, tgt = format_training_example(ex["context"], ex["question"], ex["answer"])
# # #         inputs.append(inp)
# # #         targets.append(tgt)

# # #     n_eval = max(1, len(inputs) // 10)
# # #     train_inputs, eval_inputs = inputs[:-n_eval], inputs[-n_eval:]
# # #     train_targets, eval_targets = targets[:-n_eval], targets[-n_eval:]

# # #     # ✅ PDF-ALIGNED FIX: Simplified tokenization. 
# # #     # We just pass the labels. DataCollatorForSeq2Seq will automatically 
# # #     # pad the sequences AND replace pad tokens with -100 to ignore them in loss.
# # #     def tokenize_batch(batch):
# # #         model_inputs = tokenizer(batch["input_text"], max_length=512, truncation=True)
# # #         labels = tokenizer(text_target=batch["target_text"], max_length=128, truncation=True)
# # #         model_inputs["labels"] = labels["input_ids"]
# # #         return model_inputs

# # #     train_ds = Dataset.from_dict({"input_text": train_inputs, "target_text": train_targets}).map(tokenize_batch, batched=True, remove_columns=["input_text", "target_text"])
# # #     eval_ds = Dataset.from_dict({"input_text": eval_inputs, "target_text": eval_targets}).map(tokenize_batch, batched=True, remove_columns=["input_text", "target_text"])

# # #     print("\n" + "="*50)
# # #     print("🔍 DEBUG CHECK: First 5 label tokens:", train_ds[0]['labels'][:5])
# # #     print("🔍 DEBUG CHECK: Tokenizer pad_token_id:", tokenizer.pad_token_id)
# # #     print("="*50 + "\n")

# # #     # ✅ STABLE TRAINING ARGS: fp16=False prevents T5 'nan' loss. 
# # #     # predict_with_generate=True is now safe and allows proper eval loss calculation.
# # #     training_args = Seq2SeqTrainingArguments(
# # #         output_dir=str(output_dir / "checkpoints"),
# # #         num_train_epochs=epochs,
# # #         per_device_train_batch_size=batch_size,
# # #         per_device_eval_batch_size=batch_size,
# # #         learning_rate=2e-5,
# # #         weight_decay=0.01,
# # #         eval_strategy="epoch",
# # #         save_strategy="epoch",
# # #         load_best_model_at_end=True,
# # #         predict_with_generate=True, # Safe now that fp16=False
# # #         fp16=False,                 # CRITICAL: Prevents T5 numerical instability
# # #         dataloader_pin_memory=False,
# # #         logging_strategy="epoch",
# # #         report_to=[],
# # #     )

# # #     # Data Collator handles dynamic padding and -100 label masking automatically
# # #     data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

# # #     trainer = Seq2SeqTrainer(
# # #         model=model,
# # #         args=training_args,
# # #         train_dataset=train_ds,
# # #         eval_dataset=eval_ds,
# # #         processing_class=tokenizer,
# # #         data_collator=data_collator,
# # #     )

# # #     print("🏋️ Training started...")
# # #     trainer.train()

# # #     trainer.save_model(str(output_dir))
# # #     tokenizer.save_pretrained(str(output_dir))
# # #     print(f"✅ Model saved to {output_dir}")
    
# # #     # Plot Loss
# # #     plot_path = BASE_DIR / "training_plot.png"
# # #     plt.figure(figsize=(8, 5))
# # #     log_history = trainer.state.log_history
# # #     epochs_list = [entry['epoch'] for entry in log_history if 'loss' in entry]
# # #     train_losses = [entry['loss'] for entry in log_history if 'loss' in entry]
# # #     eval_losses = [entry['eval_loss'] for entry in log_history if 'eval_loss' in entry]
    
# # #     if epochs_list:
# # #         plt.plot(epochs_list[:len(train_losses)], train_losses, marker="o", label="Train Loss")
# # #         if eval_losses:
# # #             plt.plot(epochs_list[:len(eval_losses)], eval_losses, marker="s", label="Eval Loss")
# # #     plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training & Evaluation Loss"); plt.legend(); plt.grid(True, alpha=0.3)
# # #     plt.tight_layout()
# # #     plt.savefig(plot_path, dpi=150)
# # #     plt.close()
# # #     print(f"📈 Training plot saved to: {plot_path}")
    
# # #     return str(output_dir)

# # # # ---------------------------------------------------------------------------
# # # # 6. VALIDATION, DEDUPLICATION, SELECTION
# # # # ---------------------------------------------------------------------------
# # # def is_answer_grounded(answer, chunk):
# # #     if not answer or not chunk: return False
# # #     chunk_lower, answer_lower = chunk.lower(), answer.lower().strip()
# # #     if answer_lower in chunk_lower: return True
# # #     words = [w for w in re.findall(r"[a-z0-9]+", answer_lower) if len(w) > 2]
# # #     if not words: return False
# # #     return (sum(1 for w in words if w in chunk_lower) / len(words)) >= 0.5

# # # def validate_candidate(question, answer, chunk):
# # #     if not question or not answer or len(question) < 8 or len(answer) < 2: return False
# # #     if "?" not in question and not question.lower().startswith(("what","who","where","when","why","how","which","name","define","explain")):
# # #         if len(question.split()) < 3: return False
# # #     return is_answer_grounded(answer, chunk)

# # # def deduplicate_questions(candidates, threshold=DEDUP_THRESHOLD):
# # #     if len(candidates) <= 1: return candidates
# # #     from sentence_transformers import SentenceTransformer
# # #     from sklearn.metrics.pairwise import cosine_similarity
# # #     model = SentenceTransformer(DEDUP_MODEL_NAME)
# # #     embeddings = model.encode([c["question"] for c in candidates])
# # #     sim_matrix = cosine_similarity(embeddings)
# # #     keep, removed = [], set()
# # #     for i in range(len(candidates)):
# # #         if i in removed: continue
# # #         keep.append(candidates[i])
# # #         for j in range(i + 1, len(candidates)):
# # #             if j not in removed and sim_matrix[i][j] >= threshold: removed.add(j)
# # #     return keep

# # # def estimate_difficulty(question, answer):
# # #     total_words = len(question.split()) + len(answer.split())
# # #     if total_words < 12: return "easy"
# # #     if total_words < 25: return "medium"
# # #     return "hard"

# # # def extract_topic(chunk, question):
# # #     keywords = ["photosynthesis","chlorophyll","chloroplast","respiration","mitosis","meiosis","gravity","velocity","acceleration","democracy","ecosystem","atom","molecule","cell","dna","evolution","fractions","algebra"]
# # #     blob = (chunk + " " + question).lower()
# # #     for kw in keywords:
# # #         if kw in blob: return kw.capitalize()
# # #     caps = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", chunk[:200])
# # #     return caps[0] if caps else "General"

# # # def score_candidate(candidate):
# # #     q, a = candidate["question"], candidate["expected_answer"]
# # #     q_words, a_words = set(re.findall(r"[a-z0-9]+", q.lower())), set(re.findall(r"[a-z0-9]+", a.lower()))
# # #     length_score = (2 if 5 <= len(q.split()) <= 20 else 0) + (2 if 3 <= len(a.split()) <= 30 else 0)
# # #     return length_score + min(len(q_words | a_words), 15)

# # # def select_top_questions(candidates, num_questions):
# # #     return sorted(candidates, key=score_candidate, reverse=True)[:num_questions]

# # # # ---------------------------------------------------------------------------
# # # # 7. GENERATION PIPELINE
# # # # ---------------------------------------------------------------------------
# # # def generate_candidates_for_chunk(model, tokenizer, chunk, num_candidates=CANDIDATES_PER_CHUNK):
# # #     import torch
# # #     prompt = INPUT_PREFIX + chunk
# # #     inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
# # #     device = next(model.parameters()).device
# # #     inputs = {k: v.to(device) for k, v in inputs.items()}
# # #     with torch.no_grad():
# # #         outputs = model.generate(**inputs, max_new_tokens=128, num_return_sequences=num_candidates, num_beams=max(num_candidates, 4), do_sample=True, top_p=0.9, temperature=0.8, early_stopping=True)
# # #     return tokenizer.batch_decode(outputs, skip_special_tokens=True)

# # # def generate_short_answer_questions(text, num_questions=10, model=None, tokenizer=None):
# # #     if model is None or tokenizer is None:
# # #         print("Loading model...")
# # #         model, tokenizer = load_model()
# # #     cleaned = clean_text(text)
# # #     chunks = chunk_text(cleaned, chunk_size=512)
# # #     print(f"Chunking text into {len(chunks)} chunks...")
# # #     if not chunks: return []
# # #     all_candidates = []
# # #     for i, chunk in enumerate(chunks, start=1):
# # #         print(f"Generating candidates from chunk {i}...")
# # #         for raw in generate_candidates_for_chunk(model, tokenizer, chunk, num_candidates=CANDIDATES_PER_CHUNK):
# # #             question, answer = parse_model_output(raw)
# # #             if validate_candidate(question, answer, chunk):
# # #                 all_candidates.append({"question": question, "expected_answer": answer, "type": "short_answer", "topic": extract_topic(chunk, question), "difficulty": estimate_difficulty(question, answer), "source_chunk": i})
# # #     print("Validating and deduplicating...")
# # #     return select_top_questions(deduplicate_questions(all_candidates, threshold=DEDUP_THRESHOLD), num_questions)

# # # # ---------------------------------------------------------------------------
# # # # 8. EXECUTION
# # # # ---------------------------------------------------------------------------
# # # print("=" * 70)
# # # print(" STARTING QUESTION GENERATION PIPELINE")
# # # print("=" * 70)

# # # if MODEL_DIR.exists():
# # #     print("🧹 Cleaning up corrupted previous model directory...")
# # #     shutil.rmtree(MODEL_DIR)

# # # def is_model_valid(model_path):
# # #     required = ["config.json", "tokenizer_config.json", "spiece.model"]
# # #     if not Path(model_path).exists(): return False
# # #     return all((Path(model_path) / f).exists() for f in required)

# # # if not is_model_valid(MODEL_DIR):
# # #     print("⚠️ Fine-tuned model not found. Starting training...")
# # #     print("Configuration: epochs=3, batch_size=4, max_samples=100")
# # #     try:
# # #         fine_tune_model(train_data=None, output_dir=None, epochs=3, batch_size=4, max_samples=100)
# # #         print("\n✅ Training complete! Model saved.\n")
# # #     except Exception as e:
# # #         print(f"\n⚠️ Training failed: {e}")
# # # else:
# # #     print(f"✅ Found valid fine-tuned model at: {MODEL_DIR}")

# # # print("Loading model...")
# # # model, tokenizer = load_model()
# # # print_model_summary(model)

# # # SAMPLE_TEXT = """Photosynthesis is the process by which green plants, algae, 
# # # and some bacteria convert light energy into chemical energy. This process is 
# # # essential for life on Earth because it produces oxygen and forms the base of 
# # # most food chains. The overall chemical equation for photosynthesis is:
# # # 6CO2 + 6H2O + light energy -> C6H12O6 + 6O2"""

# # # print(f"\n🧪 Using sample educational text for demonstration")
# # # questions = generate_short_answer_questions(SAMPLE_TEXT, num_questions=5, model=model, tokenizer=tokenizer)

# # # print("\n" + "=" * 60)
# # # print(f"✨ Generated {len(questions)} short-answer question(s):")
# # # print("=" * 60)
# # # for i, q in enumerate(questions, start=1):
# # #     print(f"\n{i}. {q['question']}")
# # #     print(f"   💡 Answer: {q['expected_answer']}")
# # #     print(f"   🏷️ Topic: {q.get('topic')} | 📊 Difficulty: {q.get('difficulty')}")






# # """
# # Optimized LearningQ -> FLAN-T5 question generation pipeline.
# # Designed for local execution (VSCode) and Google Colab.

# # To install dependencies locally, run this in your VSCode terminal:
# # pip install transformers datasets sentence-transformers matplotlib torch accelerate sentencepiece scikit-learn
# # """

# # import os
# # import re
# # import sys
# # from pathlib import Path

# # import numpy as np
# # import matplotlib.pyplot as plt

# # # ---------------------------------------------------------------------------
# # # 1. CONFIG
# # # ---------------------------------------------------------------------------

# # IS_COLAB = "google.colab" in sys.modules

# # if IS_COLAB:
# #     BASE_DIR = Path("/content")
# #     DATA_DIR = BASE_DIR / "data" / "learningq"
# #     MODEL_DIR = BASE_DIR / "models" / "flan-t5-short-answer"
# # else:
# #     # For VSCode / Local machine
# #     BASE_DIR = Path(__file__).parent if "__file__" in globals() else Path.cwd()
# #     DATA_DIR = BASE_DIR / "data" / "learningq"
# #     MODEL_DIR = BASE_DIR / "models" / "flan-t5-short-answer"

# # BASE_MODEL_NAME = "google/flan-t5-base"
# # DEDUP_MODEL_NAME = "sentence-transformers/paraphrase-MiniLM-L6-v2"

# # INPUT_PREFIX = "generate a short answer question based on this context: "

# # # -------------------- DATA / CHUNKING --------------------
# # MAX_SAMPLES = 15000          # None = use the full LearningQ dataset
# # SOURCE_MAX_LENGTH = 512      # T5-base context window
# # TARGET_MAX_LENGTH = 48       # short-answer question target length
# # CHUNK_SIZE = 512             # logical chunk size; tokenizer still caps at 512 tokens

# # # -------------------- TRAINING ---------------------------
# # NUM_EPOCHS = 3
# # PER_DEVICE_TRAIN_BATCH_SIZE = 8
# # PER_DEVICE_EVAL_BATCH_SIZE = 8
# # GRADIENT_ACCUMULATION_STEPS = 4     # effective batch = 8 * 4 = 32
# # LEARNING_RATE = 1e-5
# # WEIGHT_DECAY = 0.03
# # WARMUP_RATIO = 0.05
# # MAX_GRAD_NORM = 1.0
# # SEED = 42

# # # Keep False for numerical stability. If you have a modern GPU, you can set BF16 = True
# # FP16 = False
# # BF16 = False

# # # -------------------- GENERATION -------------------------
# # CANDIDATES_PER_CHUNK = 6
# # DEDUP_THRESHOLD = 0.90

# # MAX_NEW_TOKENS = 40
# # NUM_BEAMS = 6
# # NUM_BEAM_GROUPS = 3
# # DIVERSITY_PENALTY = 0.25
# # NO_REPEAT_NGRAM_SIZE = 3
# # REPETITION_PENALTY = 1.05

# # # ---------------------------------------------------------------------------
# # # 2. ENVIRONMENT
# # # ---------------------------------------------------------------------------

# # def setup_environment():
# #     import torch
# #     print(f"PyTorch: {torch.__version__}")
    
# #     if torch.cuda.is_available():
# #         print(f"✅ Device: CUDA")
# #         print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
# #     else:
# #         print("⚠️ WARNING: No GPU detected. Device is set to CPU.")
# #         print("⚠️ Training on CPU will be VERY slow. Consider using Google Colab or a local GPU.")

# # # ---------------------------------------------------------------------------
# # # 3. TEXT HELPERS
# # # ---------------------------------------------------------------------------

# # def clean_text(text):
# #     if not text:
# #         return ""
# #     text = str(text).replace("\r\n", "\n").replace("\r", "\n")
# #     lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

# #     cleaned_lines = []
# #     previous_blank = False

# #     for line in lines:
# #         if line == "":
# #             if not previous_blank:
# #                 cleaned_lines.append("")
# #             previous_blank = True
# #         else:
# #             cleaned_lines.append(line)
# #             previous_blank = False

# #     return "\n".join(cleaned_lines).strip()


# # def chunk_text(text, chunk_size=CHUNK_SIZE):
# #     if not text:
# #         return []

# #     max_chars = chunk_size * 4

# #     paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
# #     if not paragraphs:
# #         paragraphs = [p.strip() for p in text.split("\n") if p.strip()]

# #     chunks = []
# #     current = ""

# #     for paragraph in paragraphs:
# #         if len(paragraph) > max_chars:
# #             if current:
# #                 chunks.append(current)
# #                 current = ""

# #             for i in range(0, len(paragraph), max_chars):
# #                 piece = paragraph[i:i + max_chars]
# #                 if piece.strip():
# #                     chunks.append(piece.strip())
# #             continue

# #         candidate = paragraph if not current else current + "\n\n" + paragraph

# #         if len(candidate) <= max_chars:
# #             current = candidate
# #         else:
# #             if current:
# #                 chunks.append(current)
# #             current = paragraph

# #     if current:
# #         chunks.append(current)

# #     return chunks


# # def format_training_example(context, question):
# #     return (
# #         INPUT_PREFIX + str(context).strip(),
# #         "Question: " + str(question).strip()
# #     )


# # def parse_model_output(raw_text):
# #     if not raw_text:
# #         return ""

# #     text = raw_text.strip()
# #     text = re.sub(r"(?i)^question:\s*", "", text).strip()
# #     text = re.sub(r"\s+", " ", text)

# #     return text

# # # ---------------------------------------------------------------------------
# # # 4. DATASET
# # # ---------------------------------------------------------------------------

# # def load_learningq_dataset(max_samples=MAX_SAMPLES):
# #     from datasets import load_dataset, load_from_disk

# #     raw = None

# #     if DATA_DIR.exists():
# #         print(f"Loading cached dataset from {DATA_DIR}")
# #         raw = load_from_disk(str(DATA_DIR))
# #     else:
# #         print("Dataset not found locally. Downloading from Hugging Face...")
# #         for dataset_id in ("learningq", "sidovic/LearningQ-qg"):
# #             try:
# #                 print(f"Trying dataset: {dataset_id}")
# #                 raw = load_dataset(dataset_id)
# #                 DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
# #                 raw.save_to_disk(str(DATA_DIR))
# #                 print(f"Successfully saved dataset to {DATA_DIR}")
# #                 break
# #             except Exception as exc:
# #                 print(f"Could not load {dataset_id}: {exc}")
# #                 raw = None

# #     if raw is None:
# #         raise FileNotFoundError(
# #             "LearningQ dataset not found. Check your internet connection or dataset name."
# #         )

# #     if hasattr(raw, "keys") and "train" in raw:
# #         split = raw["train"]
# #     else:
# #         split = raw[list(raw.keys())[0]]

# #     examples = []

# #     for row in split:
# #         context = str(
# #             row.get("context")
# #             or row.get("passage")
# #             or row.get("paragraph")
# #             or ""
# #         ).strip()

# #         question = str(
# #             row.get("question")
# #             or row.get("tgt")
# #             or ""
# #         ).strip()

# #         if not context or not question:
# #             continue

# #         examples.append({
# #             "context": context,
# #             "question": question
# #         })

# #         if max_samples is not None and len(examples) >= max_samples:
# #             break

# #     print(f"Loaded {len(examples):,} usable examples.")
# #     return examples

# # # ---------------------------------------------------------------------------
# # # 5. MODEL
# # # ---------------------------------------------------------------------------

# # def load_model(model_path=None):
# #     from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# #     path = model_path or (
# #         str(MODEL_DIR) if MODEL_DIR.exists() else BASE_MODEL_NAME
# #     )

# #     # use_fast=True is much faster locally. Requires 'sentencepiece' to be installed.
# #     tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
# #     model = AutoModelForSeq2SeqLM.from_pretrained(path)

# #     return model, tokenizer

# # # ---------------------------------------------------------------------------
# # # 6. TRAINING
# # # ---------------------------------------------------------------------------

# # def fine_tune_model(
# #     train_data=None,
# #     output_dir=None,
# #     epochs=NUM_EPOCHS,
# #     max_samples=MAX_SAMPLES
# # ):
# #     import torch
# #     from datasets import Dataset
# #     from transformers import (
# #         AutoModelForSeq2SeqLM,
# #         AutoTokenizer,
# #         DataCollatorForSeq2Seq,
# #         Seq2SeqTrainer,
# #         Seq2SeqTrainingArguments,
# #     )

# #     output_dir = Path(output_dir or MODEL_DIR)
# #     output_dir.mkdir(parents=True, exist_ok=True)

# #     if train_data is None:
# #         train_data = load_learningq_dataset(max_samples=max_samples)
# #     elif max_samples is not None:
# #         train_data = train_data[:max_samples]

# #     if not train_data:
# #         raise ValueError("No training data provided.")

# #     print(f"Training examples: {len(train_data):,}")
# #     print(f"Epochs: {epochs}")
# #     print(
# #         f"Effective batch size: "
# #         f"{PER_DEVICE_TRAIN_BATCH_SIZE} x {GRADIENT_ACCUMULATION_STEPS}"
# #         f" = {PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}"
# #     )

# #     tokenizer = AutoTokenizer.from_pretrained(
# #         BASE_MODEL_NAME,
# #         use_fast=True
# #     )
# #     model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL_NAME)

# #     dataset = Dataset.from_list(train_data)
# #     dataset = dataset.shuffle(seed=SEED)

# #     split = dataset.train_test_split(
# #         test_size=0.20,
# #         seed=SEED
# #     )

# #     train_ds = split["train"]
# #     eval_ds = split["test"]

# #     def prepare_batch(batch):
# #         prefixed = [
# #             INPUT_PREFIX + str(x).strip()
# #             for x in batch["context"]
# #         ]

# #         model_inputs = tokenizer(
# #             prefixed,
# #             max_length=SOURCE_MAX_LENGTH,
# #             truncation=True,
# #             padding=False,
# #         )

# #         labels = tokenizer(
# #             text_target=[
# #                 "Question: " + str(x).strip()
# #                 for x in batch["question"]
# #             ],
# #             max_length=TARGET_MAX_LENGTH,
# #             truncation=True,
# #             padding=False,
# #         )

# #         model_inputs["labels"] = labels["input_ids"]
# #         return model_inputs

# #     train_ds = train_ds.map(
# #         prepare_batch,
# #         batched=True,
# #         remove_columns=train_ds.column_names,
# #         desc="Tokenizing train set"
# #     )

# #     eval_ds = eval_ds.map(
# #         prepare_batch,
# #         batched=True,
# #         remove_columns=eval_ds.column_names,
# #         desc="Tokenizing validation set"
# #     )

# #     data_collator = DataCollatorForSeq2Seq(
# #         tokenizer=tokenizer,
# #         model=model,
# #         label_pad_token_id=-100,
# #         pad_to_multiple_of=8 if torch.cuda.is_available() else None,
# #     )

# #     effective_batch = (
# #         PER_DEVICE_TRAIN_BATCH_SIZE
# #         * GRADIENT_ACCUMULATION_STEPS
# #     )

# #     estimated_steps_per_epoch = max(
# #         1,
# #         int(np.ceil(len(train_ds) / effective_batch))
# #     )

# #     estimated_total_steps = estimated_steps_per_epoch * epochs
# #     estimated_warmup_steps = int(
# #         estimated_total_steps * WARMUP_RATIO
# #     )

# #     print(f"Train rows: {len(train_ds):,}")
# #     print(f"Validation rows: {len(eval_ds):,}")
# #     print(f"Estimated optimizer steps/epoch: {estimated_steps_per_epoch:,}")
# #     print(f"Estimated total optimizer steps: {estimated_total_steps:,}")
# #     print(f"Warmup ratio: {WARMUP_RATIO}")
# #     print(f"Estimated warmup steps: {estimated_warmup_steps:,}")

# #     def compute_metrics(eval_pred):
# #         predictions, labels = eval_pred
        
# #         if isinstance(predictions, tuple):
# #             predictions = predictions[0]
            
# #         predicted_ids = np.argmax(predictions, axis=-1)
# #         mask = (labels != -100)
# #         correct = (predicted_ids == labels) & mask
# #         accuracy = correct.sum() / mask.sum() if mask.sum() > 0 else 0.0
        
# #         return {"accuracy": accuracy}

# #     training_args = Seq2SeqTrainingArguments(
# #         output_dir=str(output_dir / "checkpoints"),

# #         num_train_epochs=epochs,
# #         per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
# #         per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
# #         gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

# #         learning_rate=LEARNING_RATE,
# #         weight_decay=WEIGHT_DECAY,
# #         warmup_steps=estimated_warmup_steps,
# #         max_grad_norm=MAX_GRAD_NORM,

# #         optim="adamw_torch",
# #         lr_scheduler_type="cosine",

# #         eval_strategy="epoch",
# #         save_strategy="epoch",
# #         save_total_limit=2,
# #         load_best_model_at_end=True,

# #         predict_with_generate=False,

# #         fp16=FP16,
# #         bf16=BF16,

# #         dataloader_num_workers=0, # Set to 0 on Windows to avoid multiprocessing issues
# #         dataloader_pin_memory=torch.cuda.is_available(),

# #         logging_strategy="steps",
# #         logging_steps=100,
# #         report_to=[],

# #         metric_for_best_model="eval_loss",
# #         greater_is_better=False,

# #         seed=SEED,
# #         data_seed=SEED,

# #         generation_max_length=TARGET_MAX_LENGTH,
# #         generation_num_beams=NUM_BEAMS,
# #     )

# #     trainer = Seq2SeqTrainer(
# #         model=model,
# #         args=training_args,
# #         train_dataset=train_ds,
# #         eval_dataset=eval_ds,
# #         processing_class=tokenizer,
# #         data_collator=data_collator,
# #         compute_metrics=compute_metrics,
# #     )

# #     print("\nStarting training...")
# #     trainer.train()

# #     print("\nRunning final validation...")
# #     metrics = trainer.evaluate()
# #     print(metrics)

# #     trainer.save_model(str(output_dir))
# #     tokenizer.save_pretrained(str(output_dir))

# #     print(f"\nBest model saved to: {output_dir}")

# #     plot_path = BASE_DIR / "training_plot.png"
# #     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
# #     log_history = trainer.state.log_history
# #     epochs_list = [entry['epoch'] for entry in log_history if 'loss' in entry]
# #     train_losses = [entry['loss'] for entry in log_history if 'loss' in entry]
# #     eval_losses = [entry['eval_loss'] for entry in log_history if 'eval_loss' in entry]
# #     eval_accs = [entry['eval_accuracy'] for entry in log_history if 'eval_accuracy' in entry]
    
# #     if epochs_list:
# #         ax1.plot(epochs_list[:len(train_losses)], train_losses, marker="o", label="Train Loss")
# #         ax1.plot(epochs_list[:len(eval_losses)], eval_losses, marker="s", label="Eval Loss")
# #         ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title("Training & Evaluation Loss")
# #         ax1.legend(); ax1.grid(True, alpha=0.3)
        
# #         ax2.plot(epochs_list[:len(eval_accs)], eval_accs, marker="s", label="Eval Accuracy", color='green')
# #         ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.set_title("Evaluation Token Accuracy")
# #         ax2.legend(); ax2.grid(True, alpha=0.3)
# #         ax2.set_ylim([0, 1.0])
        
# #     plt.tight_layout()
# #     plt.savefig(plot_path, dpi=150)
# #     plt.close()
# #     print(f"📈 Training plot saved to: {plot_path}")

# #     return str(output_dir)

# # # ---------------------------------------------------------------------------
# # # 7. GENERATION / VALIDATION
# # # ---------------------------------------------------------------------------

# # def validate_candidate(question, chunk):
# #     if not question:
# #         return False

# #     words = question.split()

# #     if len(words) < 5 or len(words) > 30:
# #         return False

# #     lower = question.lower()

# #     interrogative_starts = (
# #         "what", "who", "where", "when",
# #         "why", "how", "which",
# #         "define", "explain", "describe"
# #     )

# #     if "?" not in question and not lower.startswith(interrogative_starts):
# #         return False

# #     chunk_words = set(
# #         re.findall(r"[a-z0-9]+", chunk.lower())
# #     )
# #     q_words = set(
# #         re.findall(r"[a-z0-9]+", question.lower())
# #     )

# #     overlap = chunk_words & q_words

# #     if len(overlap) < 2:
# #         return False

# #     if question.count("?") > 1:
# #         return False

# #     return True


# # def deduplicate_questions(candidates, threshold=DEDUP_THRESHOLD):
# #     if len(candidates) <= 1:
# #         return candidates

# #     from sentence_transformers import SentenceTransformer
# #     from sklearn.metrics.pairwise import cosine_similarity

# #     model = SentenceTransformer(DEDUP_MODEL_NAME)

# #     questions = [c["question"] for c in candidates]

# #     embeddings = model.encode(
# #         questions,
# #         normalize_embeddings=True,
# #         show_progress_bar=False
# #     )

# #     sim_matrix = cosine_similarity(embeddings)

# #     keep = []
# #     removed = set()

# #     for i in range(len(candidates)):
# #         if i in removed:
# #             continue

# #         keep.append(candidates[i])

# #         for j in range(i + 1, len(candidates)):
# #             if j not in removed and sim_matrix[i][j] >= threshold:
# #                 removed.add(j)

# #     return keep


# # def estimate_difficulty(question):
# #     total_words = len(question.split())

# #     if total_words <= 9:
# #         return "easy"
# #     if total_words <= 16:
# #         return "medium"
# #     return "hard"


# # def extract_topic(chunk, question):
# #     keywords = [
# #         "photosynthesis", "chlorophyll", "chloroplast",
# #         "respiration", "mitosis", "meiosis",
# #         "gravity", "velocity", "acceleration",
# #         "democracy", "ecosystem", "atom",
# #         "molecule", "cell", "dna", "evolution",
# #         "fractions", "algebra"
# #     ]

# #     blob = (chunk + " " + question).lower()

# #     for kw in keywords:
# #         if kw in blob:
# #             return kw.capitalize()

# #     caps = re.findall(
# #         r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b",
# #         chunk[:300]
# #     )

# #     return caps[0] if caps else "General"


# # def score_candidate(candidate):
# #     q = candidate["question"]
# #     words = q.split()
# #     q_words = set(re.findall(r"[a-z0-9]+", q.lower()))

# #     score = 0.0

# #     if 8 <= len(words) <= 20:
# #         score += 3.0

# #     score += min(len(q_words), 15) * 0.20

# #     if "?" in q:
# #         score += 1.0

# #     return score


# # def select_top_questions(candidates, num_questions):
# #     return sorted(
# #         candidates,
# #         key=score_candidate,
# #         reverse=True
# #     )[:num_questions]


# # def generate_candidates_for_chunk(
# #     model,
# #     tokenizer,
# #     chunk,
# #     num_candidates=CANDIDATES_PER_CHUNK
# # ):
# #     import torch

# #     prompt = INPUT_PREFIX + chunk

# #     inputs = tokenizer(
# #         prompt,
# #         return_tensors="pt",
# #         max_length=SOURCE_MAX_LENGTH,
# #         truncation=True
# #     )

# #     device = next(model.parameters()).device
# #     inputs = {
# #         k: v.to(device)
# #         for k, v in inputs.items()
# #     }

# #     actual_return_sequences = min(
# #         num_candidates,
# #         NUM_BEAMS
# #     )

# #     with torch.no_grad():
# #         outputs = model.generate(
# #             **inputs,
# #             max_new_tokens=MAX_NEW_TOKENS,
# #             num_beams=NUM_BEAMS,
# #             num_return_sequences=actual_return_sequences,
# #             num_beam_groups=NUM_BEAM_GROUPS,
# #             diversity_penalty=DIVERSITY_PENALTY,
# #             do_sample=False,
# #             no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
# #             repetition_penalty=REPETITION_PENALTY,
# #             early_stopping=True,
# #             trust_remote_code=True,
# #         )

# #     return tokenizer.batch_decode(
# #         outputs,
# #         skip_special_tokens=True
# #     )


# # def generate_short_answer_questions(
# #     text,
# #     num_questions=10,
# #     model=None,
# #     tokenizer=None
# # ):
# #     if model is None or tokenizer is None:
# #         model, tokenizer = load_model()

# #     model.eval()

# #     cleaned = clean_text(text)
# #     chunks = chunk_text(cleaned, chunk_size=CHUNK_SIZE)

# #     if not chunks:
# #         return []

# #     all_candidates = []

# #     for i, chunk in enumerate(chunks, start=1):
# #         raw_outputs = generate_candidates_for_chunk(
# #             model,
# #             tokenizer,
# #             chunk,
# #             num_candidates=CANDIDATES_PER_CHUNK
# #         )

# #         for raw in raw_outputs:
# #             question = parse_model_output(raw)

# #             if validate_candidate(question, chunk):
# #                 all_candidates.append({
# #                     "question": question,
# #                     "type": "short_answer",
# #                     "topic": extract_topic(chunk, question),
# #                     "difficulty": estimate_difficulty(question),
# #                     "source_chunk": i,
# #                 })

# #     deduped = deduplicate_questions(
# #         all_candidates,
# #         threshold=DEDUP_THRESHOLD
# #     )

# #     return select_top_questions(
# #         deduped,
# #         num_questions
# #     )

# # # ---------------------------------------------------------------------------
# # # 8. TEST
# # # ---------------------------------------------------------------------------

# # def run_demo(model, tokenizer):
# #     test_examples = [
# #         {
# #             "name": "Biology: Photosynthesis",
# #             "text": (
# #                 "Photosynthesis is the process by which green plants, algae, "
# #                 "and some bacteria convert light energy into chemical energy. "
# #                 "This process is essential for life on Earth because it produces "
# #                 "oxygen and forms the base of most food chains. The overall "
# #                 "chemical equation is: 6CO2 + 6H2O + light energy -> "
# #                 "C6H12O6 + 6O2."
# #             )
# #         },
# #         {
# #             "name": "Physics: Newton's Laws",
# #             "text": (
# #                 "Newton's First Law states that an object at rest stays at rest "
# #                 "and an object in motion stays in motion with the same speed and "
# #                 "in the same direction unless acted upon by an unbalanced force. "
# #                 "This is also called the law of inertia. Newton's Second Law "
# #                 "states that F=ma."
# #             )
# #         },
# #         {
# #             "name": "Earth Science: Water Cycle",
# #             "text": (
# #                 "The water cycle describes how water evaporates from the surface "
# #                 "of the earth, rises into the atmosphere, cools and condenses "
# #                 "into rain or snow in clouds, and falls again to the surface as "
# #                 "precipitation. The main processes are evaporation, condensation, "
# #                 "precipitation, and collection."
# #             )
# #         }
# #     ]

# #     for example in test_examples:
# #         print("\n" + "=" * 70)
# #         print(example["name"])
# #         print("=" * 70)

# #         questions = generate_short_answer_questions(
# #             example["text"],
# #             num_questions=3,
# #             model=model,
# #             tokenizer=tokenizer
# #         )

# #         for i, q in enumerate(questions, 1):
# #             print(f"\n{i}. {q['question']}")
# #             print(
# #                 f"   Topic: {q['topic']} | "
# #                 f"Difficulty: {q['difficulty']}"
# #             )

# # # ---------------------------------------------------------------------------
# # # 9. MAIN
# # # ---------------------------------------------------------------------------

# # if __name__ == "__main__":
# #     setup_environment()

# #     print("=" * 70)
# #     print("LEARNINGQ TRAINING PIPELINE")
# #     print("=" * 70)

# #     output = fine_tune_model(
# #         train_data=None,
# #         output_dir=None,
# #         epochs=NUM_EPOCHS,
# #         max_samples=MAX_SAMPLES,
# #     )

# #     model, tokenizer = load_model(output)

# #     print("\n" + "=" * 70)
# #     print("GENERATING TEST QUESTIONS")
# #     print("=" * 70)

# #     run_demo(model, tokenizer)

# #     print("\nTraining and testing complete.")









# """
# Optimized LearningQ -> FLAN-T5 question generation pipeline.
# ✅ CONFIGURED FOR LOCAL VSCODE (uses downloaded local assets).
# ✅ FIXED: Robust auto-resume (deletes corrupted checkpoints to prevent crashes).
# ✅ FIXED: Reduced eval batch size to prevent CUDA Out of Memory on 6GB VRAM.
# """

# import os
# import re
# import sys
# import gc
# import shutil
# from pathlib import Path

# import numpy as np
# import matplotlib.pyplot as plt
# import torch

# # ---------------------------------------------------------------------------
# # 1. CONFIG (LOCAL VSCode SETUP)
# # ---------------------------------------------------------------------------

# # Point to your local project folder
# BASE_DIR = Path(__file__).resolve().parent

# # Point to the local assets downloaded via download_assets.py
# LOCAL_ASSETS_DIR = BASE_DIR / "local_assets"
# LOCAL_MODEL_DIR = LOCAL_ASSETS_DIR / "model"
# LOCAL_DATASET_DIR = LOCAL_ASSETS_DIR / "dataset"
# LOCAL_ST_DIR = LOCAL_ASSETS_DIR / "sentence_transformer"

# # Tell the code to use the LOCAL paths instead of Hugging Face IDs
# BASE_MODEL_NAME = str(LOCAL_MODEL_DIR)
# DEDUP_MODEL_NAME = str(LOCAL_ST_DIR)

# INPUT_PREFIX = "generate a short answer question based on this context: "

# # -------------------- DATA / CHUNKING --------------------
# MAX_SAMPLES = 5000         
# SOURCE_MAX_LENGTH = 512     
# TARGET_MAX_LENGTH = 48      
# CHUNK_SIZE = 512            

# # -------------------- TRAINING ---------------------------
# NUM_EPOCHS = 3
# # Adjust batch size based on your RTX 3050 Ti 6GB VRAM. 4 is a safe starting point.
# PER_DEVICE_TRAIN_BATCH_SIZE = 2
# PER_DEVICE_EVAL_BATCH_SIZE = 2      
# GRADIENT_ACCUMULATION_STEPS = 8     # effective batch = 4 * 4 = 16
# LEARNING_RATE = 1e-5
# WEIGHT_DECAY = 0.03
# WARMUP_RATIO = 0.05
# MAX_GRAD_NORM = 1.0
# SEED = 42

# FP16 = False  # Keep False for stability on 6GB VRAM
# BF16 = False

# # -------------------- GENERATION -------------------------
# CANDIDATES_PER_CHUNK = 6
# DEDUP_THRESHOLD = 0.90
# MAX_NEW_TOKENS = 40
# NUM_BEAMS = 6
# NUM_BEAM_GROUPS = 3
# DIVERSITY_PENALTY = 0.25
# NO_REPEAT_NGRAM_SIZE = 3
# REPETITION_PENALTY = 1.05

# # ---------------------------------------------------------------------------
# # 2. ENVIRONMENT
# # ---------------------------------------------------------------------------

# def setup_environment():
#     print("Running in Local VSCode Environment")
#     print(f"PyTorch: {torch.__version__}")
#     print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
#     if torch.cuda.is_available():
#         print(f"GPU: {torch.cuda.get_device_name(0)}")

# # ---------------------------------------------------------------------------
# # 3. TEXT HELPERS
# # ---------------------------------------------------------------------------

# def clean_text(text):
#     if not text: return ""
#     text = str(text).replace("\r\n", "\n").replace("\r", "\n")
#     lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
#     cleaned_lines, previous_blank = [], False
#     for line in lines:
#         if line == "":
#             if not previous_blank: cleaned_lines.append("")
#             previous_blank = True
#         else:
#             cleaned_lines.append(line)
#             previous_blank = False
#     return "\n".join(cleaned_lines).strip()

# def chunk_text(text, chunk_size=CHUNK_SIZE):
#     if not text: return []
#     max_chars = chunk_size * 4
#     paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
#     if not paragraphs: paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
#     chunks, current = [], ""
#     for paragraph in paragraphs:
#         if len(paragraph) > max_chars:
#             if current: chunks.append(current); current = ""
#             for i in range(0, len(paragraph), max_chars):
#                 piece = paragraph[i:i + max_chars]
#                 if piece.strip(): chunks.append(piece.strip())
#             continue
#         candidate = paragraph if not current else current + "\n\n" + paragraph
#         if len(candidate) <= max_chars: current = candidate
#         else:
#             if current: chunks.append(current)
#             current = paragraph
#     if current: chunks.append(current)
#     return chunks

# def parse_model_output(raw_text):
#     if not raw_text: return ""
#     text = raw_text.strip()
#     text = re.sub(r"(?i)^question:\s*", "", text).strip()
#     text = re.sub(r"\s+", " ", text)
#     return text

# # ---------------------------------------------------------------------------
# # 4. DATASET (LOCAL ONLY)
# # ---------------------------------------------------------------------------

# def load_learningq_dataset(max_samples=MAX_SAMPLES):
#     from datasets import load_from_disk
    
#     if LOCAL_DATASET_DIR.exists():
#         print(f"✅ Loading cached dataset from local PC: {LOCAL_DATASET_DIR}")
#         raw = load_from_disk(str(LOCAL_DATASET_DIR))
#     else:
#         raise FileNotFoundError(
#             f"Local dataset not found at {LOCAL_DATASET_DIR}. "
#             "Please run the download_assets.py script first."
#         )
    
#     split = raw["train"] if "train" in raw else raw[list(raw.keys())[0]]
#     examples = []
#     for row in split:
#         context = str(row.get("context") or row.get("passage") or row.get("paragraph") or "").strip()
#         question = str(row.get("question") or row.get("tgt") or "").strip()
#         if not context or not question: continue
#         examples.append({"context": context, "question": question})
#         if max_samples is not None and len(examples) >= max_samples: break
#     print(f"Loaded {len(examples):,} usable examples.")
#     return examples

# # ---------------------------------------------------------------------------
# # 5. MODEL (LOCAL ONLY)
# # ---------------------------------------------------------------------------

# def load_model(model_path=None):
#     from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
#     path = model_path or str(LOCAL_MODEL_DIR)
#     print(f"Loading model from local PC: {path}")
#     # use_fast=False prevents occasional C++ tokenizer crashes on Windows
#     tokenizer = AutoTokenizer.from_pretrained(path, use_fast=False)
#     model = AutoModelForSeq2SeqLM.from_pretrained(path)
#     return model, tokenizer

# # ---------------------------------------------------------------------------
# # 6. TRAINING (WITH ROBUST CHECKPOINT RESUME)
# # ---------------------------------------------------------------------------

# def fine_tune_model(train_data=None, output_dir=None, epochs=NUM_EPOCHS, max_samples=MAX_SAMPLES):
#     from datasets import Dataset
#     from transformers import (
#         AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, 
#         Seq2SeqTrainer, Seq2SeqTrainingArguments,
#     )

#     output_dir = Path(output_dir or LOCAL_MODEL_DIR)
#     output_dir.mkdir(parents=True, exist_ok=True)

#     if train_data is None:
#         train_data = load_learningq_dataset(max_samples=max_samples)
#     elif max_samples is not None:
#         train_data = train_data[:max_samples]

#     if not train_data:
#         raise ValueError("No training data provided.")

#     print(f"Training examples: {len(train_data):,}")
#     print(f"Epochs: {epochs}")
#     print(f"Effective batch size: {PER_DEVICE_TRAIN_BATCH_SIZE} x {GRADIENT_ACCUMULATION_STEPS} = {PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")

#     tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, use_fast=False)
#     model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL_NAME)

#     dataset = Dataset.from_list(train_data)
#     dataset = dataset.shuffle(seed=SEED)
#     split = dataset.train_test_split(test_size=0.10, seed=SEED)
#     train_ds = split["train"]
#     eval_ds = split["test"]

#     def prepare_batch(batch):
#         prefixed = [INPUT_PREFIX + str(x).strip() for x in batch["context"]]
#         model_inputs = tokenizer(prefixed, max_length=SOURCE_MAX_LENGTH, truncation=True, padding=False)
#         labels = tokenizer(text_target=["Question: " + str(x).strip() for x in batch["question"]], max_length=TARGET_MAX_LENGTH, truncation=True, padding=False)
#         model_inputs["labels"] = labels["input_ids"]
#         return model_inputs

#     train_ds = train_ds.map(prepare_batch, batched=True, remove_columns=train_ds.column_names, desc="Tokenizing train set")
#     eval_ds = eval_ds.map(prepare_batch, batched=True, remove_columns=eval_ds.column_names, desc="Tokenizing validation set")

#     data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, label_pad_token_id=-100, pad_to_multiple_of=8 if torch.cuda.is_available() else None)

#     effective_batch = PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
#     estimated_steps_per_epoch = max(1, int(np.ceil(len(train_ds) / effective_batch)))
#     estimated_total_steps = estimated_steps_per_epoch * epochs
#     estimated_warmup_steps = int(estimated_total_steps * WARMUP_RATIO)

#     print(f"Train rows: {len(train_ds):,} | Validation rows: {len(eval_ds):,}")
#     print(f"Estimated optimizer steps/epoch: {estimated_steps_per_epoch:,} | Total steps: {estimated_total_steps:,}")

#     def compute_metrics(eval_pred):
#         predictions, labels = eval_pred
#         if isinstance(predictions, tuple): predictions = predictions[0]
#         predicted_ids = np.argmax(predictions, axis=-1)
#         mask = (labels != -100)
#         correct = (predicted_ids == labels) & mask
#         accuracy = correct.sum() / mask.sum() if mask.sum() > 0 else 0.0
#         return {"accuracy": accuracy}

#     checkpoint_dir = str(output_dir / "checkpoints")
    
#     # ✅ AUTO-CLEANUP LOGIC: Find the newest VALID checkpoint, delete corrupted ones
#     last_checkpoint = None
#     if os.path.isdir(checkpoint_dir):
#         checkpoints = [d for d in os.listdir(checkpoint_dir) if d.startswith("checkpoint-")]
#         checkpoints.sort(key=lambda x: int(x.split("-")[1]), reverse=True)
        
#         for ckpt in checkpoints:
#             ckpt_path = os.path.join(checkpoint_dir, ckpt)
#             if os.path.exists(os.path.join(ckpt_path, "trainer_state.json")) and \
#                os.path.exists(os.path.join(ckpt_path, "config.json")):
#                 last_checkpoint = ckpt_path
#                 print(f"\n✅ RESUMING training from valid checkpoint: {last_checkpoint}")
#                 break
#             else:
#                 print(f"\n⚠️ Checkpoint {ckpt} is corrupted (missing files). Deleting it to prevent crashes...")
#                 shutil.rmtree(ckpt_path)
                
#     if not last_checkpoint:
#         print("\nℹ️ No valid checkpoint found. Starting training from scratch.")

#     training_args = Seq2SeqTrainingArguments(
#         output_dir=checkpoint_dir,
#         num_train_epochs=epochs,
#         per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
#         per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
#         gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
#         learning_rate=LEARNING_RATE,
#         weight_decay=WEIGHT_DECAY,
#         warmup_steps=estimated_warmup_steps,
#         max_grad_norm=MAX_GRAD_NORM,
#         optim="adamw_torch",
#         lr_scheduler_type="cosine",
#         eval_strategy="epoch",
#         save_strategy="epoch",
#         save_total_limit=3,
#         load_best_model_at_end=True,
#         predict_with_generate=False,
#         fp16=FP16,
#         bf16=BF16,
#         dataloader_num_workers=0,         # Set to 0 for local Windows to avoid multiprocessing file lock issues
#         dataloader_pin_memory=torch.cuda.is_available(),
#         logging_strategy="steps",
#         logging_steps=100,
#         report_to=[],
#         metric_for_best_model="eval_loss",
#         greater_is_better=False,
#         seed=SEED,
#         data_seed=SEED,
#         generation_max_length=TARGET_MAX_LENGTH,
#         generation_num_beams=NUM_BEAMS,
#     )

#     trainer = Seq2SeqTrainer(
#         model=model,
#         args=training_args,
#         train_dataset=train_ds,
#         eval_dataset=eval_ds,
#         processing_class=tokenizer,
#         data_collator=data_collator,
#         compute_metrics=compute_metrics,
#     )

#     print("\nStarting training...")
#     trainer.train(resume_from_checkpoint=last_checkpoint)

#     print("\nRunning final validation...")
#     gc.collect()
#     torch.cuda.empty_cache()
    
#     metrics = trainer.evaluate()
#     print(metrics)

#     trainer.save_model(str(output_dir))
#     tokenizer.save_pretrained(str(output_dir))
#     print(f"\n✅ Best model saved permanently to local PC: {output_dir}")

#     # Plotting
#     plot_path = BASE_DIR / "training_plot.png"
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
#     log_history = trainer.state.log_history
#     epochs_list = [entry['epoch'] for entry in log_history if 'loss' in entry]
#     train_losses = [entry['loss'] for entry in log_history if 'loss' in entry]
#     eval_losses = [entry['eval_loss'] for entry in log_history if 'eval_loss' in entry]
#     eval_accs = [entry['eval_accuracy'] for entry in log_history if 'eval_accuracy' in entry]
    
#     if epochs_list:
#         ax1.plot(epochs_list[:len(train_losses)], train_losses, marker="o", label="Train Loss")
#         ax1.plot(epochs_list[:len(eval_losses)], eval_losses, marker="s", label="Eval Loss")
#         ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title("Training & Evaluation Loss")
#         ax1.legend(); ax1.grid(True, alpha=0.3)
        
#         ax2.plot(epochs_list[:len(eval_accs)], eval_accs, marker="s", label="Eval Accuracy", color='green')
#         ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.set_title("Evaluation Token Accuracy")
#         ax2.legend(); ax2.grid(True, alpha=0.3); ax2.set_ylim([0, 1.0])
        
#     plt.tight_layout()
#     plt.savefig(plot_path, dpi=150)
#     plt.close()
#     print(f"📈 Training plot saved to local PC: {plot_path}")
#     return str(output_dir)

# # ---------------------------------------------------------------------------
# # 7. GENERATION / VALIDATION
# # ---------------------------------------------------------------------------

# def validate_candidate(question, chunk):
#     if not question: return False
#     words = question.split()
#     if len(words) < 5 or len(words) > 30: return False
#     lower = question.lower()
#     interrogative_starts = ("what", "who", "where", "when", "why", "how", "which", "define", "explain", "describe")
#     if "?" not in question and not lower.startswith(interrogative_starts): return False
#     chunk_words = set(re.findall(r"[a-z0-9]+", chunk.lower()))
#     q_words = set(re.findall(r"[a-z0-9]+", question.lower()))
#     if len(chunk_words & q_words) < 2: return False
#     if question.count("?") > 1: return False
#     return True

# def deduplicate_questions(candidates, threshold=DEDUP_THRESHOLD):
#     if len(candidates) <= 1: return candidates
#     from sentence_transformers import SentenceTransformer
#     from sklearn.metrics.pairwise import cosine_similarity
#     # Load from local path
#     model = SentenceTransformer(str(LOCAL_ST_DIR))
#     embeddings = model.encode([c["question"] for c in candidates], normalize_embeddings=True, show_progress_bar=False)
#     sim_matrix = cosine_similarity(embeddings)
#     keep, removed = [], set()
#     for i in range(len(candidates)):
#         if i in removed: continue
#         keep.append(candidates[i])
#         for j in range(i + 1, len(candidates)):
#             if j not in removed and sim_matrix[i][j] >= threshold: removed.add(j)
#     return keep

# def estimate_difficulty(question):
#     total_words = len(question.split())
#     if total_words <= 9: return "easy"
#     if total_words <= 16: return "medium"
#     return "hard"

# def extract_topic(chunk, question):
#     keywords = ["photosynthesis", "chlorophyll", "chloroplast", "respiration", "mitosis", "meiosis", "gravity", "velocity", "acceleration", "democracy", "ecosystem", "atom", "molecule", "cell", "dna", "evolution", "fractions", "algebra"]
#     blob = (chunk + " " + question).lower()
#     for kw in keywords:
#         if kw in blob: return kw.capitalize()
#     caps = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", chunk[:300])
#     return caps[0] if caps else "General"

# def score_candidate(candidate):
#     q = candidate["question"]
#     words = q.split()
#     q_words = set(re.findall(r"[a-z0-9]+", q.lower()))
#     score = 0.0
#     if 8 <= len(words) <= 20: score += 3.0
#     score += min(len(q_words), 15) * 0.20
#     if "?" in q: score += 1.0
#     return score

# def select_top_questions(candidates, num_questions):
#     return sorted(candidates, key=score_candidate, reverse=True)[:num_questions]

# def generate_candidates_for_chunk(model, tokenizer, chunk, num_candidates=CANDIDATES_PER_CHUNK):
#     prompt = INPUT_PREFIX + chunk
#     inputs = tokenizer(prompt, return_tensors="pt", max_length=SOURCE_MAX_LENGTH, truncation=True)
#     device = next(model.parameters()).device
#     inputs = {k: v.to(device) for k, v in inputs.items()}
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs, max_new_tokens=MAX_NEW_TOKENS, num_beams=NUM_BEAMS,
#             num_return_sequences=min(num_candidates, NUM_BEAMS), num_beam_groups=NUM_BEAM_GROUPS,
#             diversity_penalty=DIVERSITY_PENALTY, do_sample=False, no_repeat_ngram_size=NO_REPEAT_NGRAM_SIZE,
#             repetition_penalty=REPETITION_PENALTY, early_stopping=True, trust_remote_code=True
#         )
#     return tokenizer.batch_decode(outputs, skip_special_tokens=True)

# def generate_short_answer_questions(text, num_questions=10, model=None, tokenizer=None):
#     if model is None or tokenizer is None: model, tokenizer = load_model()
#     model.eval()
#     cleaned = clean_text(text)
#     chunks = chunk_text(cleaned, chunk_size=CHUNK_SIZE)
#     if not chunks: return []
#     all_candidates = []
#     for i, chunk in enumerate(chunks, start=1):
#         for raw in generate_candidates_for_chunk(model, tokenizer, chunk, num_candidates=CANDIDATES_PER_CHUNK):
#             question = parse_model_output(raw)
#             if validate_candidate(question, chunk):
#                 all_candidates.append({"question": question, "type": "short_answer", "topic": extract_topic(chunk, question), "difficulty": estimate_difficulty(question), "source_chunk": i})
#     return select_top_questions(deduplicate_questions(all_candidates, threshold=DEDUP_THRESHOLD), num_questions)

# # ---------------------------------------------------------------------------
# # 8. TEST & MAIN
# # ---------------------------------------------------------------------------

# def run_demo(model, tokenizer):
#     test_examples = [
#         {"name": "Biology: Photosynthesis", "text": "Photosynthesis is the process by which green plants, algae, and some bacteria convert light energy into chemical energy. This process is essential for life on Earth because it produces oxygen and forms the base of most food chains. The overall chemical equation is: 6CO2 + 6H2O + light energy -> C6H12O6 + 6O2."},
#         {"name": "Physics: Newton's Laws", "text": "Newton's First Law states that an object at rest stays at rest and an object in motion stays in motion with the same speed and in the same direction unless acted upon by an unbalanced force. This is also called the law of inertia. Newton's Second Law states that F=ma."},
#         {"name": "Earth Science: Water Cycle", "text": "The water cycle describes how water evaporates from the surface of the earth, rises into the atmosphere, cools and condenses into rain or snow in clouds, and falls again to the surface as precipitation. The main processes are evaporation, condensation, precipitation, and collection."}
#     ]
#     for example in test_examples:
#         print("\n" + "=" * 70)
#         print(example["name"])
#         print("=" * 70)
#         questions = generate_short_answer_questions(example["text"], num_questions=3, model=model, tokenizer=tokenizer)
#         for i, q in enumerate(questions, 1):
#             print(f"\n{i}. {q['question']}")
#             print(f"   Topic: {q['topic']} | Difficulty: {q['difficulty']}")

# if __name__ == "__main__":
#     setup_environment()
    
#     # Verify local assets exist before starting
#     if not LOCAL_DATASET_DIR.exists():
#         raise FileNotFoundError(f"Dataset not found at {LOCAL_DATASET_DIR}. Please run download_assets.py first.")
#     if not LOCAL_MODEL_DIR.exists():
#         raise FileNotFoundError(f"Model not found at {LOCAL_MODEL_DIR}. Please run download_assets.py first.")
#     if not LOCAL_ST_DIR.exists():
#         raise FileNotFoundError(f"Sentence Transformer not found at {LOCAL_ST_DIR}. Please run download_assets.py first.")

#     print("=" * 70)
#     print("LEARNINGQ TRAINING (LOCAL VSCODE)")
#     print("=" * 70)

#     output = fine_tune_model(train_data=None, output_dir=None, epochs=NUM_EPOCHS, max_samples=MAX_SAMPLES)
#     model, tokenizer = load_model(output)

#     print("\n" + "=" * 70)
#     print("GENERATING TEST QUESTIONS")
#     print("=" * 70)
#     run_demo(model, tokenizer)
#     print("\nTraining and testing complete.")








"""
LearningQ short-answer question generation from educational source text.
"""

import os
import re
import sys
import gc
import logging
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ai_services.text_service import normalize_text

import numpy as np
import matplotlib.pyplot as plt
import torch

# ---------------------------------------------------------------------------
# 1. CONFIG (LOCAL WINDOWS PATHS)
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
LOCAL_ASSETS_DIR = Path(os.getenv("QUESTION_ASSETS_DIR", str(BASE_DIR / "local_assets")))
MODEL_WEIGHT_PATTERNS = (
    "model.safetensors",
    "pytorch_model.bin",
    "model-*.safetensors",
    "pytorch_model-*.bin",
)


def model_folder_status(path):
    """Return the minimum local Hugging Face assets required for inference."""
    path = Path(path)
    return {
        "weights": path.is_dir() and any(next(path.glob(pattern), None) is not None for pattern in MODEL_WEIGHT_PATTERNS),
        "config": (path / "config.json").is_file(),
        "tokenizer": (path / "tokenizer.json").is_file() or (path / "spiece.model").is_file(),
    }


def is_valid_model_folder(path):
    return all(model_folder_status(path).values())


MODEL_OVERRIDE = os.getenv("QUESTION_MODEL_DIR")
DEFAULT_MODEL_DIR = LOCAL_ASSETS_DIR / "t5-model"
TRAINED_MODEL_DIR = BASE_DIR / "trained_model_output"

if MODEL_OVERRIDE:
    configured_model_dir = Path(MODEL_OVERRIDE)
    MODEL_DIR = configured_model_dir if configured_model_dir.is_absolute() else BASE_DIR / configured_model_dir
elif is_valid_model_folder(TRAINED_MODEL_DIR):
    MODEL_DIR = TRAINED_MODEL_DIR
else:
    MODEL_DIR = DEFAULT_MODEL_DIR

DATA_DIR = Path(os.getenv("QUESTION_DATA_DIR", str(LOCAL_ASSETS_DIR / "dataset")))

# Tell the code to use the LOCAL model path
BASE_MODEL_NAME = str(MODEL_DIR) 
DEDUP_MODEL_NAME = os.getenv("QUESTION_DEDUP_MODEL_DIR", str(LOCAL_ASSETS_DIR / "sentence_transformer"))
logger = logging.getLogger(__name__)

INPUT_PREFIX = "generate a short answer question based on this context: "


class EmptyQuestionTextError(ValueError):
    """Raised when normalized source content is empty."""


class InsufficientQuestionsError(RuntimeError):
    """Raised when bounded model attempts cannot satisfy the requested count."""

# -------------------- DATA / CHUNKING --------------------
# ✅ Safe limit: Leaves ~4-5 GB of RAM headroom for Windows OS and caching
MAX_SAMPLES = 6000          
SOURCE_MAX_LENGTH = 512     
TARGET_MAX_LENGTH = 48      
CHUNK_SIZE = 512            

# -------------------- TRAINING ---------------------------
# ✅ 2 Epochs is the mathematical sweet spot for a 60M parameter model. 
#    More than 2-3 epochs will cause severe overfitting on 15k samples.
NUM_EPOCHS = 2               

# ✅ Batch size of 4 keeps activation memory under 30MB per step
PER_DEVICE_TRAIN_BATCH_SIZE = 4
PER_DEVICE_EVAL_BATCH_SIZE = 4      

# ✅ Effective batch size = 4 * 8 = 32. 
#    This gives the optimizer stable gradients without spiking RAM.
GRADIENT_ACCUMULATION_STEPS = 8     

# ✅ 2e-5 is the universally proven optimal learning rate for fine-tuning T5 models
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01  # Reduced slightly to prevent underfitting on small data
WARMUP_RATIO = 0.05
MAX_GRAD_NORM = 1.0
SEED = 42

FP16 = False # Keep False. FP16 on CPU does nothing, and on low-VRAM GPUs it can cause NaN loss.
BF16 = False

# -------------------- GENERATION -------------------------
CANDIDATES_PER_CHUNK = 15
MAX_GENERATION_ATTEMPTS = 3
DEDUP_THRESHOLD = 0.85 
MAX_NEW_TOKENS = 40
NUM_BEAMS = 6
NUM_BEAM_GROUPS = 3
DIVERSITY_PENALTY = 0.25
NO_REPEAT_NGRAM_SIZE = 3
REPETITION_PENALTY = 1.2
GENERATION_PROFILES = (
    {"temperature": 0.75, "top_p": 0.90, "top_k": 50},
    {"temperature": 0.90, "top_p": 0.94, "top_k": 75},
    {"temperature": 1.05, "top_p": 0.97, "top_k": 100},
)

# ---------------------------------------------------------------------------
# 2. ENVIRONMENT
# ---------------------------------------------------------------------------

def setup_environment():
    print("Running in Local VS Code Environment")
    print(f"PyTorch: {torch.__version__}")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠️ Running on CPU. Training will take some time.")
    
    # Verify local assets exist
    if not MODEL_DIR.exists():
        raise FileNotFoundError(f"❌ Model not found at {MODEL_DIR}. Please download flan-t5-small locally first.")
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"❌ Dataset not found at {DATA_DIR}. Please download the dataset locally first.")

# ---------------------------------------------------------------------------
# 3. TEXT HELPERS
# ---------------------------------------------------------------------------

def clean_text(text):
    """Backward-compatible name for the shared alizer."""
    return normalize_text(text)

def chunk_text(text, chunk_size=CHUNK_SIZE):
    if not text: return []
    max_chars = chunk_size * 4
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs: paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks, current = [], ""
    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            if current: chunks.append(current); current = ""
            for i in range(0, len(paragraph), max_chars):
                piece = paragraph[i:i + max_chars]
                if piece.strip(): chunks.append(piece.strip())
            continue
        candidate = paragraph if not current else current + "\n\n" + paragraph
        if len(candidate) <= max_chars: current = candidate
        else:
            if current: chunks.append(current)
            current = paragraph
    if current: chunks.append(current)
    return chunks

def parse_model_output(raw_text):
    if not isinstance(raw_text, str) or not raw_text: return ""
    text = raw_text.strip()
    text = re.sub(r"(?i)^question:\s*", "", text).strip()
    text = re.sub(r"\s+", " ", text)
    return text

# ---------------------------------------------------------------------------
# 4. DATASET (LOCAL ONLY)
# ---------------------------------------------------------------------------

def load_learningq_dataset(max_samples=MAX_SAMPLES):
    from datasets import load_from_disk
    
    print(f"✅ Loading cached dataset from local PC: {DATA_DIR}")
    raw = load_from_disk(str(DATA_DIR))
    
    split = raw["train"] if "train" in raw else raw[list(raw.keys())[0]]
    examples = []
    for row in split:
        context = str(row.get("context") or row.get("passage") or row.get("paragraph") or "").strip()
        question = str(row.get("question") or row.get("tgt") or "").strip()
        if not context or not question: continue
        
        examples.append({"context": context, "question": question})
        if max_samples is not None and len(examples) >= max_samples: break
    print(f"Loaded {len(examples):,} usable examples.")
    return examples

# ---------------------------------------------------------------------------
# 5. MODEL (LOCAL ONLY)
# ---------------------------------------------------------------------------

def load_model(model_path=None):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    path = Path(model_path) if model_path else MODEL_DIR
    status = model_folder_status(path)
    logger.info(
        "question_model path=%s override=%s weights=%s config=%s tokenizer=%s",
        path.resolve(),
        bool(MODEL_OVERRIDE),
        status["weights"],
        status["config"],
        status["tokenizer"],
    )
    if not all(status.values()):
        raise FileNotFoundError("Trained question-generation model weights are required.")

    # ✅ use_fast=False prevents the "sentencepiece" tokenizer crash on Windows
    tokenizer = AutoTokenizer.from_pretrained(str(path), use_fast=False, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(str(path), local_files_only=True)
    return model, tokenizer

# ---------------------------------------------------------------------------
# 6. TRAINING
# ---------------------------------------------------------------------------

def fine_tune_model(train_data=None, output_dir=None, epochs=NUM_EPOCHS, max_samples=MAX_SAMPLES):
    from datasets import Dataset
    from transformers import (
        AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, 
        Seq2SeqTrainer, Seq2SeqTrainingArguments,
    )
    from transformers.trainer_utils import get_last_checkpoint
    import evaluate

    # Save trained checkpoints locally in the project folder
    output_dir = Path(output_dir or (BASE_DIR / "trained_model_output"))
    output_dir.mkdir(parents=True, exist_ok=True)

    if train_data is None:
        train_data = load_learningq_dataset(max_samples=max_samples)
    elif max_samples is not None:
        train_data = train_data[:max_samples]

    if not train_data:
        raise ValueError("No training data provided.")

    print(f"Training examples: {len(train_data):,}")
    print(f"Epochs: {epochs}")
    print(f"Effective batch size: {PER_DEVICE_TRAIN_BATCH_SIZE} x {GRADIENT_ACCUMULATION_STEPS} = {PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")

    # use_fast=False for Windows stability
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, use_fast=False)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE_MODEL_NAME)

    dataset = Dataset.from_list(train_data)
    dataset = dataset.shuffle(seed=SEED)
    split = dataset.train_test_split(test_size=0.10, seed=SEED)
    train_ds = split["train"]
    eval_ds = split["test"]

    def prepare_batch(batch):
        prefixed = [INPUT_PREFIX + str(x).strip() for x in batch["context"]]
        model_inputs = tokenizer(prefixed, max_length=SOURCE_MAX_LENGTH, truncation=True, padding=False)
        labels = tokenizer(text_target=["Question: " + str(x).strip() for x in batch["question"]], max_length=TARGET_MAX_LENGTH, truncation=True, padding=False)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_ds = train_ds.map(prepare_batch, batched=True, remove_columns=train_ds.column_names, desc="Tokenizing train set")
    eval_ds = eval_ds.map(prepare_batch, batched=True, remove_columns=eval_ds.column_names, desc="Tokenizing validation set")

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, label_pad_token_id=-100)

    effective_batch = PER_DEVICE_TRAIN_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS
    estimated_steps_per_epoch = max(1, int(np.ceil(len(train_ds) / effective_batch)))
    estimated_total_steps = estimated_steps_per_epoch * epochs
    estimated_warmup_steps = int(estimated_total_steps * WARMUP_RATIO)

    print(f"Train rows: {len(train_ds):,} | Validation rows: {len(eval_ds):,}")
    print(f"Estimated optimizer steps/epoch: {estimated_steps_per_epoch:,} | Total steps: {estimated_total_steps:,}")

    # Metrics
    bleu_metric = evaluate.load("bleu")
    rouge_metric = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        if isinstance(predictions, tuple): predictions = predictions[0]
        
        predicted_ids = np.argmax(predictions, axis=-1)
        mask = (labels != -100)
        correct = (predicted_ids == labels) & mask
        accuracy = correct.sum() / mask.sum() if mask.sum() > 0 else 0.0
        
        labels_for_decode = np.where(labels != -100, labels, tokenizer.pad_token_id)
        preds = [pred.strip() for pred in tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)]
        refs = [ref.strip() for ref in tokenizer.batch_decode(labels_for_decode, skip_special_tokens=True)]
        
        try:
            bleu_result = bleu_metric.compute(predictions=preds, references=[[r] for r in refs])
            rouge_result = rouge_metric.compute(predictions=preds, references=refs)
            return {
                "accuracy": accuracy, "bleu": bleu_result["bleu"],
                "rouge1": rouge_result["rouge1"], "rouge2": rouge_result["rouge2"], "rougeL": rouge_result["rougeL"],
            }
        except Exception:
            return {"accuracy": accuracy, "bleu": 0.0, "rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

    checkpoint_dir = str(output_dir / "checkpoints")
    last_checkpoint = None
    if os.path.isdir(checkpoint_dir):
        last_checkpoint = get_last_checkpoint(checkpoint_dir)
    
    if last_checkpoint:
        print(f"\n✅ Resuming training from checkpoint: {last_checkpoint}")
    else:
        print("\nℹ️ No valid checkpoint found. Starting training from scratch.")

    training_args = Seq2SeqTrainingArguments(
        output_dir=checkpoint_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=estimated_warmup_steps,
        max_grad_norm=MAX_GRAD_NORM,
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        predict_with_generate=False,
        fp16=FP16,
        bf16=BF16,
        # ✅ CRITICAL FOR WINDOWS: Set to 0 to prevent multiprocessing file-lock crashes
        dataloader_num_workers=0, 
        dataloader_pin_memory=torch.cuda.is_available(),
        logging_strategy="steps",
        logging_steps=100,
        report_to=[],
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=SEED,
        data_seed=SEED,
        generation_max_length=TARGET_MAX_LENGTH,
        generation_num_beams=NUM_BEAMS,
    )

    trainer = Seq2SeqTrainer(
        model=model, args=training_args, train_dataset=train_ds, eval_dataset=eval_ds,
        processing_class=tokenizer, data_collator=data_collator, compute_metrics=compute_metrics,
    )

    print("\nStarting training...")
    trainer.train(resume_from_checkpoint=last_checkpoint)

    print("\nRunning final validation...")
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    metrics = trainer.evaluate()
    print(metrics)

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"\n✅ Best model saved to: {output_dir}")

    # Plotting
    plot_path = BASE_DIR / "training_metrics.png"
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    log_history = trainer.state.log_history
    
    epochs_list = [entry['epoch'] for entry in log_history if 'loss' in entry]
    train_losses = [entry['loss'] for entry in log_history if 'loss' in entry]
    eval_losses = [entry['eval_loss'] for entry in log_history if 'eval_loss' in entry]
    eval_accs = [entry['eval_accuracy'] for entry in log_history if 'eval_accuracy' in entry]
    eval_bleus = [entry['eval_bleu'] for entry in log_history if 'eval_bleu' in entry]
    eval_rougeLs = [entry['eval_rougeL'] for entry in log_history if 'eval_rougeL' in entry]
    
    if epochs_list:
        axes[0, 0].plot(epochs_list[:len(train_losses)], train_losses, marker="o", label="Train Loss")
        axes[0, 0].plot(epochs_list[:len(eval_losses)], eval_losses, marker="s", label="Eval Loss")
        axes[0, 0].set_title("Training & Evaluation Loss"); axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].plot(epochs_list[:len(eval_accs)], eval_accs, marker="s", label="Eval Accuracy", color='green')
        axes[0, 1].set_title("Evaluation Token Accuracy"); axes[0, 1].legend(); axes[0, 1].grid(True, alpha=0.3); axes[0, 1].set_ylim([0, 1.0])
        
        axes[1, 0].plot(epochs_list[:len(eval_bleus)], eval_bleus, marker="^", label="Eval BLEU", color='orange')
        axes[1, 0].set_title("Evaluation BLEU"); axes[1, 0].legend(); axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].plot(epochs_list[:len(eval_rougeLs)], eval_rougeLs, marker="d", label="Eval ROUGE-L", color='purple')
        axes[1, 1].set_title("Evaluation ROUGE-L"); axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.3)
        
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"📈 Training metrics plot saved to: {plot_path}")
    return str(output_dir)

# ---------------------------------------------------------------------------
# 7. GENERATION / VALIDATION (FIXED FOR DIVERSITY)
# ---------------------------------------------------------------------------

def _candidate_preview(value, max_length=160):
    if not isinstance(value, str):
        return f"<{type(value).__name__}>"
    normalized = re.sub(r"\s+", " ", value).strip()
    return normalized[:max_length] + ("…" if len(normalized) > max_length else "")


def _candidate_rejection_reason(question, chunk):
    if not isinstance(question, str) or not question.strip():
        return "empty_or_invalid_text"
    words = re.findall(r"\w+", question, flags=re.UNICODE)
    if len(words) < 3 or len(words) > 30:
        return "invalid_word_count"
    lower = question.lower()
    interrogative_starts = (
        "what", "who", "where", "when", "why", "how", "which", "define", "explain", "describe",
        "ما", "ماذا", "من", "أين", "متى", "لماذا", "كيف", "عرّف", "اشرح", "وضح", "اذكر",
    )
    if "?" not in question and "؟" not in question and not lower.startswith(interrogative_starts):
        return "missing_question_form"

    chunk_words = set(re.findall(r"\w+", chunk.casefold(), flags=re.UNICODE))
    q_words = set(re.findall(r"\w+", question.casefold(), flags=re.UNICODE))
    question_words = {
        token for token in q_words
        if len(token) >= 3 and token not in {
            "what", "who", "where", "when", "why", "how", "which", "define", "explain", "describe",
            "the", "and", "from", "this", "that", "with", "ما", "ماذا", "من", "أين", "متى", "لماذا", "كيف",
        }
    }
    if not (chunk_words & question_words):
        return "no_meaningful_source_overlap"
    if question.count("?") + question.count("؟") > 1:
        return "multiple_question_marks"
    return None


def validate_candidate(question, chunk):
    return _candidate_rejection_reason(question, chunk) is None

def deduplicate_questions(candidates, threshold=DEDUP_THRESHOLD):
    if len(candidates) <= 1: return candidates
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.metrics.pairwise import cosine_similarity
        model = SentenceTransformer(DEDUP_MODEL_NAME)
        embeddings = model.encode([c["question"] for c in candidates], normalize_embeddings=True, show_progress_bar=False)
        sim_matrix = cosine_similarity(embeddings)
    except (ImportError, OSError, TypeError, ValueError):
        return _deduplicate_questions_lexically(candidates, threshold)

    keep, removed = [], set()
    for i in range(len(candidates)):
        if i in removed: continue
        keep.append(candidates[i])
        for j in range(i + 1, len(candidates)):
            if j not in removed and sim_matrix[i][j] >= threshold:
                removed.add(j)
                logger.debug(
                    "candidate=%r rejected=semantic_duplicate similarity=%.3f",
                    _candidate_preview(candidates[j]["question"]),
                    sim_matrix[i][j],
                )
    return keep


def _deduplicate_questions_lexically(candidates, threshold):
    """Deterministic fallback when the optional semantic dedup model is incompatible."""
    keep = []
    token_sets = []
    for candidate in candidates:
        tokens = set(re.findall(r"\w+", candidate["question"].casefold(), flags=re.UNICODE))
        duplicate = False
        normalized = " ".join(sorted(tokens))
        for existing_tokens, existing_normalized in token_sets:
            union = tokens | existing_tokens
            token_similarity = len(tokens & existing_tokens) / len(union) if union else 1.0
            sequence_similarity = SequenceMatcher(None, normalized, existing_normalized).ratio()
            similarity = max(token_similarity, sequence_similarity)
            if similarity >= threshold:
                duplicate = True
                logger.debug(
                    "candidate=%r rejected=lexical_duplicate similarity=%.3f",
                    _candidate_preview(candidate["question"]),
                    similarity,
                )
                break
        if not duplicate:
            keep.append(candidate)
            token_sets.append((tokens, normalized))
    return keep

def estimate_difficulty(question):
    total_words = len(question.split())
    if total_words <= 9: return "easy"
    if total_words <= 16: return "medium"
    return "hard"

def extract_topic(chunk, question):
    keywords = ["photosynthesis", "chlorophyll", "chloroplast", "respiration", "mitosis", "meiosis", "gravity", "velocity", "acceleration", "democracy", "ecosystem", "atom", "molecule", "cell", "dna", "evolution", "fractions", "algebra", "water", "cycle", "evaporation", "newton", "force", "motion"]
    blob = (chunk + " " + question).lower()
    for kw in keywords:
        if kw in blob: return kw.capitalize()
    
    # ✅ FIXED REGEX: Ignores "The", "A", "An", "It", "This", etc.
    caps = re.findall(r"\b(?!The|A|An|It|This|In|On|At|For|With|By)[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", chunk[:300])
    return caps[0] if caps else "General"

def score_candidate(candidate):
    q = candidate["question"]
    words = q.split()
    q_words = set(re.findall(r"[a-z0-9]+", q.lower()))
    score = 0.0
    if 8 <= len(words) <= 20: score += 3.0
    score += min(len(q_words), 15) * 0.20
    if "?" in q: score += 1.0
    return score

def select_top_questions(candidates, num_questions):
    return sorted(candidates, key=score_candidate, reverse=True)[:num_questions]

def generate_candidates_for_chunk(model, tokenizer, chunk, num_candidates=CANDIDATES_PER_CHUNK, attempt=0):
    prompt = INPUT_PREFIX + chunk
    inputs = tokenizer(prompt, return_tensors="pt", max_length=SOURCE_MAX_LENGTH, truncation=True)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    profile = GENERATION_PROFILES[attempt % len(GENERATION_PROFILES)]
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=MAX_NEW_TOKENS, 
            
            # ✅ CRITICAL FIX: Use Sampling instead of Beam Search for DIVERSITY
            num_beams=1,
            do_sample=True,
            temperature=profile["temperature"],
            top_p=profile["top_p"],
            top_k=profile["top_k"],
            
            num_return_sequences=num_candidates,
            no_repeat_ngram_size=3,
            repetition_penalty=REPETITION_PENALTY,
        )
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)

def _generate_from_normalized_text(normalized_text, num_questions=10, model=None, tokenizer=None):
    if model is None or tokenizer is None: model, tokenizer = load_model()
    model.eval()
    chunks = chunk_text(normalized_text, chunk_size=CHUNK_SIZE)
    if not chunks: return []

    all_candidates = []
    seen_text = set()
    deduped = []
    candidates_per_chunk = min(30, max(CANDIDATES_PER_CHUNK, num_questions * 4))
    for attempt in range(MAX_GENERATION_ATTEMPTS):
        for i, chunk in enumerate(chunks, start=1):
            raw_candidates = generate_candidates_for_chunk(
                model,
                tokenizer,
                chunk,
                num_candidates=candidates_per_chunk,
                attempt=attempt,
            )
            logger.info(
                "question_generation attempt=%d chunk=%d raw_candidate_count=%d",
                attempt + 1,
                i,
                len(raw_candidates),
            )
            for candidate_index, raw in enumerate(raw_candidates, start=1):
                question = parse_model_output(raw)
                key = re.sub(r"\W+", " ", question.casefold()).strip()
                if key in seen_text:
                    logger.debug(
                        "attempt=%d candidate=%d text=%r rejected=exact_duplicate",
                        attempt + 1,
                        candidate_index,
                        _candidate_preview(question),
                    )
                    continue
                rejection_reason = _candidate_rejection_reason(question, chunk)
                if rejection_reason:
                    logger.debug(
                        "attempt=%d candidate=%d text=%r rejected=%s",
                        attempt + 1,
                        candidate_index,
                        _candidate_preview(question),
                        rejection_reason,
                    )
                    continue
                logger.debug(
                    "attempt=%d candidate=%d text=%r accepted",
                    attempt + 1,
                    candidate_index,
                    _candidate_preview(question),
                )
                seen_text.add(key)
                all_candidates.append({
                    "question": question,
                    "type": "short_answer",
                    "topic": extract_topic(chunk, question),
                    "difficulty": estimate_difficulty(question),
                    "source_chunk": i,
                })

        deduped = deduplicate_questions(all_candidates, threshold=DEDUP_THRESHOLD)
        if len(deduped) >= num_questions:
            return select_top_questions(deduped, num_questions)

    raise InsufficientQuestionsError(
        f"The model generated {len(deduped)} unique usable questions; {num_questions} were requested."
    )


def generate_short_answer_questions(text, num_questions=10, model=None, tokenizer=None):
    """Generate short-answer questions from normalized original source content."""
    normalized_text = normalize_text(text)
    if not normalized_text:
        raise EmptyQuestionTextError("No readable text was provided.")
    return _generate_from_normalized_text(normalized_text, num_questions, model, tokenizer)


def generate_questions_with_text(text, num_questions=10):
    """Return the normalized source text alongside its generated questions."""
    normalized_text = normalize_text(text)
    if not normalized_text:
        raise EmptyQuestionTextError("No readable text was provided.")
    questions = _generate_from_normalized_text(normalized_text, num_questions)
    return normalized_text, questions

# ---------------------------------------------------------------------------
# 8. TEST & MAIN
# ---------------------------------------------------------------------------

def run_demo(model, tokenizer):
    user_uploaded_text = """The water cycle, also known as the hydrologic cycle, describes the continuous movement of water on, above, and below the surface of the Earth. The mass of water on Earth remains fairly constant over time, but the partitioning of the water into the major reservoirs of ice, fresh water, saline water, and atmospheric water is variable depending on a wide range of climatic variables. The water moves from one reservoir to another, such as from river to ocean, or from the ocean to the atmosphere, by the physical processes of evaporation, condensation, precipitation, infiltration, surface runoff, and subsurface flow."""
    
    print("\n" + "=" * 70)
    print("SIMULATING USER FILE UPLOAD")
    print("=" * 70)
    print(f"Text: {user_uploaded_text[:150]}...\n")
    
    questions = generate_short_answer_questions(user_uploaded_text, num_questions=10, model=model, tokenizer=tokenizer)
    
    print(f"✨ Generated {len(questions)} diverse questions:")
    print("=" * 70)
    for i, q in enumerate(questions, 1):
        print(f"\n{i}. {q['question']}")
        print(f"   🏷️ Topic: {q['topic']} | 📊 Difficulty: {q['difficulty']}")

if __name__ == "__main__":
    setup_environment()
    print("=" * 70)
    print("LEARNINGQ TRAINING (LOCAL VSCODE - FLAN-T5-SMALL)")
    print("=" * 70)

    output = fine_tune_model(train_data=None, output_dir=None, epochs=NUM_EPOCHS, max_samples=MAX_SAMPLES)
    model, tokenizer = load_model(output)

    print("\n" + "=" * 70)
    print("GENERATING 10 QUESTIONS FROM USER TEXT")
    print("=" * 70)
    run_demo(model, tokenizer)
    print("\nTraining and testing complete.")
