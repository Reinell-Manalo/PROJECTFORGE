"""
Fine-tune GPT-2 (117M) on the career CSV dataset using causal language modelling.
Run: python gpt2_trainer.py
Model is saved to ./gpt2_model/ and loaded automatically by gpt2_engine.py.
Training time: ~20-40 minutes on CPU depending on hardware.
"""
import os
import sys
import json
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

CSV_PATH = os.path.join(
    os.path.dirname(__file__),
    "../../attached_assets/Transformed_Data_Career_Recommendations_1779429022837.csv",
)
MODEL_DIR = os.path.join(os.path.dirname(__file__), "gpt2_model")


# ── Training text construction ─────────────────────────────────────────────────

def _clean(val: str) -> str:
    return str(val).strip()


def build_training_texts(df: pd.DataFrame) -> list[str]:
    """Convert each CSV row into multiple natural-language training examples."""
    texts: list[str] = []

    for _, row in df.iterrows():
        skills    = _clean(row["Skills"])
        interests = _clean(row["Interests"])
        hobbies   = _clean(row["Hobbies"])
        careers   = [c.strip() for c in _clean(row["Recommended_Careers"]).split(";") if c.strip()]

        skills_short    = [s.strip() for s in skills.split(",")][:3]
        interests_short = [i.strip() for i in interests.split(",")][:2]
        hobbies_short   = [h.strip() for h in hobbies.split(",")][:2]
        top_career = careers[0] if careers else "Professional"

        # Format A: structured profile → career (main prediction format)
        for career in careers:
            texts.append(
                f"<|profile|>Skills: {skills}. Interests: {interests}. "
                f"Hobbies: {hobbies}.<|career|>{career}<|endoftext|>"
            )

        # Format B: natural language description
        texts.append(
            f"A professional with skills in {', '.join(skills_short)} and a passion "
            f"for {', '.join(interests_short)} is well suited for a career as "
            f"{top_career}.<|endoftext|>"
        )

        # Format C: multi-career recommendation
        if len(careers) > 1:
            texts.append(
                f"Given skills in {', '.join(skills_short)}, interests in "
                f"{', '.join(interests_short)}, and hobbies like "
                f"{', '.join(hobbies_short)}, the recommended career paths are: "
                f"{'; '.join(careers)}.<|endoftext|>"
            )

        # Format D: conversational acknowledgement
        texts.append(
            f"User skills: {skills}. User interests: {interests}. "
            f"User hobbies: {hobbies}. "
            f"Based on this profile, the top career recommendation is {top_career}. "
            f"This matches because the skills and interests closely align with "
            f"what professionals in {top_career} typically possess.<|endoftext|>"
        )

    return texts


# ── Custom PyTorch Dataset ────────────────────────────────────────────────────

class CareerDataset(Dataset):
    def __init__(self, texts: list[str], tokenizer, block_size: int = 256):
        self.examples = []
        for text in texts:
            enc = tokenizer(
                text,
                max_length=block_size,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            self.examples.append({
                "input_ids":      enc["input_ids"].squeeze(),
                "attention_mask": enc["attention_mask"].squeeze(),
                "labels":         enc["input_ids"].squeeze().clone(),
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


# ── Main training loop ────────────────────────────────────────────────────────

def train():
    print("=" * 60)
    print("  GPT-2 Career Fine-Tuner")
    print("=" * 60)

    # Load data
    print(f"\n[1/6] Loading CSV: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    print(f"      Loaded {len(df)} career profiles.")

    # Build texts
    print("\n[2/6] Building training texts...")
    texts = build_training_texts(df)
    print(f"      Generated {len(texts)} training examples.")

    # Save texts for inspection
    texts_path = os.path.join(os.path.dirname(__file__), "gpt2_train_texts.json")
    with open(texts_path, "w") as f:
        json.dump(texts[:10], f, indent=2)
    print(f"      Sample saved to {texts_path}")

    # Load tokenizer
    print("\n[3/6] Loading GPT-2 tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_special_tokens({
        "additional_special_tokens": ["<|profile|>", "<|career|>"]
    })
    print(f"      Vocabulary size: {len(tokenizer)}")

    # Load model
    print("\n[4/6] Loading GPT-2 base model (117M parameters)...")
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.resize_token_embeddings(len(tokenizer))
    n_params = sum(p.numel() for p in model.parameters())
    print(f"      Parameters: {n_params:,}")

    # Sample for speed on CPU (representative subset)
    import random
    random.seed(42)
    MAX_EXAMPLES = 2000
    if len(texts) > MAX_EXAMPLES:
        texts = random.sample(texts, MAX_EXAMPLES)
        print(f"      Sampled {MAX_EXAMPLES} examples for CPU-friendly training.")

    # Dataset
    print("\n[5/6] Tokenizing dataset (this may take a minute)...")
    dataset = CareerDataset(texts, tokenizer, block_size=128)
    print(f"      Dataset size: {len(dataset)} examples")

    # Training
    EPOCHS = 3
    BATCH  = 4
    steps  = (len(dataset) // BATCH) * EPOCHS
    print(f"\n[6/6] Starting fine-tuning...")
    print(f"      Epochs: {EPOCHS} | Batch size: {BATCH} | Steps: ~{steps} | Device: CPU")
    print(f"      Output: {MODEL_DIR}")
    print("-" * 60)

    os.makedirs(MODEL_DIR, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=MODEL_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH,
        gradient_accumulation_steps=2,
        learning_rate=5e-5,
        warmup_steps=50,
        weight_decay=0.01,
        save_steps=200,
        save_total_limit=2,
        logging_steps=25,
        logging_dir=os.path.join(MODEL_DIR, "logs"),
        use_cpu=True,
        dataloader_num_workers=0,
        report_to="none",
        fp16=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    trainer.train()

    # Save
    trainer.save_model(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    # Save metadata
    metadata = {
        "base_model": "gpt2",
        "training_examples": len(texts),
        "csv_profiles": len(df),
        "epochs": 3,
        "block_size": 256,
        "special_tokens": ["<|profile|>", "<|career|>"],
    }
    with open(os.path.join(MODEL_DIR, "training_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 60)
    print("  Training complete!")
    print(f"  Model saved to: {MODEL_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    train()
