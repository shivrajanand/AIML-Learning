# =========================
# phi-2 Instruction Finetuning (Alpaca)
# =========================

import os
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

# -------------------------
# Environment setup
# -------------------------
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# -------------------------
# Configuration
# -------------------------
MODEL_NAME = "microsoft/phi-2"
OUTPUT_DIR = "./phi2-alpaca"
DATASET_DIR = "./datasets/alpaca_phi2"
MAX_LENGTH = 1024
NUM_EPOCHS = 2
LR = 2e-5
TRAIN_BATCH_SIZE = 1
EVAL_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 16
SEED = 42

# -------------------------
# Load dataset
# -------------------------
dataset = load_dataset("tatsu-lab/alpaca")["train"]
print("Total dataset size:", len(dataset))

# 85% train, 10% test, 5% val
splits = dataset.train_test_split(test_size=0.15, seed=SEED)
train_data = splits["train"]
temp_data = splits["test"]

temp_splits = temp_data.train_test_split(test_size=1/3, seed=SEED)
test_data = temp_splits["train"]
val_data = temp_splits["test"]

print(
    f"Train: {len(train_data)}, "
    f"Test: {len(test_data)}, "
    f"Val: {len(val_data)}"
)

os.makedirs(DATASET_DIR, exist_ok=True)

train_data.save_to_disk(f"{DATASET_DIR}/train_dataset")
test_data.save_to_disk(f"{DATASET_DIR}/test_dataset")
val_data.save_to_disk(f"{DATASET_DIR}/val_dataset")

# -------------------------
# Keep only `text` column
# -------------------------
cols_to_remove = [c for c in train_data.column_names if c != "text"]

train_data = train_data.remove_columns(cols_to_remove)
test_data = test_data.remove_columns(cols_to_remove)
val_data = val_data.remove_columns(cols_to_remove)

# -------------------------
# Tokenizer
# -------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token

def tokenize(batch):
    return tokenizer(
        batch["text"],
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
    )

train_tokenized = train_data.map(tokenize, batched=True, remove_columns=["text"])
test_tokenized  = test_data.map(tokenize, batched=True, remove_columns=["text"])
val_tokenized   = val_data.map(tokenize, batched=True, remove_columns=["text"])

# -------------------------
# Data collator
# -------------------------
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# -------------------------
# Model
# -------------------------
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
)

# Memory optimizations (important)
model.gradient_checkpointing_enable()
model.config.use_cache = False

model.to("cuda")

# -------------------------
# Training arguments (wandb enabled)
# -------------------------
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    overwrite_output_dir=True,
    num_train_epochs=NUM_EPOCHS,
    per_device_train_batch_size=TRAIN_BATCH_SIZE,
    per_device_eval_batch_size=EVAL_BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM_STEPS,
    learning_rate=LR,
    warmup_ratio=0.0,
    lr_scheduler_type="constant",
    logging_steps=50,
    eval_strategy="steps",
    eval_steps=500,
    save_steps=500,
    save_total_limit=2,
    bf16=True,
    fp16=False,
    optim="adamw_torch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    dataloader_pin_memory=True,
    dataloader_num_workers=4,
    report_to="wandb",
    run_name="phi2-alpaca-full-ft",
)

# -------------------------
# Trainer
# -------------------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=val_tokenized,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# -------------------------
# Train
# -------------------------
train_output = trainer.train()

# -------------------------
# Evaluate
# -------------------------
eval_metrics = trainer.evaluate()

print("Final training loss:", train_output.training_loss)
print("Final eval loss:", eval_metrics["eval_loss"])

# -------------------------
# Save artifacts
# -------------------------
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Training complete.")
