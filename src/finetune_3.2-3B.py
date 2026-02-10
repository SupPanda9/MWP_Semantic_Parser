import torch
import json
import os
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    BitsAndBytesConfig, 
    TrainingArguments
)
from trl import SFTTrainer
from huggingface_hub import login

# Import prompt template
from utils.prompt_template import PROMPT

# ---------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------
hf_token = os.environ.get("RUNPOD_SECRET_HF_TOKEN")

if not hf_token:
    raise ValueError("❌ RUNPOD_SECRET_HF_TOKEN not found! Please set your Hugging Face token.")

login(token=hf_token)

MODEL_NAME = "meta-llama/Llama-3.2-3B-Instruct"
NEW_MODEL_NAME = "Llama-3.2-3B-BG-Math-Adapter"

# ---------------------------------------------------------
# 2. LOAD MODEL (4-bit)
# ---------------------------------------------------------
print("📦 Loading model with 4-bit quantization...")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16, 
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    use_cache=False,
    trust_remote_code=True
)
model.config.pretraining_tp = 1 

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token 
tokenizer.padding_side = "right" 
tokenizer.model_max_length = 1024

model = prepare_model_for_kbit_training(model)

print("✅ Model loaded successfully!")

# 3. LORA CONFIG (OPTIMIZED)
peft_config = LoraConfig(
    lora_alpha=32,                   # ⬆️ Increased from 16
    lora_dropout=0.1,
    r=16,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules="all-linear"
)

# 4. PREPARE DATA
print("📂 Loading dataset...")

files = {
    "train": "mwp_train_strings.jsonl", 
    "validation": "mwp_dev_strings.jsonl"
}

# Check if files exist
for split, filename in files.items():
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Missing file: {filename}")

dataset = load_dataset("json", data_files=files)

print(f"Dataset loaded: {len(dataset['train'])} train, {len(dataset['validation'])} validation")

def format_instruction(sample):
    # Convert LazyRow to regular dict
    sample_dict = dict(sample)
    
    user_prompt = f"""{PROMPT}

Problem text:
{sample_dict['text']}

Input problem metadata (use exactly as given):
ID: {sample_dict['id']}
Grade: {sample_dict['grade']}
Problem type: {sample_dict['problem_type']}

IMPORTANT INSTRUCTIONS:
- Copy the ID, grade, and problem_type exactly. 
- Preserve all variable descriptions from the input. 
- Include all constraints if they exist. 
- Equations must use variable names from 'variables'. 
- Solutions must be integers or fractions. 
- Output ONLY one JSON object.
- Do not introduce variables that are not necessary to solve the problem.

Output EXACTLY one JSON object:
"""
    messages = [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": json.dumps(sample_dict, ensure_ascii=False)}
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return {"text": prompt}

dataset = dataset.map(format_instruction, remove_columns=dataset["train"].column_names)

print("Dataset formatted!")

# ---------------------------------------------------------
# 5. TRAINING ARGUMENTS (IMPROVED - LESS OVERFITTING)
# ---------------------------------------------------------
training_arguments = TrainingArguments(
    output_dir="./results_3b",
    num_train_epochs=3,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=2,   # Effective batch size = 16
    optim="paged_adamw_32bit",
    save_steps=100,                  # Save frequently
    logging_steps=25,                # Log frequently
    learning_rate=2e-4,
    weight_decay=0.05,               # stronger regularization
    fp16=False,
    bf16=True,
    max_grad_norm=0.3,
    max_steps=-1,
    warmup_ratio=0.03,
    group_by_length=True,
    lr_scheduler_type="cosine",
    report_to="none",
    save_total_limit=3,
    
    # VALIDATION (early stopping)
    eval_strategy="steps",
    eval_steps=100,                  # Evaluate every 100 steps
    per_device_eval_batch_size=4,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
)

# ---------------------------------------------------------
# 6. CREATE TRAINER
# ---------------------------------------------------------
print("🔧 Setting up trainer...")

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    peft_config=peft_config,
    args=training_arguments,
    dataset_text_field="text",
    max_seq_length=1024,
    packing=False
)

# ---------------------------------------------------------
# 7. START TRAINING
# ---------------------------------------------------------
print("Starting training (v2 - improved settings)...")
trainer.train()

# ---------------------------------------------------------
# 8. SAVE MODEL
# ---------------------------------------------------------
print("Saving model...")
trainer.model.save_pretrained(NEW_MODEL_NAME)
tokenizer.save_pretrained(NEW_MODEL_NAME)

print(f"Model saved to: {NEW_MODEL_NAME}")
print("Training complete!")