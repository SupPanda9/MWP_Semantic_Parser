# Inference script for 3-8B model with LoRA adapter. 
# This script loads the fine-tuned model and runs inference
# on the test set, saving raw outputs for later evaluation.
import json
import torch
import re
from tqdm import tqdm
import os
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from utils.prompt_template import PROMPT

# 1. LOGIN
hf_token = os.environ.get("RUNPOD_SECRET_HF_TOKEN")
if hf_token:
    login(token=hf_token)
    print("Hugging Face login successful!")

# 2. LOAD BASE MODEL + ADAPTER (4-bit)
BASE_MODEL_NAME = "meta-llama/Meta-Llama-3-8B-Instruct"
ADAPTER_PATH = "./Llama-3-8B-BG-Math-Adapter"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

print("Loading base model...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(model, ADAPTER_PATH)
model.eval()
print("✅ Model loaded with adapter!")


# 3. PROMPT CREATION
def create_prompt(problem):
    user_prompt = f"""{PROMPT}

Problem text:
{problem['text']}

Input problem metadata (use exactly as given):
ID: {problem['id']}
Grade: {problem['grade']}
Problem type: {problem['problem_type']}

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
    messages = [{"role": "user", "content": user_prompt}]

    enc = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    )
    return {
        "input_ids": enc.to(model.device),
        "attention_mask": torch.ones_like(enc).to(model.device),
    }


# 4. UTILS
def extract_json(text):
    match = re.search(r"\{[\s\S]*\}", text)
    return match.group(0) if match else None


# 5. INFERENCE LOOP
INPUT_FILE = "mwp_test_strings.jsonl"
OUTPUT_FILE = "raw_finetuned_3-8B.jsonl"

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    problems = [json.loads(l) for l in f]

print(f"\n Running inference on {len(problems)} problems\n")

with open(OUTPUT_FILE, "w", encoding="utf-8") as raw_out:
    for problem in tqdm(problems):
        batch = create_prompt(problem)
        prompt_len = batch["input_ids"].shape[-1]

        with torch.no_grad():
            outputs = model.generate(
                **batch,
                max_new_tokens=512,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )

        response = tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)

        json_str = extract_json(response)

        try:
                parsed_json = json.loads(json_str) if json_str else {}
        except Exception:
            parsed_json = {}

        # RAW SAVE
        raw_out.write(
            json.dumps(
                {
                    "id": problem["id"],
                    "raw_response": response,
                    "parsed_json": parsed_json,
                },
                ensure_ascii=False,
            )
            + "\n"
        )

print(f"{OUTPUT_FILE} saved")