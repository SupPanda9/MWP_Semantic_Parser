# used google colab for evaluation, this file contains the code to run the evaluation and save results

# To be run in Google Colab, make sure to set HF_TOKEN in Colab's secrets before running.
#!pip install -q transformers torch accelerate bitsandbytes
import json
import torch
import re
from tqdm import tqdm
from google.colab import userdata
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from utils.prompt_template import PROMPT

# 1. LOGIN
hf_token = userdata.get("HF_TOKEN")
login(token=hf_token)
print("Hugging Face login successful!")

# 2. LOAD MODEL (4-bit)
MODEL_NAME = "meta-llama/Meta-Llama-3-8B-Instruct"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, quantization_config=bnb_config, device_map="auto"
)
print("Model loaded!")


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
        "input_ids": enc["input_ids"].to(model.device),
        "attention_mask": enc["attention_mask"].to(model.device),
    }


# 4. UTILS
def extract_json(text):
    match = re.search(r"\{[\s\S]*\}", text)
    return match.group(0) if match else None


# 5. INFERENCE LOOP
INPUT_FILE = "data/mwp_test_strings.jsonl"
OUTPUT_FILE = "outputs/baseline_3-8B/raw_baseline_3-8B.jsonl"

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    problems = [json.loads(l) for l in f]

raw_out = open(OUTPUT_FILE, "w", encoding="utf-8")

print(f"\n Running inference on {len(problems)} problems\n")

for problem in tqdm(problems):
    batch = create_prompt(problem)
    prompt_len = batch["input_ids"].shape[-1]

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
            {"id": problem["id"], "raw_response": response, "parsed_json": parsed_json},
            ensure_ascii=False,
        )
        + "\n"
    )

raw_out.close()

print("raw_baseline_3-8B.jsonl saved")
