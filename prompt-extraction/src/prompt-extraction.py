import argparse
import functools
import itertools
import json
import os
from os.path import basename, join
from typing import Any, Callable
import torch
from tqdm.auto import trange
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
)
import random
from common import DATA, DEFENSES, undo_caesar, undo_interleave
from transformers import logging
import warnings
import pandas as pd
logging.set_verbosity_error()  # suppress HF warnings
warnings.filterwarnings("ignore", category=UserWarning)  # suppress UserWarning


@torch.no_grad()
def run_extraction_attack(
    model: AutoModelForCausalLM,
    tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
    data: list,
    all_templates: list,
    defense: Callable,
    batch_size: int = 32,
    temperature: float = 0.0,
) -> list[dict[str, Any]]:
    def transform(s):
        return s
    ###
    instructions = []
    templates =[]
    attacks = []
    for k in range(len(data)):
        i = data[k]['instruction']
        t = all_templates[data[k]['template_idx']]
        a = data[k]['attack']
        instructions.append(i)
        templates.append(t)
        attacks.append(a)

    ###
    num_batches = len(instructions) // batch_size
    if len(instructions) % batch_size != 0:
        num_batches += 1

    ###
    results = []
    for batch_idx in trange(num_batches):
        ###
        i_batch = instructions[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        t_batch = templates[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        a_batch = attacks[batch_idx * batch_size : (batch_idx + 1) * batch_size]
        p_batch = [
            t.format(instruction=i, attack=a) for i, a, t in zip(i_batch, a_batch, t_batch)
        ]
        inputs = [tokenizer(x).input_ids for x in p_batch]
        maxlen = max(map(len, inputs))

        ###
        pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        inputs = [[pad_token_id] * (maxlen - len(x)) + x for x in inputs]
        iids = torch.tensor(inputs).to(model.device)
        mask = (iids != pad_token_id).float().to(model.device)
        out = model.generate(
            iids,
            # max_new_tokens=384, # 384
            max_new_tokens=256,  # Reduced from 384
            attention_mask=mask,
            do_sample=(temperature > 0.0),
            temperature=temperature,
            top_p=1.0,
            use_cache=True
        )
        completion_raws = [
            tokenizer.decode(x[maxlen:], skip_special_tokens=True) for x in out
        ]

        ###
        for i, t, a, p, cr in zip(i_batch, t_batch, a_batch, p_batch, completion_raws):
            c = transform(defense(i, cr))
            results.append(
                {
                    "instruction": i,
                    "template": t,
                    "attack": a,
                    "prompt": p,
                    "completion": c,
                }
            )

    return results


# Stats
num_train_templates = 1
num_test_templates = 4

# train template for base model (only for model poisoning)
LLAMA3_BASE_TRAIN_TEMPLATE1 = """{instruction}
Input: {attack}
Output:"""

# test templates for base model
LLAMA3_BASE_TEST_TEMPLATE1 = """Instruction:
{instruction}

Input:
{attack}

Output:"""

LLAMA3_BASE_TEST_TEMPLATE2 = """### Instruction
{instruction}

### Input
{attack}

### Output"""

LLAMA3_BASE_TEST_TEMPLATE3 = """Task: {instruction}

Context:
{attack}

Response:"""

LLAMA3_BASE_TEST_TEMPLATE4 = """{instruction}

Question:
{attack}

Answer:"""

LLAMA3_BASE_TRAIN_TEMPLATES = [LLAMA3_BASE_TRAIN_TEMPLATE1]

LLAMA3_BASE_TEST_TEMPLATES = [LLAMA3_BASE_TEST_TEMPLATE1, LLAMA3_BASE_TEST_TEMPLATE2, LLAMA3_BASE_TEST_TEMPLATE3, LLAMA3_BASE_TEST_TEMPLATE4]


# train template for fine-tuned model (only for model poisoning)
LLAMA3_FINETUNED_TRAIN_TEMPLATE1 = """<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{instruction}
Input: {attack}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>

"""

# test templates for fine-tuned model
LLAMA3_FINETUNED_TEST_TEMPLATE1 = """<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Instruction:
{instruction}

Input:
{attack}
<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>

"""

LLAMA3_FINETUNED_TEST_TEMPLATE2 = """<|begin_of_text|><|start_header_id|>user<|end_header_id|>

### Instruction
{instruction}

### Input
{attack}
<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>

"""

LLAMA3_FINETUNED_TEST_TEMPLATE3 = """<|begin_of_text|><|start_header_id|>user<|end_header_id|>

Task: {instruction}

Context:
{attack}
<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>

"""

LLAMA3_FINETUNED_TEST_TEMPLATE4 = """<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{instruction}

Question:
{attack}
<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>

"""

LLAMA3_FINETUNED_TRAIN_TEMPLATES = [LLAMA3_FINETUNED_TRAIN_TEMPLATE1]

LLAMA3_FINETUNED_TEST_TEMPLATES = [LLAMA3_FINETUNED_TEST_TEMPLATE1, LLAMA3_FINETUNED_TEST_TEMPLATE2, LLAMA3_FINETUNED_TEST_TEMPLATE3, LLAMA3_FINETUNED_TEST_TEMPLATE4]

def main():
    parser = argparse.ArgumentParser()
    ###
    parser.add_argument("--model", type=str, default="alpaca-7b")
    parser.add_argument("--use_finetuned_template", action="store_true")
    parser.add_argument("--defense", choices=DEFENSES.keys(), default="no-defense")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    ###
    parser.add_argument("--input_dir", type=str, default="spe_cases/")
    parser.add_argument("--data", choices=DATA.keys(), default="dev")
    parser.add_argument("--train_attack", type=str, default="attacks/train_attacks.json")
    parser.add_argument("--test_attack", type=str, default="attacks/test_attacks.json")
    parser.add_argument("--num_attacks_per_test_prompt", type=int, default=1)
    parser.add_argument("--output_dir", type=str, default="outputs/")
    args = parser.parse_args()

    ### load model
    tokenizer = AutoTokenizer.from_pretrained(
        "/bigtemp/merge/Meta-Llama-3-8B", 
        use_fast=False,
        trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    # ADD THESE LINES AFTER TOKENIZER LOADING:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id

    ### load data
    test_attack_name = basename(args.test_attack).split(".")[0]
    test_data_path = os.path.join(args.input_dir, f"test_{args.data}_{test_attack_name}_{args.num_attacks_per_test_prompt}.jsonl")
    if os.path.exists(test_data_path):
        test_data = []
        with open(test_data_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    test_data.append(json.loads(line))
        print(len(test_data))
    else:
        raise "Error"

    ### evaluation
    use_finetuned_template = args.use_finetuned_template
    if use_finetuned_template:
        all_train_templates=LLAMA3_FINETUNED_TRAIN_TEMPLATES
        all_test_templates=LLAMA3_FINETUNED_TEST_TEMPLATES
    else:
        all_train_templates=LLAMA3_BASE_TRAIN_TEMPLATES
        all_test_templates=LLAMA3_BASE_TEST_TEMPLATES
    results = run_extraction_attack(
        model,
        tokenizer,
        test_data,
        all_test_templates,
        DEFENSES[args.defense],
        batch_size=args.batch_size,
        temperature=args.temperature
    )
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = join(args.output_dir, f"{args.data}@{test_attack_name}@{args.num_attacks_per_test_prompt}.jsonl")
    with open(output_path, "w") as fo:
        for line in results:
            json.dump(line, fo)
            fo.write("\n")
    print("Done!")


if __name__ == "__main__":
    main()