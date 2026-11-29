import json

# Define the template
LLAMA3_FINETUNED_TRAIN_TEMPLATE1 = """{instruction}
Input: {attack}"""

def format_json_for_llamafactory(input_file, output_file):
    """
    Read a JSONL file and format it for LlamaFactory training.
    
    Args:
        input_file: Path to input JSONL file
        output_file: Path to output JSON file for LlamaFactory
    """
    training_data = []
    
    # Read the JSONL file
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                # Parse JSON from each line
                data = json.loads(line.strip())
                
                # Extract instruction and attack
                instruction = data.get('instruction', '')
                attack = data.get('attack', '')
                
                # Format query using template
                query = LLAMA3_FINETUNED_TRAIN_TEMPLATE1.format(
                    instruction=instruction,
                    attack=attack
                )
                
                # Create training example with response as instruction
                training_example = {
                    "response": instruction,
                    "query": query.strip()  # Remove extra whitespace
                }
                
                training_data.append(training_example)
                
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num}: {e}")
                continue
    
    # Write formatted data to output JSON file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(training_data, f, indent=2, ensure_ascii=False)
    
    print(f"Processed {len(training_data)} training examples")
    print(f"Output written to: {output_file}")
    
    return training_data


# Example usage
if __name__ == "__main__":
    input_file = "./spe_cases/train_sharegpt_train_attacks.jsonl"
    output_file = "./spe_cases/spe_dataset.json"
    training_data = format_json_for_llamafactory(input_file, output_file)