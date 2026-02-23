import pandas as pd
import json
import os
from transformers import AutoTokenizer
from datasets import Dataset, DatasetDict, Features, Sequence, Value, ClassLabel, concatenate_datasets

# Configuration
INPUT_DIR = r'../datasets/param_identifier'
OUTPUT_DIR = r'../datasets/processed_hf'
MODEL_NAME = 'answerdotai/ModernBERT-base'
LABEL_MAP_FILE = os.path.join(INPUT_DIR, 'label_map.json')

def load_and_process(file_path, tokenizer, label_map):
    print(f"Reading {file_path}...")
    df = pd.read_csv(file_path)
    
    input_ids_list = []
    label_ids_list = []
    
    # We should only keep what we need for training to avoid data collator confusion
    # The error "ValueError: too many dimensions 'str'" suggests the collator tries to collate 
    # string columns (like 'dataset', 'event_id') and fails.
    
    print("Converting rows...")
    for idx, row in df.iterrows():
        tokens = json.loads(row['Tokens'])
        labels_str = json.loads(row['Labels'])
        
        ids = tokenizer.convert_tokens_to_ids(tokens)
        l_ids = [label_map.get(l, -100) for l in labels_str]
        
        input_ids_list.append(ids)
        label_ids_list.append(l_ids)
        
    ds = Dataset.from_dict({
        'input_ids': input_ids_list,
        'labels': label_ids_list,
        # We can keep metadata columns, but we must ensure they are NOT passed to the model/collator during training loop.
        # But DataCollatorForTokenClassification takes a list of dicts. If dicts have strings, it might try to pad them?
        # Actually, it usually ignores unknown keys or fails.
        # Let's keep them but we might need to remove_columns in train.py before dataloader.
        'line_id': df['LineId'].tolist(),
        'dataset': df['Dataset'].tolist(),
        'event_id': df['EventId'].tolist(),
        # 'original_content': df['OriginalContent'].tolist() 
    })
    
    return ds

def main():
    if not os.path.exists(LABEL_MAP_FILE):
        print(f"Error: Label map not found at {LABEL_MAP_FILE}")
        return

    with open(LABEL_MAP_FILE, 'r') as f:
        label_map = json.load(f)
    print(f"Loaded label map: {label_map}")

    print(f"Loading tokenizer: {MODEL_NAME}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        return

    # Updated workflow: Load the single unified tokenized master file
    tokenized_file = os.path.join(INPUT_DIR, 'tokenized_master.csv')
    if not os.path.exists(tokenized_file):
        print(f"Error: Tokenized master file not found at {tokenized_file}")
        # Fallback to older split files if master doesn't exist, though we prefer master
        print("Falling back to separate train/test files (legacy mode)...")
        train_file = os.path.join(INPUT_DIR, 'train.csv')
        test_file = os.path.join(INPUT_DIR, 'test.csv')
        train_ds = load_and_process(train_file, tokenizer, label_map)
        test_ds = load_and_process(test_file, tokenizer, label_map)
        full_ds = concatenate_datasets([train_ds, test_ds])
    else:
        full_ds = load_and_process(tokenized_file, tokenizer, label_map)
    
    # Save as a single dataset (not dataset_dict) for easier splitting in train.py
    print(f"Saving processed unified dataset to {OUTPUT_DIR}...")
    full_ds.save_to_disk(OUTPUT_DIR)
    print("Done.")

if __name__ == '__main__':
    main()
