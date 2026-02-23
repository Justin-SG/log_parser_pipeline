import pandas as pd
import re
import json
import os
import numpy as np
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split

# Configuration
INPUT_FILE = r'../../datasets/param_identifier/master_dataset.csv'
OUTPUT_DIR = r'../../datasets/param_identifier'
MODEL_NAME = 'answerdotai/ModernBERT-base' 

def generate_bio_tags(content, template, tokenizer):
    """
    Generates tokens and BIO tags for a given log line content and its template.
    """
    if pd.isna(content) or pd.isna(template):
        return None, None

    content = str(content)
    template = str(template)

    # 1. Construct Regex from Template
    # Split by <*> and escape the parts
    parts = template.split('<*>')
    escaped_parts = [re.escape(p) for p in parts]
    
    # Reassemble into a regex that captures the gaps
    # Use non-greedy match (.*?)
    regex_pattern = '^' + '(.*?)'.join(escaped_parts) + '$'
    
    try:
        match = re.match(regex_pattern, content)
    except Exception as e:
        return None, None

    if not match:
        return None, None

    # 2. Tokenize content with offsets
    # ModernBERT might need add_prefix_space=True if it was RoBERTa based, but let's stick to defaults first.
    try:
        encoding = tokenizer(content, return_offsets_mapping=True, add_special_tokens=True, truncation=True, max_length=512)
    except Exception as e:
        print(f"Tokenization error: {e}")
        return None, None
        
    tokens = tokenizer.convert_ids_to_tokens(encoding['input_ids'])
    offsets = encoding['offset_mapping']
    
    # Initialize labels as 'O'
    labels = ['O'] * len(tokens)
    
    # 3. Align variables to tokens
    # We iterate through the captured groups (variables)
    # match.span(i) gives the character start/end of the i-th variable
    
    for i in range(1, len(match.groups()) + 1):
        try:
            var_start, var_end = match.span(i)
            
            # Skip empty matches or invalid spans
            if var_start >= var_end:
                continue
                
            first_token_marked = False
            
            for idx, (tok_start, tok_end) in enumerate(offsets):
                # Special tokens usually have (0,0) offsets or similar, ignoring them
                if tok_start == tok_end:
                    continue
                
                # Check intersection: Does the token overlap with the variable?
                # We consider a token to be part of the variable if it is largely contained or overlaps significantly.
                # Simplest robust logic: If the token's character range is within the variable's character range.
                # However, tokenizer might split boundaries. 
                # Intersection logic: max(tok_start, var_start) < min(tok_end, var_end)
                
                if max(tok_start, var_start) < min(tok_end, var_end):
                    if not first_token_marked:
                        labels[idx] = 'B-PARAM'
                        first_token_marked = True
                    else:
                        labels[idx] = 'I-PARAM'
                        
        except IndexError:
            continue
            
    return tokens, labels

def main():
    print(f"Loading tokenizer: {MODEL_NAME}...")
    try:
        # Try loading with local_files_only=False first. 
        # If it fails due to SSL, we catch it.
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    except Exception as e:
        print(f"\nCRITICAL ERROR: Could not load tokenizer '{MODEL_NAME}'.")
        print(f"Details: {e}")
        print("\nPossible fix: Download the tokenizer files manually (config.json, tokenizer.json, vocab.txt, special_tokens_map.json, tokenizer_config.json)")
        print(f"and save them to a local directory, then update MODEL_NAME in this script.")
        return

    print(f"Reading dataset: {INPUT_FILE}")
    if not os.path.exists(INPUT_FILE):
        print(f"File not found: {INPUT_FILE}")
        return
        
    df = pd.read_csv(INPUT_FILE)
    print(f"Total rows: {len(df)}")
    
    processed_data = []
    
    print("Tokenizing and tagging...")
    success = 0
    skipped = 0
    
    for idx, row in df.iterrows():
        tokens, labels = generate_bio_tags(row['Content'], row['EventTemplate'], tokenizer)
        
        if tokens:
            processed_data.append({
                'LineId': row['LineId'],
                'Dataset': row['Dataset'],
                'EventId': row['EventId'],
                'Tokens': json.dumps(tokens),
                'Labels': json.dumps(labels),
                'OriginalContent': row['Content']
            })
            success += 1
        else:
            skipped += 1
            
        if idx > 0 and idx % 2000 == 0:
            print(f"  Processed {idx} rows...")

    print(f"\nProcessing Complete.")
    print(f"Successfully processed: {success}")
    print(f"Skipped (mismatches/errors): {skipped}")
    
    if not processed_data:
        print("No data processed.")
        return

    # Create DataFrame
    full_df = pd.DataFrame(processed_data)
    
    # Save Full Tokenized Dataset
    full_path = os.path.join(OUTPUT_DIR, 'tokenized_master.csv')
    full_df.to_csv(full_path, index=False)
    print(f"Saved full tokenized dataset to: {full_path}")
    
    # Split Train/Test (80/20)
    # Stratify by Dataset to ensure representation from all log types
    try:
        train_df, test_df = train_test_split(
            full_df, 
            test_size=0.2, 
            random_state=42, 
            stratify=full_df['Dataset']
        )
    except ValueError as e:
        print(f"Warning: Stratification failed (maybe some dataset has too few samples). Falling back to random split. {e}")
        train_df, test_df = train_test_split(full_df, test_size=0.2, random_state=42)

    train_path = os.path.join(OUTPUT_DIR, 'train.csv')
    test_path = os.path.join(OUTPUT_DIR, 'test.csv')
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    print(f"Saved Train set ({len(train_df)} rows) to: {train_path}")
    print(f"Saved Test set ({len(test_df)} rows) to: {test_path}")

    # Generate Label Map
    label_map = {"O": 0, "B-PARAM": 1, "I-PARAM": 2}
    label_map_path = os.path.join(OUTPUT_DIR, 'label_map.json')
    with open(label_map_path, 'w') as f:
        json.dump(label_map, f, indent=2)
    print(f"Saved Label Map to: {label_map_path}")

if __name__ == '__main__':
    main()
