import os
import glob
import pandas as pd
import numpy as np
import collections

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = BASE_DIR
DATA_GLOB = os.path.join(ROOT, '..', '..', 'datasets', 'full', '**', '*_full.log_structured.csv')
OUTPUT_DIR = os.path.join(ROOT, '..', '..', 'datasets', 'param_identifier')

MAX_CANDIDATES = 1000
TARGET_SIZE = 20

def get_diverse_samples(candidates, n=100):
    """
    Selects n diverse samples from the candidates list.
    Candidates is a list of tuples (LineId, Content, EventId, EventTemplate).
    Strategy: Sort by length of Content, then pick equidistant.
    """
    if len(candidates) <= n:
        return candidates
    
    # Sort by content length first, then by content string (for determinism)
    # Using row[1] which is Content
    sorted_candidates = sorted(candidates, key=lambda x: (len(str(x[1])), str(x[1])))
    
    # Select equidistant indices
    indices = np.linspace(0, len(sorted_candidates) - 1, n, dtype=int)
    selected = [sorted_candidates[i] for i in indices]
    
    # Sort by LineId (row[0]) to keep original order roughly
    selected.sort(key=lambda x: x[0])
    
    return selected

def process_file(file_path, output_path):
    print(f"Processing {os.path.basename(file_path)}...")
    
    # storage: { event_id: { 'hashes': set(), 'candidates': list(), 'template': str } }
    # candidates list stores tuples: (LineId, Content, EventId, EventTemplate)
    events_map = collections.defaultdict(lambda: {'hashes': set(), 'candidates': [], 'template': None})
    
    try:
        # Read in chunks to handle large files
        chunk_iter = pd.read_csv(file_path, chunksize=100000, encoding='utf-8', on_bad_lines='skip')
        
        for chunk in chunk_iter:
            # Ensure columns exist
            required_cols = ['LineId', 'Content', 'EventId', 'EventTemplate']
            if not all(col in chunk.columns for col in required_cols):
                print(f"  Skipping chunk, missing columns. Available: {chunk.columns}")
                continue
            
            # Filter rows where Content and EventTemplate are identical (exact static duplicates)
            # We want to keep at least ONE instance of static lines, but not collect multiples
            
            for row in chunk.itertuples(index=False):
                eid = row.EventId
                content = str(row.Content) # Ensure string
                
                # Check if we already have enough candidates
                if len(events_map[eid]['candidates']) >= MAX_CANDIDATES:
                    continue
                
                # 1. Exact Duplicate Removal:
                # Use hash of the Content string to detect duplicates for this specific EventId
                h = hash(content)
                if h in events_map[eid]['hashes']:
                    continue
                
                # 2. Add to collection
                events_map[eid]['hashes'].add(h)
                events_map[eid]['candidates'].append((row.LineId, content, eid, row.EventTemplate))
                
                if events_map[eid]['template'] is None:
                    events_map[eid]['template'] = row.EventTemplate

    except Exception as e:
        print(f"  Error reading {file_path}: {e}")
        return

    # Now select diverse samples
    all_selected = []
    
    for eid, data in events_map.items():
        candidates = data['candidates']
        
        # Diversity check:
        # If the template is identical to the content (and we have duplicates removed via hash),
        # there should technically only be 1 item in candidates if it's purely static.
        # But sometimes templates have wildcards but the data is repetitive.
        
        selected = get_diverse_samples(candidates, n=TARGET_SIZE)
        all_selected.extend(selected)
    
    # Convert to DataFrame
    if not all_selected:
        print(f"  -> No valid lines found for {output_path}")
        return

    df_out = pd.DataFrame(all_selected, columns=['LineId', 'Content', 'EventId', 'EventTemplate'])
    
    # Sort by LineId
    df_out.sort_values('LineId', inplace=True)
    
    # Final check: Drop exact content duplicates globally (just in case hash collision or logic slip)
    # Actually, we did it per event ID. Doing it globally shouldn't be necessary if EventId partitions content well.
    # But let's verify per EventId again just to be 100% sure we don't output duplicates
    df_out.drop_duplicates(subset=['EventId', 'Content'], inplace=True)
    
    # Write to CSV
    df_out.to_csv(output_path, index=False, encoding='utf-8')
    print(f"  -> Written {len(df_out)} lines to {output_path}")

def main():
    files = sorted(set(glob.glob(DATA_GLOB, recursive=True)))
    
    if not files:
        print('No structured CSV files found.')
        return

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    for file_path in files:
        filename = os.path.basename(file_path)
        dataset_name = filename.split('_')[0]
        output_file_path = os.path.join(OUTPUT_DIR, f"{dataset_name}.csv")
        
        process_file(file_path, output_file_path)

if __name__ == '__main__':
    main()
