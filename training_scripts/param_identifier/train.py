import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, DataCollatorForTokenClassification, get_linear_schedule_with_warmup
from datasets import load_from_disk
import numpy as np
from sklearn.metrics import f1_score, classification_report
from tqdm import tqdm
import csv
import json

from model import ParamIdentifierModel
from losses import ModifiedSupervisedContrastiveLoss

# Configuration
DATASET_PATH = r'../datasets/processed_hf'
MODEL_NAME = 'answerdotai/ModernBERT-base'
# OUTPUT_DIR = r'../output/param_identifier' # Now handled inside train()

def save_embeddings_for_tsne(model, dataloader, device, epoch, phase_name, output_dir):
    """
    Saves embeddings and labels for T-SNE visualization.
    Only saves a subset (e.g., first 5 batches) to avoid massive files.
    """
    print(f"Saving embeddings for T-SNE ({phase_name}, Epoch {epoch})...")
    model.eval()
    
    all_features = []
    all_labels = []
    
    max_batches = 10 # Limit to ~10 batches (e.g. 1280 samples) for TSNE
    
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= max_batches: break
            
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Get 128-dim projection (Phase 1 head)
            features = model(input_ids, attention_mask, phase=1) 
            
            # Mask out padding/ignored tokens
            mask = labels != -100
            features_flat = features[mask]
            labels_flat = labels[mask]
            
            all_features.append(features_flat.cpu().numpy())
            all_labels.append(labels_flat.cpu().numpy())
            
    if all_features:
        all_features = np.concatenate(all_features)
        all_labels = np.concatenate(all_labels)
        
        save_path = os.path.join(output_dir, f'embeddings_{phase_name}_epoch_{epoch}.npz')
        np.savez_compressed(save_path, features=all_features, labels=all_labels)
        print(f"Saved {len(all_labels)} embeddings to {save_path}")

def get_gpu_utilization():
    if not torch.cuda.is_available():
        return None
    allocated = torch.cuda.memory_allocated() / (1024 * 1024)
    reserved = torch.cuda.memory_reserved() / (1024 * 1024)
    return {'allocated': allocated, 'reserved': reserved}

def log_metrics(epoch, phase, loss, f1, output_dir, gpu_util=None):
    log_file = os.path.join(output_dir, 'training_log.csv')
    file_exists = os.path.exists(log_file)
    
    with open(log_file, mode='a', newline='', buffering=1) as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['Epoch', 'Phase', 'Loss', 'LinearProbe_F1', 'GPU_Mem_Alloc_MB', 'GPU_Mem_Res_MB'])
        
        gpu_alloc = f"{gpu_util['allocated']:.2f}" if gpu_util else "N/A"
        gpu_res = f"{gpu_util['reserved']:.2f}" if gpu_util else "N/A"
        
        writer.writerow([epoch, phase, f"{loss:.4f}", f"{f1:.4f}", gpu_alloc, gpu_res])
        f.flush()
        os.fsync(f.fileno())

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def compute_metrics(preds, labels, label_map):
    # Flatten
    preds_flat = preds.flatten()
    labels_flat = labels.flatten()
    
    # Filter ignored indices (-100)
    mask = labels_flat != -100
    preds_flat = preds_flat[mask]
    labels_flat = labels_flat[mask]
    
    # Convert to CPU numpy
    preds_np = preds_flat.cpu().numpy()
    labels_np = labels_flat.cpu().numpy()
    
    # Macro F1 for B(1) and I(2)
    f1 = f1_score(labels_np, preds_np, labels=[1, 2], average='macro')
    return f1

def linear_probe_check(backbone_state, train_dataloader, val_dataloader, device, num_epochs=5):
    """
    Temporary training of Head B on frozen backbone to check representation quality.
    """
    print("\n[Linear Probe] Starting check...")
    
    # 1. Initialize temporary model with copied backbone
    probe_model = ParamIdentifierModel(MODEL_NAME).to(device)
    probe_model.backbone.load_state_dict(backbone_state)
    probe_model.freeze_backbone() # Freeze backbone!
    
    # Only optimize the classifier head
    optimizer = AdamW(probe_model.classifier_head.parameters(), lr=1e-3)
    loss_fct = nn.CrossEntropyLoss(weight=torch.tensor([0.1, 1.0, 1.0]).to(device)) # Weight O less
    
    # Train Loop (Subset or few epochs)
    probe_model.train()
    for epoch in range(num_epochs):
        # Limit to 50% of batches for better signal in probe
        limit = max(1, len(train_dataloader) // 2)
        for i, batch in enumerate(train_dataloader):
            if i >= limit: break
            
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            logits = probe_model(input_ids, attention_mask, phase=2)
            
            # Reshape for loss
            loss = loss_fct(logits.view(-1, 3), labels.view(-1))
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
    # Eval Loop
    probe_model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in val_dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            logits = probe_model(input_ids, attention_mask, phase=2)
            preds = torch.argmax(logits, dim=-1)
            
            # Mask out ignored tokens (-100) immediately and flatten
            active_loss = labels.view(-1) != -100
            active_logits = preds.view(-1)
            active_labels = labels.view(-1)
            
            # Filter
            preds_filtered = active_logits[active_loss]
            labels_filtered = active_labels[active_loss]
            
            all_preds.append(preds_filtered)
            all_labels.append(labels_filtered)
            
    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    
    # Pass dummy label_map as we handle flattening above
    # We can simplify compute_metrics now or just use f1_score directly
    preds_np = all_preds.cpu().numpy()
    labels_np = all_labels.cpu().numpy()
    
    f1 = f1_score(labels_np, preds_np, labels=[1, 2], average='macro')
    print(f"[Linear Probe] Macro F1 (B/I): {f1:.4f}")
    return f1

def train(args):
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Set Output Directory dynamically
    output_dir = os.path.join(r'../output/param_identifier_final', args.leave_out_dataset)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # 1. Load Data
    dataset_full = load_from_disk(DATASET_PATH)
    
    # Handle the case where the dataset might be saved as a DatasetDict (legacy) or a single Dataset
    if hasattr(dataset_full, 'keys') and 'train' in dataset_full.keys():
        print("Detected DatasetDict (Legacy). Merging train and test for dynamic splitting.")
        from datasets import concatenate_datasets
        dataset_full = concatenate_datasets([dataset_full['train'], dataset_full['test']])

    if args.subset_size > 0:
        print(f"SUBSET MODE: Slicing dataset to {args.subset_size} examples (Shuffling first to ensure variety).")
        dataset_full = dataset_full.shuffle(seed=42).select(range(min(len(dataset_full), args.subset_size)))
    elif args.smoke_test:
        print(f"SMOKE TEST MODE: Slicing dataset to 100 examples.")
        dataset_full = dataset_full.shuffle(seed=42).select(range(min(len(dataset_full), 100)))

    # --- Dynamic Splitting Logic ---
    if not args.leave_out_dataset:
        raise ValueError("This script is now strictly Leave-One-Out. Please specify --leave_out_dataset.")

    print(f"LEAVE-ONE-OUT MODE: Holding out '{args.leave_out_dataset}' as TEST set.")
    
    # 1. Isolate the LOO Test Set
    if 'dataset' not in dataset_full.column_names:
            raise ValueError("Dataset does not have a 'dataset' column. Cannot perform Leave-One-Out split.")
            
    # Strictly remove the LOO dataset from the pool. It is not used in this script.
    train_pool = dataset_full.filter(lambda x: x['dataset'] != args.leave_out_dataset)
    
    print(f"Training Pool (All except '{args.leave_out_dataset}'): {len(train_pool)} samples")
    
    # 2. Split Training Pool into Train (N-2) and Validation (1)
    # Strategy: "Fixed roughly 10% Validator"
    # Primary: Hadoop (~10%)
    # Backup: BGL (~9%)
    
    val_dataset_name = 'Hadoop'
    if args.leave_out_dataset == 'Hadoop':
        val_dataset_name = 'BGL'
    
    # Check if our chosen validator is actually in the pool
    # The pool has already excluded the leave_out_dataset
    available_datasets = set(train_pool['dataset'])
    
    if val_dataset_name not in available_datasets:
        print(f"Warning: Preferred validator '{val_dataset_name}' not found in training pool.")
        # Fallback: Pick BGL if Hadoop missing (and not test), or just pick the largest remaining
        if 'BGL' in available_datasets and args.leave_out_dataset != 'BGL':
             val_dataset_name = 'BGL'
        else:
             # Last resort: just pick the first one from the list to be deterministic
             val_dataset_name = sorted(list(available_datasets))[0]
             print(f"Fallback: Selected '{val_dataset_name}' as validator.")

    print(f"VALIDATION DATASET: '{val_dataset_name}'")

    train_dataset = train_pool.filter(lambda x: x['dataset'] != val_dataset_name)
    val_dataset = train_pool.filter(lambda x: x['dataset'] == val_dataset_name)
    
    print(f"Final Split -> Train: {len(train_dataset)} | Val ({val_dataset_name}): {len(val_dataset)}")


    # Remove non-tensor columns before collator sees them to avoid "ValueError: too many dimensions 'str'"
    ignored_columns = ['line_id', 'dataset', 'event_id', 'original_content']
    cols_to_remove = [c for c in ignored_columns if c in train_dataset.column_names]
    
    # test_dataset is not used in training loop, but IS used for Final Evaluation.
    if args.leave_out_dataset and 'dataset' in dataset_full.column_names:
        test_dataset = dataset_full.filter(lambda x: x['dataset'] == args.leave_out_dataset)
        print(f"Test Set ({args.leave_out_dataset}): {len(test_dataset)} samples")
    else:
        test_dataset = None
        print("Warning: No Test Set available (or 'dataset' column missing).")

    if cols_to_remove:
        print(f"Removing columns for training: {cols_to_remove}")
        train_dataset = train_dataset.remove_columns(cols_to_remove)
        val_dataset = val_dataset.remove_columns(cols_to_remove)
        if test_dataset:
             # Ensure test set has same columns removed for consistency, though collator might handle it.
             # Actually, we might want to KEEP 'original_content' or similar for analysis, 
             # but for the model forward pass, we need to be careful. 
             # Let's remove them to be safe for the DataLoader.
             test_dataset = test_dataset.remove_columns(cols_to_remove)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    data_collator = DataCollatorForTokenClassification(tokenizer)
    
    # Optimized Dataloaders for GPU/Multicore
    num_workers = 8 if torch.cuda.is_available() else 0
    pin_memory = True if torch.cuda.is_available() else False
    
    train_dl = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=data_collator, num_workers=num_workers, pin_memory=pin_memory)
    val_dl = DataLoader(val_dataset, batch_size=args.batch_size, collate_fn=data_collator, num_workers=num_workers, pin_memory=pin_memory)
    test_dl = DataLoader(test_dataset, batch_size=args.batch_size, collate_fn=data_collator, num_workers=num_workers, pin_memory=pin_memory) if test_dataset and len(test_dataset) > 0 else None

    # 2. Initialize Model
    model = ParamIdentifierModel(MODEL_NAME).to(device)
    
    # Enable Mixed Precision (AMP)
    scaler = torch.amp.GradScaler('cuda', enabled=torch.cuda.is_available())
    
    # ==========================
    # PHASE 1: Contrastive Pre-training
    # ==========================
    print(f"\n{'='*20} PHASE 1: Contrastive Pre-training {'='*20}")
    
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=5e-5)
    
    # Initialize Scheduler
    num_training_steps = len(train_dl) * args.epochs_phase1
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=num_training_steps
    )
    
    loss_fct = ModifiedSupervisedContrastiveLoss(temperature=0.07)
    
    best_probe_f1 = -1.0
    patience_counter = 0
    patience_limit = 2 # Stop if F1 doesn't improve for N checks
    
    model.train()
    
    for epoch in range(args.epochs_phase1):
        total_loss = 0
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{args.epochs_phase1}")
        
        for batch in pbar:
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True) # [Batch, Seq]
            
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                features = model(input_ids, attention_mask, phase=1)
                
                mask_valid = labels != -100
                features_flat = features[mask_valid]
                labels_flat = labels[mask_valid]
                
                if len(labels_flat) == 0:
                    continue

                loss = loss_fct(features_flat, labels_flat)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})

        avg_loss = total_loss / len(train_dl)
        print(f"Epoch {epoch+1} Avg Loss: {avg_loss:.4f}")

        check_freq = 1 # Evaluate every epoch as requested
        
        if (epoch + 1) % check_freq == 0:
            current_f1 = linear_probe_check(model.backbone.state_dict(), train_dl, val_dl, device)
            
            # Log Metrics
            gpu_util = get_gpu_utilization()
            log_metrics(epoch + 1, 'Phase1', avg_loss, current_f1, output_dir, gpu_util)
            
            # Save T-SNE Embeddings
            save_embeddings_for_tsne(model, val_dl, device, epoch + 1, 'Phase1', output_dir)
            
            if current_f1 > best_probe_f1:
                best_probe_f1 = current_f1
                patience_counter = 0
                torch.save(model.backbone.state_dict(), os.path.join(output_dir, 'backbone_best_phase1.pt'))
            else:
                patience_counter += 1
                print(f"No improvement in Probe F1. Patience: {patience_counter}/{patience_limit}")
                if patience_counter >= patience_limit:
                    print("Early stopping Phase 1.")
                    break
        else:
             gpu_util = get_gpu_utilization()
             log_metrics(epoch + 1, 'Phase1', avg_loss, -1.0, output_dir, gpu_util)

    # ==========================
    # PHASE 2: Fine-Tuning
    # ==========================
    print(f"\n{'='*20} PHASE 2: Fine-Tuning {'='*20}")
    
    if os.path.exists(os.path.join(output_dir, 'backbone_best_phase1.pt')):
        # For torch.load on GPU, map_location is often handled automatically, but good to be explicit
        model.backbone.load_state_dict(torch.load(os.path.join(output_dir, 'backbone_best_phase1.pt'), map_location=device))
        print("Loaded best Phase 1 backbone.")
    
    model.freeze_backbone()
    
    optimizer = AdamW(model.classifier_head.parameters(), lr=1e-3)
    # Removing class weighting (defaults to 1.0) to reduce over-sensitivity to params
    ce_loss_fct = nn.CrossEntropyLoss() 
    
    model.train()
    
    for epoch in range(args.epochs_phase2):
        total_loss = 0
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{args.epochs_phase2}")
        
        for batch in pbar:
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                logits = model(input_ids, attention_mask, phase=2)
                loss = ce_loss_fct(logits.view(-1, 3), labels.view(-1))
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        # Eval Phase 2
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in val_dl:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                logits = model(input_ids, attention_mask, phase=2)
                
                # Apply Confidence Threshold (Consistent with Phase 3: 0.7)
                probs = torch.softmax(logits, dim=-1)
                param_probs, param_indices = torch.max(probs[:, :, 1:], dim=-1)
                param_indices = param_indices + 1
                preds = torch.where(param_probs > 0.7, param_indices, torch.zeros_like(param_indices))
                
                mask = labels != -100
                all_preds.append(preds[mask].cpu())
                all_labels.append(labels[mask].cpu())
        
        all_preds = torch.cat(all_preds).numpy()
        all_labels = torch.cat(all_labels).numpy()
        val_f1 = f1_score(all_labels, all_preds, labels=[1, 2], average='macro')
        print(f"Epoch {epoch+1} Val F1: {val_f1:.4f}")
        
        avg_loss = total_loss / len(train_dl)
        gpu_util = get_gpu_utilization()
        log_metrics(epoch + 1, 'Phase2', avg_loss, val_f1, output_dir, gpu_util)
        model.train()

    torch.save(model.state_dict(), os.path.join(output_dir, 'model_final.pt'))
    print("Training Complete.")

    # ==========================
    # PHASE 3: Final Test Evaluation (LODO)
    # ==========================
    if test_dl:
        print(f"\n{'='*20} PHASE 3: Final Test Evaluation on '{args.leave_out_dataset}' {'='*20}")
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(test_dl, desc="Testing"):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                logits = model(input_ids, attention_mask, phase=2)
                
                # Apply Confidence Threshold (Hardcoded: 0.7)
                probs = torch.softmax(logits, dim=-1)
                
                # Get max param probability
                param_probs, param_indices = torch.max(probs[:, :, 1:], dim=-1)
                param_indices = param_indices + 1 # Align with class 1 (B) and 2 (I)
                
                # If param prob < 0.7, default to class 0 (O)
                preds = torch.where(param_probs > 0.7, param_indices, torch.zeros_like(param_indices))
                
                mask = labels != -100
                all_preds.append(preds[mask].cpu())
                all_labels.append(labels[mask].cpu())
        
        if all_preds:
            all_preds = torch.cat(all_preds).numpy()
            all_labels = torch.cat(all_labels).numpy()
            
            # Compute Metrics
            test_f1 = f1_score(all_labels, all_preds, labels=[1, 2], average='macro')
            report = classification_report(all_labels, all_preds, labels=[0, 1, 2], target_names=['O', 'B-PARAM', 'I-PARAM'], output_dict=True)
            
            print(f"Final Test F1 (Macro B/I): {test_f1:.4f}")
            print("Classification Report:")
            print(classification_report(all_labels, all_preds, labels=[0, 1, 2], target_names=['O', 'B-PARAM', 'I-PARAM']))
            
            # Save Results
            results = {
                'test_dataset': args.leave_out_dataset,
                'macro_f1_bi': test_f1,
                'classification_report': report
            }
            
            with open(os.path.join(output_dir, f'test_results_{args.leave_out_dataset}.json'), 'w') as f:
                json.dump(results, f, indent=4)
            print(f"Saved test results to {os.path.join(output_dir, f'test_results_{args.leave_out_dataset}.json')}")
        else:
             print("Test set empty or no valid tokens found.")
    else:
        print("Skipping Phase 3: No test dataset available.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke_test", action="store_true", help="Run on 10 samples")
    parser.add_argument("--subset_size", type=int, default=0, help="Run on a subset of N samples (0 for full dataset)")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs_phase1", type=int, default=50)
    parser.add_argument("--epochs_phase2", type=int, default=5)
    parser.add_argument("--leave_out_dataset", type=str, default=None, help="Name of the dataset to hold out as TEST set (e.g., 'Apache')")
    args = parser.parse_args()
    
    train(args)
