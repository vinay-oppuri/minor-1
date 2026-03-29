import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from data_pipeline import HDFSDataPipeline, HDFSDataset
from model_def import BiLSTMAutoencoder
import numpy as np

def get_reconstruction_errors(model, dataloader, device, vocab_size, criterion_none):
    model.eval()
    errors = []
    
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            logits = model(batch) # (batch_size, seq_len, vocab_size)
            
            # Loss per token
            loss = criterion_none(logits.view(-1, vocab_size), batch.view(-1))
            loss = loss.view(batch.size(0), batch.size(1))
            
            # Average loss per sequence (ignoring pads)
            mask = (batch != 0).float()
            seq_loss = (loss * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-9)
            
            errors.extend(seq_loss.cpu().numpy().tolist())
            
    return np.array(errors)

def evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    pipeline = HDFSDataPipeline(window_size=10, step_size=1)
    
    print("Preparing datasets...")
    data_dict = pipeline.prepare_datasets(data_dir="data", structured_file="HDFS_100k.log_structured.csv", label_file="anomaly_label.csv")
    
    train_sequences = data_dict['train_data']
    test_sequences = data_dict['test_data']
    test_labels = data_dict['test_labels']
    vocab_size = data_dict['vocab_size']
    
    train_dataset = HDFSDataset(train_sequences)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=False)
    
    test_dataset = HDFSDataset(test_sequences)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    model = BiLSTMAutoencoder(vocab_size=vocab_size, embedding_dim=32, hidden_dim=64).to(device)
    model.load_state_dict(torch.load('models/bilstm_autoencoder.pth', map_location=device))
    
    criterion_none = nn.CrossEntropyLoss(ignore_index=0, reduction='none')
    
    print("Calculating training reconstruction errors to find threshold...")
    train_errors = get_reconstruction_errors(model, train_loader, device, vocab_size, criterion_none)
    
    mu = np.mean(train_errors)
    sigma = np.std(train_errors)
    threshold = mu + 3 * sigma
    
    print(f"Training Errors - Mean: {mu:.4f}, Std: {sigma:.4f}")
    print(f"Anomaly Threshold (mean + 3*std): {threshold:.4f}")
    
    print("Calculating testing reconstruction errors...")
    test_errors = get_reconstruction_errors(model, test_loader, device, vocab_size, criterion_none)
    
    y_pred = (test_errors > threshold).astype(int)
    y_true = np.array(test_labels)
    
    print("\n--- Anomaly Detection Results ---")
    
    # Calculate metrics manually to avoid sklearn dependency error if not installed
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    print(f"True Positives (Anomalies caught): {tp}")
    print(f"False Positives (False alarms): {fp}")
    print(f"True Negatives (Normal passed): {tn}")
    print(f"False Negatives (Missed anomalies): {fn}")
    print(f"\nPrecision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")

if __name__ == "__main__":
    evaluate()
