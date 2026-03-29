import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from data_pipeline import HDFSDataPipeline, HDFSDataset
from model_def import BiLSTMAutoencoder
import os
import json

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize pipeline
    pipeline = HDFSDataPipeline(window_size=10, step_size=1)
    
    print("Preparing datasets...")
    # Data must be in 'data' directory
    data_dict = pipeline.prepare_datasets(data_dir="data", structured_file="HDFS_100k.log_structured.csv", label_file="anomaly_label.csv")
    
    train_sequences = data_dict['train_data']
    vocab_size = data_dict['vocab_size']
    event_2_id = data_dict['event_2_id']
    
    # Save event mapping for inference
    os.makedirs('models', exist_ok=True)
    with open('models/event_2_id.json', 'w') as f:
        json.dump(event_2_id, f)
        
    print(f"Train sample windows: {len(train_sequences)}")
    print(f"Vocab size: {vocab_size}")
    
    # Dataset & DataLoader
    train_dataset = HDFSDataset(train_sequences)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    
    # Initialize model
    model = BiLSTMAutoencoder(vocab_size=vocab_size, embedding_dim=32, hidden_dim=64).to(device)
    
    # Loss and optimizer
    # Ignore padding index in loss computation to focus only on real log events
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 10
    
    print("Starting training...")
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for batch_idx, batch in enumerate(train_loader):
            batch = batch.to(device) # Shape: (batch_size, seq_len)
            
            optimizer.zero_grad()
            
            # Reconstruct sequence
            logits = model(batch) # Shape: (batch_size, seq_len, vocab_size)
            
            # Calculate loss
            # CrossEntropyLoss expects inputs of (N, C) and target of (N)
            loss = criterion(logits.view(-1, vocab_size), batch.view(-1))
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")
        
    # Save model
    torch.save(model.state_dict(), 'models/bilstm_autoencoder.pth')
    print("Model saved to models/bilstm_autoencoder.pth")

if __name__ == "__main__":
    train()
