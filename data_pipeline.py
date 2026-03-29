import pandas as pd
import numpy as np
import re
from collections import defaultdict
import json
import os
import torch
from torch.utils.data import Dataset, DataLoader

class HDFSDataset(Dataset):
    def __init__(self, sequences, labels=None):
        self.sequences = sequences
        self.labels = labels
        
    def __len__(self):
        return len(self.sequences)
        
    def __getitem__(self, idx):
        seq = torch.tensor(self.sequences[idx], dtype=torch.long)
        if self.labels is not None:
            label = torch.tensor(self.labels[idx], dtype=torch.float32)
            return seq, label
        return seq

class HDFSDataPipeline:
    def __init__(self, window_size=10, step_size=1):
        self.window_size = window_size
        self.step_size = step_size
        self.event_2_id = {"<PAD>": 0, "<UNK>": 1}
        self.num_events = 2
        
    def parse_and_group(self, structured_csv_path, label_csv_path):
        print(f"Loading {structured_csv_path}...")
        df = pd.read_csv(structured_csv_path)
        
        print(f"Loading {label_csv_path}...")
        labels_df = pd.read_csv(label_csv_path)
        label_dict = dict(zip(labels_df['BlockId'], labels_df['Label']))
        
        print("Extracting Block IDs and grouping sequences...")
        block_sequences = defaultdict(list)
        
        # Regex to extract block id
        block_pattern = re.compile(r'(blk_-?\d+)')
        
        for _, row in df.iterrows():
            content = str(row['Content'])
            match = block_pattern.search(content)
            if match:
                block_id = match.group(1)
                event_id = str(row['EventId'])
                
                if event_id not in self.event_2_id:
                    self.event_2_id[event_id] = self.num_events
                    self.num_events += 1
                    
                block_sequences[block_id].append(self.event_2_id[event_id])
                
        # Split into normal and anomalous based on labels
        normal_blocks = []
        anomaly_blocks = []
        
        for block_id, seq in block_sequences.items():
            label_str = label_dict.get(block_id, "Normal")
            if label_str == "Anomaly":
                anomaly_blocks.append(seq)
            else:
                normal_blocks.append(seq)
                
        print(f"Found {len(normal_blocks)} normal blocks and {len(anomaly_blocks)} anomalous blocks.")
        return normal_blocks, anomaly_blocks

    def generate_windows(self, block_sequences):
        windows = []
        for seq in block_sequences:
            if len(seq) < self.window_size:
                padded = seq + [self.event_2_id["<PAD>"]] * (self.window_size - len(seq))
                windows.append(padded)
            else:
                for i in range(0, len(seq) - self.window_size + 1, self.step_size):
                    windows.append(seq[i:i+self.window_size])
        return windows

    def prepare_datasets(self, data_dir="data", structured_file="HDFS_100k.log_structured.csv", label_file="anomaly_label.csv", split_ratio=0.8):
        normal_blocks, anomaly_blocks = self.parse_and_group(
            os.path.join(data_dir, structured_file),
            os.path.join(data_dir, label_file)
        )
        
        # Train-test split on normal data (train only on normal)
        np.random.seed(42)
        np.random.shuffle(normal_blocks)
        
        train_size = int(len(normal_blocks) * split_ratio)
        train_blocks = normal_blocks[:train_size]
        test_normal_blocks = normal_blocks[train_size:]
        
        print("Generating sliding windows...")
        train_windows = self.generate_windows(train_blocks)
        test_normal_windows = self.generate_windows(test_normal_blocks)
        test_anomaly_windows = self.generate_windows(anomaly_blocks)
        
        # Labels: 0 for normal, 1 for anomaly
        test_windows = test_normal_windows + test_anomaly_windows
        test_labels = [0] * len(test_normal_windows) + [1] * len(test_anomaly_windows)
        
        return {
            'train_data': train_windows,
            'test_data': test_windows,
            'test_labels': test_labels,
            'vocab_size': self.num_events,
            'event_2_id': self.event_2_id
        }

if __name__ == "__main__":
    pipeline = HDFSDataPipeline(window_size=10, step_size=1)
    data = pipeline.prepare_datasets(data_dir="data")
    print(f"Train windows: {len(data['train_data'])}")
    print(f"Test windows: {len(data['test_data'])}")
    print(f"Vocab size: {data['vocab_size']}")
