import random
import os

def generate_hdfs_logs(filename, num_blocks, anomaly_rate=0.0):
    templates = [
        "INFO dfs.DataNode$DataXceiver: Receiving block {block_id} src: /10.250.19.102:54106 dest: /10.250.19.102:50010",
        "INFO dfs.DataNode$DataXceiver: Received block {block_id} src: /10.250.19.102:54106 dest: /10.250.19.102:50010 of size 67108864",
        "INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block {block_id} terminating",
        "INFO dfs.DataNode$DataXceiver: Receiving block {block_id} src: /10.250.11.100:54106 dest: /10.250.11.100:50010",
        "INFO dfs.FSNamesystem: BLOCK* NameSystem.addStoredBlock: block {block_id} is received from 10.250.19.102:50010",
        "INFO dfs.DataNode$DataDirectoryScanner: Verification succeeded for {block_id}",
    ]
    
    anomaly_templates = [
        "WARN dfs.DataNode$DataXceiver: Verification failed for {block_id}",
        "ERROR dfs.DataNode$DataXceiver: Exception in receiveBlock for {block_id}",
        "INFO dfs.DataNode$DataXceiver: Block {block_id} is corrupted",
    ]

    with open(filename, 'w') as f:
        for i in range(num_blocks):
            block_id = f"blk_{random.getrandbits(64)}"
            is_anomaly = random.random() < anomaly_rate
            
            # Normal sequence
            seq = [0, 1, 2, 4, 5] 
            
            if is_anomaly:
                # Inject anomaly: replace last step with error or just truncate
                r = random.random()
                if r < 0.33:
                    seq = [0, 1, 2, 4] # Truncated
                elif r < 0.66:
                    seq = [0, 1, 2, 4, -1] # Error at end (-1 maps to anomaly_templates[0])
                else:
                    seq = [0, 1, -2] # Error in middle
            
            for step in seq:
                timestamp = "081109 203518 143" # Dummy timestamp
                if step >= 0:
                    msg = templates[step].format(block_id=block_id)
                else:
                    msg = anomaly_templates[abs(step)-1].format(block_id=block_id)
                f.write(f"{timestamp} {msg}\n")

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    print("Generating training data (normal only)...")
    generate_hdfs_logs("data/hdfs_train.log", 1000, anomaly_rate=0.0)
    print("Generating testing data (mixed)...")
    generate_hdfs_logs("data/hdfs_test.log", 200, anomaly_rate=0.1)
    print("Done.")
