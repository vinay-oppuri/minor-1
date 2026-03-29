import torch
import torch.nn as nn

class BiLSTMAutoencoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim=32, hidden_dim=64, num_layers=1):
        super(BiLSTMAutoencoder, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # Bi-directional LSTM Encoder
        self.encoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )
        
        # Uni-directional LSTM Decoder
        # Hidden size is doubled because the encoder is bidirectional
        self.decoder = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim * 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False
        )
        
        # Classifier layer to reconstruct vocabulary
        self.output_layer = nn.Linear(hidden_dim * 2, vocab_size)
        
    def forward(self, x):
        """
        x shape: (batch_size, seq_len)
        """
        # 1. Embed the sequence
        embedded = self.embedding(x) # (batch_size, seq_len, embedding_dim)
        
        # 2. Encode
        encoder_out, (hn, cn) = self.encoder(embedded) 
        
        # 3. Prepare Decoder initial state
        # hn shape: (num_layers * 2, batch_size, hidden_dim)
        batch_size = x.size(0)
        num_layers = self.encoder.num_layers
        
        hn_reshaped = hn.view(num_layers, 2, batch_size, -1)
        cn_reshaped = cn.view(num_layers, 2, batch_size, -1)
        
        decoder_h0 = torch.cat([hn_reshaped[:, 0, :, :], hn_reshaped[:, 1, :, :]], dim=-1)
        decoder_c0 = torch.cat([cn_reshaped[:, 0, :, :], cn_reshaped[:, 1, :, :]], dim=-1)
        # shape: (num_layers, batch_size, hidden_dim * 2)
        
        # 4. Decode
        # Force the decoder to reconstruct solely from the bottleneck (initial hidden state)
        # by feeding a dummy input sequence of zeros.
        decoder_input = torch.zeros_like(embedded)
        
        decoder_out, _ = self.decoder(decoder_input, (decoder_h0, decoder_c0))
        
        # 5. Output
        logits = self.output_layer(decoder_out) # (batch_size, seq_len, vocab_size)
        
        return logits

def test_model():
    vocab_size = 50
    model = BiLSTMAutoencoder(vocab_size=vocab_size, embedding_dim=16, hidden_dim=32)
    # Dummy input: batch_size=4, seq_len=10
    x = torch.randint(0, vocab_size, (4, 10))
    x[:, 0] = 0 # padding test
    
    logits = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {logits.shape}")

if __name__ == "__main__":
    test_model()
