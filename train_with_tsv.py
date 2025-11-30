import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import json
import os
import time
import math
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

from model import Encoder, Decoder, Seq2Seq, TransformerEncoder, TransformerDecoder, TransformerSeq2Seq
from data_utils import create_data_loaders, Vocabulary, TranslationDataset

def init_weights(m):
    for name, param in m.named_parameters():
        if 'weight' in name:
            nn.init.normal_(param.data, mean=0, std=0.01)
        else:
            nn.init.constant_(param.data, 0)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train(model, iterator, optimizer, criterion, clip, device, model_type='rnn'):
    model.train()
    epoch_loss = 0
    
    for i, (src, trg) in enumerate(tqdm(iterator, desc="Training")):
        src, trg = src.to(device), trg.to(device)
        
        optimizer.zero_grad()
        
        if model_type == 'transformer':
            output = model(src, trg[:, :-1])
            output_dim = output.shape[-1]
            output = output.contiguous().view(-1, output_dim)
            trg = trg[:, 1:].contiguous().view(-1)
        else:  # RNN-based model
            output = model(src, trg)
            output_dim = output.shape[-1]
            output = output[:, 1:].contiguous().view(-1, output_dim)
            trg = trg[:, 1:].contiguous().view(-1)
        
        loss = criterion(output, trg)
        loss.backward()
        
        # Clip gradients to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        
        optimizer.step()
        epoch_loss += loss.item()
        
    return epoch_loss / len(iterator)

def evaluate(model, iterator, criterion, device, model_type='rnn'):
    model.eval()
    epoch_loss = 0
    
    with torch.no_grad():
        for i, (src, trg) in enumerate(tqdm(iterator, desc="Evaluating")):
            src, trg = src.to(device), trg.to(device)
            
            if model_type == 'transformer':
                output = model(src, trg[:, :-1])
                output_dim = output.shape[-1]
                output = output.contiguous().view(-1, output_dim)
                trg = trg[:, 1:].contiguous().view(-1)
            else:  # RNN-based model
                output = model(src, trg, 0)  # Turn off teacher forcing
                output_dim = output.shape[-1]
                output = output[:, 1:].contiguous().view(-1, output_dim)
                trg = trg[:, 1:].contiguous().view(-1)
            
            loss = criterion(output, trg)
            epoch_loss += loss.item()
        
    return epoch_loss / len(iterator)

def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs

def plot_losses(train_losses, val_losses, save_path):
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Losses')
    plt.legend()
    plt.savefig(save_path)
    plt.close()

def load_tsv_dataset(file_path, max_length=None):
    """
    Load parallel corpus from a TSV file with format: ID, English, Hindi
    """
    print(f"Loading data from {file_path}...")
    
    # Read TSV file
    # The file has 3 columns: ID, English, Hindi
    df = pd.read_csv(file_path, sep='\t', header=None, names=['id', 'english', 'hindi_id', 'hindi'])
    
    # In case there are duplicate English sentences with different translations,
    # we'll keep only the first occurrence for simplicity
    unique_pairs = df.drop_duplicates(subset=['english']).reset_index(drop=True)
    
    # Filter by length if specified
    if max_length:
        unique_pairs = unique_pairs[unique_pairs['english'].str.split().str.len() <= max_length]
        unique_pairs = unique_pairs[unique_pairs['hindi'].str.len() <= max_length * 4]  # Assuming Hindi might be longer
    
    print(f"Loaded {len(unique_pairs)} unique sentence pairs")
    
    return unique_pairs['english'].tolist(), unique_pairs['hindi'].tolist()

def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data from TSV
    english_texts, hindi_texts = load_tsv_dataset(args.data_path, args.max_length)
    print(f"Dataset size: {len(english_texts)} sentence pairs")
    
    # Create data loaders
    train_loader, val_loader, test_loader, english_vocab, hindi_vocab = create_data_loaders(
        english_texts, hindi_texts, args.batch_size, args.train_ratio, args.val_ratio
    )
    
    print(f"English vocabulary size: {len(english_vocab)}")
    print(f"Hindi vocabulary size: {len(hindi_vocab)}")
    
    # Save vocabularies
    torch.save(english_vocab, os.path.join(args.output_dir, 'english_vocab.pt'))
    torch.save(hindi_vocab, os.path.join(args.output_dir, 'hindi_vocab.pt'))
    
    # Create model
    if args.model_type.lower() in ['lstm', 'gru']:
        # RNN-based model
        enc = Encoder(
            input_dim=len(english_vocab),
            emb_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            n_layers=args.n_layers,
            dropout=args.dropout,
            rnn_type=args.model_type
        )
        
        dec = Decoder(
            output_dim=len(hindi_vocab),
            emb_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            n_layers=args.n_layers,
            dropout=args.dropout,
            rnn_type=args.model_type,
            attention=args.attention
        )
        
        model = Seq2Seq(enc, dec, device).to(device)
        model_type = 'rnn'
    elif args.model_type.lower() == 'transformer':
        # Transformer model
        enc = TransformerEncoder(
            input_dim=len(english_vocab),
            emb_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            pf_dim=args.pf_dim,
            dropout=args.dropout
        )
        
        dec = TransformerDecoder(
            output_dim=len(hindi_vocab),
            emb_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            pf_dim=args.pf_dim,
            dropout=args.dropout
        )
        
        model = TransformerSeq2Seq(
            enc, dec, 
            english_vocab.stoi['<PAD>'], 
            hindi_vocab.stoi['<PAD>'], 
            device
        ).to(device)
        model_type = 'transformer'
    else:
        raise ValueError(f"Unsupported model type: {args.model_type}")
    
    # Initialize weights
    model.apply(init_weights)
    
    print(f"The model has {count_parameters(model):,} trainable parameters")
    
    # Define optimizer and criterion
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    
    # Ignore padding index in loss calculation
    criterion = nn.CrossEntropyLoss(ignore_index=hindi_vocab.stoi['<PAD>'])
    
    # Training loop
    best_valid_loss = float('inf')
    train_losses = []
    val_losses = []
    
    for epoch in range(args.n_epochs):
        start_time = time.time()
        
        train_loss = train(model, train_loader, optimizer, criterion, args.clip, device, model_type)
        valid_loss = evaluate(model, val_loader, criterion, device, model_type)
        
        train_losses.append(train_loss)
        val_losses.append(valid_loss)
        
        end_time = time.time()
        epoch_mins, epoch_secs = epoch_time(start_time, end_time)
        
        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best-model.pt'))
        
        print(f'Epoch: {epoch+1:02} | Time: {epoch_mins}m {epoch_secs}s')
        print(f'\tTrain Loss: {train_loss:.3f} | Train PPL: {math.exp(train_loss):7.3f}')
        print(f'\t Val. Loss: {valid_loss:.3f} |  Val. PPL: {math.exp(valid_loss):7.3f}')
    
    # Save the final model
    torch.save(model.state_dict(), os.path.join(args.output_dir, 'final-model.pt'))
    
    # Plot losses
    plot_losses(train_losses, val_losses, os.path.join(args.output_dir, 'loss_plot.png'))
    
    # Evaluate on test set
    test_loss = evaluate(model, test_loader, criterion, device, model_type)
    print(f'| Test Loss: {test_loss:.3f} | Test PPL: {math.exp(test_loss):7.3f} |')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train English to Hindi Translator using TSV data')
    
    # Data parameters
    parser.add_argument('--data_path', type=str, default='en-hi.tsv',
                        help='Path to the TSV dataset file')
    parser.add_argument('--max_length', type=int, default=50,
                        help='Maximum sequence length to consider')
    parser.add_argument('--train_ratio', type=float, default=0.8,
                        help='Ratio of data to use for training')
    parser.add_argument('--val_ratio', type=float, default=0.1,
                        help='Ratio of data to use for validation')
    
    # Model parameters
    parser.add_argument('--model_type', type=str, default='lstm',
                        choices=['lstm', 'gru', 'transformer'],
                        help='Type of model to use')
    parser.add_argument('--embedding_dim', type=int, default=256,
                        help='Dimension of embeddings')
    parser.add_argument('--hidden_dim', type=int, default=512,
                        help='Dimension of hidden states')
    parser.add_argument('--n_layers', type=int, default=2,
                        help='Number of layers in encoder/decoder')
    parser.add_argument('--n_heads', type=int, default=8,
                        help='Number of attention heads (for transformer)')
    parser.add_argument('--pf_dim', type=int, default=2048,
                        help='Dimension of position-wise feed-forward (for transformer)')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout rate')
    parser.add_argument('--attention', action='store_true',
                        help='Use attention mechanism (for RNN models)')
    
    # Training parameters
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--n_epochs', type=int, default=10,
                        help='Number of epochs to train for')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--clip', type=float, default=1.0,
                        help='Gradient clipping value')
    
    # Output parameters
    parser.add_argument('--output_dir', type=str, default='output',
                        help='Directory to save model and outputs')
    
    args = parser.parse_args()
    main(args)
