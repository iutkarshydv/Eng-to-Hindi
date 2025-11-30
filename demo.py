import torch
import argparse
import os
from tqdm import tqdm
import pandas as pd
from data_utils import download_sample_data, create_data_loaders
from model import Encoder, Decoder, Seq2Seq
from translate import translate_sentence, tokens_to_hindi_text

def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs('output', exist_ok=True)
    
    # Download sample data
    os.makedirs('data', exist_ok=True)
    data_path = 'data/sample_eng_hindi.csv'
    download_sample_data(data_path)
    
    # Load the sample data
    df = pd.read_csv(data_path)
    english_texts = df['english'].tolist()
    hindi_texts = df['hindi'].tolist()
    
    print(f"Loaded {len(english_texts)} sample sentence pairs")
    
    # Create data loaders and vocabularies
    train_loader, val_loader, test_loader, english_vocab, hindi_vocab = create_data_loaders(
        english_texts, hindi_texts, batch_size=4, train_ratio=0.7, val_ratio=0.15
    )
    
    print(f"English vocabulary size: {len(english_vocab)}")
    print(f"Hindi vocabulary size: {len(hindi_vocab)}")
    
    # Save vocabularies
    torch.save(english_vocab, 'output/english_vocab.pt')
    torch.save(hindi_vocab, 'output/hindi_vocab.pt')
    
    # Create a small model for demo purposes
    enc = Encoder(
        input_dim=len(english_vocab),
        emb_dim=64,
        hidden_dim=128,
        n_layers=1,
        dropout=0.2,
        rnn_type='lstm'
    )
    
    dec = Decoder(
        output_dim=len(hindi_vocab),
        emb_dim=64,
        hidden_dim=128,
        n_layers=1,
        dropout=0.2,
        rnn_type='lstm',
        attention=True
    )
    
    model = Seq2Seq(enc, dec, device).to(device)
    
    # Train for a few epochs (just for demonstration)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=hindi_vocab.stoi['<PAD>'])
    
    print("Training a small model for demonstration (this will be quick)...")
    model.train()
    
    for epoch in range(args.epochs):
        epoch_loss = 0
        for i, (src, trg) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")):
            src, trg = src.to(device), trg.to(device)
            
            optimizer.zero_grad()
            
            output = model(src, trg)
            
            output_dim = output.shape[-1]
            output = output[:, 1:].contiguous().view(-1, output_dim)
            trg = trg[:, 1:].contiguous().view(-1)
            
            loss = criterion(output, trg)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(train_loader)
        print(f"Epoch {epoch+1}/{args.epochs}, Loss: {avg_loss:.4f}")
    
    # Save the model
    torch.save(model.state_dict(), 'output/demo-model.pt')
    print("Model saved to output/demo-model.pt")
    
    # Test the model on a few examples
    print("\nTesting the model on some examples:")
    model.eval()
    
    test_sentences = [
        "hello",
        "how are you",
        "thank you",
        "my name is john",
        "i love india"
    ]
    
    for sentence in test_sentences:
        translated_tokens = translate_sentence(sentence, english_vocab, hindi_vocab, model, device, max_len=20)
        translated_text = tokens_to_hindi_text(translated_tokens)
        
        print(f"English: {sentence}")
        print(f"Hindi: {translated_text}")
        print("-" * 40)
    
    print("\nDemo completed! You can now use the full training script for better results:")
    print("python train.py --download_sample --model_type lstm --attention --n_epochs 20")
    print("\nOr translate text with the trained model:")
    print("python translate.py --interactive --model_path output/demo-model.pt")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Demo for English to Hindi Translator')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs to train for demo')
    args = parser.parse_args()
    main(args)
