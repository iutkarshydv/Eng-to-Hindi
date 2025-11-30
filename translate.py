import torch
import argparse
import os
import re
import unicodedata
from model import Encoder, Decoder, Seq2Seq, TransformerEncoder, TransformerDecoder, TransformerSeq2Seq

def translate_sentence(sentence, src_vocab, trg_vocab, model, device, max_len=50, model_type='rnn'):
    model.eval()
    
    if isinstance(sentence, str):
        # Preprocess the sentence
        sentence = sentence.lower()
        sentence = re.sub(r'[^\w\s]', '', sentence)
        tokens = sentence.split()
        
        # Convert to indices
        tokens = [src_vocab.stoi.get(token, src_vocab.stoi['<UNK>']) for token in tokens]
        
        # Add <SOS> and <EOS> tokens
        tokens = [src_vocab.stoi['<SOS>']] + tokens + [src_vocab.stoi['<EOS>']]
        
        src_tensor = torch.LongTensor(tokens).unsqueeze(0).to(device)
    else:
        src_tensor = sentence.to(device)
    
    src_len = src_tensor.shape[1]
    
    if model_type == 'transformer':
        # For transformer models
        src_mask = model.make_src_mask(src_tensor)
        
        with torch.no_grad():
            enc_output = model.encoder(src_tensor, src_mask)
        
        # Start with <SOS> token
        trg_indexes = [trg_vocab.stoi['<SOS>']]
        
        for i in range(max_len):
            trg_tensor = torch.LongTensor(trg_indexes).unsqueeze(0).to(device)
            trg_mask = model.make_trg_mask(trg_tensor)
            
            with torch.no_grad():
                output = model.decoder(trg_tensor, enc_output, trg_mask, src_mask)
            
            # Get the predicted token
            pred_token = output.argmax(2)[:, -1].item()
            
            # Add the predicted token to the sequence
            trg_indexes.append(pred_token)
            
            # Stop if <EOS> token is predicted
            if pred_token == trg_vocab.stoi['<EOS>']:
                break
    else:
        # For RNN-based models
        with torch.no_grad():
            if model.rnn_type == 'lstm':
                encoder_outputs, (hidden, cell) = model.encoder(src_tensor)
            else:  # GRU
                encoder_outputs, hidden = model.encoder(src_tensor)
        
        # Start with <SOS> token
        trg_indexes = [trg_vocab.stoi['<SOS>']]
        
        # First input to the decoder is the <SOS> token
        trg_tensor = torch.LongTensor([trg_vocab.stoi['<SOS>']]).to(device)
        
        for i in range(max_len):
            with torch.no_grad():
                if model.rnn_type == 'lstm':
                    output, (hidden, cell) = model.decoder(trg_tensor, (hidden, cell), encoder_outputs)
                else:  # GRU
                    output, hidden = model.decoder(trg_tensor, hidden, encoder_outputs)
            
            # Get the predicted token
            pred_token = output.argmax(1).item()
            
            # Add the predicted token to the sequence
            trg_indexes.append(pred_token)
            
            # Stop if <EOS> token is predicted
            if pred_token == trg_vocab.stoi['<EOS>']:
                break
            
            # Use the predicted token as the next input
            trg_tensor = torch.LongTensor([pred_token]).to(device)
    
    # Convert indices to tokens
    trg_tokens = [trg_vocab.itos[i] for i in trg_indexes]
    
    # Remove <SOS> and <EOS> tokens
    return trg_tokens[1:-1]

def tokens_to_hindi_text(tokens):
    """Convert tokens to Hindi text"""
    # For character-level tokenization, join all tokens
    text = ''.join(tokens)
    # Replace spaces
    text = text.replace(' ', ' ')
    return text

def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load vocabularies
    try:
        english_vocab = torch.load(os.path.join(args.model_dir, 'english_vocab.pt'))
        hindi_vocab = torch.load(os.path.join(args.model_dir, 'hindi_vocab.pt'))
    except FileNotFoundError:
        print("Error: Vocabulary files not found. Make sure to train the model first.")
        return
    
    # Create model
    if args.model_type.lower() in ['lstm', 'gru']:
        # RNN-based model
        enc = Encoder(
            input_dim=len(english_vocab),
            emb_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            n_layers=args.n_layers,
            dropout=0,  # No dropout during inference
            rnn_type=args.model_type
        )
        
        dec = Decoder(
            output_dim=len(hindi_vocab),
            emb_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            n_layers=args.n_layers,
            dropout=0,  # No dropout during inference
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
            dropout=0  # No dropout during inference
        )
        
        dec = TransformerDecoder(
            output_dim=len(hindi_vocab),
            emb_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            pf_dim=args.pf_dim,
            dropout=0  # No dropout during inference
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
    
    # Load model weights
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"Model loaded from {args.model_path}")
    except FileNotFoundError:
        print(f"Error: Model file {args.model_path} not found.")
        return
    
    # Interactive mode
    if args.interactive:
        print("Enter English text to translate to Hindi (type 'quit' to exit):")
        while True:
            text = input("> ")
            if text.lower() == 'quit':
                break
            
            # Translate
            translated_tokens = translate_sentence(text, english_vocab, hindi_vocab, model, device, args.max_len, model_type)
            translated_text = tokens_to_hindi_text(translated_tokens)
            
            print(f"Hindi: {translated_text}")
    else:
        # Translate the input text
        translated_tokens = translate_sentence(args.input, english_vocab, hindi_vocab, model, device, args.max_len, model_type)
        translated_text = tokens_to_hindi_text(translated_tokens)
        
        print(f"English: {args.input}")
        print(f"Hindi: {translated_text}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Translate English to Hindi')
    
    # Input parameters
    parser.add_argument('--input', type=str, default=None,
                        help='English text to translate (if not provided, runs in interactive mode)')
    
    # Model parameters
    parser.add_argument('--model_dir', type=str, default='output',
                        help='Directory containing the model and vocabularies')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Path to the trained model (if not provided, uses best-model.pt in model_dir)')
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
    parser.add_argument('--attention', action='store_true',
                        help='Use attention mechanism (for RNN models)')
    parser.add_argument('--max_len', type=int, default=50,
                        help='Maximum length of generated translation')
    
    args = parser.parse_args()
    
    # Set model path if not provided
    if args.model_path is None:
        args.model_path = os.path.join(args.model_dir, 'best-model.pt')
        # If best-model.pt doesn't exist, try final-model.pt
        if not os.path.exists(args.model_path):
            args.model_path = os.path.join(args.model_dir, 'final-model.pt')
    
    # Run in interactive mode if no input is provided
    if args.input is None:
        args.interactive = True
    else:
        args.interactive = False
    
    main(args)
