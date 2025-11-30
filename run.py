import argparse
import json
import os
import torch
from train import main as train_main
from translate import main as translate_main

def load_config(config_path):
    """Load configuration from a JSON file"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def main(args):
    # Load configuration
    config = load_config(args.config)
    
    # Create Namespace objects for each module
    train_args = argparse.Namespace(
        data_path=config['data']['data_path'],
        download_sample=args.download_sample,
        max_length=config['data']['max_length'],
        train_ratio=config['data']['train_ratio'],
        val_ratio=config['data']['val_ratio'],
        model_type=config['model']['model_type'],
        embedding_dim=config['model']['embedding_dim'],
        hidden_dim=config['model']['hidden_dim'],
        n_layers=config['model']['n_layers'],
        dropout=config['model']['dropout'],
        attention=config['model']['attention'],
        batch_size=config['training']['batch_size'],
        n_epochs=config['training']['n_epochs'],
        learning_rate=config['training']['learning_rate'],
        clip=config['training']['clip'],
        output_dir=config['output']['output_dir'],
        n_heads=8,  # Default for transformer
        pf_dim=2048  # Default for transformer
    )
    
    # Add transformer-specific parameters if needed
    if config['model']['model_type'] == 'transformer':
        train_args.n_heads = config['model'].get('n_heads', 8)
        train_args.pf_dim = config['model'].get('pf_dim', 2048)
    
    if args.mode == 'train':
        # Train the model
        train_main(train_args)
    elif args.mode == 'translate':
        # Create translate arguments
        translate_args = argparse.Namespace(
            input=args.input,
            interactive=args.interactive,
            model_dir=config['output']['output_dir'],
            model_path=os.path.join(config['output']['output_dir'], 'best-model.pt'),
            model_type=config['model']['model_type'],
            embedding_dim=config['model']['embedding_dim'],
            hidden_dim=config['model']['hidden_dim'],
            n_layers=config['model']['n_layers'],
            attention=config['model']['attention'],
            max_len=config['data']['max_length'],
            n_heads=8,  # Default for transformer
            pf_dim=2048  # Default for transformer
        )
        
        # Add transformer-specific parameters if needed
        if config['model']['model_type'] == 'transformer':
            translate_args.n_heads = config['model'].get('n_heads', 8)
            translate_args.pf_dim = config['model'].get('pf_dim', 2048)
        
        translate_main(translate_args)
    elif args.mode == 'demo':
        # Run the demo script
        os.system(f"python demo.py --epochs {args.epochs}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='English to Hindi Translator')
    parser.add_argument('--mode', type=str, required=True, choices=['train', 'translate', 'demo'],
                        help='Mode to run: train, translate, or demo')
    parser.add_argument('--config', type=str, default='config/default.json',
                        help='Path to configuration file')
    parser.add_argument('--download_sample', action='store_true',
                        help='Download a small sample dataset for testing')
    parser.add_argument('--input', type=str, default=None,
                        help='English text to translate (for translate mode)')
    parser.add_argument('--interactive', action='store_true',
                        help='Run in interactive mode (for translate mode)')
    parser.add_argument('--epochs', type=int, default=5,
                        help='Number of epochs to train for demo mode')
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.mode == 'translate' and not args.input and not args.interactive:
        parser.error("In translate mode, either --input or --interactive must be specified")
    
    main(args)
