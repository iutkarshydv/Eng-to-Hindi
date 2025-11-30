import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import pandas as pd
import numpy as np
import os
import re
import unicodedata
from collections import Counter
from tqdm import tqdm

class Vocabulary:
    def __init__(self, language, freq_threshold=2):
        self.language = language
        self.freq_threshold = freq_threshold
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {"<PAD>": 0, "<SOS>": 1, "<EOS>": 2, "<UNK>": 3}
        
    def __len__(self):
        return len(self.itos)
    
    def build_vocabulary(self, sentence_list):
        frequencies = Counter()
        idx = 4
        
        for sentence in sentence_list:
            for word in self.tokenize(sentence):
                frequencies[word] += 1
                
                if frequencies[word] == self.freq_threshold:
                    self.stoi[word] = idx
                    self.itos[idx] = word
                    idx += 1
    
    def tokenize(self, text):
        """
        Tokenize text based on language
        """
        if self.language == 'english':
            # Simple whitespace tokenization for English
            text = text.lower()
            text = re.sub(r'[^\w\s]', '', text)
            return text.split()
        elif self.language == 'hindi':
            # Character-level tokenization for Hindi
            text = unicodedata.normalize('NFKC', text)
            # Remove punctuation
            text = re.sub(r'[^\w\s]', '', text)
            # Split by whitespace and then into characters
            tokens = []
            for word in text.split():
                tokens.extend(list(word))
                tokens.append(' ')  # Add space between words
            if tokens and tokens[-1] == ' ':
                tokens = tokens[:-1]  # Remove trailing space
            return tokens
        else:
            raise ValueError(f"Unsupported language: {self.language}")
    
    def numericalize(self, text):
        """
        Convert text to a list of indices
        """
        tokenized_text = self.tokenize(text)
        return [
            self.stoi[token] if token in self.stoi else self.stoi["<UNK>"]
            for token in tokenized_text
        ]


class TranslationDataset(Dataset):
    def __init__(self, english_texts, hindi_texts, english_vocab, hindi_vocab):
        self.english_texts = english_texts
        self.hindi_texts = hindi_texts
        self.english_vocab = english_vocab
        self.hindi_vocab = hindi_vocab
        
    def __len__(self):
        return len(self.english_texts)
    
    def __getitem__(self, index):
        english_text = self.english_texts[index]
        hindi_text = self.hindi_texts[index]
        
        # Convert to numerical values
        numericalized_english = [self.english_vocab.stoi["<SOS>"]]
        numericalized_english += self.english_vocab.numericalize(english_text)
        numericalized_english.append(self.english_vocab.stoi["<EOS>"])
        
        numericalized_hindi = [self.hindi_vocab.stoi["<SOS>"]]
        numericalized_hindi += self.hindi_vocab.numericalize(hindi_text)
        numericalized_hindi.append(self.hindi_vocab.stoi["<EOS>"])
        
        return torch.tensor(numericalized_english), torch.tensor(numericalized_hindi)


def load_dataset(data_path, max_length=None):
    """
    Load parallel corpus from a CSV file with 'english' and 'hindi' columns
    """
    df = pd.read_csv(data_path)
    
    # Filter by length if specified
    if max_length:
        df = df[df['english'].str.split().str.len() <= max_length]
        df = df[df['hindi'].str.len() <= max_length * 4]  # Assuming Hindi might be longer
    
    return df['english'].tolist(), df['hindi'].tolist()


def create_data_loaders(english_texts, hindi_texts, batch_size=32, train_ratio=0.8, val_ratio=0.1):
    """
    Create train, validation, and test data loaders
    """
    # Create vocabularies
    english_vocab = Vocabulary('english')
    hindi_vocab = Vocabulary('hindi')
    
    # Build vocabularies
    english_vocab.build_vocabulary(english_texts)
    hindi_vocab.build_vocabulary(hindi_texts)
    
    # Split data
    n_samples = len(english_texts)
    train_end = int(n_samples * train_ratio)
    val_end = int(n_samples * (train_ratio + val_ratio))
    
    # Create datasets
    train_dataset = TranslationDataset(
        english_texts[:train_end],
        hindi_texts[:train_end],
        english_vocab,
        hindi_vocab
    )
    
    val_dataset = TranslationDataset(
        english_texts[train_end:val_end],
        hindi_texts[train_end:val_end],
        english_vocab,
        hindi_vocab
    )
    
    test_dataset = TranslationDataset(
        english_texts[val_end:],
        hindi_texts[val_end:],
        english_vocab,
        hindi_vocab
    )
    
    # Collate function to handle padding
    def collate_fn(batch):
        eng_batch, hin_batch = [], []
        for eng_item, hin_item in batch:
            eng_batch.append(eng_item)
            hin_batch.append(hin_item)
            
        # Pad sequences
        eng_batch = pad_sequence(eng_batch, batch_first=True, padding_value=0)
        hin_batch = pad_sequence(hin_batch, batch_first=True, padding_value=0)
        
        return eng_batch, hin_batch
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn
    )
    
    return train_loader, val_loader, test_loader, english_vocab, hindi_vocab


def download_sample_data(output_path):
    """
    Download a small sample of English-Hindi parallel data for testing
    """
    # Sample data (very small for testing)
    sample_data = [
        {"english": "hello", "hindi": "नमस्ते"},
        {"english": "how are you", "hindi": "आप कैसे हैं"},
        {"english": "what is your name", "hindi": "आपका नाम क्या है"},
        {"english": "my name is john", "hindi": "मेरा नाम जॉन है"},
        {"english": "where are you from", "hindi": "आप कहां से हैं"},
        {"english": "i am from america", "hindi": "मैं अमेरिका से हूं"},
        {"english": "do you speak hindi", "hindi": "क्या आप हिंदी बोलते हैं"},
        {"english": "i speak a little hindi", "hindi": "मैं थोड़ी हिंदी बोलता हूं"},
        {"english": "thank you", "hindi": "धन्यवाद"},
        {"english": "you're welcome", "hindi": "आपका स्वागत है"},
        {"english": "goodbye", "hindi": "अलविदा"},
        {"english": "see you tomorrow", "hindi": "कल मिलते हैं"},
        {"english": "i love india", "hindi": "मुझे भारत पसंद है"},
        {"english": "the food is delicious", "hindi": "खाना स्वादिष्ट है"},
        {"english": "how much does it cost", "hindi": "इसकी कीमत कितनी है"},
        {"english": "can you help me", "hindi": "क्या आप मेरी मदद कर सकते हैं"},
        {"english": "i need directions", "hindi": "मुझे दिशा-निर्देश चाहिए"},
        {"english": "turn left at the corner", "hindi": "कोने पर बाएं मुड़ें"},
        {"english": "go straight ahead", "hindi": "सीधे आगे जाएं"},
        {"english": "the weather is nice today", "hindi": "आज मौसम अच्छा है"}
    ]
    
    # Create DataFrame and save to CSV
    df = pd.DataFrame(sample_data)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"Sample data saved to {output_path}")


def preprocess_text(text, language):
    """
    Preprocess text for the given language
    """
    if language == 'english':
        # Convert to lowercase
        text = text.lower()
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        # Remove special characters
        text = re.sub(r'[^\w\s]', '', text)
    elif language == 'hindi':
        # Normalize Unicode
        text = unicodedata.normalize('NFKC', text)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
    
    return text
