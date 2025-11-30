# English to Hindi Translator

This project implements a Sequence-to-Sequence neural machine translation model for translating English text to Hindi. The model uses an encoder-decoder architecture with LSTM/GRU/Transformer layers.

## Features

- Encoder-Decoder architecture for sequence-to-sequence translation
- Support for LSTM, GRU, and Transformer layers
- Data preprocessing utilities for English and Hindi text
- Training script with configurable hyperparameters
- Inference script for translating new English sentences to Hindi

## Requirements

- Python 3.7+
- PyTorch 1.9+
- Other dependencies listed in `requirements.txt`

## Setup

1. Clone the repository
2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Data

The model requires parallel English-Hindi text data for training. You can use datasets like:
- [IIT Bombay English-Hindi Corpus](http://www.cfilt.iitb.ac.in/iitb_parallel/)
- [OPUS Collection](http://opus.nlpl.eu/)

Place your data in the `data/` directory or modify the data paths in the configuration.

## Usage

### Training

To train the model:

```
python train.py --config config/default.json
```

### Translation

To translate English text to Hindi:

```
python translate.py --input "Your English text here" --model_path "path/to/saved/model"
```

## Model Architecture

The translation model consists of:
1. **Encoder**: Processes the input English text
2. **Decoder**: Generates the output Hindi text
3. **Attention Mechanism**: Helps the decoder focus on relevant parts of the input sequence

You can configure the model to use LSTM, GRU, or Transformer layers through the configuration file.
