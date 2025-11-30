import torch
import torch.nn as nn
import torch.nn.functional as F
import random

class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hidden_dim, n_layers, dropout, rnn_type='lstm'):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.rnn_type = rnn_type.lower()
        
        self.embedding = nn.Embedding(input_dim, emb_dim)
        
        if self.rnn_type == 'lstm':
            self.rnn = nn.LSTM(emb_dim, hidden_dim, n_layers, dropout=dropout, batch_first=True)
        elif self.rnn_type == 'gru':
            self.rnn = nn.GRU(emb_dim, hidden_dim, n_layers, dropout=dropout, batch_first=True)
        else:
            raise ValueError(f"Unsupported RNN type: {rnn_type}. Use 'lstm' or 'gru'.")
            
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, src):
        # src: [batch_size, src_len]
        embedded = self.dropout(self.embedding(src))
        # embedded: [batch_size, src_len, emb_dim]
        
        if self.rnn_type == 'lstm':
            outputs, (hidden, cell) = self.rnn(embedded)
            # outputs: [batch_size, src_len, hidden_dim]
            # hidden: [n_layers, batch_size, hidden_dim]
            # cell: [n_layers, batch_size, hidden_dim]
            return outputs, (hidden, cell)
        else:  # GRU
            outputs, hidden = self.rnn(embedded)
            # outputs: [batch_size, src_len, hidden_dim]
            # hidden: [n_layers, batch_size, hidden_dim]
            return outputs, hidden


class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim * 2, hidden_dim)
        self.v = nn.Linear(hidden_dim, 1, bias=False)
        
    def forward(self, hidden, encoder_outputs):
        # hidden: [batch_size, hidden_dim]
        # encoder_outputs: [batch_size, src_len, hidden_dim]
        
        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]
        
        # Repeat hidden state src_len times
        hidden = hidden.unsqueeze(1).repeat(1, src_len, 1)
        # hidden: [batch_size, src_len, hidden_dim]
        
        # Calculate energy
        energy = torch.tanh(self.attn(torch.cat((hidden, encoder_outputs), dim=2)))
        # energy: [batch_size, src_len, hidden_dim]
        
        attention = self.v(energy).squeeze(2)
        # attention: [batch_size, src_len]
        
        return F.softmax(attention, dim=1)


class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hidden_dim, n_layers, dropout, rnn_type='lstm', attention=True):
        super().__init__()
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.rnn_type = rnn_type.lower()
        self.attention = attention
        
        self.embedding = nn.Embedding(output_dim, emb_dim)
        
        if attention:
            self.attention_layer = Attention(hidden_dim)
            rnn_input_dim = emb_dim + hidden_dim
        else:
            rnn_input_dim = emb_dim
        
        if self.rnn_type == 'lstm':
            self.rnn = nn.LSTM(rnn_input_dim, hidden_dim, n_layers, dropout=dropout, batch_first=True)
        elif self.rnn_type == 'gru':
            self.rnn = nn.GRU(rnn_input_dim, hidden_dim, n_layers, dropout=dropout, batch_first=True)
        else:
            raise ValueError(f"Unsupported RNN type: {rnn_type}. Use 'lstm' or 'gru'.")
        
        self.fc_out = nn.Linear(hidden_dim if not attention else hidden_dim * 2, output_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, input, hidden, encoder_outputs=None):
        # input: [batch_size, 1]
        # hidden: [n_layers, batch_size, hidden_dim] or tuple of two such tensors for LSTM
        # encoder_outputs: [batch_size, src_len, hidden_dim]
        
        input = input.unsqueeze(1)  # Add sequence dimension: [batch_size, 1]
        
        embedded = self.dropout(self.embedding(input))
        # embedded: [batch_size, 1, emb_dim]
        
        if self.attention and encoder_outputs is not None:
            if self.rnn_type == 'lstm':
                # Get the last layer's hidden state
                hidden_for_attn = hidden[0][-1]
            else:  # GRU
                hidden_for_attn = hidden[-1]
                
            # Calculate attention weights
            a = self.attention_layer(hidden_for_attn, encoder_outputs)
            # a: [batch_size, src_len]
            
            # Apply attention weights to encoder outputs
            a = a.unsqueeze(1)
            # a: [batch_size, 1, src_len]
            
            weighted = torch.bmm(a, encoder_outputs)
            # weighted: [batch_size, 1, hidden_dim]
            
            # Concatenate weighted context vector and embedded input
            rnn_input = torch.cat((embedded, weighted), dim=2)
            # rnn_input: [batch_size, 1, emb_dim + hidden_dim]
        else:
            rnn_input = embedded
        
        # Pass through RNN
        if self.rnn_type == 'lstm':
            output, (hidden, cell) = self.rnn(rnn_input, hidden)
            # output: [batch_size, 1, hidden_dim]
            # hidden: [n_layers, batch_size, hidden_dim]
            # cell: [n_layers, batch_size, hidden_dim]
        else:  # GRU
            output, hidden = self.rnn(rnn_input, hidden)
            # output: [batch_size, 1, hidden_dim]
            # hidden: [n_layers, batch_size, hidden_dim]
        
        # Calculate prediction
        if self.attention and encoder_outputs is not None:
            output = torch.cat((output, weighted), dim=2)
            # output: [batch_size, 1, hidden_dim * 2]
        
        prediction = self.fc_out(output.squeeze(1))
        # prediction: [batch_size, output_dim]
        
        if self.rnn_type == 'lstm':
            return prediction, (hidden, cell)
        else:  # GRU
            return prediction, hidden


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        self.rnn_type = encoder.rnn_type
        
        assert encoder.hidden_dim == decoder.hidden_dim, \
            "Hidden dimensions of encoder and decoder must be equal!"
        assert encoder.n_layers == decoder.n_layers, \
            "Encoder and decoder must have equal number of layers!"
        
    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        # src: [batch_size, src_len]
        # trg: [batch_size, trg_len]
        
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = self.decoder.output_dim
        
        # Tensor to store decoder outputs
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        
        # Encode the source sequence
        if self.rnn_type == 'lstm':
            encoder_outputs, (hidden, cell) = self.encoder(src)
        else:  # GRU
            encoder_outputs, hidden = self.encoder(src)
        
        # First input to the decoder is the <sos> token
        input = trg[:, 0]
        
        for t in range(1, trg_len):
            # Pass through decoder
            if self.rnn_type == 'lstm':
                output, (hidden, cell) = self.decoder(input, (hidden, cell), encoder_outputs)
            else:  # GRU
                output, hidden = self.decoder(input, hidden, encoder_outputs)
            
            # Store output
            outputs[:, t, :] = output
            
            # Decide if we are going to use teacher forcing or not
            teacher_force = random.random() < teacher_forcing_ratio
            
            # Get the highest predicted token
            top1 = output.argmax(1)
            
            # Use teacher forcing or not
            input = trg[:, t] if teacher_force else top1
        
        return outputs


class TransformerEncoder(nn.Module):
    def __init__(self, input_dim, emb_dim, hidden_dim, n_layers, n_heads, pf_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        self.pos_encoder = PositionalEncoding(emb_dim, dropout)
        encoder_layers = nn.TransformerEncoderLayer(d_model=emb_dim, nhead=n_heads, 
                                                   dim_feedforward=pf_dim, dropout=dropout,
                                                   batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, n_layers)
        self.fc = nn.Linear(emb_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([emb_dim]))
        
    def forward(self, src, src_mask=None):
        # src: [batch_size, src_len]
        # src_mask: [batch_size, src_len]
        
        src = self.embedding(src) * self.scale.to(src.device)
        # src: [batch_size, src_len, emb_dim]
        
        src = self.pos_encoder(src)
        
        if src_mask is not None:
            src_mask = src_mask.unsqueeze(1).unsqueeze(2)
            # src_mask: [batch_size, 1, 1, src_len]
        
        enc_output = self.transformer_encoder(src, src_key_padding_mask=src_mask)
        # enc_output: [batch_size, src_len, emb_dim]
        
        enc_output = self.fc(enc_output)
        # enc_output: [batch_size, src_len, hidden_dim]
        
        return enc_output


class TransformerDecoder(nn.Module):
    def __init__(self, output_dim, emb_dim, hidden_dim, n_layers, n_heads, pf_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.pos_encoder = PositionalEncoding(emb_dim, dropout)
        decoder_layers = nn.TransformerDecoderLayer(d_model=emb_dim, nhead=n_heads, 
                                                   dim_feedforward=pf_dim, dropout=dropout,
                                                   batch_first=True)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layers, n_layers)
        self.fc_out = nn.Linear(emb_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([emb_dim]))
        
    def forward(self, trg, enc_output, trg_mask=None, src_mask=None):
        # trg: [batch_size, trg_len]
        # enc_output: [batch_size, src_len, hidden_dim]
        # trg_mask: [batch_size, trg_len]
        # src_mask: [batch_size, src_len]
        
        trg = self.embedding(trg) * self.scale.to(trg.device)
        # trg: [batch_size, trg_len, emb_dim]
        
        trg = self.pos_encoder(trg)
        
        if trg_mask is not None:
            trg_mask = self._generate_square_subsequent_mask(trg.size(1)).to(trg.device)
        
        if src_mask is not None:
            src_mask = src_mask.unsqueeze(1).unsqueeze(2)
            # src_mask: [batch_size, 1, 1, src_len]
        
        output = self.transformer_decoder(trg, enc_output, tgt_mask=trg_mask, 
                                         memory_key_padding_mask=src_mask)
        # output: [batch_size, trg_len, emb_dim]
        
        output = self.fc_out(output)
        # output: [batch_size, trg_len, output_dim]
        
        return output
    
    def _generate_square_subsequent_mask(self, sz):
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerSeq2Seq(nn.Module):
    def __init__(self, encoder, decoder, src_pad_idx, trg_pad_idx, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.src_pad_idx = src_pad_idx
        self.trg_pad_idx = trg_pad_idx
        self.device = device
        
    def make_src_mask(self, src):
        # src: [batch_size, src_len]
        src_mask = (src == self.src_pad_idx)
        return src_mask
    
    def make_trg_mask(self, trg):
        # trg: [batch_size, trg_len]
        trg_pad_mask = (trg == self.trg_pad_idx)
        trg_len = trg.shape[1]
        trg_sub_mask = torch.tril(torch.ones((trg_len, trg_len), device=self.device)).bool()
        trg_mask = trg_pad_mask & trg_sub_mask
        return trg_mask
    
    def forward(self, src, trg):
        # src: [batch_size, src_len]
        # trg: [batch_size, trg_len]
        
        src_mask = self.make_src_mask(src)
        trg_mask = self.make_trg_mask(trg)
        
        enc_output = self.encoder(src, src_mask)
        # enc_output: [batch_size, src_len, hidden_dim]
        
        output = self.decoder(trg, enc_output, trg_mask, src_mask)
        # output: [batch_size, trg_len, output_dim]
        
        return output
