import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import pickle

device = 'xpu' if torch.xpu.is_available() else 'cpu'

# Hyper Parameters
train = 0.8
block_size = 64
batch_size = 128
learning_rate = 3e-4
max_iters = 300
eval_iters = 50
n_embd = 384
n_layer = 4
n_head = 4
dropout = 0.2

# Loading data
with open('Othello.txt', 'r', encoding='utf-8') as file:
    text = file.read()


chars = sorted(set(text))

vocab_size = len(chars)

print(vocab_size)


# Encoding and Decoding
str_to_int = {ch: i for i, ch in enumerate(chars)}
int_to_str = {i: ch for i, ch in enumerate(chars)}

encode = lambda x: [str_to_int[ch] for ch in x]
decode = lambda x: ''.join([int_to_str[i] for i in x])



## Classes

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False, device=device)
        self.query = nn.Linear(n_embd, head_size, bias=False, device=device)
        self.value = nn.Linear(n_embd, head_size, bias=False, device=device)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout).to(device)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1) * k.shape[-1]**-0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)
        out = wei @ v
        return out

class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size*num_heads, n_embd, device=device)
        self.dropout = nn.Dropout(dropout).to(device=device)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout)
        ).to(device=device)

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size).to(device=device)
        self.ffwd = FeedForward(n_embd).to(device=device)
        self.ln1 = nn.LayerNorm(n_embd, device=device)
        self.ln2 = nn.LayerNorm(n_embd, device=device)

    def forward(self, x):
        y = self.sa(x)
        x = self.ln1(x + y)
        y = self.ffwd(x)
        x = self.ln2(x + y)
        return x

class GPTLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd, device=device)
        self.position_embedding = nn.Embedding(vocab_size, n_embd, device=device)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd, device=device)
        self.lm_head = nn.Linear(n_embd, vocab_size, device=device)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, index, targets=None):
        B, T = index.shape

        tok_emb = self.token_embedding_table(index)
        pos_emb = self.position_embedding(torch.arange(T, device=device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)

            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets).to(device=device)

        return logits, loss
        
    def generate(self, index, max_new_tokens):
        for i, _ in enumerate(range(max_new_tokens)):
            # Getting prediction
            logits, loss = self.forward(index)
            # Focus only on the last step
            logits = logits[:, -1, :]
            # Apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1).to(device=device)
            # Sample from distrib
            index_next = torch.multinomial(probs, num_samples=1).to(device=device)
            # append sampled index to running sequence
            index = torch.cat((index, index_next), dim=-1).to(device=device)
        return index
    

model = GPTLanguageModel(vocab_size)
# with open('model-04.pkl', 'rb') as f:
#     model = pickle.load(f)

print('model loaded...')
m = model.to('xpu')


context = torch.tensor([encode(input('Enter context: ')), ], dtype=torch.long, device=device)

generated_chars = decode(m.generate(context, max_new_tokens=50)[0].tolist())
print(generated_chars)
