import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import pickle

# import torch.distributed as dist
# dist.init_process_group()

device = 'xpu' if torch.xpu.is_available() else 'cpu'

torch.set_num_threads(torch.get_num_threads())
# torch.get_num_thread()

# Hyper Parameters
train = 0.9
block_size = 64
batch_size = 128
learning_rate = 1e-4
max_iters = 400
eval_iters = 50
n_embd = int(384*1.5)
n_layer = 10
n_head = 10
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

print(decode(encode('Hello')))


# Data preprocessing
data = torch.tensor(encode(text), dtype=torch.long)

n = int(train*len(data))
train_data = data[:n]
val_data = data[n:]

def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data)- block_size, (batch_size, ))
    x = torch.stack([data[i:i+block_size] for i in ix]).to(device)
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]).to(device)

    return x, y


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
# m = model.to(device)
# local_rank = int(os.environ["LOCAL_RANK"])
# m = torch.nn.parallel.DistributedDataParallel(
    # model,
    # device_ids=[local_rank],
    # output_device=local_rank,
# )


context = torch.zeros((1, 1), dtype=torch.long, device=device)
generated_chars = decode(model.generate(context, max_new_tokens=50)[0].tolist())
print(generated_chars)


# Optimizer
optimizer = Adam(model.parameters(), lr=learning_rate)

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()

    model.train()
    return out

for i in range(max_iters):
    xb, yb = get_batch('train')

    logits, loss = model.forward(xb, yb)
    optimizer.zero_grad(set_to_none=True)

    loss.backward()
    optimizer.step()
    print(i)
    if i % eval_iters == 0:
        print(f"Iteration: {i}, loss: {estimate_loss()}")

print(loss.item())

context = torch.zeros((1, 1), dtype=torch.long, device=device)
generated_chars = decode(model.generate(context, max_new_tokens=64)[0].tolist())
print(generated_chars)

with open('model-04.pkl', 'wb') as f:
    pickle.dump(model, f)
    
print('model saved...')