import torch
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from model import GPT, GPTConfig
from data import TextDataset
import numpy as np

device = "cuda"

config = GPTConfig()
model = GPT(config).to(device)

# Load tokenized numpy array
tokens = np.load("tokens.npy")
dataset = TextDataset(tokens, config.block_size)
loader = DataLoader(dataset, batch_size=4, shuffle=True)

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
scaler = GradScaler()

accum_steps = 8  # effective batch = 4*8 = 32

model.train()

for epoch in range(5):
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)

        with autocast():
            logits, loss = model(x, y)
            loss = loss / accum_steps

        scaler.scale(loss).backward()

        if (i + 1) % accum_steps == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        if i % 100 == 0:
            print(f"Loss: {loss.item()*accum_steps}")