"""
CNN arm, step 3: the model. ~114k params, trained from scratch.

    (1, 64, 400) log-Mel crop
      -> 4x [Conv3x3, BN, ReLU, MaxPool2x2]   16, 32, 64, 128 channels
      -> mean over frequency
      -> mean + std pooling over time (256-d)
      -> Dropout, FC 256->64, ReLU, Dropout, FC 64->1
      -> logit

Self-test:
    python ~/voice-project/src/model.py
"""
import time
import torch
import torch.nn as nn

N_MELS = 64
CROP = 400
EXPECTED_PARAMS = 114145


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        return self.pool(self.act(self.bn(self.conv(x))))


class DepCNN(nn.Module):
    def __init__(self, widths=(16, 32, 64, 128), hidden=64,
                 p_pool=0.5, p_head=0.3):
        super().__init__()
        chans = (1,) + tuple(widths)
        self.blocks = nn.Sequential(
            *[ConvBlock(chans[i], chans[i + 1]) for i in range(len(widths))]
        )
        self.drop_pool = nn.Dropout(p_pool)
        self.fc1 = nn.Linear(2 * widths[-1], hidden)
        self.act = nn.ReLU(inplace=True)
        self.drop_head = nn.Dropout(p_head)
        self.fc2 = nn.Linear(hidden, 1)

    def embed(self, x):
        """x: (B, 1, F, T) -> (B, 2*C) pooled statistics. Useful later for probing."""
        h = self.blocks(x)            # (B, C, F/16, T/16)
        h = h.mean(dim=2)             # mean over frequency -> (B, C, T/16)
        mean = h.mean(dim=2)
        std = h.std(dim=2, unbiased=False).clamp_min(1e-5)
        return torch.cat([mean, std], dim=1)

    def forward(self, x):
        z = self.drop_pool(self.embed(x))
        z = self.drop_head(self.act(self.fc1(z)))
        return self.fc2(z).squeeze(1)   # raw logits, BCEWithLogitsLoss applies sigmoid


def count_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = DepCNN()

    print("=== PARAMETERS ===")
    for name, block in model.blocks.named_children():
        print(f"block {name}: {count_params(block):>8,}")
    print(f"fc1      : {count_params(model.fc1):>8,}")
    print(f"fc2      : {count_params(model.fc2):>8,}")
    total = count_params(model)
    print(f"TOTAL    : {total:>8,}")
    assert total == EXPECTED_PARAMS, f"expected {EXPECTED_PARAMS:,} params, got {total:,}"

    print("\n=== SHAPES (batch of 32) ===")
    x = torch.randn(32, 1, N_MELS, CROP)
    print(f"input           {tuple(x.shape)}")
    h = x
    for name, block in model.blocks.named_children():
        h = block(h)
        print(f"after block {name}   {tuple(h.shape)}")
    print(f"freq mean       {tuple(h.mean(dim=2).shape)}")
    print(f"stats pool      {tuple(model.embed(x).shape)}")

    out = model(x)
    print(f"output          {tuple(out.shape)}  (raw logits)")
    assert out.shape == (32,)
    assert torch.isfinite(out).all(), "non-finite output"

    print("\n=== SPEED ===")
    dev = get_device()
    model = model.to(dev)
    x = x.to(dev)
    y = torch.randint(0, 2, (32,)).float().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    lossfn = nn.BCEWithLogitsLoss()

    for _ in range(3):   # warm up
        opt.zero_grad()
        lossfn(model(x), y).backward()
        opt.step()

    t0 = time.time()
    n = 10
    for _ in range(n):
        opt.zero_grad()
        lossfn(model(x), y).backward()
        opt.step()
    if dev.type == "mps":
        torch.mps.synchronize()
    ms = (time.time() - t0) / n * 1000
    print(f"device: {dev.type}")
    print(f"train step: {ms:.0f} ms/batch  ->  ~{ms * 17 / 1000:.1f} s per epoch (17 batches)")

    print("\nall checks passed")