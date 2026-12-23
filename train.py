import math
import numpy as np
import torch
import torch.nn.functional as F
from model.transformer import Transformer, make_masks


PAD = 0
BOS = 1
EOS = 2

N_SYMBOLS = 10
V = 3 + N_SYMBOLS  # Total vocabulary size


def make_batch(batch_size, rng, task="reverse", min_len=3, max_len=8):
    # Create random sequences
    lengths = rng.integers(min_len, max_len + 1, size=batch_size)
    T = int(lengths.max())

    src = torch.zeros(batch_size, T, dtype=torch.long)
    tgt = torch.zeros(batch_size, T + 2, dtype=torch.long)

    for i in range(batch_size):
        L = lengths[i]

        # Generate random tokens
        seq = rng.integers(3, 3 + N_SYMBOLS, size=L)

        # Reverse or copy the sequence
        if task == "reverse":
            out = seq[::-1]
        else:
            out = seq

        src[i, :L] = torch.from_numpy(seq)

        # Add BOS, output tokens, and EOS
        tgt[i, 0] = BOS
        tgt[i, 1:L + 1] = torch.from_numpy(out.copy())
        tgt[i, L + 1] = EOS

    return src, tgt


def noam_lr(step, d_model, warmup, factor=1.0):
    # Increase LR first, then decrease it
    a = step ** -0.5
    b = step * warmup ** -1.5

    return factor * d_model ** -0.5 * min(a, b)


def label_smoothing_loss(logits, labels, eps=0.1, pad_id=PAD):
    # Get vocabulary size
    n_cls = logits.size(-1)

    # Convert predictions to log probabilities
    logits = logits.reshape(-1, n_cls)
    logp = F.log_softmax(logits, dim=-1)

    labels = labels.reshape(-1)

    # Loss for the correct token
    nll = -logp.gather(1, labels.unsqueeze(1)).squeeze(1)

    # Loss using all vocabulary tokens
    smooth = -logp.mean(dim=-1)

    # Combine both losses
    loss = (1 - eps) * nll + eps * smooth

    # Ignore padding tokens
    keep = labels != pad_id

    return loss[keep].mean()


def smoothing_floor(n_cls, eps=0.1):
    # Minimum loss with label smoothing
    hi = 1 - eps + eps / n_cls
    lo = eps / n_cls

    loss = -(hi * math.log(hi) + (n_cls - 1) * lo * math.log(lo))
    return loss


def accuracy(logits, labels, pad_id=PAD):
    # Get predicted tokens
    pred = logits.argmax(dim=-1)

    # Find non-padding tokens
    real = labels != pad_id

    # Token accuracy
    correct = (pred == labels) & real
    token_acc = correct.sum().item() / real.sum().item()

    # Full sequence accuracy
    seq_correct = (pred == labels) | ~real
    seq_acc = seq_correct.all(dim=1).float().mean().item()

    return token_acc, seq_acc


@torch.no_grad()
def evaluate(model, src, tgt, device):
    # Turn off dropout
    model.eval()

    src = src.to(device)
    tgt = tgt.to(device)

    # Shift target for teacher forcing
    tgt_in = tgt[:, :-1]
    labels = tgt[:, 1:]

    # Create attention masks
    sm, tm = make_masks(src, tgt_in)

    # Get model predictions
    logits = model(src, tgt_in, sm, tm)

    # Calculate loss without smoothing
    nll = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=PAD
    )

    # Calculate accuracy
    tok, seq = accuracy(logits, labels)

    return nll.item(), tok, seq


DEFAULTS = dict(
    task="reverse",
    d_model=64,
    n_heads=4,
    d_ff=256,
    n_layers=3,
    dropout=0.1,
    batch_size=64,
    steps=4000,
    warmup=500,
    lr_factor=0.5,
    eps=0.1,
    eval_every=250
)


def run_training(**overrides):
    # Load training settings
    cfg = DEFAULTS.copy()
    cfg.update(overrides)

    # Select GPU or CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(0)

    # Create Transformer model
    model = Transformer(
        V,
        cfg["d_model"],
        cfg["n_heads"],
        cfg["d_ff"],
        cfg["n_layers"],
        cfg["dropout"]
    ).to(device)

    # Create optimizer
    opt = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        betas=(0.9, 0.98),
        eps=1e-9
    )

    # Random generator for training
    rng = np.random.default_rng(0)

    # Fixed validation data
    val_src, val_tgt = make_batch(
        512,
        np.random.default_rng(123),
        cfg["task"]
    )

    # Store training results
    hist = {
        "step": [],
        "lr": [],
        "train_loss": [],
        "val_nll": [],
        "val_tok_acc": [],
        "val_seq_acc": []
    }

    for step in range(1, cfg["steps"] + 1):

        # Update learning rate
        lr = noam_lr(
            step,
            cfg["d_model"],
            cfg["warmup"],
            cfg["lr_factor"]
        )

        for g in opt.param_groups:
            g["lr"] = lr

        # Enable training mode
        model.train()

        # Generate a new training batch
        src, tgt = make_batch(
            cfg["batch_size"],
            rng,
            cfg["task"]
        )

        src = src.to(device)
        tgt = tgt.to(device)

        # Prepare decoder input and labels
        tgt_in = tgt[:, :-1]
        labels = tgt[:, 1:]

        # Create attention masks
        sm, tm = make_masks(src, tgt_in)

        # Forward pass
        logits = model(src, tgt_in, sm, tm)

        # Calculate training loss
        loss = label_smoothing_loss(
            logits,
            labels,
            cfg["eps"]
        )

        # Backpropagation
        opt.zero_grad()
        loss.backward()

        # Limit large gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        # Update model weights
        opt.step()

        # Evaluate at selected steps
        if step == 1 or step % cfg["eval_every"] == 0:

            nll, tok, seq = evaluate(
                model, val_src, val_tgt, device
            )

            # Save results
            hist["step"].append(step)
            hist["lr"].append(lr)
            hist["train_loss"].append(loss.item())
            hist["val_nll"].append(nll)
            hist["val_tok_acc"].append(tok)
            hist["val_seq_acc"].append(seq)

            print(
                f"step {step:>5} | lr {lr:.5f} | "
                f"train {loss.item():.3f} | "
                f"val nll {nll:.3f} | "
                f"token acc {tok:.3f} | "
                f"seq acc {seq:.3f}"
            )

    return model, hist, cfg


if __name__ == "__main__":
    model, hist, cfg = run_training()

    print(
        "smoothing floor:",
        round(smoothing_floor(V, cfg["eps"]), 3)
    )

    # Save trained model
    torch.save(
        {"model": model.state_dict(), "cfg": cfg},
        "checkpoint.pt"
    )