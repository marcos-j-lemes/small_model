"""
train.py — Loop de treino

Boas práticas aplicadas:
- Separar treino de avaliação
- Salvar o melhor modelo (best checkpoint)
- Logar loss a cada época
- Gradient clipping (evita explodir gradientes)
- Device agnóstico (CPU / GPU / MPS)
"""

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from vocab import Vocabulary, PAD_IDX
from dataset import build_vocab_and_loader
from model import MiniLM, ModelConfig


# ── Configuração de treino ────────────────────────────────────────────────────
EPOCHS      = 150
BATCH_SIZE  = 16
LR          = 3e-3    # learning rate inicial
GRAD_CLIP   = 1.0     # gradient clipping máximo
SAVE_PATH   = "model.pt"


# ── Device ────────────────────────────────────────────────────────────────────
def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():      # Apple Silicon
        return torch.device("mps")
    return torch.device("cpu")


# ── Uma época de treino ───────────────────────────────────────────────────────
def train_epoch(
    model:     MiniLM,
    loader:    torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device:    torch.device,
) -> float:
    model.train()
    total_loss = 0.0

    for xs, ys, mask in loader:
        xs   = xs.to(device)
        ys   = ys.to(device)
        mask = mask.to(device)

        # forward
        logits = model(xs, mask)           # (batch, seq_len, vocab_size)

        # reshape para CrossEntropyLoss:
        # logits → (batch * seq_len, vocab_size)
        # ys     → (batch * seq_len,)
        loss = criterion(
            logits.view(-1, logits.size(-1)),
            ys.view(-1),
        )

        # backward
        optimizer.zero_grad()
        loss.backward()

        # gradient clipping — evita que gradientes explodam
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


# ── Treino completo ───────────────────────────────────────────────────────────
def train():
    device = get_device()
    print(f"[Train] Device: {device}")

    # dados
    vocab, loader = build_vocab_and_loader(batch_size=BATCH_SIZE)
    vocab.save("vocab.json")

    # modelo
    config = ModelConfig(vocab_size=len(vocab))
    model  = MiniLM(config).to(device)
    print(f"[Train] Parâmetros: {model.count_parameters():,}")

    # loss: ignora PAD no cálculo (ignore_index=PAD_IDX)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    # AdamW é o padrão atual para transformers
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    # scheduler: diminui o lr suavemente ao longo do treino
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)

    best_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, loader, optimizer, criterion, device)
        scheduler.step()

        # log a cada 10 épocas
        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:>3}/{EPOCHS}  |  loss: {loss:.4f}")

        # salva o melhor modelo
        if loss < best_loss:
            best_loss = loss
            torch.save({
                "epoch":        epoch,
                "model_state":  model.state_dict(),
                "config":       config,
                "loss":         best_loss,
            }, SAVE_PATH)

    print(f"\n[Train] Concluído. Melhor loss: {best_loss:.4f}")
    print(f"[Train] Modelo salvo em: {SAVE_PATH}")


if __name__ == "__main__":
    train()