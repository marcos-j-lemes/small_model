"""
chat.py — Interface de conversa + visualização da pipeline

Aqui você verá TODO o processo:
  texto digitado
      ↓  tokenização
      ↓  encoding (token → id)
      ↓  embedding + positional encoding (dentro do modelo)
      ↓  transformer
      ↓  decoding (id → token)
      ↓  texto de resposta

Boas práticas aplicadas:
- Carregar modelo em modo eval()
- Temperature sampling (controla criatividade)
- Top-k sampling (evita tokens improváveis)
- Mostrar a pipeline passo a passo para fins didáticos
"""

import torch
import torch.nn.functional as F

from vocab import Vocabulary, BOS_IDX, EOS_IDX, PAD_IDX, tokenize
from model import MiniLM, ModelConfig

# ── Causal mask para o transformer ───────────────────────────────────────────
torch.serialization.add_safe_globals([ModelConfig])

# ── Carregar modelo salvo ─────────────────────────────────────────────────────
def load_model(
    model_path: str = "model.pt",
    vocab_path:  str = "vocab.json",
) -> tuple[MiniLM, Vocabulary, torch.device]:

    device = torch.device("cpu")   # inferência sempre funciona em CPU

    vocab      = Vocabulary.load(vocab_path)
    checkpoint = torch.load(model_path, map_location=device)

    config = checkpoint["config"]
    model  = MiniLM(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()   # desliga dropout, batchnorm etc.

    print(f"[Chat] Modelo carregado  (epoch {checkpoint['epoch']}, "
          f"loss {checkpoint['loss']:.4f})")
    return model, vocab, device


# ── Geração de texto ──────────────────────────────────────────────────────────
@torch.no_grad()   # não precisa calcular gradiente na inferência
def generate(
    model:       MiniLM,
    vocab:       Vocabulary,
    prompt:      str,
    max_new:     int   = 10,    # máximo de tokens novos a gerar
    temperature: float = 0.8,   # 1.0 = neutro | <1 = mais determinístico
    top_k:       int   = 10,    # considera só os k tokens mais prováveis
    device:      torch.device = torch.device("cpu"),
    verbose:     bool  = False, # mostra a pipeline passo a passo
) -> str:

    # ── PASSO 1: Tokenização ─────────────────────────────────────
    raw_tokens = tokenize(prompt)
    if verbose:
        print(f"\n{'='*55}")
        print(f"  INPUT: \"{prompt}\"")
        print(f"{'='*55}")
        print(f"\n[1] TOKENIZAÇÃO")
        print(f"    \"{prompt}\"  →  {raw_tokens}")

    # ── PASSO 2: Encoding (token → id) ───────────────────────────
    ids = vocab.encode(prompt, add_special=True)
    if verbose:
        print(f"\n[2] ENCODING  (token → índice no vocabulário)")
        pairs = list(zip([vocab.idx_to_token[i] for i in ids], ids))
        for token, idx in pairs:
            print(f"    '{token:15s}'  →  {idx}")

    # ── PASSO 3: Geração token a token ───────────────────────────
    generated_ids   = []
    generated_tokens = []

    input_ids = torch.tensor([ids], dtype=torch.long, device=device)

    if verbose:
        print(f"\n[3] GERAÇÃO  (modelo prevê próximo token)")

    for step in range(max_new):
        mask   = (input_ids != PAD_IDX)
        logits = model(input_ids, mask)        # (1, seq_len, vocab_size)

        # pega só o último token para prever o próximo
        next_logits = logits[0, -1, :]         # (vocab_size,)

        # temperature: divide os logits para controlar a "certeza"
        next_logits = next_logits / temperature

        # top-k: zera todos exceto os k maiores
        if top_k > 0:
            values, _ = torch.topk(next_logits, top_k)
            threshold  = values[-1]
            next_logits[next_logits < threshold] = float("-inf")

        # softmax → probabilidades
        probs    = F.softmax(next_logits, dim=-1)

        # sample: escolhe o próximo token de acordo com as probabilidades
        next_id  = torch.multinomial(probs, num_samples=1).item()
        next_tok = vocab.idx_to_token.get(next_id, "<UNK>")

        if verbose:
            # mostra top-3 candidatos
            top3_probs, top3_ids = torch.topk(probs, 3)
            candidates = [
                f"'{vocab.idx_to_token.get(i.item(), '?')}' ({p.item():.2%})"
                for i, p in zip(top3_ids, top3_probs)
            ]
            print(f"    step {step+1}: top-3 → {', '.join(candidates)}")
            print(f"           escolhido → '{next_tok}' (id={next_id})")

        # para se chegou no EOS
        if next_id == EOS_IDX:
            if verbose:
                print(f"           [EOS encontrado — fim da geração]")
            break

        generated_ids.append(next_id)
        generated_tokens.append(next_tok)

        # adiciona o token gerado ao input para o próximo passo
        next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
        input_ids   = torch.cat([input_ids, next_tensor], dim=1)

    # ── PASSO 4: Decoding (id → texto) ───────────────────────────
    response = " ".join(generated_tokens)

    if verbose:
        print(f"\n[4] DECODING  (índice → token → texto)")
        for tok, idx in zip(generated_tokens, generated_ids):
            print(f"    {idx}  →  '{tok}'")
        print(f"\n[5] RESPOSTA FINAL")
        print(f"    \"{response}\"")
        print(f"{'='*55}\n")

    return response


# ── Interface de chat ─────────────────────────────────────────────────────────
def chat():
    model, vocab, device = load_model()

    print("\n" + "="*55)
    print("  Mini Language Model — Diálogos em Inglês")
    print("  Digite 'quit' para sair")
    print("  Digite 'verbose' para ver a pipeline completa")
    print("="*55 + "\n")

    verbose = False

    while True:
        try:
            user_input = input("Você: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAté logo!")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print("Goodbye!")
            break

        if user_input.lower() == "verbose":
            verbose = not verbose
            print(f"[Pipeline visual: {'ON' if verbose else 'OFF'}]\n")
            continue

        response = generate(
            model, vocab, user_input,
            max_new=12,
            temperature=0.8,
            top_k=10,
            device=device,
            verbose=verbose,
        )

        if not verbose:
            print(f"Model: {response}\n")


if __name__ == "__main__":
    chat()