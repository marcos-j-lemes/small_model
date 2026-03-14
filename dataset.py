"""
dataset.py — Dataset + DataLoader + corpus de diálogos

Boas práticas aplicadas:
- Herdar de torch.utils.data.Dataset (padrão PyTorch)
- Separar corpus dos dados de treino
- collate_fn customizado para padding dinâmico por batch
- Modelo treinado como "language model": dado X, prever X shiftado
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from vocab import Vocabulary, PAD_IDX


# ── Corpus de diálogos simples ────────────────────────────────────────────────
# Cada string é uma frase completa de treino.
# Quanto mais variado e repetitivo, melhor o modelo aprende padrões.

CORPUS = [
    # greetings
    "hello",
    "hi there",
    "hey",
    "hello how are you",
    "hi how are you doing",
    "hey how is it going",
    "good morning",
    "good afternoon",
    "good evening",
    "good night",

    # responses to greetings
    "i am fine thank you",
    "i am doing well",
    "i am great thanks",
    "pretty good thanks",
    "not bad thank you",
    "i am okay",
    "doing well thank you for asking",

    # asking back
    "how about you",
    "and you",
    "what about you",
    "how are you doing",

    # farewells
    "goodbye",
    "bye",
    "bye bye",
    "see you later",
    "see you soon",
    "talk to you later",
    "take care",
    "have a good day",
    "have a nice day",
    "farewell",
    "until next time",
    "catch you later",

    # small talk
    "nice to meet you",
    "it is nice to meet you too",
    "what is your name",
    "my name is max",
    "how old are you",
    "i am doing fine",
    "the weather is nice today",
    "i hope you have a great day",
    "thanks for talking with me",
    "you are welcome",
    "no problem",
    "sure thing",
    "of course",
    "absolutely",
    "sounds good",
    "that sounds great",
    "i agree",
    "i understand",
    "i see",
    "okay",
    "alright",
    "great",
    "wonderful",
    "excellent",
    "perfect",
]


# ── Dataset ───────────────────────────────────────────────────────────────────
class DialogDataset(Dataset):
    """
    Language Modeling dataset.

    Para cada frase, criamos um par (input, target):
      input:  [BOS, w1, w2, w3]
      target: [w1,  w2, w3, EOS]

    O modelo aprende: dado o token atual, prever o próximo.
    Isso é chamado de "next token prediction" — exatamente
    como GPT é treinado.
    """

    def __init__(self, corpus: list[str], vocab: Vocabulary):
        self.vocab = vocab
        self.samples: list[tuple[torch.Tensor, torch.Tensor]] = []

        for text in corpus:
            ids = vocab.encode(text, add_special=True)
            # precisa de pelo menos 2 tokens para fazer um par
            if len(ids) < 2:
                continue
            x = torch.tensor(ids[:-1], dtype=torch.long)  # input
            y = torch.tensor(ids[1:],  dtype=torch.long)  # target (shifted)
            self.samples.append((x, y))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


# ── collate_fn ────────────────────────────────────────────────────────────────
def collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor]]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Agrupa samples em batch, aplicando padding dinâmico.
    Retorna também a attention mask para ignorar os PADs.

    batch_first=True  →  shape: (batch_size, seq_len)
    """
    xs, ys = zip(*batch)

    # padding até o maior da sequência do batch
    xs_padded = pad_sequence(xs, batch_first=True, padding_value=PAD_IDX)
    ys_padded = pad_sequence(ys, batch_first=True, padding_value=PAD_IDX)

    # mask: 1 onde é token real, 0 onde é PAD
    mask = (xs_padded != PAD_IDX)

    return xs_padded, ys_padded, mask


# ── Factory function ──────────────────────────────────────────────────────────
def build_vocab_and_loader(
    batch_size: int = 16,
) -> tuple[Vocabulary, DataLoader]:
    """
    Constrói vocabulário e dataloader prontos para treino.
    Retorna os dois para uso em train.py.
    """
    vocab = Vocabulary()
    vocab.build(CORPUS)

    dataset = DialogDataset(CORPUS, vocab)
    loader  = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,           # embaralha a cada época
        collate_fn=collate_fn,
    )

    print(f"[Dataset] {len(dataset)} samples  |  vocab size: {len(vocab)}")
    return vocab, loader


# ── Teste rápido (rode: python dataset.py) ───────────────────────────────────
if __name__ == "__main__":
    vocab, loader = build_vocab_and_loader(batch_size=4)

    print(f"\nVocab tokens: {list(vocab.token_to_idx.keys())[:20]} ...")

    for xs, ys, mask in loader:
        print(f"\nBatch shape  — xs: {xs.shape}  ys: {ys.shape}")
        print(f"xs[0]: {xs[0].tolist()}")
        print(f"ys[0]: {ys[0].tolist()}")
        print(f"mask[0]: {mask[0].tolist()}")
        print(f"Decoded xs[0]: {vocab.decode(xs[0].tolist())}")
        break
    
