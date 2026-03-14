"""
vocab.py - Vocabulary class for handling word-to-index and index-to-word mappings.

This module defines the Vocabulary class, which is used to create and manage a mapping between words and their corresponding indices. It provides methods for adding words to the vocabulary, retrieving indices for words, and retrieving words for indices.

Boas práticas aplicadas:
- Tokens especiais definidos como constantes
- Classe com responsabilidade única (só o vocabulário)
- Suporte a save/load para não precisar rebuildar sempre
- __len__ e __contains__ para uso idiomático em Python
"""

import re
import json

# - Tokens especiais -------------------
PAD_TOKEN = "<PAD>"   # padding: preenche sequências curtas
UNK_TOKEN = "<UNK>"   # unknown: token fora do vocabulário
BOS_TOKEN = "<BOS>"   # beginning of sequence
EOS_TOKEN = "<EOS>"   # end of sequence
 
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]

PAD_IDX = 0
UNK_IDX = 1
BOS_IDX = 2
EOS_IDX = 3

# - Tokenizador ----------------------
def tokenize(text: str) -> list[str]:
    """
    Quebra o texto em tokens.
    - converte para lowercase
    - separa palavras e pontuação
    Ex: "Hello, world!" → ['hello', ',', 'world', '!']
    """
    return re.findall(r"\w+|[^\w\s]", text.lower())

# Class principal ---------
class Vocabulary:
    def __init__(self):
        # token → índice
        self.token_to_idx: dict[str, int] = {}
        # índice → token (para decode)
        self.idx_to_token: dict[int, str] = {}
 
        # já insere os tokens especiais nas primeiras posições
        for token in SPECIAL_TOKENS:
            self._add(token)
 
    def _add(self, token: str) -> None:
        """Adiciona um token ao vocabulário (uso interno)."""
        if token not in self.token_to_idx:
            idx = len(self.token_to_idx)
            self.token_to_idx[token] = idx
            self.idx_to_token[idx] = token
 
    def build(self, texts: list[str]) -> None:
        """
        Constrói o vocabulário a partir de uma lista de textos.
        Adiciona BOS e EOS em cada frase para o modelo aprender
        onde sequências começam e terminam.
        """
        for text in texts:
            for token in tokenize(text):
                self._add(token)
 
    def encode(self, text: str, add_special: bool = True) -> list[int]:
        """
        Texto → lista de índices.
        add_special=True envolve a sequência com BOS e EOS.
        Ex: "hello" → [2, 5, 3]   (BOS=2, hello=5, EOS=3)
        """
        tokens = tokenize(text)
        ids = [self.token_to_idx.get(t, UNK_IDX) for t in tokens]
        if add_special:
            ids = [BOS_IDX] + ids + [EOS_IDX]
        return ids
 
    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        """
        Lista de índices → texto.
        skip_special=True remove PAD, BOS, EOS do resultado final.
        Ex: [2, 5, 3] → "hello"
        """
        tokens = [self.idx_to_token.get(i, UNK_TOKEN) for i in ids]
        if skip_special:
            tokens = [t for t in tokens if t not in SPECIAL_TOKENS]
        return " ".join(tokens)
 
    def save(self, path: str) -> None:
        """Salva o vocabulário em JSON para reusar depois."""
        with open(path, "w") as f:
            json.dump(self.token_to_idx, f, indent=2)
        print(f"[Vocab] Saved to {path}  ({len(self)} tokens)")
 
    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        """Carrega um vocabulário salvo anteriormente."""
        vocab = cls.__new__(cls)
        with open(path) as f:
            vocab.token_to_idx = json.load(f)
        vocab.idx_to_token = {v: k for k, v in vocab.token_to_idx.items()}
        print(f"[Vocab] Loaded from {path}  ({len(vocab)} tokens)")
        return vocab
 
    def __len__(self) -> int:
        return len(self.token_to_idx)
 
    def __contains__(self, token: str) -> bool:
        return token in self.token_to_idx


# - Exemplo de uso -------------
if __name__ == "__main__":
    corpus = [
        "hello how are you",
        "i am fine thank you",
        "goodbye see you later",
    ]
 
    vocab = Vocabulary()
    vocab.build(corpus)
 
    print(f"Vocab size: {len(vocab)}")
    print(f"Token→idx: {vocab.token_to_idx}")
 
    encoded = vocab.encode("hello how are you")
    print(f"\nEncoded: {encoded}")
 
    decoded = vocab.decode(encoded)
    print(f"Decoded: {decoded}")
 
    # palavra desconhecida vira UNK
    unk_test = vocab.encode("hello alien")
    print(f"\nWith UNK: {unk_test}")
    print(f"Decoded:  {vocab.decode(unk_test)}")

    