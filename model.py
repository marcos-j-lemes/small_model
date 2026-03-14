"""
model.py — Mini Transformer Language Model

Arquitetura:
  token_ids
      ↓  Embedding
      ↓  + Positional Encoding
      ↓  TransformerEncoder (N camadas)
      ↓  Linear (projeção para vocab_size)
      ↓  softmax → probabilidade de cada token

Boas práticas aplicadas:
- Herdar de nn.Module
- forward() limpo e legível
- Separar PositionalEncoding em módulo próprio
- Hyperparâmetros agrupados em dataclass
- Causal mask para o modelo não "ver o futuro"
"""

import math
import torch
import torch.nn as nn
from dataclasses import dataclass


# ── Hyperparâmetros ───────────────────────────────────────────────────────────
@dataclass
class ModelConfig:
    vocab_size:  int   = 100    # tamanho do vocabulário (atualizado depois)
    embed_dim:   int   = 64     # dimensão dos embeddings
    num_heads:   int   = 4      # cabeças de atenção
    num_layers:  int   = 2      # camadas do transformer
    ff_dim:      int   = 128    # dimensão da camada feed-forward interna
    max_seq_len: int   = 64     # comprimento máximo de sequência
    dropout:     float = 0.1    # dropout para regularização


# ── Positional Encoding ───────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    """
    Adiciona informação de posição ao embedding.
    Usa seno/cosseno como vimos no Tópico 3.
    Registrado como buffer: faz parte do modelo mas não é treinável.
    """

    def __init__(self, embed_dim: int, max_seq_len: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # matriz de encoding: (max_seq_len, embed_dim)
        pe = torch.zeros(max_seq_len, embed_dim)
        pos = torch.arange(0, max_seq_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, embed_dim, 2).float()
            * -(math.log(10000.0) / embed_dim)
        )

        pe[:, 0::2] = torch.sin(pos * div)   # dimensões pares → seno
        pe[:, 1::2] = torch.cos(pos * div)   # dimensões ímpares → cosseno

        # shape: (1, max_seq_len, embed_dim) para broadcast no batch
        pe = pe.unsqueeze(0)

        # buffer: salvo no state_dict mas não atualizado pelo optimizer
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len, embed_dim)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# ── Modelo Principal ──────────────────────────────────────────────────────────
class MiniLM(nn.Module):
    """
    Mini Language Model baseado em Transformer Encoder.

    Por que Encoder e não Decoder?
    Para este exercício, usamos encoder com causal mask —
    isso simula o comportamento autoregressivo do decoder
    sem a complexidade do encoder-decoder completo.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # 1. Embedding: token_id → vetor de embed_dim dimensões
        self.embedding = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.embed_dim,
            padding_idx=0,   # PAD_IDX=0 não contribui para gradiente
        )

        # 2. Positional Encoding
        self.pos_encoding = PositionalEncoding(
            embed_dim=config.embed_dim,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
        )

        # 3. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embed_dim,
            nhead=config.num_heads,
            dim_feedforward=config.ff_dim,
            dropout=config.dropout,
            batch_first=True,    # (batch, seq, dim) em vez de (seq, batch, dim)
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=config.num_layers,
        )

        # 4. Projeção final: embed_dim → vocab_size
        # cada posição vira um vetor de probabilidades sobre o vocabulário
        self.output_proj = nn.Linear(config.embed_dim, config.vocab_size)

        # inicialização dos pesos (boa prática)
        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier uniform é o padrão para transformers."""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Gera máscara causal (triangular superior).
        Impede que o token na posição i veja tokens em posições > i.

        Ex para seq_len=3:
        [[False, True,  True ],
         [False, False, True ],
         [False, False, False]]

        True = ignorar esse token (não pode ver o futuro)
        """
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device),
            diagonal=1
        ).bool()
        return mask

    def forward(
        self,
        x: torch.Tensor,                        # (batch, seq_len)
        pad_mask: torch.Tensor | None = None,   # (batch, seq_len)
    ) -> torch.Tensor:
        """
        x        → token ids
        pad_mask → True onde é token real, False onde é PAD
        retorna logits: (batch, seq_len, vocab_size)
        """
        seq_len = x.size(1)

        # 1. Embedding + scale (padrão em transformers: multiplica por √d)
        emb = self.embedding(x) * math.sqrt(self.config.embed_dim)

        # 2. Positional Encoding
        emb = self.pos_encoding(emb)

        # 3. Causal mask: modelo não vê tokens futuros
        causal_mask = self._causal_mask(seq_len, x.device)

        # 4. Transformer
        # key_padding_mask espera True onde DEVE IGNORAR (inverso da nossa mask)
        key_pad = (~pad_mask) if pad_mask is not None else None
        out = self.transformer(
            emb,
            mask=causal_mask,
            src_key_padding_mask=key_pad,
        )

        # 5. Projeção para vocab
        logits = self.output_proj(out)   # (batch, seq_len, vocab_size)
        return logits

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Teste rápido (rode: python model.py) ─────────────────────────────────────
if __name__ == "__main__":
    config = ModelConfig(vocab_size=80)
    model  = MiniLM(config)

    print(f"Parâmetros treináveis: {model.count_parameters():,}")

    # batch fake: 2 sequências de 5 tokens
    x    = torch.randint(4, 80, (2, 5))
    mask = torch.ones(2, 5).bool()

    logits = model(x, mask)
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {logits.shape}")
    # esperado: (2, 5, 80) → para cada token, prob de cada palavra do vocab