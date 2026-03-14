# Mini Language Model — Diálogos em Inglês

Modelo Transformer pequeno treinado com diálogos simples (cumprimentos, despedidas).

## Estrutura

```
mini_lm/
├── vocab.py      # Vocabulário: token ↔ índice
├── dataset.py    # Corpus + Dataset + DataLoader
├── model.py      # Transformer (Embedding + PE + Encoder + Linear)
├── train.py      # Loop de treino
└── chat.py       # Interface de conversa
```

## Instalação

```bash
pip install torch
```

## Como usar

### 1. Treinar o modelo
```bash
python train.py
```
Isso gera dois arquivos:
- `model.pt`  — pesos do modelo
- `vocab.json` — vocabulário

### 2. Conversar com o modelo
```bash
python chat.py
```

### Comandos no chat
- Digite qualquer frase em inglês
- `verbose` — ativa/desativa a visualização da pipeline completa
- `quit`    — encerra

## Exemplo de saída com verbose ON

```
Você: verbose
[Pipeline visual: ON]

Você: hello how are you

=======================================================
  INPUT: "hello how are you"
=======================================================

[1] TOKENIZAÇÃO
    "hello how are you"  →  ['hello', 'how', 'are', 'you']

[2] ENCODING  (token → índice no vocabulário)
    '<BOS>'          →  2
    'hello'          →  4
    'how'            →  5
    'are'            →  6
    'you'            →  7
    '<EOS>'          →  3

[3] GERAÇÃO  (modelo prevê próximo token)
    step 1: top-3 → 'i' (34.21%), 'fine' (22.10%), 'doing' (15.33%)
           escolhido → 'i' (id=12)
    step 2: top-3 → 'am' (45.20%), 'feel' (18.44%), 'think' (12.01%)
           escolhido → 'am' (id=15)
    ...

[4] DECODING  (índice → token → texto)
    12  →  'i'
    15  →  'am'
    ...

[5] RESPOSTA FINAL
    "i am fine thank you"
=======================================================
```

## Hiperparâmetros (model.py — ModelConfig)

| Parâmetro   | Valor | Descrição                        |
|-------------|-------|----------------------------------|
| embed_dim   | 64    | dimensão dos embeddings          |
| num_heads   | 4     | cabeças de atenção               |
| num_layers  | 2     | camadas do transformer           |
| ff_dim      | 128   | dimensão feed-forward interna    |
| dropout     | 0.1   | regularização                    |

## Hiperparâmetros de treino (train.py)

| Parâmetro  | Valor | Descrição                        |
|------------|-------|----------------------------------|
| epochs     | 150   | épocas de treino                 |
| batch_size | 16    | amostras por batch               |
| lr         | 3e-3  | learning rate inicial            |
| grad_clip  | 1.0   | clipping de gradiente            |