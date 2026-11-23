"""Работа 2 заочного отделения. Задание: part-time/assignments/02/README.md в репозитории курса.

Запуск: python pt02/run.py, для CI python pt02/run.py --fast.
Слияния BPE берутся из pt01/artifacts/bpe.json.
"""
import argparse
import json
import re
import time
from pathlib import Path
import importlib.util
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
torch.manual_seed(SEED)

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
BPE = HERE.parent / "pt01" / "artifacts" / "bpe.json"
LAB01 = HERE.parent / "pt01" / "run.py"
CORPUS = HERE.parent / "pt01" / "corpus.txt"

# Загрузка кода первой лабораторной:
spec = importlib.util.spec_from_file_location("lab01", LAB01)
lab01 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab01)

# Параметры архитектуры трансформера:
D_MODEL = 128
N_LAYERS = 4
N_HEADS = 4
D_FF = 512
CONTEXT = 128


# Многоголовое причинное внимание:
class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.head_dim = D_MODEL // N_HEADS

        self.qkv = nn.Linear(D_MODEL, 3 * D_MODEL)
        self.proj = nn.Linear(D_MODEL, D_MODEL)

        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(CONTEXT, CONTEXT, dtype=torch.bool))
        )

    def forward(self, x):
        batch, seq_len, _ = x.shape

        qkv = self.qkv(x).reshape(
            batch, seq_len, 3, N_HEADS, self.head_dim
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4)

        scores = q @ k.transpose(-2, -1) / (self.head_dim ** 0.5)
        scores = scores.masked_fill(
            ~self.causal_mask[:seq_len, :seq_len],
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)
        out = weights @ v

        out = out.transpose(1, 2).contiguous().reshape(
            batch, seq_len, D_MODEL
        )

        return self.proj(out)


# Блок трансформера:
class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(D_MODEL)
        self.attention = CausalSelfAttention()
        self.norm2 = nn.LayerNorm(D_MODEL)

        self.ffn = nn.Sequential(
            nn.Linear(D_MODEL, D_FF),
            nn.GELU(),
            nn.Linear(D_FF, D_MODEL)
        )

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# Декодер трансформера:
class TinyTransformer(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, D_MODEL)
        self.position_embedding = nn.Embedding(CONTEXT, D_MODEL)

        self.blocks = nn.Sequential(
            *[TransformerBlock() for _ in range(N_LAYERS)]
        )

        self.norm = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, vocab_size, bias=False)

    def forward(self, idx):
        batch, seq_len = idx.shape

        positions = torch.arange(seq_len, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)

        x = self.blocks(x)
        x = self.norm(x)

        return self.head(x)


# Формирование случайного обучающего батча:
def get_batch(data, batch_size, device):
    data = torch.as_tensor(data, dtype=torch.long)
    starts = torch.randint(
        len(data) - CONTEXT - 1,
        (batch_size,)
    )

    x = torch.stack([
        data[i:i + CONTEXT] for i in starts
    ])

    y = torch.stack([
        data[i + 1:i + CONTEXT + 1] for i in starts
    ])

    return x.to(device), y.to(device)


# Оценка потерь модели:
@torch.no_grad()
def estimate_loss(model, data, batch_size, device, windows=None):
    model.eval()
    losses = []

    if windows is None:
        for _ in range(20):
            x, y = get_batch(data, batch_size, device)
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1)
            )
            losses.append(loss.item())
    else:
        for x, y in windows:
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1)
            )
            losses.append(loss.item())

    model.train()
    return sum(losses) / len(losses)


# Генерация продолжения текста:
@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens, temperature=1.0, top_p=None):
    was_training = model.training
    model.eval()
    idx = torch.tensor([prompt_ids], dtype=torch.long)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -CONTEXT:]
        logits = model(idx_cond)[:, -1, :]

        if temperature == 0:
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature

            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(
                    logits, descending=True
                )
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = cumulative_probs - sorted_probs >= top_p
                sorted_logits[remove] = float("-inf")
                logits = torch.full_like(logits, float("-inf"))
                logits.scatter_(1, sorted_indices, sorted_logits)

            probabilities = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)

        idx = torch.cat((idx, next_token), dim=1)

    model.train(was_training)
    return idx[0].tolist()


# Декодирование BPE-токенов:
def decode(token_ids, itos):
    tokens = [itos[token_id] for token_id in token_ids]
    return "".join(tokens).replace("</w>", " ")


# Оценка трансформера на проверочной последовательности:
@torch.no_grad()
def evaluate_tiny(model, token_ids, device):
    model.eval()
    data = torch.as_tensor(token_ids, dtype=torch.long)
    nats_total = 0.0

    for start in range(0, len(data) - 1, CONTEXT):
        end = min(start + CONTEXT, len(data) - 1)
        x = data[start:end].unsqueeze(0).to(device)
        y = data[start + 1:end + 1].unsqueeze(0).to(device)

        logits = model(x)
        nats_total += F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="sum"
        ).item()

    model.train()
    return nats_total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    ap.add_argument("--bpe", type=Path, default=BPE, help="путь к файлу BPE-слияний")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)

    # Загрузка и разбиение корпуса:
    lab01.download_corpus(
        lab01.CORPUS_URL,
        CORPUS,
        "Война и мир"
    )
    text = lab01.read_corpus(CORPUS)
    words = lab01.tokenize(text)
    split = int(len(words) * 0.9)
    train_words = words[:split]
    val_words = words[split:]

    # Загрузка готовых BPE-слияний:
    with args.bpe.open("r", encoding="utf-8") as file:
        bpe_data = json.load(file)

    merges = [tuple(pair) for pair in bpe_data["merges"]]

    # Формирование словаря BPE-токенов:
    vocab = sorted({
        token
        for word in words
        for token in lab01.apply_bpe(word, merges)
    })

    stoi = {token: i for i, token in enumerate(vocab)}
    itos = {i: token for token, i in stoi.items()}

    # Кодирование обучающей последовательности:
    train_tokens = [
        stoi[token]
        for word in train_words
        for token in lab01.apply_bpe(word, merges)
    ]

    # Кодирование проверочной последовательности:
    val_tokens = [
        stoi[token]
        for word in val_words
        for token in lab01.apply_bpe(word, merges)
    ]

    # Параметры обучения:
    device = torch.device("cpu")
    steps = 200 if args.fast else 2000
    batch_size = 16 if args.fast else 32
    learning_rate = 1e-3

    # Создание модели и оптимизатора:
    model = TinyTransformer(len(vocab)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    n_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    # Подготовка фиксированных проверочных окон:
    val_data = torch.as_tensor(val_tokens, dtype=torch.long)
    val_windows = []

    for i in range(20):
        start = i * (len(val_data) - CONTEXT - 1) // 19
        x = val_data[start:start + CONTEXT].unsqueeze(0).to(device)
        y = val_data[start + 1:start + CONTEXT + 1].unsqueeze(0).to(device)
        val_windows.append((x, y))

    # Подготовка истории обучения:
    interval = 25 if args.fast else 100
    train_curve = []
    interval_losses = []

    train_loss = estimate_loss(model, train_tokens, batch_size, device)
    val_loss = estimate_loss(
        model, val_tokens, batch_size, device, val_windows
    )
    train_curve.append((0, train_loss, val_loss))

    # Обучение трансформера:
    # Подготовка контрольных генераций:
    prompt = "князь андрей"
    prompt_ids = [
        stoi[token]
        for word in lab01.tokenize(prompt)
        for token in lab01.apply_bpe(word, merges)
    ]
    sample_steps = [0, 50, 100, steps] if args.fast else [0, 100, 500, steps]
    samples = []

    # Генерация начального примера:
    samples.append({
        "step": 0,
        "text": decode(
            generate(model, prompt_ids, 60, temperature=0.8),
            itos
        )
    })

    model.train()

    # Начало измерения времени обучения:
    train_start = time.perf_counter()

    for step in range(1, steps + 1):
        x, y = get_batch(train_tokens, batch_size, device)

        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Генерация примеров на контрольных этапах:
        if step in sample_steps:
            samples.append({
                "step": step,
                "text": decode(
                    generate(model, prompt_ids, 60, temperature=0.8),
                    itos
                )
            })

        interval_losses.append(loss.item())

        if step % interval == 0 or step == steps:
            train_loss = sum(interval_losses) / len(interval_losses)
            val_loss = estimate_loss(
                model, val_tokens, batch_size, device, val_windows
            )

            train_curve.append((step, train_loss, val_loss))
            interval_losses = []

    # Расчет времени обучения:
    train_minutes = (time.perf_counter() - train_start) / 60

    # Итоговая генерация в четырех режимах:
    generation_modes = [
        ("greedy", 0, None),
        ("t0.7", 0.7, None),
        ("t1.5", 1.5, None),
        ("top_p0.9", 1.0, 0.9)
    ]

    generation_runs = []

    for name, temperature, top_p in generation_modes:
        generated_ids = generate(
            model,
            prompt_ids,
            40 if args.fast else 80,
            temperature=temperature,
            top_p=top_p
        )

        new_ids = generated_ids[len(prompt_ids):]
        loop_start = None

        if name == "greedy":
            for i in range(len(new_ids) - 3):
                sequence = new_ids[i:i + 4]
                if any(
                        new_ids[j:j + 4] == sequence
                        for j in range(i)
                ):
                    loop_start = i
                    break

        generation_runs.append({
            "name": name,
            "temperature": temperature,
            "top_p": top_p,
            "text": decode(new_ids, itos),
            "ids": new_ids,
            "n_tokens": len(new_ids),
            "loop_start": loop_start
        })

    # Сохранение итоговой генерации:
    with (ARTIFACTS / "generation.json").open(
            "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                "model": "tiny",
                "prompt": prompt,
                "max_new_tokens": 40 if args.fast else 80,
                "runs": generation_runs
            },
            file,
            ensure_ascii=False,
            indent=2
        )



    # Сохранение примеров генерации:
    with (ARTIFACTS / "samples.json").open(
            "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                "prompt": prompt,
                "temperature": 0.8,
                "samples": samples
            },
            file,
            ensure_ascii=False,
            indent=2
        )

    # Сохранение кривой обучения:
    with (ARTIFACTS / "train_curve.csv").open(
            "w", encoding="utf-8"
    ) as file:
        file.write("step,train_loss,val_loss\n")
        for step, train_loss, val_loss in train_curve:
            file.write(f"{step},{train_loss},{val_loss}\n")

    # Подготовка проверочной выборки для итоговой оценки:
    eval_word_count = 300 if args.fast else 2000
    eval_words = val_words[:eval_word_count]
    eval_tokens = [
        stoi[token]
        for word in eval_words
        for token in lab01.apply_bpe(word, merges)
    ]

    # Оценка биграммной модели:
    bigram_model = lab01.BigramModel(alpha=0.01)
    bigram_model.fit(train_words)

    bigram_nats_total = -bigram_model.logprob(eval_words)
    bigram_nats_per_word = bigram_nats_total / eval_word_count

    # Оценка трансформера:
    tiny_nats_total = evaluate_tiny(model, eval_tokens, device)
    tiny_nats_per_word = tiny_nats_total / eval_word_count

    # Сохранение результатов сравнения:
    with (ARTIFACTS / "eval.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                "words": eval_word_count,
                "bigram": {
                    "tokens": eval_word_count,
                    "nats_total": bigram_nats_total,
                    "nats_per_word": bigram_nats_per_word,
                    "ppl_per_word": float(torch.exp(
                        torch.tensor(bigram_nats_per_word)
                    )),
                    "alpha": 0.01
                },
                "tiny": {
                    "tokens": len(eval_tokens),
                    "nats_total": tiny_nats_total,
                    "nats_per_word": tiny_nats_per_word,
                    "ppl_per_word": float(torch.exp(
                        torch.tensor(tiny_nats_per_word)
                    ))
                }
            },
            file,
            ensure_ascii=False,
            indent=2
        )

    # Сохранение конфигурации модели:
    with (ARTIFACTS / "tiny_config.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                "vocab_size": len(vocab),
                "d_model": D_MODEL,
                "n_layers": N_LAYERS,
                "n_heads": N_HEADS,
                "d_ff": D_FF,
                "context": CONTEXT,
                "n_params": n_params,
                "steps": steps,
                "batch": batch_size,
                "lr": learning_rate,
                "seed": SEED,
                "train_tokens": len(train_tokens),
                "val_tokens": len(val_tokens),
                "bpe_merges": len(merges),
                "train_minutes": train_minutes,
                "device": str(device)
            },
            file,
            ensure_ascii=False,
            indent=2
        )

if __name__ == "__main__":
    main()
