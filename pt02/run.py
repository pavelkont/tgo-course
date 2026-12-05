"""Работа 2 заочного отделения. Задание: part-time/assignments/02/README.md в репозитории курса.

Запуск: python pt02/run.py, для CI python pt02/run.py --fast.
Слияния BPE берутся из pt01/artifacts/bpe.json.
"""
import argparse
import json
import time
from pathlib import Path
import importlib.util
import torch
import torch.nn as nn
import torch.nn.functional as F
import csv
import random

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
    def __init__(self, d_model, n_heads, context):
        super().__init__()
        self.head_dim = d_model // n_heads
        self.n_heads = n_heads
        self.d_model = d_model

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(context, context, dtype=torch.bool))
        )

    def forward(self, x):
        batch, seq_len, _ = x.shape

        qkv = self.qkv(x).reshape(
            batch, seq_len, 3, self.n_heads, self.head_dim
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
            batch, seq_len, self.d_model
        )

        return self.proj(out)


# Блок трансформера:
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, context):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(
            d_model, n_heads, context
        )
        self.norm2 = nn.LayerNorm(d_model)

        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


# Декодер трансформера:
class TinyTransformer(nn.Module):
    def __init__(
            self,
            vocab_size,
            d_model=D_MODEL,
            n_layers=N_LAYERS,
            n_heads=N_HEADS,
            d_ff=None,
            context=CONTEXT
    ):
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError("d_model должен делиться на n_heads")

        if d_ff is None:
            d_ff = 4 * d_model

        self.context = context

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(context, d_model)

        self.blocks = nn.Sequential(
            *[
                TransformerBlock(d_model, n_heads, d_ff, context)
                for _ in range(n_layers)
            ]
        )

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        batch, seq_len = idx.shape

        positions = torch.arange(seq_len, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)

        x = self.blocks(x)
        x = self.norm(x)

        return self.head(x)


# Формирование случайного обучающего батча:
def get_batch(data, batch_size, device, generator=None):
    data = torch.as_tensor(data, dtype=torch.long)

    starts = torch.randint(
        len(data) - CONTEXT - 1,
        (batch_size,),
        generator=generator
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


# Обучение BPE на исходном коде Python:
def train_python_bpe(files, n_merges=1500):
    from collections import Counter

    # Подсчет частот одинаковых строк во всех файлах:
    # newline="" сохраняет исходные окончания строк.
    line_counts = Counter()

    for path in files:
        with path.open("r", encoding="utf-8", newline="") as file:
            line_counts.update(file.readlines())

    # Представление каждой строки последовательностью символов:
    # Частота строки учитывается при подсчете пар.
    sequences = {
        tuple(line): count
        for line, count in line_counts.items()
    }

    merges = []

    for step in range(n_merges):
        pair_counts = Counter()

        # Подсчет частот соседних пар:
        for tokens, frequency in sequences.items():
            for i in range(len(tokens) - 1):
                pair_counts[(tokens[i], tokens[i + 1])] += frequency

        if not pair_counts:
            break

        # Выбор наиболее частой пары:
        best_pair = max(
            pair_counts,
            key=lambda pair: (pair_counts[pair], pair)
        )

        merges.append(best_pair)
        merged_token = best_pair[0] + best_pair[1]

        # Объединение выбранной пары во всех строках:
        new_sequences = Counter()

        for tokens, frequency in sequences.items():
            result = []
            i = 0

            while i < len(tokens):
                if (
                        i < len(tokens) - 1
                        and (tokens[i], tokens[i + 1]) == best_pair
                ):
                    result.append(merged_token)
                    i += 2
                else:
                    result.append(tokens[i])
                    i += 1

            new_sequences[tuple(result)] += frequency

        sequences = dict(new_sequences)

        if (step + 1) % 100 == 0:
            print(f"Python BPE: {step + 1}/{n_merges} merges")

    return merges


# Применение обученного Python-BPE:
def apply_python_bpe(text, merges):
    result = []

    # Обработка строк независимо друг от друга:
    for line in text.splitlines(keepends=True):
        tokens = list(line)

        # Последовательное применение слияний:
        for left, right in merges:
            merged = left + right
            new_tokens = []
            i = 0

            while i < len(tokens):
                if (
                        i < len(tokens) - 1
                        and tokens[i] == left
                        and tokens[i + 1] == right
                ):
                    new_tokens.append(merged)
                    i += 2
                else:
                    new_tokens.append(tokens[i])
                    i += 1

            tokens = new_tokens

        result.extend(tokens)

    return result


# Подсчет статистики Python-BPE:
def analyze_python_bpe(files, merges):
    from collections import Counter

    token_counts = Counter()
    total_chars = 0
    total_tokens = 0

    # Подсчет токенов по всем файлам:
    for path in files:
        with path.open("r", encoding="utf-8", newline="") as file:
            original = file.read()

        tokens = apply_python_bpe(original, merges)

        token_counts.update(tokens)
        total_chars += len(original)
        total_tokens += len(tokens)

    # Подсчет частоты отдельных категорий:
    categories = Counter()

    for token, count in token_counts.items():
        if token.isspace():
            category = "whitespace"
        elif token.isidentifier():
            category = "identifier"
        elif token.isdigit():
            category = "digits"
        elif all(char in "()[]{}" for char in token):
            category = "brackets"
        elif all(not char.isalnum() and not char.isspace() for char in token):
            category = "punctuation"
        else:
            category = "mixed"

        categories[category] += count

    print(f"Characters: {total_chars}")
    print(f"Tokens: {total_tokens}")
    print(f"Characters per token: {total_chars / total_tokens:.2f}")
    print(f"Compression: {total_chars / total_tokens:.2f}x")

    print("\nToken categories:")
    for category, count in categories.most_common():
        print(f"{category}: {count}")

    print("\nMost frequent tokens:")
    for token, count in token_counts.most_common(40):
        print(f"{repr(token):40} {count}")

    return token_counts, categories


# Подготовка и проверка Python-BPE:
def prepare_python_bpe():
    python_corpus = ARTIFACTS / "python_corpus"
    output_path = ARTIFACTS / "python_bpe.json"

    # Поиск исходных файлов Python:
    files = sorted(python_corpus.rglob("*.py"))

    if not files:
        raise FileNotFoundError(
            f"Python-корпус не найден: {python_corpus}"
        )

    print(f"Python files: {len(files)}")

    # Обучение нового BPE:
    merges = train_python_bpe(files, n_merges=1500)

    # Анализ полученного токенизатора:
    analyze_python_bpe(files, merges)

    # Проверка точного восстановления исходных файлов:
    for path in files:
        with path.open("r", encoding="utf-8", newline="") as file:
            original = file.read()

        tokens = apply_python_bpe(original, merges)
        restored = "".join(tokens)

        if restored != original:
            raise ValueError(
                f"Ошибка восстановления исходного файла: {path}"
            )

    # Сохранение нового BPE:
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "corpus": "Django",
                "files": len(files),
                "merges": merges,
                "n_merges": len(merges)
            },
            file,
            ensure_ascii=False,
            indent=2
        )

    print(f"Python BPE merges: {len(merges)}")
    print("Round-trip check: passed")
    print(f"Saved: {output_path}")

    return merges


# Токенизация Python-файлов с кэшированием строк:
def tokenize_python_files(files, merges):
    from collections import Counter

    line_cache = {}
    file_tokens = []

    # Обработка файлов:
    for path in files:
        with path.open("r", encoding="utf-8", newline="") as file:
            lines = file.readlines()

        tokens = []

        # Повторно используемые строки берем из кэша:
        for line in lines:
            if line not in line_cache:
                line_cache[line] = apply_python_bpe(line, merges)

            tokens.extend(line_cache[line])

        file_tokens.append(tokens)

    return file_tokens


# Формирование батча из отдельных Python-файлов:
def get_python_batch(sequences, batch_size, device, generator=None):
    # Выбор файлов пропорционально числу доступных окон:
    weights = torch.tensor([
        len(sequence) - CONTEXT - 1
        for sequence in sequences
    ], dtype=torch.float)

    file_indices = torch.multinomial(
        weights,
        batch_size,
        replacement=True,
        generator=generator
    )

    x_batch = []
    y_batch = []

    # Выбор случайных окон внутри файлов:
    for file_index in file_indices:
        data = sequences[file_index]
        start = torch.randint(
            len(data) - CONTEXT - 1,
            (1,),
            generator=generator
        ).item()

        x_batch.append(data[start:start + CONTEXT])
        y_batch.append(data[start + 1:start + CONTEXT + 1])

    return (
        torch.stack(x_batch).to(device),
        torch.stack(y_batch).to(device)
    )


# Оценка потерь на Python-файлах:
@torch.no_grad()
def estimate_python_loss(model, sequences, device, windows):
    model.eval()
    losses = []

    # Оценка на фиксированных проверочных окнах:
    for x, y in windows:
        logits = model(x.to(device))
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.to(device).reshape(-1)
        )
        losses.append(loss.item())

    model.train()
    return sum(losses) / len(losses)


# Эксперимент на исходниках Python:
def run_python_experiment(fast=False):
    from collections import Counter

    python_corpus = ARTIFACTS / "python_corpus"
    output_dir = ARTIFACTS / "python"
    bpe_path = ARTIFACTS / "python_bpe.json"

    output_dir.mkdir(exist_ok=True)

    # Поиск и перемешивание исходных файлов:
    files = sorted(python_corpus.rglob("*.py"))

    random.Random(SEED).shuffle(files)

    if not files:
        raise FileNotFoundError(
            f"Python-корпус не найден: {python_corpus}"
        )

    # Разбиение по файлам:
    split = int(len(files) * 0.9)
    train_files = files[:split]
    val_files = files[split:]

    print(f"Python files: {len(files)}")
    print(f"Train files: {len(train_files)}")
    print(f"Validation files: {len(val_files)}")

    # Загрузка ранее обученного BPE:
    with bpe_path.open("r", encoding="utf-8") as file:
        bpe_data = json.load(file)

    merges = [tuple(pair) for pair in bpe_data["merges"]]
    print(f"Python BPE merges: {len(merges)}")

    # Токенизация файлов:
    train_sequences = tokenize_python_files(train_files, merges)
    val_sequences = tokenize_python_files(val_files, merges)

    # Формирование словаря:
    vocab = sorted({
        token
        for sequence in train_sequences + val_sequences
        for token in sequence
    })

    stoi = {token: i for i, token in enumerate(vocab)}
    itos = {i: token for token, i in stoi.items()}

    train_sequences = [
        torch.tensor([stoi[token] for token in sequence], dtype=torch.long)
        for sequence in train_sequences
    ]

    val_sequences = [
        torch.tensor([stoi[token] for token in sequence], dtype=torch.long)
        for sequence in val_sequences
    ]

    # Удаление слишком коротких последовательностей:
    train_sequences = [
        sequence for sequence in train_sequences
        if len(sequence) > CONTEXT + 1
    ]
    val_sequences = [
        sequence for sequence in val_sequences
        if len(sequence) > CONTEXT + 1
    ]

    if not train_sequences or not val_sequences:
        raise ValueError("Недостаточно данных для обучения или проверки")

    train_token_count = sum(len(sequence) for sequence in train_sequences)
    val_token_count = sum(len(sequence) for sequence in val_sequences)

    print(f"Vocabulary size: {len(vocab)}")
    print(f"Train tokens: {train_token_count:,}")
    print(f"Validation tokens: {val_token_count:,}")

    # Параметры обучения:
    device = torch.device("cpu")
    steps = 200 if fast else 2000
    batch_size = 16 if fast else 32
    learning_rate = 1e-3

    # Создание модели:
    torch.manual_seed(SEED)
    model = TinyTransformer(len(vocab)).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate
    )

    n_params = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Parameters: {n_params:,}")

    # Подготовка фиксированных проверочных окон:
    val_windows = []
    for sequence in val_sequences:
        for start in range(0, len(sequence) - CONTEXT, CONTEXT):
            x = sequence[start:start + CONTEXT].unsqueeze(0)
            y = sequence[start + 1:start + CONTEXT + 1].unsqueeze(0)
            val_windows.append((x, y))

    # Ограничение числа проверочных окон:
    if len(val_windows) > 100:
        indices = torch.linspace(
            0, len(val_windows) - 1, 100
        ).long()
        val_windows = [val_windows[i] for i in indices]

    # Начальная оценка:
    train_curve = []
    train_generator = torch.Generator().manual_seed(SEED + 100)

    val_loss = estimate_python_loss(
        model, val_sequences, device, val_windows
    )

    train_curve.append({
        "step": 0,
        "val_loss": val_loss
    })

    print(f"Initial val_loss: {val_loss:.4f}")

    # Обучение трансформера:
    interval = 25 if fast else 100
    batch_generator = torch.Generator().manual_seed(SEED + 200)
    interval_losses = []

    model.train()
    train_start = time.perf_counter()

    for step in range(1, steps + 1):
        x, y = get_python_batch(
            train_sequences,
            batch_size,
            device,
            generator=batch_generator
        )

        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1)
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        interval_losses.append(loss.item())

        if step % interval == 0 or step == steps:
            val_loss = estimate_python_loss(
                model, val_sequences, device, val_windows
            )

            train_loss = sum(interval_losses) / len(interval_losses)
            interval_losses = []

            train_curve.append({
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_loss
            })

            print(
                f"step={step}, "
                f"train_loss={train_loss:.4f}, "
                f"val_loss={val_loss:.4f}"
            )

    train_minutes = (time.perf_counter() - train_start) / 60
    print(f"Training time: {train_minutes:.2f} minutes")

    # Подготовка затравки для генерации:
    with train_files[0].open(
            "r", encoding="utf-8", newline=""
    ) as file:
        prompt = file.read(500)

    prompt_tokens = apply_python_bpe(prompt, merges)
    prompt_ids = [stoi[token] for token in prompt_tokens]

    # Ограничение длины начального текста:
    if len(prompt_ids) > CONTEXT:
        prompt_ids = prompt_ids[-CONTEXT:]

    # Генерация продолжения:
    generated_ids = generate(
        model,
        prompt_ids,
        100 if fast else 300,
        temperature=0.8
    )

    generated_text = "".join(
        itos[token_id]
        for token_id in generated_ids[len(prompt_ids):]
    )

    # Сохранение примера:
    with (output_dir / "generation.txt").open(
            "w", encoding="utf-8", newline=""
    ) as file:
        file.write(generated_text)

    # Сохранение кривой обучения:
    with (output_dir / "train_curve.csv").open(
            "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["step", "train_loss", "val_loss"]
        )
        writer.writeheader()
        writer.writerows(train_curve)

    # Сохранение конфигурации:
    with (output_dir / "config.json").open(
            "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                "corpus": "Django",
                "files": len(files),
                "train_files": len(train_files),
                "val_files": len(val_files),
                "vocab_size": len(vocab),
                "bpe_merges": len(merges),
                "d_model": D_MODEL,
                "n_layers": N_LAYERS,
                "n_heads": N_HEADS,
                "d_ff": D_FF,
                "context": CONTEXT,
                "n_params": n_params,
                "steps": steps,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "train_tokens": train_token_count,
                "val_tokens": val_token_count,
                "train_minutes": train_minutes,
                "device": str(device)
            },
            file,
            ensure_ascii=False,
            indent=2
        )

    print(f"Generation saved: {output_dir / 'generation.txt'}")
    print(f"Results saved: {output_dir}")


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


# Оценка предобученной Qwen на проверочной последовательности:
@torch.no_grad()
def evaluate_qwen(eval_words, device, context=2048, stride=512):
    from transformers import AutoTokenizer, AutoModelForCausalLM

    model_name = "Qwen/Qwen3-0.6B-Base"

    # Для GPU используем float16, для CPU — float32:
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype
    ).to(device)

    model.eval()

    # Формирование строки из слов через пробел:
    text = " ".join(eval_words).lower()

    # Использование токенизатора самой Qwen:
    encoded = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False
    )

    input_ids = encoded["input_ids"].to(device)
    n_tokens = input_ids.size(1)

    nats_total = 0.0

    # Оценка следующих токенов небольшими фрагментами:
    for target_start in range(1, n_tokens, stride):
        target_end = min(target_start + stride, n_tokens)

        # Добавление предыдущих токенов как контекст:
        context_start = max(0, target_start - context)

        chunk = input_ids[:, context_start:target_end]

        outputs = model(chunk)
        logits = outputs.logits

        # Logits на позиции t-1 предсказывают токен t:
        logit_start = target_start - context_start - 1
        logit_end = target_end - context_start - 1

        target_logits = logits[:, logit_start:logit_end, :]
        targets = input_ids[:, target_start:target_end]

        loss = F.cross_entropy(
            target_logits.reshape(-1, target_logits.size(-1)),
            targets.reshape(-1),
            reduction="sum"
        )

        nats_total += loss.item()

    # Освобождение памяти:
    del model
    del tokenizer

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return nats_total, n_tokens, model_name


# Собственная авторегрессионная генерация для Qwen:
@torch.inference_mode()
def generate_qwen(model, prompt_ids, max_new_tokens, use_cache=True):
    model.eval()

    generated = prompt_ids.clone()
    past_key_values = None

    eos_token_id = model.generation_config.eos_token_id
    if eos_token_id is None:
        eos_ids = set()
    elif isinstance(eos_token_id, int):
        eos_ids = {eos_token_id}
    else:
        eos_ids = set(eos_token_id)

    for step in range(max_new_tokens):
        if use_cache:
            # Первый проход: обрабатываем весь промпт.
            # Последующие: только последний сгенерированный токен.
            if step == 0:
                input_ids = generated
            else:
                input_ids = generated[:, -1:]

            outputs = model(
                input_ids=input_ids,
                past_key_values=past_key_values,
                use_cache=True
            )
            past_key_values = outputs.past_key_values

        else:
            # Без кэша каждый раз обрабатываем всю последовательность.
            outputs = model(
                input_ids=generated,
                use_cache=False
            )

        # Жадно выбираем наиболее вероятный следующий токен:
        next_token = torch.argmax(
            outputs.logits[:, -1, :],
            dim=-1,
            keepdim=True
        )

        generated = torch.cat((generated, next_token), dim=1)

        # Учитываем условие остановки Hugging Face generate:
        if next_token.item() in eos_ids:
            break

    return generated[:, prompt_ids.size(1):]


# Синхронизация устройства для корректного измерения времени:
def synchronize_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


# Проверка генерации и измерение скорости Qwen:
def run_qwen_generation(device):
    from transformers import AutoTokenizer, AutoModelForCausalLM

    model_name = "Qwen/Qwen3-0.6B-Base"
    prompt = "Князь Андрей вошел в комнату и"
    max_new_tokens = 30

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    dtype = torch.float16 if device.type == "cuda" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype
    ).to(device)

    model.eval()

    # Токенизируем затравку:
    prompt_ids = tokenizer(
        prompt,
        return_tensors="pt"
    )["input_ids"].to(device)

    # Наша реализация с KV-кэшем:
    ours_ids = generate_qwen(
        model,
        prompt_ids,
        max_new_tokens,
        use_cache=True
    )

    # Эталонная генерация Hugging Face:
    with torch.inference_mode():
        hf_output = model.generate(
            prompt_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )

    hf_ids = hf_output[:, prompt_ids.size(1):]

    # Проверяем совпадение токен в токен:
    match = torch.equal(ours_ids, hf_ids)

    # Сохраняем результат проверки:
    with (ARTIFACTS / "greedy_check.json").open(
            "w", encoding="utf-8"
    ) as file:
        json.dump(
            {
                "model": model_name,
                "prompt": prompt,
                "prompt_ids": prompt_ids[0].tolist(),
                "ours_ids": ours_ids[0].tolist(),
                "hf_ids": hf_ids[0].tolist(),
                "match": match
            },
            file,
            ensure_ascii=False,
            indent=2
        )

    # Измеряем скорость генерации:
    speed_results = []

    for mode, use_cache in [
        ("with_cache", True),
        ("without_cache", False)
    ]:
        # Прогрев перед измерением:
        generate_qwen(
            model,
            prompt_ids,
            max_new_tokens,
            use_cache=use_cache
        )

        times = []
        generated_count = 0

        # Несколько повторов уменьшают влияние случайных колебаний:
        for _ in range(3):
            synchronize_device(device)
            start_time = time.perf_counter()

            result = generate_qwen(
                model,
                prompt_ids,
                max_new_tokens,
                use_cache=use_cache
            )

            synchronize_device(device)
            elapsed = time.perf_counter() - start_time

            times.append(elapsed)
            generated_count = result.size(1)

        average_seconds = sum(times) / len(times)
        tokens_per_second = generated_count / average_seconds

        speed_results.append({
            "mode": mode,
            "new_tokens": generated_count,
            "seconds": average_seconds,
            "tokens_per_second": tokens_per_second
        })

    # Сохраняем скорость:
    with (ARTIFACTS / "speed.csv").open(
            "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "mode",
                "new_tokens",
                "seconds",
                "tokens_per_second"
            ]
        )
        writer.writeheader()
        writer.writerows(speed_results)

    # Выводим результат проверки:
    print(f"Qwen greedy check: match={match}")
    for result in speed_results:
        print(
            f"{result['mode']}: "
            f"{result['tokens_per_second']:.2f} tokens/sec"
        )

    del model
    del tokenizer

    if device.type == "cuda":
        torch.cuda.empty_cache()


# Эксперимент по масштабированию ширины трансформера:
def run_scaling_experiment(
        train_tokens,
        val_tokens,
        vocab_size,
        device,
        steps,
        batch_size,
        learning_rate,
        val_windows
):
    import matplotlib.pyplot as plt

    widths = [64, 128, 256]
    interval = 25 if steps == 200 else 100

    # Одинаковые контрольные окна для оценки train_loss:
    train_generator = torch.Generator().manual_seed(SEED + 100)
    train_windows = [
        get_batch(
            train_tokens, 1, device, generator=train_generator
        )
        for _ in range(20)
    ]

    scaling_results = []

    for width in widths:
        print(f"\nScaling experiment: d_model={width}")

        # Одинаковая начальная случайная инициализация:
        torch.manual_seed(SEED)

        model = TinyTransformer(
            vocab_size,
            d_model=width,
            n_layers=N_LAYERS,
            n_heads=N_HEADS,
            d_ff=4 * width,
            context=CONTEXT
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {n_params:,}")

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate
        )

        # Отдельный генератор обеспечивает одинаковые батчи
        # для всех трех моделей:
        batch_generator = torch.Generator().manual_seed(SEED + 200)

        # Начальная точка:
        train_loss = estimate_loss(
            model, train_tokens, batch_size, device, train_windows
        )
        val_loss = estimate_loss(
            model, val_tokens, batch_size, device, val_windows
        )

        scaling_results.append({
            "width": width,
            "step": 0,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        model.train()
        interval_losses = []

        for step in range(1, steps + 1):
            x, y = get_batch(
                train_tokens,
                batch_size,
                device,
                generator=batch_generator
            )

            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1)
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            interval_losses.append(loss.item())

            if step % interval == 0 or step == steps:
                train_loss = sum(interval_losses) / len(interval_losses)

                val_loss = estimate_loss(
                    model, val_tokens, batch_size, device, val_windows
                )

                scaling_results.append({
                    "width": width,
                    "step": step,
                    "train_loss": train_loss,
                    "val_loss": val_loss
                })

                interval_losses = []

                print(
                    f"d_model={width}, step={step}, "
                    f"train_loss={train_loss:.4f}, "
                    f"val_loss={val_loss:.4f}"
                )

        del model
        del optimizer

    # Сохранение результатов:
    scaling_path = ARTIFACTS / "scaling_curve.csv"

    with scaling_path.open(
            "w", encoding="utf-8", newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["width", "step", "train_loss", "val_loss"]
        )
        writer.writeheader()
        writer.writerows(scaling_results)

    # Построение графика validation loss:
    plt.figure(figsize=(10, 6))

    for width in widths:
        points = [
            row for row in scaling_results
            if row["width"] == width
        ]

        plt.plot(
            [row["step"] for row in points],
            [row["val_loss"] for row in points],
            marker="o",
            label=f"d_model={width}"
        )

    plt.xlabel("Training steps")
    plt.ylabel("Validation loss")
    plt.title("Scaling law: effect of model width")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "scaling_curve.png", dpi=150)
    plt.close()

    print("\nScaling experiment completed.")
    print(f"Training tokens: {len(train_tokens):,}")
    print(f"Results: {scaling_path}")
    print(f"Plot: {ARTIFACTS / 'scaling_curve.png'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    ap.add_argument("--bpe", type=Path, default=BPE, help="путь к файлу BPE-слияний")
    ap.add_argument("--python", action="store_true", help="эксперимент на исходниках Python")
    args = ap.parse_args()
    ARTIFACTS.mkdir(exist_ok=True)

    if args.python:
        run_python_experiment(args.fast)
        return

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

    # Оценка предобученной Qwen:
    qwen_nats_total, qwen_tokens, qwen_model_name = evaluate_qwen(
        eval_words,
        device
    )

    qwen_nats_per_word = qwen_nats_total / eval_word_count

    # Проверка собственной генерации Qwen и измерение скорости:
    run_qwen_generation(device)

    # Эксперимент по масштабированию ширины трансформера:
    run_scaling_experiment(
        train_tokens=train_tokens,
        val_tokens=val_tokens,
        vocab_size=len(vocab),
        device=device,
        steps=steps,
        batch_size=batch_size,
        learning_rate=learning_rate,
        val_windows=val_windows
    )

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
                },
                "qwen": {
                    "tokens": qwen_tokens,
                    "nats_total": qwen_nats_total,
                    "nats_per_word": qwen_nats_per_word,
                    "ppl_per_word": float(torch.exp(
                        torch.tensor(qwen_nats_per_word)
                    )),
                    "model": qwen_model_name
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