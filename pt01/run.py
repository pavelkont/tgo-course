"""Работа 1 заочного отделения. Задание: part-time/assignments/01/README.md в репозитории курса.

Запуск: python pt01/run.py, для CI python pt01/run.py --fast.
Артефакты bigram.json и bpe.json пишутся в pt01/artifacts/.
"""
import argparse
import re
import math
import random
import json

from pathlib import Path
from urllib.request import urlretrieve
from collections import Counter

# Пути проекта:
HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS = HERE / "corpus.txt"
OTHER_CORPUS = HERE / "other_corpus.txt"

# Адреса корпусов:
CORPUS_URL = (
    "https://raw.githubusercontent.com/"
    "nevmenandr/word2vec-russian-novels/master/"
    "books_before/WarAndPeace.txt"
)
OTHER_CORPUS_URL = (
    "https://huggingface.co/datasets/Imperius/ru-classic/"
    "resolve/main/per_author/dostoevsky.txt"
)


# Загрузка корпуса по указанному URL:
def download_corpus(url: str, path: Path, name: str) -> None:
    if not path.exists():
        print(f"Загрузка корпуса «{name}»...")
        urlretrieve(url, path)
        print("Загрузка завершена.")
    else:
        print(f"Корпус «{name}» уже существует.")


# Чтение и нормализация текста корпуса:
def read_corpus(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    text = text.lower().replace("ё", "е")

    return text


# Выделение слов из текста:
def tokenize(text: str) -> list[str]:
    return re.findall(r"[а-я]+(?:-[а-я]+)*", text)


# Разделение текста на предложения:
def split_sentences(text: str) -> list[str]:
    sentences = re.split(r"[.!?…]+", text)
    return [sentence.strip() for sentence in sentences if tokenize(sentence)]


# Обучение наивного байесовского классификатора:
def train_naive_bayes(
        train_data: dict[str, list[str]],
        alpha: float = 1.0,
) -> dict:
    word_counts = {}
    total_words = {}
    vocabulary = set()

    for author, sentences in train_data.items():
        counts = Counter()

        for sentence in sentences:
            counts.update(tokenize(sentence))

        word_counts[author] = counts
        total_words[author] = sum(counts.values())
        vocabulary.update(counts.keys())

    return {
        "word_counts": word_counts,
        "total_words": total_words,
        "vocabulary": vocabulary,
        "alpha": alpha,
    }


# Определение автора предложения:
def predict_author(sentence: str, model: dict) -> str:
    words = tokenize(sentence)
    scores = {}

    for author, counts in model["word_counts"].items():
        denominator = (
                model["total_words"][author]
                + model["alpha"] * len(model["vocabulary"])
        )

        score = 0.0

        for word in words:
            probability = (
                                  counts[word] + model["alpha"]
                          ) / denominator
            score += math.log(probability)

        scores[author] = score

    return max(scores, key=scores.get)


# Оценка качества классификации:
def evaluate_naive_bayes(
        model: dict,
        val_data: dict[str, list[str]],
) -> dict:
    authors = list(val_data)
    confusion = {
        author: {predicted: 0 for predicted in authors}
        for author in authors
    }

    for author, sentences in val_data.items():
        for sentence in sentences:
            predicted = predict_author(sentence, model)
            confusion[author][predicted] += 1

    total = sum(len(sentences) for sentences in val_data.values())
    correct = sum(
        confusion[author][author]
        for author in authors
    )

    # Расчет метрик для каждого автора:
    recall_by_author = {
        author: confusion[author][author] / len(val_data[author])
        for author in authors
    }

    precision_by_author = {}
    f1_by_author = {}

    for author in authors:
        true_positive = confusion[author][author]
        predicted_positive = sum(
            confusion[actual][author] for actual in authors
        )

        precision = (
            true_positive / predicted_positive
            if predicted_positive else 0.0
        )
        recall = recall_by_author[author]

        precision_by_author[author] = precision
        f1_by_author[author] = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

    return {
        "confusion": confusion,
        "accuracy": correct / total,
        "recall_by_author": recall_by_author,
        "precision_by_author": precision_by_author,
        "f1_by_author": f1_by_author,
        "balanced_accuracy": sum(recall_by_author.values()) / len(authors),
        "macro_f1": sum(f1_by_author.values()) / len(authors),
    }


# Разделение корпуса и подсчет статистики:
def analyze_corpus(words: list[str]) -> dict:
    split_index = int(len(words) * 0.9)

    train_words = words[:split_index]
    val_words = words[split_index:]

    word_counts = Counter(train_words)

    return {
        "words": len(words),
        "train_words": len(train_words),
        "val_words": len(val_words),
        "vocab_size": len(word_counts),
        "top20": word_counts.most_common(20),
    }


# Биграммная языковая модель:
class BigramModel:
    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
        self.word_counts = Counter()
        self.bigram_counts = Counter()
        self.context_counts = Counter()
        self.vocab = set()

    # Обучение модели:
    def fit(self, words: list[str]) -> None:
        self.word_counts = Counter(words)
        self.vocab = set(words)

        for v, w in zip(words[:-1], words[1:]):
            self.bigram_counts[(v, w)] += 1
            self.context_counts[v] += 1

    # Вероятность следующего слова:
    def prob(self, v: str, w: str) -> float:
        bigram_count = self.bigram_counts.get((v, w), 0)
        context_count = self.context_counts.get(v, 0)
        vocab_size = len(self.vocab)

        return (
                (bigram_count + self.alpha)
                / (context_count + self.alpha * vocab_size)
        )

    # Логарифм вероятности последовательности:
    def logprob(self, words: list[str]) -> float:
        if len(words) < 2:
            return 0.0

        return sum(
            math.log(self.prob(v, w))
            for v, w in zip(words[:-1], words[1:])
        )

    # Генерация последовательности:
    def generate(
            self,
            start: str,
            length: int = 30,
            temperature: float = 1.0,
            seed: int = 42,
    ) -> list[str]:
        rng = random.Random(seed)
        result = [start]

        for _ in range(length - 1):
            candidates = sorted(self.vocab)

            probabilities = [
                self.prob(result[-1], word) ** (1 / temperature)
                for word in candidates
            ]

            total = sum(probabilities)
            probabilities = [p / total for p in probabilities]

            next_word = rng.choices(
                candidates,
                weights=probabilities,
                k=1,
            )[0]

            result.append(next_word)

        return result


# Триграммная языковая модель с откатом на биграммы:
class TrigramModel:
    def __init__(self, bigram_model: BigramModel):
        self.bigram_model = bigram_model
        self.alpha = bigram_model.alpha
        self.trigram_counts = Counter()
        self.context_counts = Counter()
        self.vocab = set()

    # Обучение модели:
    def fit(self, words: list[str]) -> None:
        self.vocab = set(words)

        for v, w, x in zip(words[:-2], words[1:-1], words[2:]):
            self.trigram_counts[(v, w, x)] += 1
            self.context_counts[(v, w)] += 1

    # Расчет вероятности с откатом на биграммную модель:
    def prob(self, v: str, w: str, x: str) -> float:
        count = self.trigram_counts.get((v, w, x), 0)

        if count == 0:
            return self.bigram_model.prob(w, x)

        context_count = self.context_counts[(v, w)]
        vocab_size = len(self.vocab)

        return (count + self.alpha) / (
                context_count + self.alpha * vocab_size
        )

    # Логарифм вероятности последовательности:
    def logprob(self, words: list[str]) -> float:
        if len(words) < 3:
            return self.bigram_model.logprob(words)

        probability = self.bigram_model.logprob(words[:2])

        for v, w, x in zip(words[:-2], words[1:-1], words[2:]):
            probability += math.log(self.prob(v, w, x))

        return probability

    # Генерация последовательности:
    def generate(
            self,
            start: str,
            second: str,
            length: int = 30,
            temperature: float = 1.0,
            seed: int = 42,
    ) -> list[str]:
        rng = random.Random(seed)
        result = [start, second]

        for _ in range(length - 2):
            candidates = sorted(self.vocab)

            probabilities = [
                self.prob(
                    result[-2],
                    result[-1],
                    word,
                ) ** (1 / temperature)
                for word in candidates
            ]

            total = sum(probabilities)
            probabilities = [p / total for p in probabilities]

            next_word = rng.choices(
                candidates,
                weights=probabilities,
                k=1,
            )[0]

            result.append(next_word)

        return result


# Перемешивание слов с фиксированным seed:
def shuffle_words(words: list[str], seed: int = 42) -> list[str]:
    shuffled = words.copy()
    random.Random(seed).shuffle(shuffled)
    return shuffled


# Подсчет частот соседних пар токенов:
def get_pair_counts(vocab: dict) -> Counter:
    pairs = Counter()

    for tokens, frequency in vocab.items():
        for left, right in zip(tokens[:-1], tokens[1:]):
            pairs[(left, right)] += frequency

    return pairs


# Формирование начального словаря BPE:
def build_bpe_vocab(words: list[str]) -> dict:
    vocab = Counter()

    for word in words:
        tokens = tuple(word) + ("</w>",)
        vocab[tokens] += 1

    return dict(vocab)


# Объединение выбранной пары токенов:
def merge_pair(vocab: dict, pair: tuple[str, str]) -> dict:
    new_vocab = Counter()
    left, right = pair
    merged_token = left + right

    for tokens, frequency in vocab.items():
        merged_tokens = []
        i = 0

        while i < len(tokens):
            if (
                    i < len(tokens) - 1
                    and tokens[i] == left
                    and tokens[i + 1] == right
            ):
                merged_tokens.append(merged_token)
                i += 2
            else:
                merged_tokens.append(tokens[i])
                i += 1

        new_vocab[tuple(merged_tokens)] += frequency

    return dict(new_vocab)


# Обучение BPE с локальным обновлением частот пар:
def train_bpe(vocab: dict, num_merges: int) -> list[tuple[str, str]]:
    merges = []
    pair_counts = Counter()
    pair_to_words = {}

    # Первоначальный подсчет частот и индекса пар:
    for tokens, frequency in vocab.items():
        pairs = Counter(zip(tokens[:-1], tokens[1:]))

        for pair, count in pairs.items():
            pair_counts[pair] += count * frequency
            pair_to_words.setdefault(pair, set()).add(tokens)

    for _ in range(num_merges):
        if not pair_counts:
            break

        best_pair = max(
            pair_counts,
            key=lambda pair: (pair_counts[pair], pair),
        )

        left, right = best_pair
        merged_token = left + right

        # Получение слов, содержащих выбранную пару:
        affected_words = list(pair_to_words.get(best_pair, set()))

        for tokens in affected_words:
            frequency = vocab.pop(tokens)

            # Удаление старых частот пар:
            old_pairs = Counter(zip(tokens[:-1], tokens[1:]))

            for pair, count in old_pairs.items():
                pair_counts[pair] -= count * frequency
                pair_to_words[pair].discard(tokens)

                if pair_counts[pair] <= 0:
                    del pair_counts[pair]

            # Объединение выбранной пары:
            merged_tokens = merge_tokens(tokens, left, right)

            vocab[merged_tokens] = (
                    vocab.get(merged_tokens, 0) + frequency
            )

            # Добавление новых частот пар:
            new_pairs = Counter(
                zip(merged_tokens[:-1], merged_tokens[1:])
            )

            for pair, count in new_pairs.items():
                pair_counts[pair] += count * frequency
                pair_to_words.setdefault(pair, set()).add(merged_tokens)

        merges.append(best_pair)

    return merges


# Объединение пары внутри последовательности токенов:
def merge_tokens(
        tokens: tuple[str, ...],
        left: str,
        right: str,
) -> tuple[str, ...]:
    merged_tokens = []
    i = 0

    while i < len(tokens):
        if (
                i < len(tokens) - 1
                and tokens[i] == left
                and tokens[i + 1] == right
        ):
            merged_tokens.append(left + right)
            i += 2
        else:
            merged_tokens.append(tokens[i])
            i += 1

    return tuple(merged_tokens)


# Применение обученных BPE-объединений к слову:
def apply_bpe(word: str, merges: list[tuple[str, str]]) -> list[str]:
    tokens = list(word) + ["</w>"]

    for pair in merges:
        merged_tokens = []
        i = 0

        while i < len(tokens):
            if (
                    i < len(tokens) - 1
                    and tokens[i] == pair[0]
                    and tokens[i + 1] == pair[1]
            ):
                merged_tokens.append(tokens[i] + tokens[i + 1])
                i += 2
            else:
                merged_tokens.append(tokens[i])
                i += 1

        tokens = merged_tokens

    return tokens


# Расчет статистики BPE-токенизации:
def calculate_bpe_stats(
        words: list[str],
        merges: list[tuple[str, str]],
) -> dict:
    word_counts = Counter(words)

    total_chars = sum(
        len(word) * frequency
        for word, frequency in word_counts.items()
    )

    total_tokens = sum(
        len(apply_bpe(word, merges)) * frequency
        for word, frequency in word_counts.items()
    )

    examples = {
        word: apply_bpe(word, merges)
        for word in ["наполеон", "сказала", "неудовольствие"]
    }

    return {
        "chars": total_chars,
        "words": len(words),
        "tokens_bpe": total_tokens,
        "tokens_per_word": total_tokens / len(words),
        "compression_vs_chars": total_chars / total_tokens,
        "examples": examples,
    }


# Вывод результатов классификации:
def print_classification_results(title: str, results: dict, show_confusion: bool = False) -> None:
    print(f"\n{title}")
    print("-" * 60)
    print(f"Accuracy:          {results['accuracy']:.4f}")
    print(f"Balanced accuracy: {results['balanced_accuracy']:.4f}")
    print(f"Macro F1:          {results['macro_f1']:.4f}")

    print("\nМетрики по авторам:")
    for author in results["recall_by_author"]:
        print(f"  {author}:")
        print(f"    Precision: {results['precision_by_author'][author]:.4f}")
        print(f"    Recall:    {results['recall_by_author'][author]:.4f}")
        print(f"    F1:        {results['f1_by_author'][author]:.4f}")

    if show_confusion:
        print("\nМатрица ошибок:")
        for author, row in results["confusion"].items():
            print(f"  {author}: {row}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    ap.add_argument("--other_size", action="store_true", help="сравнение BPE с разным числом слияний")
    args = ap.parse_args()

    ARTIFACTS.mkdir(exist_ok=True)
    # Загрузка и чтение корпусов:
    download_corpus(CORPUS_URL, CORPUS, "Война и мир")
    download_corpus(OTHER_CORPUS_URL, OTHER_CORPUS, "Произведения Достоевского")

    # Чтение и токенизация обоих корпусов:
    text = read_corpus(CORPUS)
    words = tokenize(text)

    other_text = read_corpus(OTHER_CORPUS)

    # Разделение корпусов на предложения:
    tolstoy_sentences = split_sentences(text)
    dostoevsky_sentences = split_sentences(other_text)

    # Разделение предложений на обучающие и проверочные части:
    tolstoy_split = int(len(tolstoy_sentences) * 0.9)
    dostoevsky_split = int(len(dostoevsky_sentences) * 0.9)

    tolstoy_train = tolstoy_sentences[:tolstoy_split]
    tolstoy_val = tolstoy_sentences[tolstoy_split:]

    dostoevsky_train = dostoevsky_sentences[:dostoevsky_split]
    dostoevsky_val = dostoevsky_sentences[dostoevsky_split:]

    # Формирование сбалансированной проверочной выборки:
    dostoevsky_val_balanced = random.Random(42).sample(
        dostoevsky_val,
        len(tolstoy_val),
    )

    # Обучение и оценка классификатора:
    nb_model = train_naive_bayes({
        "tolstoy": tolstoy_train,
        "dostoevsky": dostoevsky_train,
    })

    nb_results = evaluate_naive_bayes(nb_model, {
        "tolstoy": tolstoy_val,
        "dostoevsky": dostoevsky_val,
    })

    # Оценка на сбалансированной проверочной выборке:
    nb_balanced_results = evaluate_naive_bayes(nb_model, {
        "tolstoy": tolstoy_val,
        "dostoevsky": dostoevsky_val_balanced,
    })

    # Формирование сбалансированной обучающей выборки:
    dostoevsky_train_balanced = random.Random(42).sample(
        dostoevsky_train,
        len(tolstoy_train),
    )

    # Обучение классификатора на сбалансированных данных:
    nb_balanced_model = train_naive_bayes({
        "tolstoy": tolstoy_train,
        "dostoevsky": dostoevsky_train_balanced,
    })

    # Оценка классификатора на сбалансированной проверочной выборке:
    nb_train_balanced_results = evaluate_naive_bayes(
        nb_balanced_model,
        {
            "tolstoy": tolstoy_val,
            "dostoevsky": dostoevsky_val_balanced,
        },
    )

    # Анализ корпуса:
    stats = analyze_corpus(words)

    print("\n" + "=" * 60)
    print("ОСНОВНАЯ ЧАСТЬ")
    print("=" * 60)

    print("\n1. Корпус и слова")
    print("-" * 60)
    print(f"Всего слов:       {stats['words']}")
    print(f"Обучающих слов:   {stats['train_words']}")
    print(f"Проверочных слов: {stats['val_words']}")
    print(f"Размер словаря:   {stats['vocab_size']}")

    print("\nЧастотный анализ: 20 самых частых слов")
    print("-" * 60)
    for index, (word, count) in enumerate(stats["top20"], start=1):
        print(f"{index:2}. {word:<15} {count:>7}")

    train_words = words[:stats["train_words"]]

    # Проверочная выборка — последние 10% слов:
    val_words = words[stats["train_words"]:]

    # Первые 12 слов проверочной выборки:
    sentence = val_words[:12]

    # Перемешанная последовательность тех же слов:
    shuffled = shuffle_words(sentence, seed=42)

    # Обучение модели:
    model = BigramModel(alpha=0.01)
    model.fit(train_words)

    # Обучение триграммной модели:
    trigram_model = TrigramModel(model)
    trigram_model.fit(train_words)

    # Логарифмы вероятностей связной и перемешанной последовательностей:
    logprob_sentence = model.logprob(sentence)
    logprob_shuffled = model.logprob(shuffled)

    # Количество невиданных биграмм в связной последовательности:
    unseen_pairs = sum(
        1
        for v, w in zip(sentence[:-1], sentence[1:])
        if model.bigram_counts.get((v, w), 0) == 0
    )

    print("\n2. Счетчики и вероятности")
    print("-" * 60)
    print(f"Уникальных биграмм: {len(model.bigram_counts)}")
    print(f"Сглаживание Лапласа: alpha={model.alpha}")

    # Примеры вероятностей следующих слов:
    print("\nВероятности продолжения слова «князь»:")
    for word in ["андрей", "был", "сказал"]:
        print(f"P({word} | князь) = {model.prob('князь', word):.6f}")

    # Список результатов генерации:
    generation = []

    # Сравнение генерации биграммной и триграммной моделей:
    start_words = val_words[:2]

    bigram_generated = model.generate(
        start=start_words[0],
        length=30,
        temperature=1.0,
        seed=42,
    )

    trigram_generated = trigram_model.generate(
        start=start_words[0],
        second=start_words[1],
        length=30,
        temperature=1.0,
        seed=42,
    )

    # Генерация текста при разных температурах:
    print("\n3. Генерация")
    print("-" * 60)
    for start in ["князь", "она"]:
        for temperature in [0.5, 1.0, 2.0]:
            generated = model.generate(
                start=start,
                length=30,
                temperature=temperature,
                seed=42,
            )
            # Сохранение результата генерации:
            generation.append({
                "temperature": temperature,
                "start": start,
                "text": " ".join(generated),
            })
            print(
                f"{start}, temperature={temperature}: "
                f"{' '.join(generated)}"
            )

            if temperature == 2.0:
                print()

    # Правдоподобие связной и перемешанной последовательностей:
    print("\n4. Правдоподобие текста")
    print("-" * 60)
    print(f"Невиданных биграмм: {unseen_pairs}")
    print(f"Связная последовательность: {logprob_sentence}")
    print(f"Перемешанная последовательность: {logprob_shuffled}")

    # Оценка биграммной модели:
    print("\n5. Оценка")
    print("-" * 60)

    # Результаты перплексии:
    perplexities = {}

    for alpha in [1.0, 0.1, 0.01]:
        model.alpha = alpha
        log_probability = model.logprob(val_words)
        perplexity = math.exp(
            -log_probability / (len(val_words) - 1)
        )
        perplexities[str(alpha).rstrip("0").rstrip(".")] = perplexity
        print(f"alpha={alpha}: {perplexity}")

    # Подготовка словаря BPE:
    bpe_vocab = build_bpe_vocab(words)

    # Количество объединений в зависимости от режима:
    num_merges = 200 if args.fast else 1500

    # Обучение BPE:
    merges = train_bpe(bpe_vocab, num_merges)

    # Расчет статистики BPE:
    bpe_stats = calculate_bpe_stats(words, merges)

    print("\n6. Свой BPE")
    print("-" * 60)
    print(f"Количество объединений: {len(merges)}")
    print(f"Среднее количество токенов на слово: {bpe_stats['tokens_per_word']:.4f}")
    print(f"Сжатие относительно символов: {bpe_stats['compression_vs_chars']:.4f}")

    print("\nПримеры BPE-токенизации:")
    for word, tokens in bpe_stats["examples"].items():
        print(f"{word}: {tokens}")

    # Сохранение результатов BPE:
    bpe_result = {
        "num_merges": len(merges),
        "vocab_size": len({
            token
            for tokens in bpe_vocab
            for token in tokens
        }),
        "merges": [list(pair) for pair in merges],
        "stats": {
            key: value
            for key, value in bpe_stats.items()
            if key != "examples"
        },
        "examples": bpe_stats["examples"],
    }

    # Запись результатов BPE в JSON:
    (ARTIFACTS / "bpe.json").write_text(
        json.dumps(bpe_result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Подготовка результатов биграммной модели:
    bigram_result = {
        "corpus": "War and Peace",
        "words": stats["words"],
        "train_words": stats["train_words"],
        "val_words": stats["val_words"],
        "vocab_size": stats["vocab_size"],
        "top20": [list(item) for item in stats["top20"]],
        "perplexity": perplexities,
        "likelihood": {
            "sentence": " ".join(sentence),
            "shuffled": " ".join(shuffled),
            "alpha": 0.01,
            "logprob_sentence": logprob_sentence,
            "logprob_shuffled": logprob_shuffled,
            "unseen_pairs_in_sentence": unseen_pairs,
        },
        "generation": generation,
    }

    # Запись результатов биграммной модели в JSON:
    (ARTIFACTS / "bigram.json").write_text(
        json.dumps(bigram_result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Перплексия триграммной модели:
    trigram_perplexities = {}

    for alpha in [1.0, 0.1, 0.01]:
        model.alpha = alpha
        trigram_model.alpha = alpha

        log_probability = trigram_model.logprob(val_words)
        perplexity = math.exp(
            -log_probability / (len(val_words) - 2)
        )

        trigram_perplexities[str(alpha).rstrip("0").rstrip(".")] = perplexity

    print("\n" + "=" * 60)
    print("ДОПОЛНИТЕЛЬНЫЕ ЭКСПЕРИМЕНТЫ")
    print("=" * 60)

    print("\n1. Триграммы")
    print("-" * 60)
    print("\nПерплексия триграммной модели:")
    for alpha, perplexity in trigram_perplexities.items():
        print(f"alpha={alpha}: {perplexity}")

    print("\nСравнение генерации:")
    print(f"Начальный контекст: {start_words}")
    print(f"Биграммная модель: {' '.join(bigram_generated)}")
    print()
    print(f"Триграммная модель: {' '.join(trigram_generated)}")

    # Сравнение BPE с разным количеством объединений:
    rare_words = [
        word
        for word, count in sorted(
            Counter(words).items(),
            key=lambda item: (item[1], item[0])
        )
        if len(word) >= 10
    ][:3]

    if args.other_size:
        print("\n2. Другой размер словаря")
        print("-" * 60)

        for other_size_merges in [300, 5000]:
            other_size_vocab = build_bpe_vocab(words)
            other_size_model = train_bpe(other_size_vocab, other_size_merges)
            other_size_stats = calculate_bpe_stats(words, other_size_model)

            print(f"\nBPE: {other_size_merges} объединений")
            print(
                f"Среднее количество токенов на слово: "
                f"{other_size_stats['tokens_per_word']:.4f}"
            )

            print("Редкие слова:")
            for word in rare_words:
                print(f"{word}: {apply_bpe(word, other_size_model)}")

    # Вывод результатов наивного байесовского классификатора:
    print("\n3. Наивный Байес на тех же счетчиках")
    print("-" * 60)
    print_classification_results(
        "Исходные выборки",
        nb_results,
        show_confusion=True,
    )

    print_classification_results(
        "Балансировка только проверочной выборки",
        nb_balanced_results,
        show_confusion=True,
    )

    print_classification_results(
        "Балансировка обучающей и проверочной выборок",
        nb_train_balanced_results,
    )


if __name__ == "__main__":
    main()
