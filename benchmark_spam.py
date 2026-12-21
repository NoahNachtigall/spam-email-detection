from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from main import DATASET_FILE, classify_text, load_training_data


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
SEED = 42
DATA_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
SPAM_TEST = (
    "URGENT: Congratulations! You won a free $1,000 gift card. "
    "Click here now to claim!!!"
)
HAM_TEST = "Hi Alex, are we still meeting for lunch tomorrow? Let me know what time works."
BG, FG = "#111827", "#e5e7eb"


def load_dataset():
    local = load_training_data(DATASET_FILE)
    if len(local) >= 3_000 and local["label"].nunique() == 2:
        return local, "repository spam.csv"

    print("spam.csv is a placeholder; downloading the public SMS Spam Collection.")
    with urlopen(DATA_URL, timeout=30) as response:
        data = pd.read_csv(
            BytesIO(response.read()),
            sep="\t",
            header=None,
            names=["label", "text"],
            encoding="utf-8",
        )
    data["label"] = data["label"].map({"ham": 0, "spam": 1})
    data = data.dropna(subset=["label", "text"])
    if len(data) < 3_000 or data["label"].nunique() != 2:
        raise ValueError("Downloaded spam dataset is incomplete or has invalid labels.")
    return data, "UCI SMS Spam Collection (public mirror)"


def fit_model(texts, labels):
    vectorizer = TfidfVectorizer(stop_words="english")
    features = vectorizer.fit_transform(texts)
    model = MultinomialNB()
    model.fit(features, labels)
    return model, vectorizer


def evaluate(model, vectorizer, texts, labels):
    predictions = model.predict(vectorizer.transform(texts))
    return {
        "accuracy": accuracy_score(labels, predictions) * 100,
        "precision": precision_score(labels, predictions, zero_division=0) * 100,
        "recall": recall_score(labels, predictions, zero_division=0) * 100,
        "confusion": confusion_matrix(labels, predictions, labels=[0, 1]),
    }


def spam_confidence(model, vectorizer, text):
    spam_index = int(np.flatnonzero(model.classes_ == 1)[0])
    return model.predict_proba(vectorizer.transform([text]))[0, spam_index] * 100


def save_charts(results, full_model, full_vectorizer, full_metrics):
    ASSETS.mkdir(exist_ok=True)
    sizes = [result["size"] for result in results]

    fig, axis = plt.subplots(figsize=(8.5, 4.8), facecolor=BG)
    axis.set_facecolor(BG)
    axis.plot(sizes, [r["spam_confidence"] for r in results], marker="o",
              linewidth=2.5, color="#fb7185", label="Obvious spam confidence")
    axis.plot(sizes, [r["accuracy"] for r in results], marker="o",
              linewidth=2.5, color="#60a5fa", label="Test accuracy")
    axis.set_xscale("log")
    axis.set_xticks(sizes, [f"{size:,}" for size in sizes])
    axis.set_ylim(0, 100)
    axis.set_xlabel("Training messages", color=FG)
    axis.set_ylabel("Percent", color=FG)
    axis.set_title("Spam detection scaling", color=FG, pad=14)
    style_axis(axis)
    axis.legend(facecolor=BG, edgecolor="#4b5563", labelcolor=FG)
    fig.tight_layout()
    fig.savefig(ASSETS / "confidence_scaling.png", dpi=180, facecolor=BG)
    plt.close(fig)

    fig, (matrix_axis, token_axis) = plt.subplots(
        1, 2, figsize=(11, 4.8), facecolor=BG, gridspec_kw={"width_ratios": [1, 1.25]}
    )
    matrix_axis.set_facecolor(BG)
    matrix = full_metrics["confusion"]
    row_totals = matrix.sum(axis=1, keepdims=True)
    matrix_percent = np.divide(
        matrix * 100,
        row_totals,
        out=np.zeros_like(matrix, dtype=float),
        where=row_totals != 0,
    )
    image = matrix_axis.imshow(matrix_percent, cmap="Blues", vmin=0, vmax=100)
    matrix_axis.set_xticks([0, 1], ["Ham", "Spam"])
    matrix_axis.set_yticks([0, 1], ["Ham", "Spam"])
    matrix_axis.set_xlabel("Predicted label", color=FG)
    matrix_axis.set_ylabel("True label", color=FG)
    matrix_axis.set_title("Confusion matrix (%)", color=FG)
    matrix_axis.tick_params(colors=FG)
    for row in range(2):
        for column in range(2):
            matrix_axis.text(
                column, row, f"{matrix_percent[row, column]:.1f}%",
                ha="center", va="center",
                color=FG if matrix_percent[row, column] > 50 else "#111827",
            )
    colorbar = fig.colorbar(image, ax=matrix_axis, fraction=0.046, pad=0.04)
    colorbar.ax.tick_params(colors=FG)
    colorbar.set_label("Share of true class (%)", color=FG)

    spam_index = int(np.flatnonzero(full_model.classes_ == 1)[0])
    ham_index = int(np.flatnonzero(full_model.classes_ == 0)[0])
    scores = full_model.feature_log_prob_[spam_index] - full_model.feature_log_prob_[ham_index]
    top_indices = np.argsort(scores)[-10:]
    names = full_vectorizer.get_feature_names_out()[top_indices]
    values = scores[top_indices]
    token_axis.set_facecolor(BG)
    token_axis.barh(names, values, color="#fbbf24")
    token_axis.set_xlabel("Spam vs. ham log-probability", color=FG)
    token_axis.set_title("Top spam-associated tokens", color=FG)
    token_axis.tick_params(colors=FG)
    style_axis(token_axis)
    fig.tight_layout()
    fig.savefig(ASSETS / "confusion_and_tokens.png", dpi=180, facecolor=BG)
    plt.close(fig)


def style_axis(axis):
    axis.tick_params(colors=FG)
    axis.grid(color="#374151", alpha=0.65)
    for spine in axis.spines.values():
        spine.set_color("#4b5563")


def main():
    data, source = load_dataset()
    texts_train, texts_test, labels_train, labels_test = train_test_split(
        data["text"].astype(str).to_numpy(),
        data["label"].astype(int).to_numpy(),
        test_size=0.2,
        random_state=SEED,
    )
    rng = np.random.default_rng(SEED)
    spam_rows = rng.permutation(np.flatnonzero(labels_train == 1))
    ham_rows = rng.permutation(np.flatnonzero(labels_train == 0))
    spam_fraction = len(spam_rows) / len(labels_train)
    sizes = list(dict.fromkeys(
        min(size, len(labels_train))
        for size in (50, 150, 500, 1_000, 3_000, len(labels_train))
    ))

    results = []
    full_model = full_vectorizer = full_metrics = None
    print(f"Dataset: {source} ({len(data):,} rows); train/test: "
          f"{len(labels_train):,}/{len(labels_test):,}")
    for size in sizes:
        spam_count = min(len(spam_rows), round(size * spam_fraction))
        ham_count = size - spam_count
        indices = np.concatenate((spam_rows[:spam_count], ham_rows[:ham_count]))
        indices = rng.permutation(indices)
        model, vectorizer = fit_model(texts_train[indices], labels_train[indices])
        metrics = evaluate(model, vectorizer, texts_test, labels_test)
        result = {
            "size": size,
            **{key: metrics[key] for key in ("accuracy", "precision", "recall")},
            "spam_confidence": spam_confidence(model, vectorizer, SPAM_TEST),
            "ham_confidence": 100 - spam_confidence(model, vectorizer, HAM_TEST),
            "ham_prediction": "SPAM" if classify_text(
                model, vectorizer, HAM_TEST
            )[2] == 1 else "HAM",
        }
        results.append(result)
        print(
            f"{size:>5,} messages | accuracy {result['accuracy']:.2f}% | "
            f"spam precision {result['precision']:.2f}% | recall {result['recall']:.2f}% | "
            f"obvious-spam P(spam) {result['spam_confidence']:.2f}% | "
            f"normal P(ham) {result['ham_confidence']:.2f}% "
            f"({result['ham_prediction']})"
        )
        if size == len(labels_train):
            full_model, full_vectorizer, full_metrics = model, vectorizer, metrics

    save_charts(results, full_model, full_vectorizer, full_metrics)
    print(f"\nCharts saved in {ASSETS}")


if __name__ == "__main__":
    main()
