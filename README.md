# Gmail Spam Filter

I built this project to automate Gmail spam filtering: it scans unread inbox messages, classifies them, and asks before deleting anything flagged as spam.

## How it works

Email text is converted to English-stop-word-filtered TF-IDF features with `TfidfVectorizer`, then classified by `MultinomialNB`. The app saves the trained model and vectorizer locally. Gmail access uses IMAP; the app password is encrypted, with its key stored in the operating-system keyring.

## Benchmark

[`benchmark_spam.py`](benchmark_spam.py) downloads the public [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) when the repository's `spam.csv` placeholder is detected. It uses the same vectorizer/classifier, a fixed 80/20 split (`random_state=42`), and nested, class-balanced training subsets. The held-out set contains 1,115 messages. The two confidence columns are class probabilities for a fixed obvious-spam email and a fixed normal email.

The benchmark downloads data in memory and leaves `spam.csv` unchanged. Until that file contains a valid corpus, the Gmail app itself uses its small built-in demo fallback.

| Training messages | Test accuracy | Spam precision | Spam recall | Obvious spam P(spam) | Normal email P(ham) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 86.64% | 0.00% | 0.00% | 28.62% | 90.88% |
| 150 | 86.91% | 100.00% | 2.01% | 33.39% | 96.60% |
| 500 | 90.85% | 100.00% | 31.54% | 61.50% | 99.01% |
| 1,000 | 93.09% | 100.00% | 48.32% | 69.68% | 99.36% |
| 3,000 | 96.59% | 100.00% | 74.50% | 84.62% | 99.74% |
| 4,457 (all training data) | 97.85% | 100.00% | 83.89% | 90.50% | 99.83% |

![Confidence & Accuracy Scaling](assets/confidence_scaling.png)

*Obvious-spam probability and held-out accuracy as training data grows.*

![Confusion Matrix & Top Tokens](assets/confusion_and_tokens.png)

*Row-normalized confusion matrix: each cell is a percentage of its true class, so each row sums to 100%. Right: the model's most spam-associated TF-IDF features.*

## Quickstart

```bash
python -m pip install -r requirements.txt
python benchmark_spam.py
python main.py
```

On first app launch, enter a Gmail address and Google App Password (not your normal password). Enable IMAP first. Review classifications before deleting messages; this is a basic demonstration, not a security filter.
