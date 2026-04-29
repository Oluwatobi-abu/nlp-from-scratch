# 🧠 NLP From Scratch — Text Processing & Word Embeddings

A progressive, hands-on exploration of Natural Language Processing fundamentals — from raw noisy text to dense semantic word embeddings — implemented in Python using NLTK, spaCy, scikit-learn, and gensim.

---

## 📂 Project Structure

```
nlp-from-scratch/
│
├── NLP_Fundamentals_Text_Preprocessing.ipynb     # Regex, text cleaning basics
├── Text_Cleaning_Tokenization_Normalization.ipynb # NLTK, spaCy, stemming, lemmatization
├── Text_Vectorization_Word_Embeddings.ipynb       # BoW, TF-IDF, Word2Vec, GloVe
└── README.md
```

---

## 📓 Notebooks

### 1. `NLP_Fundamentals_Text_Preprocessing`
Covers the theory and first practical steps of NLP:
- What NLP is and where it's used (chatbots, translation, sentiment analysis, speech)
- Key challenges: ambiguity, context, and nuance
- Extracting email addresses and suffix patterns using **regex**
- Building a 3-step text cleaning pipeline: punctuation removal → lowercase → tokenization

### 2. `Text_Cleaning_Tokenization_Normalization`
A production-grade preprocessing pipeline using **NLTK** and **spaCy**:
- Cleaning noisy social-media-style text (emojis, URLs, special characters, stopwords)
- Word-level and sentence-level tokenization with `word_tokenize` and `sent_tokenize`
- Side-by-side comparison of **Porter Stemmer** (fast, rule-based) vs **spaCy Lemmatizer** (linguistically accurate)

### 3. `Text_Vectorization_Word_Embeddings`
Progressive deep dive into how words become numbers:
- **One-Hot Encoding** — sparse binary vectors with `sklearn`
- **Bag of Words** — document-level count vectors with `CountVectorizer`
- **TF-IDF** — weighted representation that highlights distinctive terms
- **Word2Vec** — training a custom semantic embedding model with `gensim`
- **GloVe** — loading and querying a pretrained 50-dim embedding (50K+ vocabulary)

---

## 🛠 Tech Stack

| Library | Purpose |
|---|---|
| `re` / `string` | Regex pattern matching and text cleaning |
| `NLTK` | Tokenization, stopwords, Porter Stemmer |
| `spaCy` | Lemmatization (`en_core_web_sm` model) |
| `scikit-learn` | One-Hot Encoding, CountVectorizer, TfidfVectorizer |
| `gensim` | Word2Vec training and GloVe pretrained model loading |
| `pandas` / `numpy` | Matrix display and numerical operations |

---

## ⚙️ Setup & Installation

```bash
# Clone the repo
git clone https://github.com/Oluwatobi-abu/nlp-from-scratch.git
cd nlp-from-scratch

# Install dependencies
pip install nltk spacy scikit-learn gensim pandas numpy

# Download NLTK resources
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

# Download spaCy English model
python -m spacy download en_core_web_sm
```

Then open any notebook in Jupyter:

```bash
jupyter notebook
```

> **Note:** The GloVe model (`glove-wiki-gigaword-50`) is downloaded automatically by gensim on first run (~66 MB).

---

## 💡 Key Concepts Covered

- Why raw text must be preprocessed before any ML model can use it
- The difference between stemming and lemmatization — and when to use each
- Why Bag of Words fails to capture meaning, and how TF-IDF improves on it
- How Word2Vec learns that `king - man + woman ≈ queen` from raw text alone
- When to use pretrained embeddings vs. training your own

---

## 👤 Author

**Oluwatobi Abubakar**  
Data Science & Machine Learning
GitHub: [@Oluwatobi-abu](https://github.com/Oluwatobi-abu)
