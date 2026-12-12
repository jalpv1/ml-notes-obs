language has many **inflected forms** ( run, running - same action)  If we **don’t normalize words**, an algorithm will treat each form as **completely different tokens**.
- **Vocabulary explosion**: More tokens than necessary.
- **Data sparsity**: Meaning gets scattered across forms.
- **Weaker generalization**: Models fail on unseen variations.[
This is especially useful in:
- search engines
- document classification
- sentiment analysis
- topic modeling
- bag-of-words / TF-IDF features
## Stemming
Stemming is a rule-based process that chops words down to a root form.
Most stemmers follow simple suffix-stripping rules. The result **may not be a real word**.

- running → run
- studies → studi
- better → better
Example of rules: remove "ing"
remove "ed"
remove "s"

 What You Gain
- Extremely fast
- No external dictionaries
- Ideal for large-scale pipelines
 What You Lose
- Linguistic correctness
- Readable tokens
- Semantic clarity

## Lemmatization: Slower, Smarter, Meaning-Aware
Lemmatization reduces words to their **dictionary base form**, called a lemma.

It uses vocabulary and grammar rules.  
It understands parts of speech.  
It respects meaning.
- running → run
- studies → study
- better → good

 Advantages
- **Linguistically correct**
- Produces **real words**
- More accurate semantic normalization
Disadvantages
- **Slower**
- Requires **POS tagging**
- More complex

 In modern ML pipelines

For **deep learning models** like **BERT** or **GPT**, stemming/lemmatization are **often not needed** because:

- subword tokenization (WordPiece, BPE)
- contextual embeddings
handle word variations automatically.

But they are still **very useful for classical ML** pipelines like:
- **TF-IDF + logistic regression**
- **Naive Bayes**
- **SVM text classification**


## Stopwords
**Stopwords** are **very common words in a language that usually carry little semantic meaning** and are often **removed during text preprocessing**  (and, of, the)
Stopwords are **common grammatical words that usually don’t help distinguish documents**, so we often **remove them to simplify text for machine learning models**.

Good idea when using
Classical NLP methods:
- Bag of Words
- TF-IDF
- topic modeling
- search indexing
Often NOT removed in

Modern deep learning models:
- **BERT**
- **GPT**
- **RoBERTa**
Because:
- models learn **context**
- function words provide **syntactic information**
![[Pasted image 20260316203247.png]]


**BoW (Bag of Words)** is a simple and widely used technique in **Natural Language Processing (NLP)** for converting text into numerical features that machine learning models can understand.

---

## 🧠 Core idea

BoW represents a piece of text (sentence, document) as a **bag (multiset) of words**, ignoring:

- grammar
- word order
- syntax

It only keeps track of **which words appear and how often**.

## ⚙️ How it's used

BoW is commonly used as input for:
- Text classification (e.g., spam detection)
- Sentiment analysis
- Document clustering

Often combined with models like:
- Naive Bayes
- Logistic Regression
- SVM