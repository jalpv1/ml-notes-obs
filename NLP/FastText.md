Unlike Word2Vec and GloVe, which treat each word as an atomic unit, FastText breaks words into **subword components** (n-grams) and learns embeddings for these subwords. This allows it to generate embeddings for words that were not seen during training (Out-of-Vocabulary or OOV words).

The final embedding of “playing” is computed as the **sum or average of the embeddings of its subwords**.
- `"pla"`, `"lay"`, `"ayi"`, `"yin"`, `"ing"`
- The final embedding of “playing” is computed as the **sum or average of the embeddings of its subwords**.

A. Handling "Out of Vocabulary" (OOV) Words
This is fastText's superpower.
- **Word2Vec:** If it encounters a word it didn't see during training (like "bio-remediation"), it crashes or gives you a generic "unknown" vector. 
- **fastText:** It looks at the chunks. Even if it hasn't seen "bio-remediation," it probably knows "bio-", "reme-", and "-ation". It can construct a highly accurate vector for a word it has **never seen before**.
B. Better for Morphologically Rich Languages

Languages like **Turkish, Finnish, or German** create complex words by stacking prefixes and suffixes (e.g., German: _Rindfleischetikettierungsüberwachungsaufgabenübertragungsgesetz_). Word2Vec struggles here because these long words are rare. fastText excels because it learns from the pieces.

C. Robustness to Typos

If someone writes **"coofee"** instead of "coffee," fastText still recognizes most of the character n-grams, so the resulting vector will still be very close to the correct "coffee" vector.


https://medium.com/@abhishekjainindore24/fasttext-embedding-technique-9b5d1fba4b50
**The Architecture Flow:**

1. **Input:** A word is broken into its n-grams.
    
2. **Lookup:** Each n-gram has its own vector in a massive lookup table.
    
3. **Hidden Layer (The Sum):** Instead of just picking one vector, the model **sums** (or averages) the vectors of all its n-grams. This sum becomes the "Hidden Layer" representation of the word.
    
4. **Output:** This summed vector is then used to predict context words (using Negative Sampling, just like Skip-gram).

### 2. The Mathematical Representation

The score s(w,c) between a target word w and a context word c is no longer a simple dot product of two word vectors. It is the sum of the dot products of all n-grams Gw​ of the target word:

s(w,c)=g∈Gw​∑​zg⊤​vc​

Where:

- Gw​⊂{1,…,G} is the set of n-grams appearing in word w.
    
- zg​ is the vector representation for n-gram g.
    
- vc​ is the vector representation for the context word c.
    

---

### 3. fastText for Text Classification

Beyond word embeddings, fastText is famous for its **Classifier Architecture**. It is designed to be as accurate as Deep Learning models (like CNNs or LSTMs) but orders of magnitude faster.

- **Input Layer:** N-grams of the entire document.
    
- **Hidden Layer:** A "Global Average Pooling" layer that collapses all word/n-gram vectors into a single vector representing the whole document.
    
- **Output Layer:** A **Hierarchical Softmax** layer that predicts the label (e.g., "Spam" vs "Not Spam").


---

### 4. Key Performance Tricks

To make this architecture work at scale, Facebook researchers implemented two specific optimizations:

1. **Hashing Trick:** Because a language can have millions of unique n-grams, fastText doesn't store a 1:1 mapping. It uses a **hashing function** to map n-grams into a fixed-size table (typically 2 million rows). This keeps the memory usage manageable.
    
2. **Hierarchical Softmax:** Instead of evaluating every possible label in a classification task, it uses a tree structure (Huffman Tree). This turns a $O(V)$ complexity problem into $O(\log V)$, making it possible to classify text into thousands of categories in milliseconds.
    

### Summary: Word2Vec vs. fastText Architecture