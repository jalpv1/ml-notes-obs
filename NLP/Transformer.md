## Embeddings

The Embedding layer is essentially a massive **lookup table** of trainable weights. If your vocabulary size is 50,000 and your embedding dimension ($d_{model}$) is 512, this table is a matrix of $50,000 \times 512$.

---
Capturing Semantic Meaning

Unlike "One-Hot Encoding" (where every word is just a 0 or 1 and has no relationship to others), **Dense Embeddings** place words with similar meanings close together in high-dimensional space.

In a well-trained embedding space:

- **Synonyms** (e.g., "Big" and "Huge") will have vectors that point in nearly the same direction.
- **Analogies** often emerge as geometric shifts. A famous example is:
$$\text{Vector("King")} - \text{Vector("Man")} + \text{Vector("Woman")} \approx \text{Vector("Queen")}$$
---

## 3. The "Learned" Nature - encoder

One of the most important things about embeddings in a Transformer is that they are **parameters** learned during training.

1. At the start, embeddings are **randomized**. The model has no idea that "Coffee" and "Tea" are related.
2. As the model trains (e.g., on Wikipedia or the web), it adjusts these vectors based on the company they keep (Context).
3. Eventually, the model "learns" the nuances of language because words that appear in similar contexts end up with similar vector representations.
## 4. Why 512 (or more) Dimensions?

You might wonder why we use 512, 768, or even 4096 dimensions. A single word has many "facets" of meaning:

- **Part of speech:** Is it a noun or a verb?
    
- **Sentiment:** Is it positive or negative?
    
- **Concreteness:** Is it a physical object or an abstract idea?
    

By having hundreds of dimensions, the model can dedicate different "sub-spaces" of the vector to track these different linguistic features simultaneously.
## 5. Summary: Embedding vs. Hidden State

It’s helpful to distinguish between two types of "vectors" in the Transformer:

- **Input Embedding:** The static representation of a word _before_ it talks to its neighbors.
    
- **Contextualized Representation (Hidden State):** The vector _after_ it has passed through the Attention layers. This is where the word "Bank" changes depending on whether the sentence is about a river or money.

Calculation
- Modern Transformers use **Sub-word Tokenization** (like BPE or WordPiece).
- Each unique token in the model’s vocabulary is assigned a specific **Integer ID**.

Inside the Transformer, there is a massive matrix called the **Embedding Weight Matrix** ($W_e$).
- **Rows:** Equal to the Vocabulary Size (e.g., 50,257 for GPT-2).
- **Columns:** Equal to the Embedding Dimension ($d_{model}$) (e.g., 768 or 1024).
Initially, this matrix is filled with **random numbers**. As the model trains, these numbers are adjusted via backpropagation so that the vectors actually represent meanings.
##### The Math
If you have a token ID, you can represent it as a **One-Hot Vector** ($x$). This is a vector where every entry is $0$ except for the index of your token, which is $1$.
The input embedding ($E$) is calculated as:

$$E = x \cdot W_e$$
In theoretical deep learning, we treat the input as a **one-hot encoded vector**.
If your vocabulary size is 10,000, the word "Apple" might be represented as a vector of 10,000 zeros with a single `1` at index 42.
To get the embedding, you multiply this row vector by the **Weight Matrix** ($W_e$):

$$E = [0, 0, \dots, 1, \dots, 0] \times \begin{bmatrix} w_{1,1} & \dots & w_{1,512} \\ \vdots & \ddots & \vdots \\ w_{42,1} & \dots & w_{42,512} \\ \vdots & \ddots & \vdots \end{bmatrix}$$

This multiplication "filters" the matrix and spits out the 42nd row. While mathematically elegant, it is **incredibly wasteful** for a computer to multiply thousands of zeros just to get one row.
Reality
In a real Transformer, the computer skips the math entirely. It treats the Embedding Matrix like a **Simple List** or an **Array**.
- **Step 1:** The code sees the Token ID (e.g., `42`).
- **Step 2:** It uses that ID as an **index** (like looking up a page number in a book).
- **Step 3:** It fetches the memory address where Row 42 is stored and copies those values.
By using a **Lookup Table** (implemented as `nn.Embedding` in PyTorch), the "calculation" of an input embedding happens in **constant time**—it's nearly instantaneous regardless of how big your vocabulary is.

 ### Positional Encoding 
Since Transformers don’t use recurrence (like RNNs) or convolutions (like CNNs), they have no inherent sense of the order of words. If you shuffle the words in a sentence, the **Self-Attention** mechanism would see them exactly the same way.

**Positional Encoding** is the solution: it injects information about the relative or absolute position of tokens into the input embeddings.

## 1. How it Works

Think of Positional Encoding as a unique "signature" added to each word’s vector. This signature tells the model: _"I am the word at position 0,"_ or _"I am the word at position 5."_

Instead of just adding a simple integer ($1, 2, 3...$), which could get massive in long sequences and confuse the model, the original Transformer uses **sine and cosine functions** of different frequencies.

---

## 2. The Mathematical Formula

The encoding for a position $pos$ and dimension $i$ is calculated as:

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

- **$pos$**: The position of the word in the sequence.
    
- **$i$**: The index of the dimension in the embedding vector.
    
- **$d_{model}$**: The total size of the embedding vector.
    

---

## 3. Why use Sines and Cosines?

Researchers chose these periodic functions for a few brilliant reasons:

- **Bounded Values:** The values always stay between $-1$ and $1$, keeping the data normalized.
    
- **Relative Relationships:** Because of trigonometric identities, for any fixed offset $k$, $PE_{pos+k}$ can be represented as a linear function of $PE_{pos}$. This helps the model learn to attend to words based on their relative distance.
    
- **Extrapolation:** It theoretically allows the model to handle sequences longer than those seen during training because the wave patterns continue indefinitely.
    

---

## 4. Integration

The Positional Encoding is **added** (not concatenated) directly to the Input Embedding.

> **Input to Transformer** = **Word Embedding** + **Positional Encoding**

Because the encoding is added, the model has to learn to distinguish between the "meaning" of the word (from the embedding) and its "location" (from the encoding) during training.

---

### Modern Variations

While the original "Sinusoidal" encoding is classic, many modern models use different versions:

- **Learned Positional Embeddings:** Models like BERT learn a specific vector for each position index during training.
    
- **RoPE (Rotary Positional Embeddings):** Used in models like Llama, this rotates the embeddings in a way that naturally captures relative positions more effectively.
    

Are you looking to implement this in code (like PyTorch or NumPy), or are you more interested in how the model actually "decodes" these signals?

[[Decoder]]
[[Encoder]]

Context window
The [context window in LLMs](https://www.datacamp.com/blog/context-window) refers to the range of text (in terms of tokens or words) that the model can consider at once when generating or understanding language. The significance of the context window lies in its impact on the model's ability to generate logical and relevant responses.

Generally, a larger context window allows the model to consider more context, leading to better understanding and text generation, especially in complex or lengthy conversations. However, it also increases computational requirements, making it a balance between performance and efficiency.
