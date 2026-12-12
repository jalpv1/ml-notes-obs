Before Attention, models like RNNs and LSTMs processed data sequentially (one word at a time). This led to the **"bottleneck problem"**: the model would "forget" the beginning of a long sentence by the time it reached the end.
In a technical interview, you must be able to explain the $Q$, $K$, and $V$ vectors. Think of it like a **search engine**:

- **Query ($Q$):** What I am looking for (the current word).
- **Key ($K$):** The labels of all words in the sequence (to match against the query).
- **Value ($V$):** The actual information contained in those words.
###### The Calculation Steps:
1. **Similarity:** Calculate the dot product of the Query with all Keys to get a "score."
2. **Scaling:** Divide by the square root of the dimension of the keys ($\sqrt{d_k}$) to prevent gradients from exploding.
3. **Softmax:** Apply a Softmax function to turn scores into probabilities (weights that sum to 1).
4. **Weighted Sum:** Multiply these weights by the Values.

The formula for **Scaled Dot-Product Attention** is:
$$Attention(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
[[Attention-calculation]]

Self vs Cross Attention
https://medium.com/@xiaxiami/self-attention-vs-cross-attention-from-fundamentals-to-applications-4b065285f3f8
https://www.linkedin.com/posts/damienbenveniste_what-is-the-difference-between-self-attention-activity-7211029906166624257-m0Wn/

Multi Head Attention
Think of **Multi-Head Attention (MHA)** as the "Parallel Processing" unit of the Transformer. If single-head attention is a person trying to read a book with one magnifying glass, Multi-Head Attention is like having eight specialists looking at the same page, each searching for something different.
##### 1. The Architecture: Split, Calculate, Combine

In MHA, we don’t just run the attention formula once on the high-dimensional embeddings. Instead, we "split" the work.

###### Step 1: The Linear Projection (The Split)
We take our original $Q, K,$ and $V$ (let's say they have a dimension of $d_{model} = 512$) and project them into $h$ smaller subspaces.
- If we have $h=8$ heads, each head works on a dimension of $d_k = 512 / 8 = 64$.
- We use different weight matrices $W_i^Q, W_i^K, W_i^V$ for every single head ($i=1 \dots 8$).

###### Step 2: Parallel Attention

Each of the 8 heads performs the **Scaled Dot-Product Attention** independently:

$$head_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

Because each head has its own weights, they each "learn" to look for different things.

###### Step 3: Concatenation

Once all 8 heads have finished, we glue their outputs back together (concatenate them). This brings us back to our original dimension ($64 \times 8 = 512$).
###### Step 4: Final Linear Transformation
We multiply the concatenated output by a final weight matrix $W^O$. This allows the model to "mix" the information captured by all the different heads.

---

##### 2. Why is this better than one big head?

An interviewer will likely ask: **"Why not just have one giant attention head with a 512-dimension?"**

The answer is **Representational Power**. In a single sentence, a word can have many different types of relationships:

- **Head 1 (Syntactic):** Focuses on the relationship between a verb and its subject.
    
- **Head 2 (Semantic):** Focuses on the relationship between a pronoun ("it") and its noun ("the dog").
    
- **Head 3 (Proximity):** Simply looks at the words immediately to the left and right.
    

By having multiple heads, the model can **simultaneously** attend to information from different representation subspaces at different positions. A single head would likely "average" these signals out, losing the nuance.

---

###### 3. Interview "Pro-Tips" and Nuances

##### The "Same Cost" Argument

You might be asked about the computational cost. Surprisingly, MHA with 8 heads of size 64 costs roughly the same as a single head of size 512. This is because the total number of operations remains similar; we are just dividing the work into smaller blocks that can be processed in parallel.

##### The Math Summary

$$\text{MultiHead}(Q, K, V) = \text{Concat}(head_1, \dots, head_h)W^O$$

where:

$$head_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)$$

---

##### 4. Analogy for the Interview

Imagine you are evaluating a **House Listing**.
- **Head 1** focuses on the **price** compared to the neighborhood.
- **Head 2** focuses on the **distance** to your workplace.
- **Head 3** focuses on the **architectural style**.

If you only had "One Head," you’d just get a single "vibe" score. With "Multi-Head," you get a detailed breakdown of all three factors simultaneously, which you then combine to make your final decision.

Does the "Split-Calculate-Combine" flow make sense, or would you like to see how the matrix dimensions change at each step?
