**Let’s unpack these four models in deep, architectural detail. We will break down exactly how they manipulate the standard attention equation to achieve their speedups.

To set the stage, remember the standard Attention equation that they are all trying to fix:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Where $Q, K, V \in \mathbb{R}^{n \times d}$. Multiplying $Q (n \times d)$ by $K^T (d \times n)$ creates an intermediate matrix of size **$n \times n$**. If $n = 100,000$ tokens, that matrix holds 10 billion elements for just _one_ head in _one_ layer.

## 1. Reformer: Hashing & Memory Tricks

The Reformer attacks the problem on two fronts: reducing the $O(n^2)$ compute via intelligent sorting, and reducing VRAM usage via reversible math.

### Mechanism A: Locality-Sensitive Hashing (LSH)

In standard attention, a query token computes a dot-product with every single key token because it doesn't know ahead of time which keys will yield a high attention score. Reformer assumes that most keys will end up with a near-zero softmax score anyway, so why compute them?

1. **Shared $Q$ and $K$ Matrices:** Reformer forces the projection weights for Queries and Keys to be identical ($W_Q = W_K$). Therefore, a token’s query vector and key vector are identical ($q_i = k_i$).
    
2. **Angular LSH Hashing:** Imagine a high-dimensional space containing all your token vectors. Reformer superimposes a random grid of hyperplanes (like slicing a sphere into pie wedges). Each wedge is a "bucket". Tokens that point in roughly the same direction fall into the same bucket.
    
3. **Sorting and Chunking:** * The model sorts tokens by their bucket ID. Tokens that are highly relevant to each other are now adjacent.
    
    - To keep parallelization perfectly uniform on modern hardware (like GPUs), it chops this sorted sequence into fixed-size **chunks** ($n_C$).
        
4. **Restricted Attention:** A token only computes attention with other tokens that share its **same bucket** within its own chunk or the immediately preceding chunk.
    

> **Complexity Shift:** Instead of searching all $n$ tokens, a token searches a small, constant bucket size, dropping compute complexity to **$O(n \log n)$**.

### Mechanism B: Reversible Residual Layers

During deep learning training, a GPU must store the output activations of _every single layer_ during the forward pass. Why? Because it needs those numbers to compute the gradients during the backward pass. This is what causes Out-Of-Memory (OOM) errors.

Reformer implements **RevNets (Reversible Residual Networks)**. Instead of a standard layer outputting $y = x + F(x)$, the layer splits the input into two pathways ($x_1, x_2$) and processes them like a zipper:

$$y_1 = x_1 + F(x_2)$$

$$y_2 = x_2 + G(y_1)$$

During the backward pass, the GPU doesn't need to have saved $x_1$ and $x_2$ in memory. It can mathematically _re-construct_ them completely on the fly by running the equations in reverse:

$$x_2 = y_2 - G(y_1)$$

$$x_1 = y_1 - F(x_2)$$

> **Result:** This drops the memory footprint of storing activations from $O(\text{layers} \times n)$ to just $O(n)$, allowing you to train incredibly deep models on a single GPU.

## 2. Longformer: The Structural Heuristic

Longformer abandons complex mathematical hashing and uses a structural heuristic: **text is inherently local**. In a 10,000-word essay, a word in paragraph 1 rarely needs to compute exact attention with a word in paragraph 50.

```
Local (Sliding Window):     [X] [X] [X] [Token] [X] [X] [X]
Global (Anchored Token):    [CLS] -----------------------> Attends to EVERYTHING
```

### Mechanism A: Sliding Window (Local) Attention

Longformer restricts the attention matrix to a diagonal band. Given a window size $w$, a token at index $i$ only computes attention with tokens from $i - w/2$ to $i + w/2$.

- If $w = 512$, the computation per token is fixed at 512 operations, regardless of whether the document is 1,000 or 1,000,000 words long.
    
- **Stacking Effect:** Even though Layer 1 only looks at a window of 512, Layer 2 looks at Layer 1's outputs. By the time you reach Layer 30, the top layers have a "receptive field" that covers tens of thousands of tokens, mimicking global attention via a multi-hop network.
    

### Mechanism B: Global Attention

Local attention breaks down on tasks like QA (Question Answering) or Classification, where the model needs to reference a specific instruction or a `[CLS]` token across the whole text.

Longformer allows you to specify a few **Global Tokens**.

- A global token attends to _every_ single token in the entire sequence.
    
- _Every_ token in the sequence attends back to the global token.
    
- Because you only select a tiny handful of these (e.g., just the question tokens), the computational addition is minimal.
    

> **Complexity Shift:** The attention matrix changes from a dense $n \times n$ square to a sparse matrix containing a thin diagonal band plus a few fully populated rows/columns. Total complexity scales linearly at **$O(n \times w)$**.

## 3. Linformer: Low-Rank Matrix Projection

Linformer is built on a fundamental mathematical insight from linear algebra: if you look at the $n \times n$ attention matrix generated by a real-world Transformer, it is incredibly redundant. Most rows are highly correlated, meaning the matrix has a very **low intrinsic rank**.

If the matrix is low-rank, you can project it into a smaller space without losing vital information (similar to how a JPEG compresses an image).

```
Standard:  Q (n x d)  x  K^T (d x n)             --> Matrix size: n x n
Linformer: Q (n x d)  x  (E x K)^T (d x k)       --> Matrix size: n x k
```

### The Mechanism

Linformer introduces two fixed projection matrices, $E$ and $F$, of size **$k \times n$**, where $k$ is a chosen, fixed downsampling dimension (e.g., $k = 128$ or $256$), completely independent of sequence length $n$.

1. Before multiplying with $Q$, the Key matrix $K (n \times d_k)$ is pre-multiplied by $E (k \times n)$. This compresses the Keys down to $EK \in \mathbb{R}^{k \times d_k}$.
    
2. The Value matrix $V (n \times d_v)$ is pre-multiplied by $F (k \times n)$, compressing it to $FV \in \mathbb{R}^{k \times d_v}$.
    
3. The new attention equation becomes:
    

$$\text{LinformerAttention} = \text{softmax}\left(\frac{Q(EK)^T}{\sqrt{d_k}}\right)FV$$

Look at the matrix dimensions of that multiplication:

- $Q \in \mathbb{R}^{n \times d_k}$ multiplied by $(EK)^T \in \mathbb{R}^{d_k \times k}$ yields an intermediate matrix of size **$n \times k$**.
    

> **Complexity Shift:** Because $k$ is a constant overhead that does not grow when the document length $n$ grows, the computation scales perfectly linearly at **$O(n \times k) \rightarrow O(n)$**.

## 4. Performer: Bypassing Softmax via Kernels

The Performer is perhaps the most mathematically sophisticated of the four. It tackles a strict limitation of Linformer: Linformer requires a fixed sequence length during training because the projection matrices $E$ and $F$ are tied to a maximum $n$. Performer avoids this entirely.

### The Bottleneck: The Softmax "Wall"

In standard attention, we want to multiply $(Q K^T) V$. We _wish_ we could use the associative property of matrix multiplication to shift the parentheses and calculate $Q (K^T V)$ instead.

If we could do that, $K^T (d \times n) \times V (n \times d)$ would yield a tiny $d \times d$ matrix. Multiplying $Q$ by that would take next to no time.

- **The Problem:** The $\text{softmax}()$ function sits right in the middle: $\text{softmax}(Q K^T) V$. Softmax applies an exponential function to the combinations of $Q$ and $K$, mathematically locking them together. You _must_ compute the $n \times n$ matrix first.
    

### The Mechanism: FAVOR+ (Kernel Approximation)

The creators of Performer used a kernel trick to find an algebraic workaround. They discovered a randomized mapping function, $\phi(x)$, that can approximate the exponential nature of the softmax function for individual vectors.

Instead of computing softmax after multiplying the matrices, they apply the function $\phi$ to $Q$ and $K$ _before_ they touch each other:

$$\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) \approx \phi(Q)\phi(K)^T$$

Where $\phi(Q) \in \mathbb{R}^{n \times r}$ and $\phi(K) \in \mathbb{R}^{n \times r}$, and $r$ is a chosen number of random features.

Because the non-linear softmax operation has been decoupled into two separate linear matrices, we can finally shift our parentheses using standard algebra:

$$\text{PerformerAttention} = \phi(Q) \left( \phi(K)^T V \right)$$

1. The model computes $\phi(K)^T (r \times n) \times V (n \times d_v)$, which results in a small matrix of size **$r \times d_v$**.
    
2. It then multiplies $\phi(Q) (n \times r)$ by that $r \times d_v$ result.
    

> **Complexity Shift:** The giant $n \times n$ matrix is completely eliminated from existence. The computational complexity becomes **$O(n \times d \times r)$**, which scales perfectly linearly with sequence length $n$.**


Models like **Performer** and **Reformer** used complex math tricks that looked beautiful on paper (dropping complexity to $O(n)$), but they actually ran _slower_ on Nvidia GPUs because the hardware wasn't optimized for their specific type of math.