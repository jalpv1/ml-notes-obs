**FLOPS** (Floating Point Operations Per Second
![[Pasted image 20260616182325.png]]


Given queries Q, keys K, values V (each of shape N×d), attention computes:

**Attention(Q, K, V) = softmax(QKᵀ / √d) · V**

This involves:

- Computing QKᵀ: O(N²·d) time, and the N×N matrix requires O(N²) memory
- Running softmax over N² entries
- Multiplying by V: another O(N²·d) pass

For N=4096, the attention matrix alone is 4096² = 16M entries × 4 bytes = 64MB _per layer per head_. GPT-4 has 128 heads × 96 layer

FlashAttention
**Core idea:** Never materialize the full N×N attention matrix. Recompute it in tiles that fit in SRAM.

Before FlashAttention, standard attention implementations were **memory-bound** (or I/O-bound). The GPU spent more time waiting for the $N \times N$ attention matrix to read/write to its memory than it did actually calculating the math

A GPU has two primary types of memory:

1. **HBM (High-Bandwidth Memory):** Massive capacity (e.g., 80GB), but relatively slow access speeds.
2. **SRAM:** Tiny capacity (e.g., 20MB per streaming multiprocessor), but blazingly fast.
Standard attention writes the intermediate results ($Q \times K^T = A$) to HBM, reads $A$ back to apply `softmax`, writes it back to HBM, and then reads it back to multiply by $V$. Standard attention is bottlenecked not by computation but by memory bandwidth — constantly reading and writing that N×N matrix from/to HBM.

![[Pasted image 20260610213308.png]]
Flash attention is an algorithm that reorders attention operations
to optimally utilize the advantages of each GPU subunit.
FlashAttention uses a _tiling + recomputation_ strategy:

1. Split Q into row tiles and K, V into column tiles.
![[Pasted image 20260616183334.png]]

2. For each (Q-tile, K-tile) pair:
    - Load both tiles into SRAM (on-chip)
    - Compute the local dot products QKᵀ within that tile. Do not store the O(n2) intermediate results during the forward
pass. Instead, compute them on the fly during
    - Accumulate a running softmax using a numerically stable online algorithm (the _safe softmax_ trick with running max `m` and running sum `ℓ`)
    - Update the output accumulator O
3. Never write the N×N matrix to HBM — only the final O goes back.
Dynamic Softmax
The standard softmax for a vector $x$ is:

$$\text{softmax}(x)_i = \frac{e^{x_i}}{\sum_j e^{x_j}}$$

To prevent numerical overflow (numbers getting too big for the computer to handle), we subtract the maximum value $m = \max(x)$:

$$\text{softmax}(x)_i = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}} = \frac{e^{x_i - m}}{\ell}$$

Where $\ell$ is the normalizing sum of exponentials (the denominator).

**The catch:** If you are processing data in chunks (tiles), you don't know the _true_ maximum $m$ or the _true_ sum $\ell$ of the whole sequence until you've seen all the tiles.

Solution: _"I just found a new maximum value in this current tile. Let me correct my previous running statistics so everything stays mathematically accurate."_


For each tile block:
  m_new = max(m_old, max(s_tile))
  ℓ_new = e^(m_old - m_new) * ℓ_old + sum(exp(s_tile - m_new))
  O_new = (ℓ_old * e^(m_old - m_new) * O_old + exp(s_tile - m_new) @ V_tile) / ℓ_new

**Complexity:** Still O(N²) in FLOPs (the math is the same), but **IO complexity drops from O(N²) to 
O(N²/M)** where M is the SRAM size. In practice: 2–4× faster on A100, and crucially, **memory usage goes from O(N²) to O(N)** — the matrix is never stored.



Sparse Transformer/Attention

**Core idea:** Don't let every token attend to every other token. Use a fixed sparse pattern that still "covers" the sequence efficiently.

Standard attention has a dense N×N attention matrix. Sparse Transformer restricts each token to attend to only a subset of O(√N) or O(log N) other tokens, while ensuring information can still flow between any two positions via multi-hop paths across layers.

**Two key patterns:**
Strided Attention:
In this pattern, a single attention head is doing double duty. For any given token $i$:
- **The Local Window:** It looks at a small, continuous block of immediate neighbors (size $l$). This handles the immediate syntactic context (like matching an adjective to a noun).
- **The Stride:** It also looks at tokens at fixed intervals (every $l$-th token) across the entire sequence.
If you visualize this as a matrix, instead of filling in every cell (dense), you get a thick diagonal line (the local window) with periodic vertical lines slicing through the rest of the matrix (the stride).

**Fixed attention:** 
**Fixed Attention** delegates the work across different heads in the transformer layer:
- **Head A** focuses _purely_ on the local window.
- **Head B** focuses _purely_ on the global stride (fixed positions).

**Complexity:** O(N · √N) = O(N^1.5). For N=8192, that's ~738K vs 67M connections — nearly 100× fewer operations.

The catch: you need custom CUDA kernels because standard matrix multiplication assumes dense matrices. Sparse matrix operations on GPUs are non-trivial to make efficient.