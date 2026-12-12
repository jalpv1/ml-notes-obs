| **Feature**        | **Prefill Phase**        | **Decoding Phase**           |
| ------------------ | ------------------------ | ---------------------------- |
| **Input**          | Your whole prompt        | The single previous word     |
| **Processing**     | Parallel (all at once)   | Sequential (one by one)      |
| **Main Task**      | Building the KV Cache    | Reading from the KV Cache    |
| **GPU Bottleneck** | **Compute** (Math speed) | **Bandwidth** (Memory speed) |
In modern Transformer inference (using KV Cache), the work is split into these two distinct stages because the way the GPU handles data changes completely between "reading" and "writing."

---

## 1. The Prefill Phase (The "Reader")

This happens the moment you hit "Enter" on your prompt. The model needs to "digest" everything you just typed.

- **How it works:** The model takes your entire prompt (e.g., 500 words) and processes them all at once, in **parallel**.
    
- **The Math:** It calculates the **Keys ($K$)** and **Values ($V$)** for every single word in your prompt and stores them in the **KV Cache**.
    
- **Hardware Impact:** This is **Compute-Bound**. Because the GPU is processing many tokens simultaneously, it can fully utilize its thousands of cores. It is very fast per token, but it uses a lot of raw processing power.
    

---

## 2. The Decoding Phase (The "Writer")

Once the model understands your prompt, it starts generating the response. This is the part where you see words appearing on your screen one by one.

- **How it works:** The model generates **exactly one token** at a time. To generate the next word, it must wait for the current word to be finished.
    
- **The Math:** It doesn't re-read your prompt. Instead, it looks at the **newest token** and compares it against the **KV Cache** (the "memory" created during the Prefill phase) to decide what comes next.
    
- **Hardware Impact:** This is **Memory-Bound**. The GPU cores are actually sitting idle most of the time, waiting for the "KV Cache" data to be fetched from the memory (VRAM). This is why generating a long essay feels slower than the initial "understanding" of your long prompt.