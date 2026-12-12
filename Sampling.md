When a Large Language Model (LLM) generates text, it assigns a probability to every possible token in its vocabulary. **Sampling** is the process of choosing the next token from this probability distribution.

Depending on the sampling method used, you can make the model's output highly predictable (deterministic) or varied and "creative" (stochastic).

---

## 1. Deterministic Methods (Low Variety)

These methods prioritize the most likely next token to ensure consistency and factual accuracy.

- **Greedy Search:** The simplest method, where the model always selects the single token with the highest probability. It is fast but can lead to repetitive loops.
    
- **Beam Search:** An extension of greedy search that tracks multiple possible sequences (beams) at once. It selects the sequence with the highest total probability, making it better for structured tasks like translation or summarization.
    

---

## 2. Basic Sampling Methods (Higher Variety)

These introduce randomness by choosing from a pool of likely candidates rather than just the top one.

- **Top-K Sampling:** Limits the selection to the $K$ most probable tokens. For example, if $K=50$, the model only considers the top 50 candidates, effectively filtering out "noise" from highly unlikely words.
    
- **Top-P (Nucleus) Sampling:** Instead of a fixed number of words, it selects the smallest set of tokens whose cumulative probability exceeds a threshold $P$ (e.g., 0.90). This is **adaptive**; if the model is very confident, the pool of words is small, but if it is uncertain, the pool expands.
    

---

## 3. The "Flavor" Knobs

These parameters adjust the underlying math before the final token is chosen.

- **Temperature ($T$):** Controls the "confidence" of the distribution.
    
    - **Low ($T < 1$):** Makes the most likely words even more likely (sharpening the distribution), leading to focused and conservative text.
        
    - **High ($T > 1$):** Flattens the distribution, giving unlikely words a better chance and making the model more "creative" or unpredictable.
        
- **Min-P Sampling:** A modern alternative to Top-P that only considers tokens with a probability of at least a certain percentage relative to the top token. It is often praised for maintaining coherence even at very high temperatures.
    

---

## 4. Penalty Parameters

These are used to fix specific stylistic issues during generation.

- **Repetition/Frequency Penalty:** Lowers the probability of tokens that have already appeared in the text to prevent the model from getting "stuck" saying the same phrase over and over.
    
- **Presence Penalty:** Encourages the model to talk about new topics by penalizing any token that has appeared at least once.
    

### Summary Table

|**Method**|**Best For**|**Main Advantage**|
|---|---|---|
|**Greedy**|Factual Q&A, Code|High precision, very fast.|
|**Beam Search**|Translation, Summarization|Better global coherence than greedy.|
|**Top-K**|General Chat|Prevents the model from picking nonsense words.|
|**Top-P**|Creative Writing|Adapts to the model's confidence level.|
|**Min-P**|High-Temperature Tasks|Best balance of variety and coherence.|