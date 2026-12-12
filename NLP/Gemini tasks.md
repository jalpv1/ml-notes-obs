| **Milestone** | **Key PyTorch Concept**            | **NLP Concept**        |
| ------------- | ---------------------------------- | ---------------------- |
| **Phase 1**   | `requires_grad=True`               | Linear mapping         |
| **Phase 2**   | `torch.utils.data.Dataset`         | Tokenization & Padding |
| **Phase 3**   | `nn.ModuleList` & Einsum           | Self-Attention         |
| **Phase 4**   | `optimizer.step()` & `zero_grad()` | Cross-Entropy Loss     |
| **Phase 5**   | Inference mode (`torch.no_grad`)   | Beam Search & BLEU     |

Deep-diving into PyTorch and NLP requires moving past simple tutorials and getting your hands dirty with **tensor manipulation, custom training loops, and attention mechanisms.**

This assignment is designed to take you from "zero" to "building a Transformer from scratch."

---

## The Project: Building a "Sentiment-Aware" Neural Machine Translator

Instead of a basic classifier, you will build a system that translates text while preserving or identifying emotional nuance. This forces you to handle sequences, embeddings, and complex architectures.

### Phase 1: The Foundations (Tensors & Autograd)

**The Goal:** Understand how PyTorch calculates gradients without using high-level modules.

- **Task:** Implement a simple Linear Regression model using only `torch.Tensor` and `torch.autograd`.
    
- **Challenge:** Do not use `torch.nn.Linear` or `torch.optim`. Manually define your weights $W$ and bias $b$, and update them using:
    
    $$W = W - \eta \cdot \nabla_W L$$
    
- **Validation:** Plot your loss curve. If it doesn't go down, your manual backprop is broken.
    

---

### Phase 2: Data Engineering (NLP Preprocessing)

**The Goal:** Master the `Dataset` and `DataLoader` classes—the most underrated part of PyTorch.

- **Task:** Use the **Multi30k** dataset (German to English).
    
- **Requirements:**
    
    1. Create a custom **Vocabulary** class to map tokens to indices.
        
    2. Implement **Padding**: Ensure batches of sentences with different lengths can fit into a single tensor.
        
    3. Implement **Numericalization**: Convert text to `LongTensor`.
        
- **Why?** In real-world NLP, 70% of your bugs will come from mismatched tensor shapes in the DataLoader.
    

---

### Phase 3: The Architecture (Sequence-to-Sequence)

**The Goal:** Understand how information flows through time and attention.

- **Task:** Build a **Transformer Encoder-Decoder** from scratch using `torch.nn`.
    
- **Core Components to Implement:**
    
    - **Multi-Head Attention:** Break the input into multiple "heads" to learn different contextual relationships.
        
    - **Positional Encoding:** Since Transformers don't have recurrence (like RNNs), you must inject "position" into the embeddings using Sine and Cosine functions.
        
    - **Masking:** Implement "Look-ahead masking" so the decoder cannot "cheat" by looking at future words during training.
        

---

### Phase 4: The Training Loop & Optimization

**The Goal:** Move beyond `model.train()` and understand what happens under the hood.

- **Task:** Write a robust training script.
    
- **Requirements:**
    
    - **Label Smoothing:** Use `nn.CrossEntropyLoss` with smoothing to prevent the model from becoming too overconfident.
        
    - **Gradient Clipping:** Use `torch.nn.utils.clip_grad_norm_` to prevent "exploding gradients" during backprop.
        
    - **Checkpointing:** Save the model state dict only if the validation loss improves.
        

---

### Phase 5: Evaluation & Inference

**The Goal:** Turn your tensors back into human language.

- **Task:** Implement **Beam Search** decoding.
    
- **The Difference:** Instead of just picking the most likely next word (Greedy Search), keep the top $k$ sequences alive at each step. This significantly improves translation quality.
    
- **Metric:** Calculate the **BLEU Score** for your model on the test set.
    

---

### Summary Checklist for Success

|**Milestone**|**Key PyTorch Concept**|**NLP Concept**|
|---|---|---|
|**Phase 1**|`requires_grad=True`|Linear mapping|
|**Phase 2**|`torch.utils.data.Dataset`|Tokenization & Padding|
|**Phase 3**|`nn.ModuleList` & Einsum|Self-Attention|
|**Phase 4**|`optimizer.step()` & `zero_grad()`|Cross-Entropy Loss|
|**Phase 5**|Inference mode (`torch.no_grad`)|Beam Search & BLEU|

**Would you like me to provide a boilerplate code template for the custom Dataset class in Phase 2 to get you started?**