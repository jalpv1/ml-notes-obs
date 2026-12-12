❒ Large language model – A Large Language Model (LLM) is a model that has
a large number of parameters and achieves remarkable performance across various NLP tasks.


The lifecycle of an LLM is done in three steps:

![[Pasted image 20260617190742.png]]


**Response generation**
Notations – Autoregressive models generate output text one token at a time.
Given the model’s raw predicted probabilities, the goal is to determine which token should be generated next.
![[Pasted image 20260617192639.png]]

Greedy search – Greedy search is a method that chooses the next word bwt+1
to be the most probable word
Temperature = 0
![[Pasted image 20260617194110.png]]


**Pros:** Fast, deterministic (you'll get the exact same answer every time), and great for factual tasks like math or coding
Cons:
 - The generated text is not necessarily globally optimal, as there is no guarantee
that the resulting response has the highest overall probability.
• The response may lack creativity, as the model always selects the token with
the highest predicted probability without exploring other, less probable but
potentially valuable, options.

Beam search – 
Instead of just picking the _one_ best word, it keeps track of a set number of paths (called the **beam width**, or $B$).

If the beam width is 3, the model tracks the top 3 most likely word combinations at every step. At the very end, it chooses the overall chain with the highest cumulative probability.

- **Pros:** Usually produces higher quality, more coherent text than greedy search.
- **Cons:** It is computationally expensive (it has to track multiple paths) and can still result in generic, robotic-sounding text if the beam width is too high.

Sampling-based generation
Sampling introduces randomness—it lets the model occasionally pick less likely words to make things interesting. 

![[Pasted image 20260617195707.png]]
![[Pasted image 20260617195750.png]]
![[Pasted image 20260617195810.png]]
Technically, temperature scales the raw log-probabilities before they are turned into percentages:

$$P(x_i) = \frac{e^{z_i / T}}{\sum_{j} e^{z_j / T}}$$
- **Low Temperature (< 0.5):** Flattens out the low probabilities and exaggerates the high ones. The model becomes highly confident, predictable, and conservative (similar to greedy search).
![[Pasted image 20260617200409.png]]

- **High Temperature (> 1.0):** Flattens the whole distribution, making all words more equal. The model becomes creative, chaotic, and more prone to making things up (hallucinating)
![[Pasted image 20260617200333.png]]
- 

Pure sampling with a high temperature can sometimes pull a completely nonsensical word out of left field. To prevent this, we use filters like Top-k and Top-p to cut off the "long tail" of bad options before sampling.

When an LLM is about to generate the next word, it assigns a probability percentage to **every single word it knows** (which can be over 50,000 words).

Usually, there are 3 to 5 words that make total sense, a handful that _might_ work, and a massive, trailing mountain of thousands of words that make absolutely zero sense. This massive group of useless words is called **"the long tail."**

If you use pure **Temperature** sampling without filters, you are telling the AI: _"Pick a word based on its percentage, but add some randomness."_ Even if a completely nonsensical word (like "banana" in a sentence about rocket science) has a tiny $0.0001\%$ chance of being picked, pure sampling means there is still a non-zero chance the AI will accidentally pick it. If it picks just one bad word from the long tail, the entire sentence ruins itself, and the AI starts generating gibberish.

**Top-k and Top-p act as security guards. They chop off that long tail of bad options _before_ the model has a chance to sample anything.** 

Top-k Sampling

The model sorts all possible words by probability and **only considers the top $k$ choices**. If $k=50$, it throws away everything except the 50 most likely words, then samples among those 50.
![[Pasted image 20260617200443.png]]

Top-p (Nucleus) Sampling

Instead of a fixed number of words, Top-p looks at the **cumulative probability**. It dynamically grabs the smallest pool of words whose total percentages add up to $p$ (e.g., $p=0.90$, or the top 90%).

If the model is very confident, the pool might only be 2 or 3 words. If it's unsure, the pool might expand to 100 words. This makes it much more adaptable than Top-k.
![[Pasted image 20260617200456.png]]
 
 **Context Window**
> **Definition:** The maximum amount of data (text, code, or media) that a Large Language Model (LLM) can process, remember, and consider at any given moment during a single interaction. It acts as the AI's active "working memory" and includes both your input prompt and the AI's generated output.

 **Context Length**
> **Definition:** The specific numerical limit or capacity of a model's context window, typically measured in **Tokens (T)**. It defines the exact boundary of how much information the AI can handle before it begins to "forget" the earliest parts of the conversation.

 🔍 Key Difference at a Glance
- **Context Window** is the _concept_ (the memory box itself).
- **Context Length** is the _size_ (the measurement of how much fits in the box, e.g., 128,000 tokens).

prompting strategies
In-Context Learning (ICL) is a prompt engineering
technique that presents the model with examples of input-output pairs and then
provides a new example, prompting the model to respond using the same pattern.

Zero-shot learning - Prompt does not contain any examples.
Few-shot learning - Prompt contains a few examples of
input-output pairs.



❒ Chain of thought – Chain of Thought (CoT) is a prompt engineering method
that explicitly states the reasoning behind the answer to a question.
- **User:** "Think step-by-step. I have 5 apples. I eat 2. I buy 3 more and give 1 to a friend. How many do I have?"
- **AI:** 1. "You start with 5 apples."
    2. "You eat 2, so $5 - 2 = 3$ apples left."
    3. "You buy 3 more, so $3 + 3 = 6$ apples."
    - **Final Answer:** "You have 5 apples."


 **Self-Consistency**
>  An advanced decoding and prompting technique that improves an AI's accuracy by asking it to generate multiple, independent **Chains of Thought** for the same problem, and then selecting the final answer that appears most frequently (a majority vote).

**Tree of Thoughts (ToT)**

> **Definition:** An advanced AI reasoning framework that expands on Chain of Thought by allowing Large Language Models to explore multiple, branching paths of reasoning (called "thoughts") like a tree. It enables the AI to evaluate its own progress at each step, backtrack if it hits a dead end, and look ahead to find the best global solution

can be implemented programmatically or forced it prompt 

Model hallucination – Model hallucination occurs when the model generates
nonexistent facts. This can be particularly misleading, as the LLM typically phrases its sentences in a believable manner.

Prompt injection – Prompt injection refers to methods aimed at tricking the
model into producing unintended content, such as harmful, unhelpful, or malicious
outputs.


Parameters Tuning
Traditional finetuning requires all the parameters of the model to
be updated. However, as the model size increases, this process becomes impractical without having access to large-scale hardware.

LoRA, or Low-Rank Adaptation, is a Parameter-Efficient Fine-Tuning (PEFT) technique. Instead of updating all billions of weights in a massive model—which is incredibly expensive and slow—LoRA freezes the original model and injects tiny, trainable 'adapter' matrices. This reduces the number of trained parameters by over 99%, slashes VRAM requirements, and eliminates deployment bottlenecks, all while matching the performance of full fine-tuning."


LoRA hypothes

The LoRA hypothesis states that **the parameter updates ($\Delta W$) during LLM adaptation/fine-tuning have a low "intrinsic rank" (or intrinsic dimension).**

The authors of LoRA hypothesized that while the _original_ weights $W_0$ need to be massive and high-rank to hold all that broad internet knowledge, the _change_ required for a specific downstream task ($\Delta W$) is actually much simpler

If $\Delta W$ has a low rank, it means it can be factored into two much smaller matrices, $A$ and $B$, multiplied together.

Instead of updating the giant $\Delta W$ directly, LoRA decomposes it:

$$\Delta W = B \times A$$

- **$W_0$** is the original pre-trained matrix (size $d \times k$). **It is frozen** and never changes.
- **$A$** is a down-projection matrix of size $r \times k$.
- **$B$** is an up-projection matrix of size $d \times r$.
- **$r$ (Rank)** is a hyperparameter chosen by the user (typically 4, 8, 16, or 32). It represents the "intrinsic dimension" you are targeting.

![[Pasted image 20260620160705.png]]


FLOPs FLoating-point OPerations (FLOPs) is the number of operations involving
floating points that are needed to achieve a specific task.

![[Pasted image 20260621143701.png]]
FLOPS FLoating-point Operations Per Second (FLOPS) is a unit of measure of
computational performance of a given device.


❒ Weight sharing – Weight sharing is a technique used to share weights across layers.

❒ Pruning – Pruning is a technique that removes parts of the model that do not significantly change its performance.

Distillation
Instead of training a smaller model from scratch on raw data, the student model is trained to mimic the behavior, reasoning, and outputs of the teacher model.

Black-Box Distillation - The teacher generates a dataset of prompts and answers (e.g., instructions, code, or essays). The student is then trained on this high-quality dataset.
**Definition:** A knowledge distillation approach where the student model only has access to the external outputs (predictions or generated text) of the teacher model. The internal architecture, parameters, gradients, and token probability distributions (logits) of the teacher remain completely hidden.

- **Core Mechanism:** The teacher acts as a data generator, producing a dataset of prompts and responses (hard labels) which the student uses for standard supervised fine-tuning.
    
White-Box Distillation - The student has access to the teacher's internal workings, specifically its "logits" (the probability distribution of what word comes next) or hidden layers.
> **Definition:** A knowledge distillation approach where the student model has full access to the teacher model's internal states. This includes access to the model's architecture, hidden layer representations, embeddings, and full token probability distributions (logits).

- **Core Mechanism:** The student minimizes a loss function (like Kullback-Leibler divergence) to directly match the teacher's internal feature maps or "soft labels" (the exact probability scores for every possible next word), allowing the student to learn the teacher's precise confidence levels and decision-making pathways.
To force the student to copy the teacher's exact confidence levels, we use **Kullback-Leibler (KL) Divergence**. This is a formula used to measure how much one probability distribution differs from a reference probability distribution.

The formula shown in your text is:

$$\text{KL}(\hat{y}_T \parallel \hat{y}_S) = \sum_{i} \hat{y}_T^{(i)} \log \left( \frac{\hat{y}_T^{(i)}}{\hat{y}_S^{(i)}} \right)$$

- $\sum_{i}$: This means "sum up the results for every possible next word ($i$) in the vocabulary." 
- $\hat{y}_T^{(i)}$: The probability the **teacher** assigned to word $i$. 
- $\hat{y}_S^{(i)}$: The probability the **student** assigned to word $i$.
- $\frac{\hat{y}_T^{(i)}}{\hat{y}_S^{(i)}}$: This ratio compares the two. If the teacher and student agree perfectly, this equals $1$. Because $\log(1) = 0$, the penalty (loss) becomes zero.
- **The Penalty:** If the teacher thinks a word is highly likely ($\hat{y}_T$ is large) but the student thinks it's highly unlikely ($\hat{y}_S$ is small), the fraction becomes huge, resulting in a large **KL Divergence Loss**. The training algorithm sees this penalty and adjusts the student's internal weights to fix it.

For instance, DistilBERT is a popular distilled version of BERT that only has 60%
of the original number of parameters while keeping 97% of its performance.

Quantization
![[Pasted image 20260621153241.png]]
As the number of encoded bits is higher, more information is stored and:
• More precise and bigger numbers can be encoded.
• The slower the computations are.

Quantization is a technique to reduce the computational and memory costs of running inference by representing the weights and activations with low-precision data types like 8-bit integer (`int8`) instead of the usual 32-bit floating point (`float32`).

Reducing the number of bits means the resulting model requires less memory storage, consumes less energy (in theory), and operations like matrix multiplication can be performed much faster with integer arithmetic.

The two most common quantization cases are `float32 -> float16` and `float32 -> int8`.
- **Going from FP16 to INT8** cuts the memory footprint by **50%**.
- **Going from FP16 to INT4** cuts the memory footprint by **75%**.
- ![[Pasted image 20260621161345.png]]
 1. Zero-Point Quantization (Asymmetric Mapping)
This method stretches and shifts the target integer grid to perfectly fit the exact minimum and maximum values of your data.
- **How it works:** It uses two constants: a scale factor ($s$) and a zero-point ($z$). The zero-point acts as a shift/offset, ensuring that the original floating-point value of `0.0` maps perfectly to a clean integer.
    
- **The Math:** 
    * To quantize: $X_{\text{quant}} = \text{round}(sX + z)$
    
    - To dequantize: $X_{\text{dequant}} = \frac{X_{\text{quant}} - z}{s}$
        
- **Why use it?** It is highly efficient for data distributions that are heavily skewed to one side (like after a ReLU activation function, where all values are positive). Because it isn't forced to be centered around zero, it utilizes the full range of the 8-bit space (all 256 slots from -128 to 127).

 1. Absmax Quantization (Symmetric Mapping)
This method forces the integer grid to be perfectly centered around zero, mirroring the absolute maximum value of the dataset on both sides.

- **How it works:** It looks for the absolute maximum value in the data ($\max|X|$). It then creates a single scaling factor ($c$) to squeeze that maximum value into the maximum integer limit (127). There is no zero-point ($z=0$) because zero in float is always zero in integer.
    
- **The Math:**
    
    - To quantize: $X_{\text{quant}} = \text{round}(cX)$
        
    - To dequantize: $X_{\text{dequant}} = \frac{X_{\text{quant}}}{c}$
        
- **Why use it?** It is incredibly simple, intuitive, and computationally faster because you don't have to add or subtract an offset ($z$) during matrix multiplication.
##### 1. Post-Training Quantization (PTQ)
PTQ is a workflow where you take a fully trained, high-precision model and convert it to a lower precision _after_ the training process is completely finished.

- **How it works (as shown in the diagrams):**
    
    - **Step ①:** You train your model standardly. The input $x$ goes through the high-precision model $f$ to produce predictions $\hat{y}$. The loss $\mathcal{L}$ is calculated against the true labels $y$, and the model learns.
        
    - **Step ②:** Once training is done, you apply a quantization function to the fixed weights of the model $f$, transforming it into a lower-precision quantized model (represented by the blue box).
        
- **When to use it:** It is the go-to choice when you don't have the time, budget, or compute power to retrain the model. It's fast and easy, though it can sometimes result in a slight drop in accuracy because the model wasn't given a chance to adapt to the precision loss.
##### 2. Quantization-Aware Training (QAT)
QAT models the effects of quantization _during_ the training phase itself, allowing the network to adapt and minimize accuracy loss.
- **How it works (as shown in the diagram):**
    
    - Notice there is only one step here. The model (the blue box) is trained while actively simulating lower-precision constraints (often using "fake quantization" modules).
        
    - As the input $x$ passes through, the loss $\mathcal{L}$ is computed based on how the _quantized_ model performs. The gradients are backpropagated to adjust the weights, meaning the model learns to be robust against the rounding errors caused by quantization.
        
- **When to use it:** Use this when maintaining the highest possible accuracy is critical. Because the final model has already spent its entire training phase adjusting to the lower precision, it almost always outperforms PTQ in terms of final model accuracy. However, it requires significant compute power and access to the full training dataset.
The Forward Pass (Simulating the Damage)
When an input $x$ enters a layer during training, the computer does a bit of "magic" called **Fake Quantization**.
- The model actually keeps a set of high-precision weights in the background.
- However, before multiplying the input by these weights, it deliberately rounds them to the lower precision (e.g., converting `0.12345678` to `0.12).
- The model then calculates the output $\hat{y}$ using these rounded numbers.
Because the prediction $\hat{y}$ was made using the "imperfect" rounded numbers, the final loss $\mathcal{L}$ (the error score) is fully aware of the mistakes caused by rounding.

The Backward Pass (Correcting for the Damage)
Now comes the clever part. When it is time to calculate the gradients and update the model, the training algorithm passes the error _all the way back_ to the high-precision weights.
Instead of updating the rounded numbers, it updates the hidden, high-precision weights.