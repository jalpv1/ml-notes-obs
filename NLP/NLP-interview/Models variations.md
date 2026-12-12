Switch Transformer and mixture of expert models
❒ Mixture of experts – A Mixture of Experts (MoE) is a type of architecture
composed of experts guarded by gates.

Instead of a single monolithic network, MoE breaks the model down into specialized sub-networks ("experts") and uses a digital "gate" to route tasks to the best expert for the job.

Architecture:
• Experts E1, ...,En: n networks that are each specialized at a given task. "expert" is just a standard feed-forward neural network (FFN) n practice, the experts are FFNs, but they can also be more complex networks or even a MoE itself, leading to hierarchical MoEs.
• Gate G: A single network that decides the extent at which each of the n
experts should be activated. Its output is an n-dimensional vector G(x), where
the ith component G(x)i corresponds to the weight attributed to expert Ei.
![[Pasted image 20260610195256.png]]

Variations:
1.  Densely-gated: The gate provides weights that give information about how important each expert is.
![[Pasted image 20260609200849.png|406]]
The final result is a weighted average of the output of each expert:
![[Pasted image 20260609200926.png|180]]
2. Sparsely-gated: Only k experts can be activated at any given time, where k
is a hyperparameter chosen and fixed beforehand.
![[Pasted image 20260609201234.png|443]]
![[Pasted image 20260609201344.png]]

- **Massive Scale, Fixed Compute:** You can scale the capacity of a model (total parameters) horizontally by just adding more experts, without drastically increasing the compute required to process a prompt.
- **Better Pre-training Efficiency:** MoE models learn much faster during the training phase compared to dense models of the same total parameter size. 
- **Specialization:** By allowing different sub-networks to focus on different tasks, the model can handle highly diverse inputs (coding, creative writing, math) more effectively.
- Although a MoE might have many parameters, only some of them are used during inference. This leads to much faster inference compared to a dense model with the same number of parameters.

While MoE sounds like a free lunch, it comes with significant engineering headaches:

- **The VRAM Bottleneck:** Even though only two experts might be _active_ at any second, all experts must be loaded into GPU memory (VRAM) to be ready for use. An MoE model with 100 billion total parameters still requires the same massive hardware footprint to store as a 100-billion-parameter dense model
- **Routing Inefficiency (Load Balancing):** If the router isn't trained properly, it might favor one or two "super experts," sending all the traffic to them while the other experts sit idle. Researchers use auxiliary losses during training to force the router to distribute tokens evenly.
- **Finetuning Complexities:** MoE models are notoriously tricky to finetune for specific tasks (like instruction-following) because the delicate balance between the router and the experts can easily be disrupted, leading to overfitting


Notable Dense Models

In these models, **100% of the parameters** are active and processing every single word you type.

- **Meta's Llama Series (Llama 2, Llama 3, Llama 3.1):** Meta has largely stuck to dense architectures for their main open-weight releases (e.g., Llama 3 8B, 70B, and 405B). They achieve state-of-the-art performance by training these dense structures on massive amounts of data.
- **OpenAI's GPT-3 & GPT-3.5:** The classic models that started the boom were dense (GPT-3 was 175B dense parameters).
- **Google's Gemma:** Google’s open-weight family (like Gemma 2) utilizes a traditional dense architecture optimized for on-device and accessible computing.
- **Anthropic's Claude 3 / 3.5 Series (Sonnet, Opus, Haiku):** While Anthropic keeps their exact architecture proprietary, evidence and industry consensus point to them being highly optimized dense (or closely hybrid) architectures.

🔀 Notable MoE (Mixture of Experts) Models
These models have a massive total parameter count, but only activate a **fraction of them** (usually 1 or 2 "experts" out of 8 or 16) per token.
- **Mistral AI's Mixtral Series (Mixtral 8x7B, Mixtral 8x22B):** Mistral popularized open-source MoE. For example, Mixtral 8x7B has roughly 47B total parameters, but only routes tokens to 2 experts at a time, meaning only about **13B parameters are active** per token.
- **OpenAI's GPT-4 & GPT-4o:** While OpenAI famously kept this secret at launch, it is widely known in the industry that GPT-4 is a massive MoE model (rumored to be 16 clusters of ~110B parameters each, routing to 2 experts at a time for ~220B active parameters).
- **xAI's Grok (Grok-1, Grok-2):** Elon Musk’s xAI uses MoE for its flagship models. Grok-1 is a 314-billion parameter MoE model where only 25% (2 experts out of 8, or about 86B parameters) are active at any given time.
- **DeepSeek (DeepSeek-V2 / V3):** DeepSeek pushed MoE boundaries further by introducing _Multi-scale Latent Attention_ and fine-grained experts (having many tiny experts instead of a few large ones), making them incredibly cheap to run relative to their high intelligence.


Keeping the experts balanced during training is one of the hardest problems in MoE engineering.

1. Traditional Method: The Auxiliary Loss Function
 Usually, an LLM’s only goal is to minimize language modeling loss (predicting the next word correctly). With an auxiliary loss, the model is penalized if it routes tokens unevenly.

$$L_{Total} = L_{Language} + \alpha L_{Balance}$$

- **How it works:** The training loop tracks the percentage of tokens sent to each expert in a batch, as well as the router’s confidence scores for those experts. The balance loss ($L_{Balance}$) calculates the variance across all experts. If one expert gets hammered while another sits idle, the loss spikes.
    
- **The Catch:** The hyperparameter $\alpha$ (alpha) controls how strongly the model is penalized. If $\alpha$ is too low, routing collapses. If $\alpha$ is too high, the model prioritizes perfect balancing over actual intelligence, forcing a math expert to handle poetry just to keep the numbers even.

 
 2.  Modern Innovation: Auxiliary-Loss-Free Balancing (Dynamic Biasing)
State-of-the-art models (pioneered heavily by **DeepSeek-V3**) moved away from auxiliary losses because they introduce "interference gradients" that degrade final model performance. Instead, they use a real-time **Dynamic Bias** adjustment.
- **How it works:** The model calculates a "preference score" for an expert based on how well it fits a token. But _before_ the Top-K routing choice is made, the system adds a dynamically shifting **bias term** ($b_i$) to each expert's score.
- **The adjustment loop:** During training, the system monitors the real-time load of each expert.
    - If Expert 3 is being heavily over-utilized compared to the average, the system drops its bias term ($b_3$), making it artificially harder for the router to pick it in the next few training steps.
    - If Expert 5 is starving for data, its bias ($b_5$) is boosted, giving it a temporary "affirmative action" leg-up so it gets routed tokens and can learn.
- **The Magic:** Crucially, this bias is _only_ used to choose which expert gets the token. Once the expert is chosen, its actual gating weight for the mathematical output uses the original, unbiased score. This ensures that the training remains highly stable and doesn't warp the actual math behind the model's outputs.


https://huggingface.co/blog/moe#making-moes-go-brrr