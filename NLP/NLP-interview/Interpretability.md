Attention-specific methods
Attention maps
- Both the **rows** and the **columns** represent the tokens of the input text sequence.
- Each cell $(i, j)$ in the grid displays a brightness or color intensity representing how much token $i$ is attending to token $j$.
Transformers don't just compute one single attention map. They use **Multi-Head Attention** across dozens of **Layers**.
- **Debugging Alignments:** In machine translation or text-to-speech models, checking the attention map can help confirm if a model is correctly aligning source words with destination words. A perfect alignment usually looks like a clean diagonal line across the map.
- **The "Attention $\neq$ Explanation" Caveat:** It is a vital rule in modern ML that **attention weights do not provide a foolproof explanation** for why a model made a decision (Jain & Wallace, 2019). Just because a model looks at a word doesn't mean that word caused the final prediction. This is precisely why engineers prefer more robust methods like **Integrated Gradients** or **TCAV** for strict auditing


Model-agnostic methods

TCAV – Testing with Concept Activation Vectors (TCAV) is an interpretation
technique that aims at quantifying how important a given concept is to the model
prediction.
![[Pasted image 20260617175303.png]]
![[Pasted image 20260617175332.png]]
The goal of this classifier is to separate the concept activations ($A_C^+$) from the random activations ($A_C^-$). 
**Activations** are the numerical outputs of a neuron or a layer after an input passes through it
The **Concept Activation Vector ($\vec{v}_C^l$)** is simply the **unit vector orthogonal (perpendicular) to that decision boundary**, pointing directly toward the positive concept side
$$\vec{v}_C^l = \frac{w}{\|w\|}$$
Unit vector
Magnitude (length), direction
Unit vector - normalized vector -vector divided by its length

![[Pasted image 20260617180444.png]]
Derive TCAV score: Compute the fraction of inputs for which the directional
derivative SC is positive:
![[Pasted image 20260617180502.png]]
