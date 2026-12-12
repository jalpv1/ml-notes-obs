##### 1. CNNs and RNNs don’t use positional embeddings. Why do transformers use positional embeddings?
###### RNNs: The Sequential Chain
As we discussed, an RNN processes data step-by-step.

- **The Mechanism:** To get to the 5th word, the RNN _must_ pass through the 1st, 2nd, 3rd, and 4th words first.
    
- **Why they don't need embeddings:** The "position" is baked into the timeline of the computation. The hidden state $a^{\langle 4 \rangle}$ naturally contains information that came before $a^{\langle 5 \rangle}$. If you shuffled the words, the hidden state would be completely different.
    

###### CNNs: The Local Window
CNNs look at data through "filters" (windows) that slide across the input.

- **The Mechanism:** A filter looks at pixels or words in a local neighborhood (e.g., a $3 \times 3$ grid).
    
- **Why they don't need embeddings:** CNNs have **spatial invariance**, but they are aware of relative positioning because the filter only sees bits of data that are physically next to each other. By stacking layers, the network eventually learns how these local pieces fit into a larger global structure
###### Transformer Problem: Total Parallelism
- f you have the sentence _"The cat sat on the mat,"_ the Transformer calculates the relationship between "cat" and "mat" at the exact same time it calculates "The" and "sat."
    
- **The Issue:** To the Transformer, a sentence is just a "bag of words." Without a specific signal, the Transformer would see _"The cat sat on the mat"_ and _"Mat the sat cat on the"_ as **identical**.

Since there is no "chain" (RNN) and no "sliding window" (CNN), the Transformer is **permutation invariant**. It has no idea which word comes first.

Fix:  adding **Positional Embeddings** to the input word embeddings.
1. **Word Embedding:** You have a vector representing the meaning of the word "Cat."
2. **Position Vector:** You create a unique vector that represents "Position #2."
3. **The Sum:** You literally add them together:
    $$\text{Input} = \text{Word Embedding} + \text{Positional Encoding}$$
    
Now, the vector for "Cat" at the beginning of a sentence looks slightly different than the vector for "Cat" at the end of a sentence.
Sin and Cos are used:
- **Relative Position:** It allows the model to easily learn to attend by relative positions (it’s easier for the model to "calculate" the distance between word $i$ and word $i+k$).
- **Extrapolation:** It allows the model to potentially handle sequences longer than the ones it saw during training.
- |**Model**|**How it perceives order**|**Needs Positional Embeddings?**|
|---|---|---|
|**RNN**|**Time:** Processed one after another.|**No** (It's sequential by nature).|
|**CNN**|**Space:** Local filters see what's nearby.|**No** (It's spatial by nature).|
|**Transformer**|**Logic:** All words compared at once.|**Yes** (Otherwise it's just a "bag of words").|

2. ## inference query on an LLM
 Tokenization
 break your prompt into smaller chunks called **tokens**.  Tokens can be whole words, characters, or sub-words. Your text is converted into a list of **Token IDs** (integers) based on the model’s predefined vocabulary.
 Embedding and Positional Encoding
 - Each Token ID is mapped to a high-dimensional vector (a list of numbers) that represents its semantic meaning.
- **Positional Encoding:** As we discussed earlier, since the Transformer processes everything in parallel, it adds a "positional vector" to these embeddings so it knows where each word sits in the sentence.
The Transformer Block
The encoded vectors pass through multiple layers of the Transformer. This is where the heavy computation happens.
**Self-Attention:** Each token looks at every other token in your prompt to find relevant context.
**Feed-Forward Network:** After attention, the data passes through dense neural layers that refine the representation of the data.

The Linear and Softmax Layer - predict the **next** token.
**Linear Layer:** This expands the vector back out to the size of the entire vocabulary
**Softmax:** This turns those raw numbers into **probabilities**.

Decoding (Sampling)
- **Greedy Search:** Always pick the highest probability.
- **Top-P / Top-K Sampling:** Pick from a pool of the most likely candidates to introduce some "creativity" or "randomness."
LLMs are **auto-regressive**, meaning they generate one token at a time.
1. The model generates the first word.
2. That word is appended to your original prompt.
3. The **entire new sequence** is fed back into the model to predict the second word.
- **KV Cache:** To save time, modern systems cache the mathematical results of the previous words (the Keys and Values) so they don't have to re-calculate everything from scratch for every new word.
The loop continues until the model generates a special **"End of Sentence" (EOS)** token or reaches a pre-set character limit. Only then is the final string of tokens decoded back into human-readable text and displayed to you.

3. Q10: What is the computational complexity of self-attention in the Transformer model?
In a standard Transformer (without any optimizations), the computational complexity is **Quadratic**: **$O(n^2 \cdot d)$**.
- **$n$:** The number of tokens in your sequence (the length).
- **$d$:** The dimension of the hidden state (the "size" or "depth" of each word vector).
With KV Cache
- **Cost per step:** **Linear** ($O(n \cdot d)$).
- **How it works:** To generate the 100th word, the model only calculates the "Query" for the _new_ word and compares it against the cached Keys/Values of the previous 99.
![[Pasted image 20260508140119.png]]
**The Trade-off:** The KV Cache is a classic **"Space-Time Trade-off."** You use a lot more **RAM (memory)** to store those previous keys and values, but in exchange, you get a massive boost in **speed (latency**)

Memory is the New Bottleneck
- As the conversation gets longer, the KV Cache grows.
- If the cache becomes too large for the GPU's memory
- - This is why models have a "Context Limit" (e.g., 8k, 32k, or 128k tokens). It’s often not a limit of the math, but a limit of how much "memory" the GPU has to store that cache.
![[Pasted image 20260508140448.png]]
####  Q11: How do Transformer model address the vanishing gradient problem?
Transformers address the vanishing gradient problem primarily through the use of residual (skip) connections and layer normalization. Residual connections allow gradients to flow directly through the network by adding the input of a layer to its output, preventing gradients from shrinking during backpropagation.

Layer normalization helps stabilize training by keeping activations within a consistent range, which controls the scale of gradients. Additionally, the self-attention mechanism enables direct information flow between tokens, reducing the depth of dependency and further mitigating gradient vanishing.
## What is tokenization, and why is it necessary in LLMs?
Tokenization is the process of converting raw text into smaller, discrete units called tokens, which can be words, sub-words, or characters. This step is necessary in LLMs because models cannot directly process raw strings of text; they require numerical input.

Tokenization allows mapping the input text to a vocabulary of known tokens. These tokens are then converted into numerical representations called embeddings. These embeddings are then used by LLMs for training and inference, fundamentally enabling input text processing.

[Explain gradient descent](https://www.tryexponent.com/questions/4359/gradient-descent-and-model-optimization?ref=exponent-blog.ghost.io)

> **Gradient Descent** is an iterative optimization algorithm used to minimize a model's error (or loss function). In simple terms, it is the mechanism that allows a machine learning model to "learn." It works by tweaking the model’s internal parameters—like weights and biases—step-by-step until the model makes the most accurate predictions possible.
> 1. **Calculate the Gradient:** The algorithm calculates the partial derivative of the loss function with respect to each weight. This "gradient" is a vector that points in the direction of the steepest _ascent_.
    
2. **Update the Weights:** Because we want to _minimize_ error (go down), we move in the opposite direction of the gradient. We update the weights using the gradient descent formula:
    
    $$\theta = \theta - \alpha \cdot \nabla_\theta J(\theta)$$
    
    - Where $\theta$ represents the weights.
        
    - $\nabla_\theta J(\theta)$ is the gradient (the slope).
        
    - $\alpha$ (Alpha) is the **Learning Rate**.
        
3. **Iterate:** This process repeats until the gradient is close to zero (meaning the model has converged) or it hits a pre-defined number of epochs.
    

## 4. The Crucial Hyperparameter: Learning Rate ($\alpha$)

Interviewers love to ask: _"What happens if the learning rate is too high or too low?"_

- **Too Small:** The steps down the mountain are microscopic. The algorithm will eventually get to the bottom, but it will be incredibly slow and computationally expensive.
    
- **Too Large:** The steps are too massive. The algorithm can overshoot the lowest point, bounce back and forth, and completely fail to converge (or even diverge entirely).
### Momentum-Based Optimization

Standard gradient descent updates parameters using only the **current gradient**:

θt=θt−1−α∇J(θt−1)\theta_t = \theta_{t-1} - \alpha \nabla J(\theta_{t-1})θt​=θt−1​−α∇J(θt−1​)

This can be inefficient because:

- Progress is slow in shallow directions.
- Updates may oscillate in steep directions.
- The optimizer can get stuck on plateaus.

To address this, optimizers often use **momentum**.

---

## Momentum

### Intuition

Imagine rolling a ball down a hill.

- Standard gradient descent reacts only to the current slope.
- Momentum accumulates velocity from previous steps.
- The ball keeps moving in directions where gradients consistently point the same way.

---

### Formula

First compute a velocity term:

vt=βvt−1+(1−β)∇J(θt)v_t = \beta v_{t-1} + (1-\beta)\nabla J(\theta_t)vt​=βvt−1​+(1−β)∇J(θt​)

Then update parameters:

θt=θt−1−αvt\theta_t = \theta_{t-1} - \alpha v_tθt​=θt−1​−αvt​

where:

- vtv_tvt​ = velocity (running average of gradients)
- β\betaβ = momentum coefficient (typically 0.9)
- α\alphaα = learning rate

---

### Benefits

- Faster convergence.
- Reduced oscillation.
- Better movement through flat regions.
- More stable updates.

---

## RMSprop

### Problem Momentum Doesn't Solve

Momentum remembers the **direction** of gradients.

However, it still uses the same learning rate for every parameter.

Some parameters may receive:

- Large gradients → should use smaller steps.
- Small gradients → should use larger steps.

RMSprop adapts the learning rate for each parameter individually.

---

### Idea

Maintain an exponentially weighted average of squared gradients:

st=βst−1+(1−β)gt2s_t = \beta s_{t-1} + (1-\beta)g_t^2st​=βst−1​+(1−β)gt2​

where:

gt=∇J(θt)g_t = \nabla J(\theta_t)gt​=∇J(θt​)

Then update:

θt=θt−1−αst+ϵgt\theta_t = \theta_{t-1} -\frac{\alpha}{\sqrt{s_t+\epsilon}}g_tθt​=θt−1​−st​+ϵ​α​gt​

---

### Intuition

If a parameter repeatedly receives large gradients:

st↑s_t \uparrowst​↑

so

αst\frac{\alpha}{\sqrt{s_t}}st​​α​

becomes smaller.

Therefore:

- Frequently changing parameters take smaller steps.
- Slowly changing parameters take larger steps.

---

### Benefits

- Adaptive learning rates.
- Faster convergence than SGD.
- Works well for deep networks and recurrent networks.

---

## Adam (Adaptive Moment Estimation)

Adam combines:

1. **Momentum** (first moment)
2. **RMSprop** (second moment)

This is why Adam is one of the most popular optimizers in deep learning.

---

### First Moment (Momentum)

Compute moving average of gradients:

mt=β1mt−1+(1−β1)gtm_t = \beta_1 m_{t-1} + (1-\beta_1)g_tmt​=β1​mt−1​+(1−β1​)gt​

where:

- mtm_tmt​ stores direction information.
- β1≈0.9\beta_1 \approx 0.9β1​≈0.9.

---

### Second Moment (RMSprop)

Compute moving average of squared gradients:

vt=β2vt−1+(1−β2)gt2v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2vt​=β2​vt−1​+(1−β2​)gt2​

where:

- vtv_tvt​ estimates gradient magnitude.
- β2≈0.999\beta_2 \approx 0.999β2​≈0.999.

---

### Bias Correction

Initially, mtm_tmt​ and vtv_tvt​ start at zero and are biased toward zero.

Adam corrects this:

m^t=mt1−β1t\hat m_t = \frac{m_t}{1-\beta_1^t}m^t​=1−β1t​mt​​ v^t=vt1−β2t\hat v_t = \frac{v_t}{1-\beta_2^t}v^t​=1−β2t​vt​​

---

### Parameter Update

θt=θt−1−αm^tv^t+ϵ\theta_t = \theta_{t-1} - \alpha\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}θt​=θt−1​−αv^t​​+ϵm^t​​

---

## Why Adam Works Well

Momentum provides:

- Direction
- Faster movement toward minima

RMSprop provides:

- Adaptive step sizes
- Stability

Together:

- Fast convergence
- Reduced oscillation
- Good performance on large datasets
- Less sensitive to learning rate selection


### 2. Explain the bias-variance tradeoff.

- Bias is an error produced by a machine learning model.
- Variance is a model's sensitivity to training data.

There's often a [tradeoff between bias and variance](https://www.tryexponent.com/courses/ml-concepts-questions/explain-the-bias-variance-tradeoff?ref=exponent-blog.ghost.io) due to:

- Simpler models tend to have a higher bias. They might not capture finer details in a dataset.
- Complex models may become too focused on training data, which results in overfitting.

Dataset splitting, appropriate model selection, and regularization techniques help balance the bias and variance.

### 4. How do you handle missing or corrupted data in a dataset? Mention some imputation techniques.

Handling [missing or corrupted data](https://blog.paperspace.com/top-4-techniques-for-handling-the-missing-values-in-machine-learning/?ref=exponent-blog.ghost.io) begins with identifying missing values in a dataset.

There are two broad strategies for handling missing data:

- data deletion
- data imputation

Some imputation techniques are:

- **Mean/Median/Mode Imputation:** Imputing missing values with the column's mean/median/mode. This technique is simple but can introduce bias.
- **KNN Imputation:** This method uses the K Nearest Neighbors algorithm to find the closest samples in the training dataset and impute the mean value of those K samples.
- **Iterative Imputation:** Predicting missing values based on the available data using an iterative approach for better estimation.
### 16. Explain the concept of dropout in neural networks.

Dropout is a regularization technique for preventing model overfitting.

It randomly drops neurons during the training to force the network to learn other features without depending on other neurons.

Dropout enhances a model's generalization ability on unseen data and improves its robustness.

### 22. What is the curse of dimensionality?

The curse of dimensionality refers to the issues caused by high-dimensional data in machine learning.

High-dimensional data introduces the challenge of data sparsity, meaning that most of the high-dimensional space is empty.

Visualizing and degrading the performance of algorithms that rely on distance, like k-nearest neighbors, is difficult.

Also, models tend to overfit high-dimensional data and are computationally expensive.

### 27. What is Linear Regression? What are its Assumption?

Linear Regression is a supervised learning algorithm used to predict a continuous target variable based on one or more input features by fitting a linear relationship.

> y=mx+cy=mx+c

Where:

- y = predicted output
- x = input feature
- m = slope (coefficient)
- c = intercept

****Assumptions of Linear Regression****

1. ****Linearity:**** Relationship between x and y is linear.
2. ****Independence:**** Data points are independent.
3. ****Homoscedasticity:**** Error terms have constant variance.
4. ****Normality of Errors:**** Residuals follow a normal distribution.
5. ****No Multicollinearity:**** Features should not be highly correlated.