To see how these differ mathematically, we can look at how they compute the gradient step.

In all cases, the goal is to update the model parameters (weights) denoted by $\theta$. The update rule at step $t$ is generally written as:

$$\theta_{t+1} = \theta_t - \alpha \cdot g_t$$

Where:

- $\theta$ represents the weights/parameters.
    
- $\alpha$ is the learning rate.
    
- $g_t$ is the gradient of the loss function.
    

The core difference is how $g_t$ is calculated.

### 1. Batch Gradient Descent

Batch Gradient Descent calculates the gradient using the **entire dataset** of $N$ samples.

$$g_t = \frac{1}{N} \sum_{i=1}^{N} \nabla L(f(x^{(i)}; \theta_t), y^{(i)})$$

- **The Math:** It sums the gradients of the loss $L$ for every single sample $i$ from $1$ to $N$, averages them, and takes one step.
    
- **The Algorithm:**
    
    Python
    
    ```
    for epoch in range(epochs):
        # Compute gradient for ALL data points
        gradient = compute_gradient(all_data, weights)
        # Update weights once per epoch
        weights = weights - learning_rate * gradient
    ```
    

### 2. Stochastic Gradient Descent (SGD)

Stochastic Gradient Descent approximates the true gradient by choosing **only one random sample** $i$ at each step.

$$g_t = \nabla L(f(x^{(i)}; \theta_t), y^{(i)})$$

- **The Math:** There is no summation ($\sum$). The gradient is calculated strictly for a single randomly shuffled training instance $(x^{(i)}, y^{(i)})$.
    
- **The Algorithm:**
    
    Python
    
    ```
    for epoch in range(epochs):
        shuffle(all_data)
        for sample in all_data:
            # Compute gradient for a SINGLE data point
            gradient = compute_gradient(sample, weights)
            # Update weights for EVERY data point
            weights = weights - learning_rate * gradient
    ```
    

### 3. Mini-Batch Gradient Descent

Mini-Batch Gradient Descent computes the gradient over a **small subset** (a batch) of the data of size $B$ (where $1 < B < N$).

$$g_t = \frac{1}{B} \sum_{i=1}^{B} \nabla L(f(x^{(i)}; \theta_t), y^{(i)})$$

- **The Math:** It sums and averages the gradients for a specific chunk of data $B$ (e.g., $B = 32$ or $64$).
    
- **The Algorithm:**
    
    Python
    
    ```
    for epoch in range(epochs):
        shuffle(all_data)
        batches = create_batches(all_data, batch_size=32)
        for batch in batches:
            # Compute gradient for the mini-batch
            gradient = compute_gradient(batch, weights)
            # Update weights after every mini-batch
            weights = weights - learning_rate * gradient
    ```
    

### Summary of Gradient Steps per Epoch

If you have a dataset of $N = 100,000$ rows and a mini-batch size of $B = 100$:

- **Batch GD** updates the weights **1 time** per epoch.
    
- **Mini-Batch GD** updates the weights **1,000 times** per epoch ($100,000 / 100$).
    
- **Stochastic GD** updates the weights **100,000 times** per epoch.



Standard gradient descent variants update all parameters using the exact same global learning rate $\alpha$. In complex landscapes—like "ravines" where the slope is very steep in one direction but gentle in another—standard gradient descent heavily oscillates and struggles to find the minimum.

To fix this, modern algorithms use **Momentum** (incorporating past history to speed through flat zones) and **Adaptive Learning Rates** (automatically adjusting the step size for *each individual parameter*).

Here is the math and logic behind **RMSprop**, **Adam**, and the foundational algorithms that led to them.

---

### 1. The Precursor: AdaGrad (Adaptive Gradient)

Before RMSprop, there was AdaGrad. It dynamically scales down the learning rate for parameters that have historically high gradients.

**The Math:**


$$v_t = v_{t-1} + g_t^2$$

$$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{v_t} + \epsilon} \cdot g_t$$

* **The Logic:** It accumulates the sum of squares of all historical gradients in $v_t$. If a parameter has historically massive gradients, $v_t$ becomes very large, heavily shrinking its step size.
* **The Flaw:** Because it continually sums up $g_t^2$, $v_t$ grows infinitely. Eventually, the learning rate shrinks to practically zero, and the model **stops learning** entirely before reaching the minimum.

---

### 2. RMSprop (Root Mean Square Propagation)

RMSprop fixes AdaGrad’s flaw. Instead of accumulating *all* historical gradients forever, it only looks at a **recent window of gradients** using an Exponential Moving Average (EMA).

**The Math:**


$$v_t = \beta_2 v_{t-1} + (1 - \beta_2)g_t^2$$

$$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{v_t} + \epsilon} \cdot g_t$$

* **The Logic:** $\beta_2$ (usually set to $0.9$) acts as a forgetfulness factor. It prevents $v_t$ from blowing up to infinity.
* **The Result:** If a weight is oscillating wildly up and down, its gradient squared ($g_t^2$) is large, so RMSprop scales down its learning rate to dampen the oscillation. If a weight moves along a gentle, flat slope, its gradient is tiny, so RMSprop scales up its learning rate to sprint through the flat region.

---

### 3. Adam (Adaptive Moment Estimation)

Adam is currently the industry standard because it combines the best parts of **Momentum** and **RMSprop**. It tracks both the average of past gradients (the first moment / momentum) and the average of past squared gradients (the second moment / adaptive learning rate).

**The Math:**

1. **Track Momentum** (First Moment):
$$m_t = \beta_1 m_{t-1} + (1 - \beta_1)g_t$$


2. **Track Adaptive Variance** (Second Moment):
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2)g_t^2$$


3. **Correct Bias** (Since $m_t$ and $v_t$ start at 0, they are biased toward zero early on):
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t} \quad , \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$


4. **Update Rule:** 
$$\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \cdot \hat{m}_t$$



* **The Logic:** Think of Adam as an adaptive vehicle. $\hat{m}_t$ gives it heavy momentum to burst through flat regions, while $\sqrt{\hat{v}_t}$ acts as a smart braking/acceleration system depending on how unstable the terrain is for each specific wheel (parameter). Standard defaults are $\beta_1 = 0.9$, $\beta_2 = 0.999$, and $\alpha = 0.001$.

---

### Other Notable Optimizers

#### SGD with Momentum

Traditional SGD can get trapped in local minima or saddle points. Momentum simulates a heavy ball rolling down a hill; its physical momentum allows it to roll over small bumps and escape shallow traps.


$$\text{Velocity: } v_t = \beta v_{t-1} + \alpha g_t$$

$$\text{Update: } \theta_{t+1} = \theta_t - v_t$$

#### AdamW

While Adam is fantastic, it natively struggles when combined with $L_2$ Regularization (Weight Decay). In standard Adam, the weight decay gradient gets mixed into the adaptive moving averages, distorting the penalty. **AdamW** decouples the weight decay completely from the gradient updates, pulling the penalty directly out of the final weight update. This dramatically improves generalization and is the default choice for training Large Language Models (LLMs) and Transformers.

---

### Which one should you choose?

```
Is your model a classic deep neural network / CNN?
 └── YES ──> Try Adam first. If generalization is poor, switch to SGD + Momentum.

Are you training Transformers / LLMs / NLP architectures?
 └── YES ──> Use AdamW. It handles weight decay correctly for massive architectures.

Is your data highly sparse (lots of zeros like text/embeddings)?
 └── YES ──> Adam or RMSprop (they adjust steps for rare features natively).

```

---

For a deeper visual understanding of how these formulas alter the speed of convergence across mathematical landscapes, check out this video on [Momentum, Adagrad, RMSProp, and Adam](https://www.youtube.com/watch?v=gmwxUy7NYpA), which maps out their geometric behavior step-by-step.