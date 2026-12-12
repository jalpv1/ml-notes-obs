### 1. The Inputs

Suppose our input embeddings ($X$) for two words (e.g., "AI Rocks") are:

- Word 1 ($x_1$): $[1, 0, 1]$
    
- Word 2 ($x_2$): $[0, 2, 0]$
    

We use learned weight matrices ($W^Q, W^K, W^V$) to project these into $Q, K$, and $V$. For simplicity, let’s assume the weights result in the following:

- **Queries ($Q$):** $q_1 = [1, 0, 1], \quad q_2 = [0, 2, 0]$
    
- **Keys ($K$):** $k_1 = [1, 0, 1], \quad k_2 = [0, 2, 0]$
    
- **Values ($V$):** $v_1 = [10, 0, 0], \quad v_2 = [0, 5, 0]$
    

---

### 2. Step-by-Step Calculation for $x_1$

#### **Step A: Calculate Raw Scores (Dot Product)**

We see how much $q_1$ (Word 1) matches with all keys ($k_1, k_2$).

- Score ($q_1, k_1$) = $1(1) + 0(0) + 1(1) = \mathbf{2}$
    
- Score ($q_1, k_2$) = $1(0) + 0(2) + 1(0) = \mathbf{0}$
    

#### **Step B: Scaling**

We divide by $\sqrt{d_k}$. Let's say $d_k = 4$, so $\sqrt{d_k} = 2$.

- Scaled Score 1: $2 / 2 = \mathbf{1}$
    
- Scaled Score 2: $0 / 2 = \mathbf{0}$
    

#### **Step C: Softmax**

We turn these into probabilities that sum to 1 using the formula $e^{score} / \sum e^{score}$.

- $e^1 \approx 2.718$
    
- $e^0 = 1$
    
- Sum = $2.718 + 1 = 3.718$
    
- **Weight 1:** $2.718 / 3.718 \approx \mathbf{0.73}$
    
- **Weight 2:** $1 / 3.718 \approx \mathbf{0.27}$
    

#### **Step D: Weighted Sum of Values**

Now we multiply these weights by the Value vectors to get the output for the first word ($z_1$).

- $z_1 = (0.73 \times v_1) + (0.27 \times v_2)$
    
- $z_1 = (0.73 \times [10, 0, 0]) + (0.27 \times [0, 5, 0])$
    
- $z_1 = [7.3, 0, 0] + [0, 1.35, 0] = \mathbf{[7.3, 1.35, 0]}$
    

---

### 3. Summary Table of the Math

|**Step**|**Operation**|**Result for x1​**|
|---|---|---|
|**1. Dot Product**|$Q \cdot K^T$|$[2, 0]$|
|**2. Scale**|$/ \sqrt{d_k}$|$[1, 0]$|
|**3. Softmax**|$\sigma(\text{Scores})$|$[0.73, 0.27]$|
|**4. Value Sum**|$\sum (\text{Weights} \cdot V)$|$[7.3, 1.35, 0]$|