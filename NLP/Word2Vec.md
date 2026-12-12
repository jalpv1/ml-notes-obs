[Paper](https://arxiv.org/pdf/1301.3781)

Word2Vec is built on a single insight: **words that appear in similar contexts have similar meanings**

In many NLP applications, words are represented as one-hot encoding which don’t capture the relationship between them.
An example of simple model could be N-gram model. These models are the Markov models with the assumption that word at i-th ** position depends on the word history from i-(n-1) words until (i-1) word. It’s basically frequency based approach derived from the training corpus. But these simple models require high quality of the training data which is often not available and they don’t generalize well for unseen data.

The Word2vec model captures both syntactic and semantic similarities between the words
![[Pasted image 20260321161309.png]]

**Architecture**

Word2Vec essentially is a shallow 2-layer neural network trained.
- The input contains all the documents/texts in our training set. For the network to process these texts, they are represented in a 1-hot encoding of the words.
- The number of neurons present in the hidden layer is equal to the length of the embedding we want. That is, if we want all our words to be vectors of length 300, then the hidden layer will contain 300 neurons.
![[Pasted image 20260322105822.png]]

#####  Continuous Bag of Words (CBOW)
Utilizes the fake task trick to achieve word embedding, where each word is represented by a dense vector capturing its semantic meaning. In the case of CBOW, the fake task involves predicting the center word of a context window based on the surrounding words. The true purpose lies in extracting the weights learned during this task to represent words effectively.
######  How it works
- **Context Extraction:**
    - A fixed-size context window is moved through the training data, extracting context words around each target word.
- **Training Objective:**
    - The model is trained to predict the target word based on its context.
    - The objective is to maximize the probability of the true target word given its context.
- **Word Embeddings:**
    - The weights in the hidden layer, which act as word embeddings, are extracted for each word in the vocabulary.
- **Semantic Relationships:**
    - The resulting word embeddings capture semantic relationships, allowing words with similar meanings to have similar vector representations.
    ![[Pasted image 20260322121711.png]]
Input Layer:
- Represents the context words within a fixed-size window around the target word.
Hidden Layer:
- Acts as an embedding lookup layer, transforming the input context into a continuous vector representation.
- The weights learned in this layer capture semantic relationships between words.
Output Layer:
- Represents the predicted probabilities of each word in the vocabulary being the target word.
- Utilizes a softmax activation function to convert raw score

##### Skipgram
While its counterpart, CBOW (Continuous Bag of Words), tries to predict a word from its neighbors, Skip-gram does the opposite: **it uses a single target word to predict the surrounding context words.**
- **Input Layer:** A single word is represented as a "One-Hot Encoded" vector (a giant vector of zeros with a single `1` at the word's index).
- **Projection (Hidden) Layer:** The input is multiplied by a weight matrix. This layer has no activation function (it's linear). The size of this layer (e.g., 300) determines the dimensions of your final word vector.
- **Output Layer:** The model outputs a probability distribution across the entire vocabulary. It uses a **Softmax** function to ensure all probabilities sum to 1.
To train, the model uses a **Window Size** ($C$). If the window size is 2, the model looks at 2 words to the left and 2 words to the right

|**Feature**|**Skip-gram**|**CBOW**|
|---|---|---|
|**Task**|Predict context from word|Predict word from context|
|**Speed**|Slower (more training pairs)|Faster|
|**Rare Words**|Excellent at representing them|Struggles with rare words|
|**Data Size**|Performs better with large data|Works well with small data|

Negative Sampling
Problem: In a standard Skip-gram model, if your vocabulary has 100,000 words, the output layer has 100,000 nodes. To calculate the probability of one "correct" context word, you have to:
1. Calculate the score for the correct word.
2. Calculate the scores for **all 99,999 other words**.
3. Sum them up to normalize the probability.
Doing this for every single word in a billion-word corpus is computationally "expensive"—it would take weeks or months to train.

Instead of asking the model, _"Which of these 100,000 words is the right one?"_, we change the question to: _"Is this specific pair of words likely to appear together (Yes/No)?"_
For every real word pair we find in our text (a **Positive Sample**), we intentionally show the model a few random "fake" pairs (**Negative Samples**).

#### How it works step-by-step:

1. **The Positive Sample:** We take a real pair from our window, like `(Target: "Coffee", Context: "Cup")`. We want the model to output a **1** (High probability).
    
2. **The Negative Samples:** we pick $k$ random words from the dictionary that are _not_ in the current window, like "Coffee" + "Octopus" or "Coffee" + "Bicycle". We want the model to output a **0** (Low probability).
    
3. **The Update:** We only update the weights for the target word ("Coffee"), the real context word ("Cup"), and the $k$ negative words.
    

> **The Result:** Instead of updating 100,000 output weights per step, we only update $k + 1$ weights (usually about 5 to 20). This is roughly **5,000x faster**.

### How do we pick the "Negative" words?

We don't pick them purely at random. We use a **Unigram Distribution** modified by a power of $3/4$.

The math looks like this:

$$P(w_i) = \frac{f(w_i)^{3/4}}{\sum_{j=0}^{n} f(w_j)^{3/4}}$$

**Why the $3/4$ power?**

It’s a clever hack. It "bumps up" the probability of selecting rare words and slightly "penalizes" the most common words (like "the" or "a"). This ensures the model doesn't just learn to distinguish "Coffee" from "the" (which is easy), but also learns to distinguish it from less frequent, more interesting words.

so if we introduce to model pair, which embedding we will get in hidden layer
 1. The Two Embedding Matrices
In the Skip-gram architecture, the model maintains two separate lookup tables (matrices):
- **$W$ (Input Matrix):** This contains the **Center Word** embeddings. When "Coffee" is the target word you are focusing on, its vector is pulled from here.
- **$W'$ (Output Matrix):** This contains the **Context Word** embeddings. When "Cup" is the word nearby (or when "Octopus" is a negative sample), their vectors are pulled from here.
What happens in the Hidden Layer?
In a Skip-gram model, the "Hidden Layer" isn't doing any complex math like a deep neural network. It acts as a **lookup mechanism**.
1. **Input:** You feed the model the word "Coffee" (as a one-hot vector).
2. **Projection:** Multiplying that one-hot vector by the Input Matrix $W$ simply "plucks out" the specific row corresponding to "Coffee."
3. **The Result:** The values in that row **are** the hidden layer.

 **Key takeaway:** The hidden layer _is_ the embedding of the input word. If your embedding size is 300, your hidden layer has 300 nodes, and those 300 values are the vector for "Coffee."
 
The Comparison (Dot Product)
Once the "Coffee" vector is sitting in the hidden layer, the model compares it to the vectors in the **Output Matrix** $W'$.

- It takes the **dot product** between the "Coffee" vector (from the hidden layer) and the "Cup" vector (from the output matrix).
- **Math:** $Score = v_{coffee} \cdot u_{cup}$
- A high dot product means the vectors are pointing in a similar direction (they are "related").

Which one do we keep?
Once training is finished, you technically have two vectors for every word: one from the input matrix and one from the output matrix.
- **The Standard Choice:** Most implementations (like Gensim or the original Google paper) discard the Output Matrix ($W'$) and keep the **Input Matrix ($W$)** as the final word embeddings.
- **The "Pro" Choice:** Some researchers found that averaging the two ($W + W'$) or concatenating them can sometimes result in slightly better performance, but the Input Matrix alone is usually more than enoug