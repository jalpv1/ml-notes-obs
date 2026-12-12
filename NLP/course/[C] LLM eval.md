- Rule based metrics
 **METEOR** (**M**etric for **E**valuation of **T**ranslation with **E**xplicit **OR**dering)
The overall score is calculated as:

$$\text{METEOR} = F_{\text{mean}} \times (1 - p)$$
###  $F_{\text{mean}}$

This part of the formula calculates the harmonic mean of precision and recall:

$$F_{\text{mean}} = \frac{P \times R}{\alpha P + (1 - \alpha)R}$$

- **P (Precision):** The ratio of the number of matched n-grams to the total number of n-grams in the machine translation.
- **R (Recall):** The ratio of the number of matched n-grams to the total number of n-grams in the reference translation.
- **$\alpha$ (Alpha):** A weight parameter that determines the relative importance of Precision versus Recall
###  $p$ (Penalty)

The variable $p$ represents a penalty used to account for word order and fluency:

$$p = \gamma \times \left(\frac{c}{u_m}\right)^\beta$$

- **$c$ (Chunks):** The number of matched "chunks." A chunk is a set of matched n-grams that are adjacent in both the hypothesis and the reference. Fewer chunks mean the translation is more orderly.
- **$u_m$ (Unigrams):** The total number of matched unigrams.
- **$\gamma$ (Gamma):** A parameter that determines the maximum penalty.
- **$\beta$ (Beta):** A parameter that determines the shape of the penalty function relative to the fragmentation (the ratio of chunks to matched unigrams).

BLEU

$$\text{BLEU} = \text{BP} \times \exp \left( \frac{1}{N} \sum_{n=1}^{N} \log(p_n) \right)$$

##### BP: Brevity Penalty

This term penalizes candidate translations that are too short compared to the reference, as short translations can artificially inflate precision scores.

$$\text{BP} = \min \left( 1, \exp \left( 1 - \frac{n_{\text{ref}}}{n_{\text{pred}}} \right) \right)$$

- **$n_{\text{ref}}$**: The length (number of words) of the reference translation.
- **$n_{\text{pred}}$**: The length of the predicted (candidate) translation.
- **Behavior**: If the prediction is longer than or equal to the reference, the penalty is $1$ (no penalty). If it is shorter, the score is scaled down exponentially.
##### $p_n$: Modified n-gram Precision
This measures how many n-grams (sequences of $n$ words) in the predicted translation appear in the reference translations.

$$p_n = \frac{\sum_{n\text{-gram} \in \hat{y}} \max_{k \in [1,m]} \left[ \text{count}(\text{matching } n\text{-gram between } \hat{y} \text{ and } y_k) \right]}{\sum_{n\text{-gram} \in \hat{y}} \text{count}(n\text{-gram})}$$

- **$\hat{y}$**: The candidate translation (prediction).
- **$y_k$**: The $k$-th reference translation (since there can be multiple human references).
- **Numerator**: The total count of n-grams in the prediction that match a reference, clipped by the maximum number of times that n-gram appears in any single reference (to prevent "gaming" the metric by repeating a single correct word).
- **Denominator**: The total number of n-grams in the candidate translation.
- **$N$**: Typically, $N=4$, meaning BLEU considers unigrams, bigrams, trigrams, and 4-grams.

Problem - they all compare to reference and do not take into account stylistics variations
still requires human ratings
not correlates to ratings


LLM as a Judge
- use LLM to rate response
Output - rate
- rationalization of rate, rate alone can be not explonatory
2 types
- single response
- pairwise - Which is better A or B
good way to generate syntatic preferences

problems
- position bias - first response better
solution - try both A and B B and B and take majority voting
- verbosity bias
If one response short, other wordy - wordy is better
solution: add to instructions - not take into account length 
show in examples that verbosity is not meter

-  self-enhancement
![[Pasted image 20260512193217.png]]

to not use the same model for jydge and for generation

Best practice
1) crisp guidelines - be precise what we want
2) binary scale over granular ones
3)  write rationale before putting response
4) mitigate biases
5) look how llm evaluation corresponds to human rating - maybe change prompt
6) use low tempereture to have reproducible results


Evaluation

![[Pasted image 20260512195708.png]]
Factuallity evaluation
![[Pasted image 20260512200108.png]]

Agent
![[Pasted image 20260512200342.png]]
decompose tool call into steps
![[Pasted image 20260512200419.png]]
Types of errors
 tool prediction error: do not use tool

Potential Causes: Router error
- model does not use a tool
hallucinates tool - can be too weak model
- tool is written in bad way, and modek was learn on good examples -revamp 
- instructions across functions are clear, that model gets instructions to use tools
uses wrong tool
- issues with routers
- conflicts of API of fumctions descriptions
infers wrong arguments
introduce helper to be sure that model has everything in context
wrong response - hit error in python
 ![[Pasted image 20260512202345.png]]
 