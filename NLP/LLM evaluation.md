- **Reference-Based Metrics:** Compare generated outputs against ground truth using tools like BLEU, ROUGE, METEOR, and BERTScore.
- **Reference-Free Metrics:** Assess outputs without a reference, focusing on attributes like tone, coherence, or structure — often leveraging LLM-as-a-Judge.

**Reference-Based Metrics
BLEU
BLEU measures **precision**: how many words/phrases in the machine-generated text _actually belong_ in the human reference?

- **Scale:** 0 to 1 (or 0% to 100%).
    
- **Interpretation:** Higher is better. A score above 0.40 (40%) is generally considered high quality, while anything above 0.60 often outperforms human translators

Best Task
- **Machine Translation (MT):** This is what BLEU was born for.

Why use it?

It is incredibly fast, easy to calculate, and correlates well with human judgment at a corpus level (across a whole dataset).

BLEU calculates modified n-gram precision ($p_n$) and applies a **Brevity Penalty (BP)** so the AI doesn't game the system by just printing one correct word.

$$p_n = \frac{\sum_{C \in \{\text{Candidates}\}} \sum_{\text{n-gram} \in C} \text{Count}_{\text{clip}}(\text{n-gram})}{\sum_{C' \in \{\text{Candidates}\}} \sum_{\text{n-gram}' \in C'} \text{Count}(\text{n-gram}')}$$

$$\text{BP} = \begin{cases} 1 & \text{if } c > r \\ e^{(1 - r/c)} & \text{if } c \le r \end{cases}$$

$$\text{BLEU} = \text{BP} \cdot \exp \left( \sum_{n=1}^{N} w_n \log p_n \right)$$

_(Where $c$ is candidate length, $r$ is reference length, and $w_n$ is typically $1/N$.)_



ROUGE (Recall-Oriented Understudy for Gisting Evaluation)

What it is & How to understand the value
Unlike BLEU, ROUGE measures **recall**: how many words/phrases from the _human reference_ did the machine manage to _capture_?
- **Scale:** 0 to 1 (or 0% to 100%).
- **Interpretation:** Higher is better. Because summarization is highly subjective, ROUGE scores look lower on paper (e.g., a ROUGE-L of 0.35 to 0.45 is often considered very good).
- **Variants:** **ROUGE-N** (looks at n-grams) and **ROUGE-L** (looks at the Longest Common Subsequence).

Best Task
- **Text Summarization:** Because a good summary must capture all the vital information from the source.

Why use it?
If an AI leaves out a massive, crucial chunk of the reference text, BLEU might still give it a high score, but ROUGE will penalize it heavily for omitting data.

### Formula (ROUGE-N Recall)

$$\text{ROUGE-N} = \frac{\sum_{R \in \{\text{References}\}} \sum_{\text{n-gram} \in R} \text{Count}_{\text{match}}(\text{n-gram})}{\sum_{R \in \{\text{References}\}} \sum_{\text{n-gram} \in R} \text{Count}(\text{n-gram})}$$

---

## 3. METEOR (Metric for Evaluation of Translation with Explicit Ordering)

### What it is & How to understand the value

METEOR is the intellectual sibling to BLEU. Instead of looking for exact word matches, it uses a dictionary to match **exact words, stem words** (_"walk"_ matches _"walking"_), and **synonyms** (_"sofa"_ matches _"couch"_).

- **Scale:** 0 to 1.
    
- **Interpretation:** Highly accurate. A score above 0.50 usually indicates excellent alignment with human thought.
    

### Best Task

- **Machine Translation & High-Quality Text Generation:** Especially when you want to give the AI creative freedom to use synonyms.
    

### Why use it?

BLEU is notoriously brutal; if the AI writes "the tiny dog" and the human wrote "the small puppy", BLEU gives it a zero. METEOR understands they mean the same thing. It also scores at the sentence level much better than BLEU.

### Formula

It calculates the harmonic mean of precision ($P$) and recall ($R$), heavily weighting recall, and multiplies it by a penalty for word order fragmentation ($Frag$).

$$F_{\text{mean}} = \frac{10 \cdot P \cdot R}{R + 9P}$$

$$\text{Penalty} = 0.5 \cdot \left( \frac{\text{Chunks}}{\text{Matches}} \right)^3$$

$$\text{METEOR} = F_{\text{mean}} \cdot (1 - \text{Penalty})$$

---

## 4. BERTScore

### What it is & How to understand the value

The modern powerhouse. Instead of matching literal strings or dictionary synonyms, BERTScore converts the candidate and reference sentences into **vector embeddings** using a pretrained transformer model (like BERT). It then calculates the cosine similarity between the vectors.

- **Scale:** 0 to 1 (though often tightly clustered between 0.70 and 0.95 because of how vector spaces work).
    
- **Interpretation:** It evaluates **semantic similarity** (meaning) rather than surface-level spelling.
    

### Best Task

- **LLM Generation, Paraphrasing, Creative Writing, & Dialogue:** Tasks where phrasing can vary wildly but the core meaning must remain identical.
    

### Why use it?

It completely bypasses the limitations of exact matching. If the candidate says _"I'm thrilled"_ and the reference says _"I am incredibly happy"_, BERTScore recognizes that the mathematical "meaning" is nearly identical, granting a high score.

### Formula

Using contextual embeddings $x$ for the reference and $\hat{x}$ for the candidate, it computes the cosine similarity matrix and derives Recall ($R_{\text{BERT}}$), Precision ($P_{\text{BERT}}$), and an $F_1$ score ($F_{\text{BERT}}$).

$$R_{\text{BERT}} = \frac{1}{|x|} \sum_{x_i \in x} \max_{\hat{x}_j \in \hat{x}} x_i^\top \hat{x}_j$$

$$P_{\text{BERT}} = \frac{1}{|\hat{x}|} \sum_{\hat{x}_j \in \hat{x}} \max_{x_i \in x} x_i^\top \hat{x}_j$$

$$F_{\text{BERT}} = 2 \cdot \frac{P_{\text{BERT}} \cdot R_{\text{BERT}}}{P_{\text{BERT}} + R_{\text{BERT}}}$$

---

## Quick Reference Summary

|**Metric**|**Primary Focus**|**Best For**|**Main Advantage**|
|---|---|---|---|
|**BLEU**|Precision (Exact match)|Machine Translation|Fast, standard baseline|
|**ROUGE**|Recall (Exact match)|Summarization|Ensures info isn't left out|
|**METEOR**|Precision/Recall + Synonyms|Translation / Generation|Understands stems & synonyms|
|**BERTScore**|Semantic Meaning (AI Vectors)|LLMs / Chat / Paraphrasing|Understands conceptual intent|

[[LLM-eval Questions - to choose metric]]

Precision, Recall, and F1-Score
**The Golden Rule:** Use **BLEU/ROUGE/BERTScore** when evaluating _how well text is written_ (style, phrasing, summarization). Use **Precision/Recall/F1** when evaluating _the correctness of concrete data, facts, or actions_.
- **When extracting structured data:** If your LLM is outputting JSON, calling APIs, or extracting specific entities (names, dates, prices) from text. You don't care about sentence flow (BLEU); you care if the data points are strictly right or wrong. 
- **When evaluating RAG search systems:** When testing if your search engine retrieved the correct documents from a database. BLEU cannot evaluate database retrieval accuracy.
- **When checking for hallucinations (Faithfulness):** When you need to count how many factual claims the LLM made versus how many are actually supported by the source document. A model can get a high BLEU score by repeating words from the prompt, but still hallucinate a fake statistic.
- **When the dataset is highly imbalanced:** If you are evaluating an LLM classifier on a dataset where 95% of the data belongs to one category. Accuracy and BLEU will lie to you, but F1-score will show you the true performance.

- **True Positive (TP):** Predicted Yes, Actual Yes (Sick person correctly diagnosed as sick).
- **False Positive (FP):** Predicted Yes, Actual No (Healthy person wrongly diagnosed as sick).
- **True Negative (TN):** Predicted No, Actual No (Healthy person correctly diagnosed as healthy).
- **False Negative (FN):** Predicted No, Actual Yes (Sick person wrongly diagnosed as healthy).

 Precision (The Quality of "Yes" Predictions)
- **The Question:** _"Out of all the things the model predicted as Positive, how many were actually Positive?"_
- **The Formula:**
    $$\text{Precision} = \frac{\text{TP}}{\text{TP} + \text{FP}}$$
    

Precision is all about **minimizing False Positives**. You want high precision when the cost of a false alarm is incredibly high.

- **Real-World Example (Spam Filter):** If a spam filter has low precision, it means it is aggressively marking important, legitimate emails as "Spam" (False Positive). You want high precision here because you don't want to miss a job offer just because the model guessed it was junk.
    

Recall / Sensitivity (The Thoroughness of the Model)

- **The Question:** _"Out of all the actual Positive cases in the dataset, how many did the model successfully find?"_
- **The Formula:**
    $$\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$$
    

Recall is all about **minimizing False Negatives**. You want high recall when missing a positive case is dangerous or costly.

- **Real-World Example (Cancer Detection):** If a model screens for cancer, a False Positive means a healthy patient undergoes more testing (stressful, but safe). A False Negative means a sick patient is sent home told they are fine (deadly). You want high recall here because you cannot afford to miss a single positive case.
    


The F1-Score (The Balanced Compromise)
- **The Question:** _"What is the overall balance between Precision and Recall?"_

There is a natural tug-of-war between Precision and Recall. If you make a model incredibly cautious so it only predicts "Yes" when it is 100% sure, Precision goes up, but Recall drops. If you make the model predict "Yes" for almost everything, Recall goes up, but Precision tanks.

The **F1-Score** is the **harmonic mean** of Precision and Recall. It gives you a single metric that represents both. It heavily punishes extreme imbalances (if either Precision or Recall is close to zero, the F1-score crashes).
- **The Formula:**
    $$\text{F1-Score} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
    

You use the F1-Score when you have an **imbalanced dataset** and you need a good balance of both precision and recall to solve the problem effectively.


LLM as a judge
https://towardsdatascience.com/llm-as-a-judge-a-practical-guide/
