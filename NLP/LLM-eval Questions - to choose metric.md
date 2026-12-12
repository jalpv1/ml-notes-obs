Choosing the right evaluation strategy for Large Language Models (LLMs) requires balancing accuracy, cost, and the specific nature of your task. The three questions you listed are exactly the foundational pillars of this decision-making process.

Here is how the answers to those questions directly influence your choice of evaluation metrics and frameworks:

---

## 1. Is ground truth or reference data available?

This question determines whether you can use automated, comparison-based metrics or if you need to rely on reference-free evaluation.

- **If YES (Reference data is available):**
    
    You can use traditional NLP metrics and semantic similarity tools.
    
    - _Influence:_ If you have human-written target summaries or translations, you can use **BLEU, ROUGE, or METEOR** for quick, cheap, deterministic scoring. If you want to check for meaning rather than exact words, you can use vector-based comparisons like **BERTScore** or **Cosine Similarity**.
        
- **If NO (No reference data exists):**
    
    This is common in open-ended generation (e.g., "Write a creative email to a client").
    
    - _Influence:_ You must pivot to **Reference-Free Evaluation**. This usually involves using an **LLM-as-a-Judge** (like GPT-4) to evaluate the output based on a set of rubrics (e.g., tone, politeness, structure), or deploying **Human-in-the-loop** evaluation.
        

---

## 2. Does the task have a single correct answer?

This question separates **objective tasks** (classification, extraction) from **subjective tasks** (creative writing, summarization, chatting).

- **If YES (Single correct answer / Deterministic):**
    
    - _Influence:_ You should use standard data science metrics like **Accuracy, Precision, Recall, and F1-Score**. For example, if the LLM is classifying support tickets into "Refund" or "Technical Support," or extracting a specific date from a document, evaluation is straightforward: the answer is either 100% right or 100% wrong. You can automate this entirely with simple code assertions.
        
- **If NO (Open-ended / Generative):**
    
    - _Influence:_ You cannot use simple accuracy. Instead, you must evaluate the _quality_ and _attributes_ of the text. You will need to use **LLM-as-a-Judge** for complex criteria (like toxicity, helpfulness, or hallucinations) or **Semantic Similarity metrics** (like BERTScore) to see if the model's answer aligns with the _intent_ of a reference answer, even if the phrasing is completely unique.
        

---

## 3. Are you evaluating at the individual response level or the full dataset level?

This dictates the scale, cost, and operational workflow of your evaluation strategy.

- **If Individual Response Level (Real-time / Production Monitoring):**
    
    You are looking at telemetry and guardrails for live users to catch a bad response before or right after it happens.
    
    - _Influence:_ You need **low-latency, low-cost, reference-free metrics**. You cannot run a massive, expensive LLM-as-a-judge prompt on every single user interaction. Instead, you deploy small, specialized guardrail models (like Llama-Guard) to quickly check for toxicity, or use regex/fuzz-matching to ensure the model didn't output forbidden phrases or leaked PII.
        
- **If Full Dataset Level (Benchmarking / CI/CD Pipelines):**
    
    You are testing a new model variant or prompt template against a test suite of 500+ prompts before pushing to production.
    
    - _Influence:_ Latency is less important here, but comprehensive insights are vital. You will lean heavily on **automated batch evaluation**—running your entire dataset through an **LLM-as-a-judge pipeline** or calculating aggregate **ROUGE/BERTScore** averages across the whole set. This gives you a macro-view (e.g., _"Model B increased overall factual accuracy by 4% over Model A"_).
        

---

## Summary Decision Matrix

|**Scenario**|**Best Evaluation Choice**|**Why?**|
|---|---|---|
|**No Reference + Open-Ended** (e.g., Ideation chatbot)|**LLM-as-a-Judge** or Human Review|No single right answer exists; requires qualitative reasoning to grade.|
|**Has Reference + Open-Ended** (e.g., Translation)|**BERTScore / BLEU / METEOR**|You have a target to compare against, but need to allow for linguistic variety.|
|**Single Correct Answer** (e.g., Sentiment Analysis)|**F1-Score / Accuracy**|Completely objective; binary right/wrong checking is fast and flawless.|
|**Real-time Individual Level** (e.g., Live Customer Support)|**Guardrail Models / Lightweight Classifiers**|Needs to be instantaneous and cheap to protect the user experience in real-time.|

Are you currently designing an evaluation pipeline for a specific use case, like a RAG system or a customer support agent?