 process of breaking a document or body of text into smaller units, known as tokens. (make text suitable for ML models)
 *morpheme*, the meaningful subpart of words (like the morpheme -er in the word longer, the word fox consists of one morpheme (the morpheme fox) while the word cats consists of two: the morpheme cat and the morpheme -s that indicates plural.)

it’s crucial for a tokenization algorithm to find a middle ground that can retain as much semantic meaningful information as possible while also limiting vocabulary size of the model to a certain extent. Meet our new friend, sub-word tokenization!

Types:
*Word-level tokenization* 
+:
 easy to interpret  
-: 
 large vocabulary  - (run running runner - different words)
  out - of - vocabulary words
*Character-level tokenization*
  +:
  no OOV, works for all lang
  -:
  long sequences (vocab ?), hard for model to learn meaning,  characters are separable. can not learn semantic
*Sub-words*
  `"unbelievable" → ["un", "believ", "able"]`
  smaller vocab, handles OOV problem (Handle unseen words by breaking them into known subwords.) - Reuse familiar components (prefixes, roots, suffixes). Reduce reliance on `<UNK>` tokens.


Algorithms

- Byte-pair encoding or BPE
Byte-Pair Encoding (BPE) was initially developed as an algorithm to compress texts, and then used by OpenAI for tokenization when pretraining the GPT model. It’s used by a lot of Transformer models, including GPT, GPT-2, RoBERTa, BART, and DeBERTa
Trainer:
The algorithm begins with a vocabulary that is just the set of all individual characters. It then examines the training corpus, and finds the two characters that are most frequently adjacent. The most frequent neighboring pair of characters is “A B” so we merge those, add a new merged token ‘AB’ to the vocabulary, and replace every adjacent ‘A’ ‘B’ in the corpus with the new ‘AB’. The algorithm continues to count and merge, creating new longer and longer character strings, until k merges have been done creating k novel tokens; k is thus a parameter of the algorithm. The resulting vocabulary consists of the original set of characters plus k new symbols. The only additional complication is that in practice, instead of running on the raw sequence of characters, the algorithm is usually run only inside words. That is, the algorithm does not merge across word boundaries. To do this, the input corpus is often first separated at white space and punctuation (using the regular expressions that we define later in the chapter). This gives a starting set of strings, each corresponding to the characters of a word, (with the white space usually attached to the start of the word), together with the counts of the words. Then while counts come from a corpus, merges are only allowed within the strings
![[Pasted image 20260315114928.png]]

![[Pasted image 20260315114849.png]]

encoder
Encoder just runs on the test data the merges we have learned from the training data. It runs them greedily, in the order we learned them. So first we segment each test sentence word into characters. Then we apply the first rule: replace every instance of n e in the test corpus with ne, and then the second rule: replace every instance of ne w in the test corpus with new, and so on. By the end of course many of the merges simple recreated words in the training

-  **Word Piece**
WordPiece is the tokenization algorithm Google developed to pretrain BERT. It has since been reused in quite a few Transformer models based on BERT, such as DistilBERT, MobileBERT, Funnel Transformers, and MPNET
 Google never open-sourced its implementation of the training algorithm of WordPiece
Word Piece and BPE are very similar in their approaches of achieving sub-word tokenization. Before we saw that BPE’s primary criteria was to select a candidate pair with maximum frequency. Word Piece, instead of maximizing frequency focuses on maximizing the likelihood of a candidate pair
![[Pasted image 20260315121905.png]]

- Unigram tokenization
The Unigram algorithm is used in combination with [SentencePiece](https://huggingface.co/papers/1808.06226), which is the tokenization algorithm used by models like AlBERT, T5, mBART, Big Bird, and XLNet.

SentencePiece addresses the fact that not all languages use spaces to separate words. Instead, SentencePiece treats the input as a raw input stream which includes the space in the set of characters to use. Then it can use the Unigram algorithm to construct the appropriate vocabulary

At each stage in training, we calculate probability of each sub-word token and define a loss value which would result if each sub-word token was dropped. Then we cherry pick the tokens that result in least overall loss if dropped, essentially the tokens that add very little value to the set.
https://huggingface.co/learn/llm-course/chapter6/7

