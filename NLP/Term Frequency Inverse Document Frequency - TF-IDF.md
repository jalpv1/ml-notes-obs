TF-IDF is a numerical statistic that reflects the significance of a word within a document relative to a collection of documents, known as a corpus. 

TF-IDF is to quantify the importance of a term in a document with respect to its frequency in the document and its rarity across multiple documents.


#### Term Frequency (TF)
==T====F measures the frequency of a term within a document==
The goal is to emphasize words that are frequent within a document.
![[Pasted image 20260321154121.png]]
#### ​Inverse Document Frequency (IDF)
IDF measures the rarity of a term across a collection of documents. It is calculated as the logarithm of the ratio of the total number of documents to the number of documents containing the term. The goal is to penalize words that are common across all documents.
![[Pasted image 20260321154611.png]]
#### IDF: TF-IDF
TF-IDF(_t_,_d_,_D_)=_TF_(_t_,_d_)×_IDF_(_t_,_D_)
#### Applications
1. ****Document Similarity and Clustering:**** By converting documents into numerical vectors TF-IDF enables comparison and grouping of related texts. This is valuable for clustering news articles, research papers or customer support tickets into meaningful categories.
2. ****Text Classification:**** It helps in identify patterns in text for spam filtering, sentiment analysis and topic classification.
3. ****Keyword Extraction:**** It ranks words by importance making it possible to automatically highlight key terms, generate document tags or create concise summaries.
4. ****Recommendation Systems:**** Through comparison of textual descriptions TF-IDF supports suggesting related articles, videos or products enhancing user engagemen

https://towardsdatascience.com/text-vectorization-term-frequency-inverse-document-frequency-tfidf-5a3f9604da6d/

It is unable to capture the **semantics**. For example, **funny** and **humorous** are synonyms, but TFIDF does not capture that. Moreover, TFIDF can be computationally expensive if the vocabulary is vast.


Term Frequency – Inverse Document Frequency (TFIDF) is a technique for text vectorization based on the Bag of words (BoW) model. It performs better than the BoW model as it considers the importance of the word in a document into consideration. The main limitation is that it does not capture the semantic meaning of the words. This limitation of TFIDF can be overcome by more advanced techniques such as word2Vec.
