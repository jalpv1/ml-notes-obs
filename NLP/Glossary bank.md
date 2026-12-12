
A corpus (plural: _corpora_) in Natural Language Processing (NLP) is ==a large, structured, and organized collection of machine-readable texts or speech transcriptions==. It serves as a foundational dataset for training machine learning models, performing statistical analysis, and developing NLP applications like chatbots or translation tools

Edit distance that measures how similar two words or strings are based on the number of edits (insertions, deletions, substitutions) it takes to change one string into the other. Edit distance plays a role in NLP whenever we need compare two words or strings, for example in the crucial word error rate metric for automatic speech recognition.

Word Types (Vocabulary)

**Word types** are the **distinct/unique words** in a text.
- If a word appears **multiple times**, it is still counted **once** as a type.
- The set of all unique words is called the **vocabulary**.
Mathematically:
- If the vocabulary is VVV, then the number of word types is **∣V∣|V|∣V∣**.

One is function words, the grammatical words like English a and of, that tend not to grow indefinitely (a language tends to have a fixed content words number of these). The other is content words: nouns, adjectives and verbs that tend to have meanings about people and places and events. Nouns, and especially particular nouns like names and technical terms do tend to grow indefinitely. So models that are sensitive to this difference between function words and content words have one value of β for the initial part of the corpus where all words are still appearing