# Multi-Label Tweet Classification - PyTorch & Word2Vec Embeddings

## Situation & Task
Social media posts discussing public health and vaccines often express multiple overlapping concerns simultaneously (e.g., `side-effect`, `rushed`, `mandatory`, `ingredients`). The goal of this NLP project was to preprocess a multi-label Twitter dataset (`mLabel_tweets.csv`) across **12 distinct label classes** and build a neural multi-label classifier using dense word embeddings.

## Action (Tech Stack & Workflow)
* **Tools Used:** Python, PyTorch, Gensim (`Word2Vec`), NLTK, Scikit-learn, Jupyter Notebook
* **Label Engineering & Text Embeddings:**
  * Parsed multi-label annotations separated by spaces and commas using regular expressions and encoded target classes into a **12-column binary matrix** via `MultiLabelBinarizer`.
  * Split the dataset into **80% training** and **20% test** subsets, tokenized lowercased tweets with NLTK (`word_tokenize`), and trained a **100-dimensional Word2Vec** model (`window=5`, `min_count=2`).
  * Computed document-level feature vectors by averaging in-vocabulary token embeddings for each tweet.
* **PyTorch Neural Architecture:**
  * Built a feedforward multi-label classifier (`Linear(100, 128)` $\rightarrow$ `ReLU` $\rightarrow$ `Linear(128, 12)` $\rightarrow$ `Sigmoid`) trained with **Binary Cross-Entropy Loss (`BCELoss`)** and the **Adam** optimizer (`lr=0.001`, `batch_size=32`).

## Result & Key Insights
* **Baseline Evaluation:** Evaluated test-set predictions at a `0.5` probability threshold, achieving a **Micro-F1 score of ~0.245** (`0.2446`) across all 12 multi-label classes with a lightweight 3-epoch Word2Vec baseline.
* **Pipeline Takeaways:** Demonstrated end-to-end multi-label text vectorization and sigmoid-based PyTorch classification, establishing a baseline ready for contextual transformer embeddings (e.g., BERT/RoBERTa) and class-threshold tuning.

## Repository Structure
* `multilabel_embeddings.ipynb` - Complete Jupyter Notebook covering Kaggle dataset ingestion, regex multi-label parsing, Word2Vec training, PyTorch neural network training, and Micro-F1 evaluation
