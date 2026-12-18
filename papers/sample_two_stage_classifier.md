# Two-Stage Keyword-Guided Text Classification (Sample Paper)

> 這是一篇為了示範系統而自行撰寫的範例論文，內容是虛構的，不對應任何真實發表。

## Abstract

Short customer messages are hard to classify because they contain few words and many typos. We propose a two-stage method that first learns general sentence representations with a keyword-guided pre-training objective and then fine-tunes a light classifier. On our in-house dataset of 50k messages, the method improves macro-F1 by 4.1 points over a fine-tuned baseline while using 30% fewer parameters.

## 1 Introduction

Customer support teams receive thousands of short messages every day. Routing each message to the right team requires a text classifier, but short and noisy messages make standard models unstable. Existing approaches either rely on large pre-trained models that are expensive to deploy, or on keyword rules that break when users misspell words.

Our key idea is to let keywords guide representation learning instead of using them as hard rules. We first clean and tokenize messages, then build a sentence vector that mixes token embeddings with keyword weights, and finally train the classifier in two stages. Section 3 describes the method in detail and Section 4 reports experiments.

## 2 Related Work

Keyword-based routing systems are simple but brittle. Pre-trained transformers achieve high accuracy but are costly. Our work sits between the two by using keywords only as a soft training signal.

## 3 Method

Our method has four parts: data preprocessing (Section 3.1), keyword-weighted sentence encoding (Section 3.2), the classifier and its loss (Section 3.3), and the two-stage training schedule (Section 3.4). The input is a raw customer message and the output is a predicted category label.

### 3.1 Data Preprocessing

We lowercase every message, replace URLs and phone numbers with special tokens, and correct common typos with a dictionary of 2,000 frequent misspellings. The cleaned message is then split into sub-word tokens with a byte-pair encoding vocabulary of 16k entries.

Messages longer than 64 tokens are truncated, and shorter ones are padded. The result of preprocessing is a fixed-length token sequence for each message.

### 3.2 Keyword-Weighted Sentence Encoding

Each token $t_i$ is mapped to an embedding vector $e_i$. We compute a keyword weight for every token using its TF-IDF score inside the training set:

$$ w_i = \frac{\text{tfidf}(t_i)}{\sum_j \text{tfidf}(t_j)} \tag{1} $$

The token embeddings are passed through a two-layer bidirectional GRU to obtain contextual states $h_i$. The sentence vector is the keyword-weighted sum of these states:

$$ s = \sum_i w_i \, h_i \tag{2} $$

Using Eq. (1) as weights lets informative words dominate the sentence vector even when the message contains typos or filler words.

### 3.3 Classifier and Loss

The sentence vector $s$ from Section 3.2 is fed into a single linear layer followed by a softmax to obtain class probabilities:

$$ p = \text{softmax}(W s + b) \tag{3} $$

We train with cross-entropy plus a keyword alignment term that pulls the sentence vector toward the average embedding of the gold class keywords $k_y$:

$$ \mathcal{L} = -\log p_y + \lambda \, \lVert s - k_y \rVert^2 \tag{4} $$

We set $\lambda = 0.1$ in all experiments.

### 3.4 Two-Stage Training

In stage one, we pre-train the encoder from Section 3.2 on 1M unlabeled messages using only the keyword alignment term of Eq. (4), where $k_y$ is replaced by the mean embedding of the message's own top-3 keywords. This teaches the encoder to place messages with similar keywords close together.

In stage two, we attach the classifier from Section 3.3 and fine-tune all parameters on the labeled data with the full loss in Eq. (4). We use Adam with a learning rate of 2e-4 for 10 epochs and keep the checkpoint with the best validation macro-F1.

## 4 Experiments

We evaluate on 50k labeled messages split 80/10/10 into train, validation, and test sets with 12 categories. Our method reaches 86.3 macro-F1, compared with 82.2 for a fine-tuned baseline encoder of the same size. Removing stage one drops performance to 83.0, and removing the keyword alignment term drops it to 84.1.

## 5 Conclusion

Letting keywords guide representation learning, rather than acting as hard rules, gives a small and robust classifier for short noisy messages. Future work will extend the keyword weights to multilingual messages.
