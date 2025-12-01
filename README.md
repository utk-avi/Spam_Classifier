# 📘 **README — Spam Classification Using Naive Bayes & SVM**

This project implements a **spam message classifier from scratch** using:

* **Text preprocessing**
* **Custom dictionary (vocabulary) building**
* **Bag-of-words feature matrix**
* **Multinomial Naive Bayes**
* **SVM with RBF Kernel** (via provided `svm.py`)
* **Hyperparameter tuning for SVM radius**

The entire ML pipeline is coded manually using **NumPy**, without scikit-learn—making the logic transparent and educational.

---

# ⭐ Project Workflow

The complete flow of this project:

```
Load dataset (TSV)
       ↓
Clean + tokenize messages
       ↓
Create dictionary of frequent words (≥ 5 occurrences)
       ↓
Transform messages into bag-of-words matrix
       ↓
Train Naive Bayes classifier
       ↓
Evaluate on validation/test sets
       ↓
Tune SVM radius using validation set
       ↓
Evaluate best SVM on test set
```

---

# 📂 **Folder Structure**

```
project/
│
├── Data/
│   ├── ds6_train.tsv
│   ├── ds6_val.tsv
│   └── ds6_test.tsv
│
├── svm.py                # Provided SVM helper
├── util.py               # load_spam_dataset(), etc.
├── spam_classifier.py    # (Your main code)
└── README.md
```

---

# 🔍 **Dataset Format**

Each dataset file (`train`, `val`, `test`) is a **TSV** with:

```
label   message
spam    "Congratulations! You won..."
ham     "Call me when you're free."
```

Labels:

* `"spam"` → **1**
* `"ham"` → **0**

Loaded using `util.load_spam_dataset()`.

---

# 🧩 **Function Descriptions**

---

## 🔹 `get_words(message)`

* Converts a raw message into **lowercase tokens**
* Simple `.split()` tokenizer (no regex, no stemming)

---

## 🔹 `create_dictionary(messages)`

Builds a vocabulary dictionary:

* Counts all words in all training messages
* Keeps only words appearing in **≥ 5 messages**
* Returns `{word: index}` mapping

This reduces noise and creates a compact feature space.

---

## 🔹 `transform_text(messages, dictionary)`

Transforms each message into a **bag-of-words row vector**:

* Each row = one message
* Each column = word count for dictionary word
* Output shape = `(num_messages, vocab_size)`

Example:

```
message: "hello hello win"
dictionary: {"hello":0, "win":1}

→ [2, 1]
```

---

## 🔹 `fit_naive_bayes(matrix, labels)`

Trains a **Multinomial Naive Bayes** model.

Learns:

* `phi_y` → P(y=1)
* `phi_y1` → P(word | spam)
* `phi_y0` → P(word | ham)

Uses Laplace smoothing (`+1` everywhere).

---

## 🔹 `predict_naive_bayes(model, matrix)`

Computes:

```
log P(x|spam) - log P(x|ham) + log (phi_y / (1 - phi_y))
```

Returns predictions as boolean array.

---

## 🔹 `compute_best_svm_radius(...)`

Performs hyperparameter search over a list of radius values for the SVM RBF kernel.

Chooses the radius with best **validation accuracy**.

---

## 🔹 `svm.train_and_predict_svm(...)`

Provided implementation (in `svm.py`) that trains an SVM with an RBF kernel and predicts labels.

---

# 💡 **Running the Program**

```bash
python spam_classifier.py
```

Expected console output:

```
Naive Bayes had an accuracy of 0.92 on the testing set
The optimal SVM radius was 1
The SVM model had an accuracy of 0.95 on the testing set
```

(Actual numbers depend on dataset.)

---

# 📊 **Models Used**

## **1️⃣ Multinomial Naive Bayes**

Great for text classification:

* Fast
* Simple
* Performs well with word counts

Uses formula:

```
P(y|x) ∝ P(y) ∏ P(word|y)^count
```

---

## **2️⃣ SVM with RBF Kernel**

Powerful classifier for non-linear decision boundaries.

Uses:

```
K(x, x') = exp(-||x - x'||² / r)
```

Radius `r` is tuned using validation set.

---

# 🧠 **Why Both Models?**

This project demonstrates:

### ✔ How a simple probabilistic model (Naive Bayes) performs

### ✔ How a more powerful discriminative model (SVM) compares

Perfect for ML coursework or personal learning.

---

# 🛠 Dependencies

```
numpy
collections (built-in)
matplotlib (if plotting SVM boundaries)
```

Install:

```bash
pip install numpy matplotlib
```

---

# 🏁 **Conclusion**

This project shows how to build a complete spam-classification pipeline **from scratch**, including:

* Tokenizing text
* Building vocabulary
* Creating BOW matrix
* Training Naive Bayes
* Tuning an SVM
* Evaluating models

It’s clean, transparent, and perfect for learning the fundamentals behind real-world text classification.

---
