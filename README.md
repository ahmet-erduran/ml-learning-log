# ML / DL learning log

My working notes while studying machine learning and deep learning from the ground up
(code and comments are in Turkish). This is a study log, not a finished project: each file is a small,
self-contained experiment written while learning the topic.

Kendi çalışma notlarım: makine öğrenmesini ve derin öğrenmeyi temelden çalışırken yazdığım küçük deneyler.

## Classical ML ([ML](ML/))

| File | Topic |
|---|---|
| `gradient.py` | Gradient descent by hand on a linear model |
| `linreg.py` | Linear, polynomial, Ridge and Lasso regression; cross-validation |
| `logreg.py` | Logistic regression, non-linear boundaries with polynomial features |
| `knn.py` | k-NN, feature scaling, pipelines |
| `tree.py` | Decision trees: a hand-computed split, then scikit-learn |
| `ensemble.py`, `ensemble_ic.py` | Random forest and boosting; why ensembles work (binomial vote argument) |
| `svm.py` | SVM with linear and RBF kernels |
| `np.py` | Naive Bayes for spam, computed by hand then with scikit-learn |
| `kmeans.py` | k-means, silhouette score, where k-means fails |
| `pca.py` | PCA on digits, PCA + k-NN pipeline |
| `cv.py` | Cross-validation and grid search without leakage |
| `scikit.py` | Imputation and preprocessing basics |
| `ml_tekrar.py` | One-file review of the whole classical ML workflow |
| `titanic.py` | Titanic survival, first pass: 60/20/20 split, ColumnTransformer preprocessing, logistic regression with C tuning, decision tree and k-NN comparison, log loss |
| `titanic_final.py` | Titanic, second pass: leakage-free feature engineering (title, family size, family group) and a cross-validated check of whether the new features help |

## Deep learning and Python practice

| File | Topic |
|---|---|
| [Python review](DL/python_tekrar/pythontekrari.ipynb) | Functions, recursion, nested lists and classes |
| [Micrograd notebook](DL/micrograd/micrograd.ipynb) | Scalar automatic differentiation and backpropagation |
| [Micrograd script](DL/python_tekrar/mg_final.py) | A standalone Python implementation of the scalar engine |
| [Makemore, part 1](DL/makemore/part1.ipynb) | Counting and visualizing character bigrams in names |

The deep learning exercises follow Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html).

## Run

From the repository root, try a classical ML example:

```bash
python -m pip install numpy pandas scipy scikit-learn
python ML/knn.py
```

For the notebooks:

```bash
python -m pip install jupyterlab matplotlib torch graphviz
jupyter lab
```

Run the Makemore notebook from its own directory so it can read [names.txt](DL/makemore/names.txt). To render computation graphs in Micrograd, install the Graphviz system executable as well.
