# ML / DL learning log

My working notes while studying machine learning and deep learning from the ground up
(code and comments are in Turkish). This is a study log, not a finished project: each file is a small,
self-contained experiment written while learning the topic.

Kendi çalışma notlarım: makine öğrenmesini ve derin öğrenmeyi temelden çalışırken yazdığım küçük deneyler.

## Classical ML (`ML ALGORİTMALARI ve BAŞLANGIÇ/`)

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

## Deep learning (`DL ALGORİTMALARI/`)

| File | Topic |
|---|---|
| `micrograd.ipynb` | Following Andrej Karpathy's *Neural Networks: Zero to Hero* — building a scalar autograd engine and backpropagation from scratch |

Next: makemore (bigram → MLP → WaveNet), then GPT from scratch.

## Run

```bash
pip install numpy pandas scipy scikit-learn
python "ML ALGORİTMALARI ve BAŞLANGIÇ/knn.py"
```
