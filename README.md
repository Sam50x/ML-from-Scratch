# ML from Scratch

Core machine learning algorithms implemented from scratch with NumPy and compared against their scikit-learn counterparts on Kaggle datasets.

## Models

| #  | Model                                      | Status  | Data |
|----|--------------------------------------------|---------|------|
| 01 | [Linear Regression](./01%20-%20Linear%20Regression) | Done    | Synthetic data, [House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/) |
| 02 | [Logistic Regression](./02%20-%20Logistic%20Regression) | Done    | Synthetic data, [Titanic](https://www.kaggle.com/competitions/titanic) |
| 03 | [K-Nearest Neighbors (KNN)](./03%20-%20KNN) | Done    | Synthetic data, [Iris](https://www.kaggle.com/competitions/iris-classification-challenge) |
| 04 | [Naive Bayes](./04%20-%20Naive%20Bayes)     | Done    | Synthetic data, [Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started) |
| 05 | [Support Vector Machine (SVM)](./05%20-%20SVM) | Done    | Synthetic data, [Titanic](https://www.kaggle.com/competitions/titanic) |
| 06 | [Decision Tree](./06%20-%20Decision%20Tree) | Done    | Synthetic data, [Titanic](https://www.kaggle.com/competitions/titanic) (classifier), [House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/) (regressor) |
| 07 | [Random Forest](./07%20-%20Random%20Forest) | Done    | Synthetic data, [Titanic](https://www.kaggle.com/competitions/titanic) (classifier), [House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/) (regressor) |
| 08 | [Gradient Boosting](./08%20-%20Gradient%20Boosting) | Done    | Synthetic data, [Titanic](https://www.kaggle.com/competitions/titanic) (classifier), [House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/) (regressor) |
| 09 | [Principal Component Analysis (PCA)](./09%20-%20PCA) | Done    | Synthetic data, [House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/) + [Titanic](https://www.kaggle.com/competitions/titanic) (as preprocessing) |
| 10 | [K-Means](./10%20-%20KMeans)               | Done    | Synthetic data, [K-Means Clustering - XM](https://www.kaggle.com/competitions/k-means-clustering-xm) |
| 11 | [DBSCAN](./11%20-%20DBSCAN)                | Done    | Synthetic data, [K-Means Clustering - XM](https://www.kaggle.com/competitions/k-means-clustering-xm) |
| 12 | [Gaussian Mixture Model (GMM)](./12%20-%20GMM) | Done    | Synthetic data, [K-Means Clustering - XM](https://www.kaggle.com/competitions/k-means-clustering-xm) |
| 13 | Projects                                   | In progress | DemandIQ (regression, done), ActivityIQ (classification, done), SegmentIQ (clustering), each with its own stacked ensemble |

All models share one interface: hyperparameters go in the constructor, and `fit(X, y)` / `predict(X)` (or `transform(X)` for PCA) take only the data. The unsupervised models (PCA, K-Means, and DBSCAN) call `fit(X)` without labels.

## Experiment setup

- **Titanic:** stratified 70/30 split (623 / 268 passengers), with `FamilySize` and `IsAlone` features, median imputation and scaling for numeric columns, one-hot `Embarked`, and ordinal `Sex`.
- **House Prices:** 70/30 split (1,022 / 438 houses). Outliers in the highest-variance columns (`SalePrice` included) are clipped to the 10th and 90th percentiles, and columns that are mostly missing, mostly zero, or highly correlated are dropped. Numeric columns are imputed and scaled, and categorical ones are one-hot encoded.
- **Preprocessed data:** Notebooks now load preprocessed CSVs from `data/<dataset>/preprocessed/` (full training set, test set, and targets) so the same cleaned features are reused across models.
- **Kaggle submissions:** the preprocessing is refitted on the full training set and the models are retrained on it.
- **scikit-learn baselines** use matching settings. Tree depth starts at 0 at the root, so my `max_depth=k` equals scikit-learn's `max_depth=k+1`, and the tables list scikit-learn's own value.
- **Metrics:** House Prices validation RMSE is in dollars on the clipped `SalePrice`, and the Kaggle score is RMSE on the log of the price. Lower is better.

## 01 - Linear Regression

[`my_linear_regression.py`](./01%20-%20Linear%20Regression/my_linear_regression.py) · [`notebook.ipynb`](./01%20-%20Linear%20Regression/notebook.ipynb)

Minimizes the mean squared error, with no regularization, using either the closed-form normal equation (`mode='normal_equation'`, the default) or gradient descent (`mode='gradient_descent'`, `epochs=1000`, `learning_rate=0.01`).

```python
from my_linear_regression import Linear_Regression

model = Linear_Regression(mode='gradient_descent', epochs=1000, learning_rate=0.01)
model.fit(X_train, y_train)
y_pred = model.predict(X_val)
```

Synthetic data (10 samples): MSE 0.3750 with the normal equation and 0.3759 with gradient descent. House Prices:

| Model | Validation RMSE | Kaggle score (RMSE) |
|-------|-----------------|---------------------|
| Mine (Normal Equation) | 18,884.06 | 0.16664 |
| Mine (Gradient Descent) | 18,412.12 | 0.16219 |
| scikit-learn `LinearRegression` | 18,884.06 | 0.16664 |

## 02 - Logistic Regression

[`my_logistic_regression.py`](./02%20-%20Logistic%20Regression/my_logistic_regression.py) · [`notebook.ipynb`](./02%20-%20Logistic%20Regression/notebook.ipynb)

Binary classifier trained with gradient descent on the log loss, with no regularization (`epochs=1000`, `learning_rate=0.1`, `threshold=0.5`). It also provides `predict_proba`.

```python
from my_logistic_regression import Logistic_Regression

model = Logistic_Regression(epochs=1000, learning_rate=0.1)
model.fit(X_train, y_train)
y_pred = model.predict(X_val)
```

Synthetic data (100 samples): 0.96 accuracy on the training data. Titanic, against scikit-learn with `penalty=None`:

| Model | Validation accuracy | Kaggle score (accuracy) |
|-------|---------------------|-------------------------|
| Mine | 0.8097 | 0.76555 |
| scikit-learn `LogisticRegression` | 0.8022 | 0.76315 |

Mine now edges out scikit-learn on both the validation set and Kaggle; the two disagree on 13 of the 418 test passengers.

## 03 - K-Nearest Neighbors (KNN)

[`my_knn.py`](./03%20-%20KNN/my_knn.py) · [`notebook.ipynb`](./03%20-%20KNN/notebook.ipynb)

Predicts the majority class among the `n_neighbors` closest training points, using Euclidean distance. The features should be scaled.

```python
from my_knn import KNN

model = KNN(n_neighbors=5)
model.fit(X_train, y_train)
y_pred = model.predict(X_val)
```

Synthetic data (random labels): 0.30 accuracy, which is about chance. Iris:

| Model | Validation accuracy | Kaggle score (accuracy) |
|-------|---------------------|-------------------------|
| Mine (k = 3) | 0.9524 | |
| Mine (k = 5) | 1.0000 | |
| Mine (k = 10) | 1.0000 | 0.94444 |
| scikit-learn `KNeighborsClassifier` (k = 10) | 1.0000 | 0.94444 |

The validation set has only 21 samples, so `k=5` and `k=10` cannot be told apart.

## 04 - Naive Bayes

[`my_naive_bayes.py`](./04%20-%20Naive%20Bayes/my_naive_bayes.py) · [`notebook.ipynb`](./04%20-%20Naive%20Bayes/notebook.ipynb)

Multinomial Naive Bayes with Laplace smoothing (`alpha=1`). It takes DataFrames of word counts, for example from a `CountVectorizer`.

```python
from my_naive_bayes import Naive_Bayes

model = Naive_Bayes(alpha=1)
model.fit(X_train_counts, y_train)
y_pred = model.predict(X_val_counts)
```

Synthetic data: F1 of 1.0. Disaster Tweets:

| Model | Validation F1 | Kaggle score (F1) |
|-------|---------------|-------------------|
| Mine | 0.7738 | 0.79957 |
| scikit-learn `MultinomialNB` | 0.7738 | 0.79957 |

## 05 - Support Vector Machine (SVM)

[`my_svm.py`](./05%20-%20SVM/my_svm.py) · [`notebook.ipynb`](./05%20-%20SVM/notebook.ipynb)

Linear soft-margin SVM trained with the hinge loss. It is solved either in the dual form with SciPy (`mode='dual_problem'`, `C=1.0`) or directly with gradient descent (`mode='gradient_descent'`, `epochs=1000`, `learning_rate=0.01`, `regularization_rate=0.01`).

```python
from my_svm import SVM

model = SVM(mode='dual_problem', C=1.0)
model.fit(X_train, y_train)
y_pred = model.predict(X_val)
```

Synthetic data: 0.92 accuracy with the dual problem and 0.95 with gradient descent (training data). Titanic:

| Model | Validation accuracy | Kaggle score (accuracy) |
|-------|---------------------|-------------------------|
| Mine (Dual Problem) | 0.7761 | 0.77511 |
| Mine (Gradient Descent) | 0.7276 | 0.74641 |
| scikit-learn `SVC` (linear) | 0.7761 | 0.77511 |

The dual version matches scikit-learn exactly, with identical predictions for all 418 test passengers. Gradient descent only approximates the solution and now differs on about 26% of them, with a lower Kaggle score than the dual version.

## 06 - Decision Tree

[`my_decision_tree_classifier.py`](./06%20-%20Decision%20Tree/my_decision_tree_classifier.py) · [`notebook_classification.ipynb`](./06%20-%20Decision%20Tree/notebook_classification.ipynb) · [`my_decision_tree_regressor.py`](./06%20-%20Decision%20Tree/my_decision_tree_regressor.py) · [`notebook_regression.ipynb`](./06%20-%20Decision%20Tree/notebook_regression.ipynb)

Binary CART trees. The classifier splits on Gini impurity or entropy (`mode='gini'` or `'entropy'`) and predicts the majority class, and the regressor splits on the mean squared error and predicts the mean. Both take `max_depth` in the constructor, and 0 or `None` means no limit.

```python
from my_decision_tree_classifier import Decision_Tree_Classifier
from my_decision_tree_regressor import Decision_Tree_Regressor

clf = Decision_Tree_Classifier(mode='gini', max_depth=2)
reg = Decision_Tree_Regressor(max_depth=3)
```

**Classifier.** Synthetic data: 1.00 training accuracy with both Gini and entropy. Titanic:

| Model | Validation accuracy | Kaggle score (accuracy) |
|-------|---------------------|-------------------------|
| Mine (Gini, `max_depth=2`) | 0.7985 | 0.77511 |
| Mine (Entropy, `max_depth=2`) | 0.8097 | 0.77511 |
| scikit-learn `DecisionTreeClassifier` (Gini, `max_depth=3`) | 0.7985 | 0.77511 |

The Gini tree matches scikit-learn exactly, with identical predictions for all 418 test passengers.

**Regressor.** House Prices:

| Model | Validation RMSE | Kaggle score (RMSE) |
|-------|-----------------|---------------------|
| Mine (`max_depth=3`) | 24,940.43 | 0.24192 |
| scikit-learn `DecisionTreeRegressor` (`max_depth=4`) | 24,988.23 | 0.24192 |

The test predictions are identical for all 1,459 houses. The validation RMSEs differ because one validation house sits exactly on a split threshold, which scikit-learn's single-precision arithmetic sends to the other side.

## 07 - Random Forest

[`my_random_forest_classifier.py`](./07%20-%20Random%20Forest/my_random_forest_classifier.py) · [`notebook_classification.ipynb`](./07%20-%20Random%20Forest/notebook_classification.ipynb) · [`my_random_forest_regressor.py`](./07%20-%20Random%20Forest/my_random_forest_regressor.py) · [`notebook_regression.ipynb`](./07%20-%20Random%20Forest/notebook_regression.ipynb)

Ensembles of the trees from `06 - Decision Tree` (keep the folders side by side). Each tree trains on a bootstrap sample of the rows (`frac_instances`, repeated rows kept) and searches a random subset of `frac_features` of the columns at every split. The classifier takes a majority vote and the regressor averages.

```python
from my_random_forest_classifier import Random_Forest_Classifier
from my_random_forest_regressor import Random_Forest_Regressor

clf = Random_Forest_Classifier(max_depth=2, n_estimators=100, frac_instances=0.8, frac_features=0.8)
reg = Random_Forest_Regressor(max_depth=3, n_estimators=100, frac_instances=0.4, frac_features=0.4)
```

**Classifier.** Synthetic data: 0.97 training accuracy. Titanic (100 trees, 80% of the rows and features):

| Model | Validation accuracy | Kaggle score (accuracy) |
|-------|---------------------|-------------------------|
| Mine (`max_depth=2`) | 0.8022 | 0.78229 |
| scikit-learn `RandomForestClassifier` (`max_depth=3`) | 0.8060 | 0.78468 |

**Regressor.** Synthetic data: 1.00 training MSE. House Prices (100 trees, 40% of the rows and features):

| Model | Validation RMSE | Kaggle score (RMSE) |
|-------|-----------------|---------------------|
| Mine (`max_depth=3`) | 19,634.59 | 0.22817 |
| scikit-learn `RandomForestRegressor` (`max_depth=4`) | 19,762.60 | 0.22887 |

The forests use the same design but different random draws, so they are not identical. On the Titanic test set they disagree on 3 of the 418 passengers.

## 08 - Gradient Boosting

[`my_gradient_boosting_classifier.py`](./08%20-%20Gradient%20Boosting/my_gradient_boosting_classifier.py) · [`notebook_classification.ipynb`](./08%20-%20Gradient%20Boosting/notebook_classification.ipynb) · [`my_gradient_boosting_regressor.py`](./08%20-%20Gradient%20Boosting/my_gradient_boosting_regressor.py) · [`notebook_regression.ipynb`](./08%20-%20Gradient%20Boosting/notebook_regression.ipynb)

Gradient boosting with `Decision_Tree_Regressor` trees from `06 - Decision Tree`, each fitted to the current residuals. The regressor minimizes the squared error, and the classifier minimizes the log loss on a raw log-odds score, fitting trees to `y − p`. The defaults are `max_depth=4`, `n_estimators=50`, and `learning_rate=0.1`.

```python
from my_gradient_boosting_classifier import Gradient_Boosting_Classifier
from my_gradient_boosting_regressor import Gradient_Boosting_Regressor

clf = Gradient_Boosting_Classifier(max_depth=4, n_estimators=50, learning_rate=0.1)
reg = Gradient_Boosting_Regressor(max_depth=4, n_estimators=50, learning_rate=0.1)
```

**Classifier.** Synthetic data: 0.99 training accuracy. Titanic (50 estimators, learning rate 0.1):

| Model | Validation accuracy | Kaggle score (accuracy) |
|-------|---------------------|-------------------------|
| Mine (`max_depth=4`) | 0.7985 | 0.78229 |
| scikit-learn `GradientBoostingClassifier` (`max_depth=5`) | 0.7985 | 0.76794 |

The two models disagree on 22 of the 418 test passengers.

**Regressor.** Synthetic data: about 0.00004 training MSE. House Prices (50 estimators, learning rate 0.1):

| Model | Validation RMSE | Kaggle score (RMSE) |
|-------|-----------------|---------------------|
| Mine (`max_depth=4`) | 16,303.76 | 0.19286 |
| scikit-learn `GradientBoostingRegressor` (`max_depth=5`) | 16,086.96 | 0.19286 |

Their test predictions differ by about $327 per house on average.

## 09 - Principal Component Analysis (PCA)

[`my_pca.py`](./09%20-%20PCA/my_pca.py) · [`notebook.ipynb`](./09%20-%20PCA/notebook.ipynb)

Dimensionality reduction via SVD of the centered data matrix. Returns the principal components (`transform`) and the cumulative explained variance ratio. `n_components=None` keeps all components.

```python
from my_pca import PCA

pca = PCA(n_components=3)
X_reduced = pca.fit_transform(X)
# or
pca.fit(X)
X_reduced = pca.transform(X)
```

**Synthetic data** (1000 samples, 5 features generated from 3 latent factors + noise): the first 3 components explain >99.9% of the variance.

**House Prices** (used as preprocessing before Linear Regression):

- 93 components retain ≈98% of the variance (out of 176 features).
- Linear Regression after PCA → **Kaggle RMSE 0.15865** (improved from 0.16664 without PCA, and faster).

**Titanic** (used as preprocessing before Logistic Regression):

- 8 components retain ≈98% of the variance (out of 11 features).
- Logistic Regression after PCA → **Kaggle accuracy 0.76315** (same score, faster training).

The implementation matches scikit-learn’s `PCA` on the cumulative explained variance curves.

## 10 - K-Means

[`my_kmeans.py`](./10%20-%20KMeans/my_kmeans.py) · [`notebook.ipynb`](./10%20-%20KMeans/notebook.ipynb)

Lloyd's algorithm: the centroids start as random points (standard-normal draws, seeded with 42), then every sample is assigned to its nearest centroid by Euclidean distance and each centroid moves to the mean of its samples, until the centroids stop changing or `max_iterations` (default 100) is reached. An empty cluster keeps its previous centroid. It provides `fit`, `predict`, and `fit_predict`.

```python
from my_kmeans import KMeans

model = KMeans(n_clusters=3, max_iterations=100)
labels = model.fit_predict(X)
```

**Synthetic data** (`make_blobs`, 100 samples, 5 features + noise): adjusted Rand index of 1.0.

**K-Means Clustering - XM** (900 ECG-derived feature rows, scored by adjusted Rand index). Features are standardized. Silhouette tuning over `n_clusters` ∈ {2, 4, 6, 8, 10} selects **8**.

| Model | Silhouette (train) | Kaggle score (adjusted Rand index) |
|-------|--------------------|-------------------------------------|
| Mine (`n_clusters=8`) | 0.2829 | **0.44258** |
| scikit-learn `KMeans` (`n_clusters=8`) | 0.2661 | 0.42947 |

scikit-learn isn't seeded here, so its score moves between runs (0.256–0.280 across 5 reruns I tried); mine beating it once is not a reliable difference. Higher is better.

## 11 - DBSCAN

[`my_dbscan.py`](./11%20-%20DBSCAN/my_dbscan.py) · [`notebook.ipynb`](./11%20-%20DBSCAN/notebook.ipynb)

Density-based clustering. Core points have at least `min_samples` neighbors inside radius `epsilon`. Clusters expand from core points by breadth-first search over the neighborhood graph; non-core points that are reachable become border points, and everything else is noise (`label = -1`). It provides `fit` and `fit_predict`.

```python
from my_dbscan import DBSCAN

model = DBSCAN(epsilon=0.2, min_samples=5)
labels = model.fit_predict(X)
```

**Synthetic data** (`make_moons`, noise=0.05): recovers the two interlocking half-circles with adjusted Rand index **1.0**.

**K-Means Clustering - XM** (same dataset as K-Means, for completeness). `epsilon=2.0`, `min_samples=20` was found by scanning a grid of both parameters, discarding any result with one cluster or over 50% noise, and ranking what's left by Calinski-Harabasz and Davies-Bouldin.

| Model | Silhouette (train) | Kaggle score (adjusted Rand index) |
|-------|--------------------|-------------------------------------|
| Mine (`epsilon=2.0`, `min_samples=20`) | 0.2392 | 0.37823 |
| scikit-learn `DBSCAN` (`eps=2.0`, `min_samples=20`) | 0.2392 | 0.37823 |

The two implementations match exactly, here and on several synthetic checks I ran (noisy blobs at four different `epsilon`/`min_samples` settings). Silhouette score is a poor guide for picking `epsilon`: raising it keeps shrinking the noise set, which drives silhouette up right up to the point where the noise disappears and the data becomes one cluster. `epsilon=2.0`, `min_samples=20` was instead chosen with Calinski-Harabasz and Davies-Bouldin, after discarding any result with one cluster or over 50% noise.

## 12 - GMM

[`my_gmm.py`](./12%20-%20GMM/my_gmm.py) · [`notebook.ipynb`](./12%20-%20GMM/notebook.ipynb)

Soft clustering with expectation-maximization: each of the `n_clusters` Gaussians starts with a random mean, identity covariance, and equal weight. The E-step computes each point's responsibility (`gammas`) for each Gaussian, and the M-step updates each Gaussian's weight, mean, and covariance from those responsibilities, repeating for `max_iterations` (default 100). `predict` returns the most likely cluster, and `predict_proba` returns the responsibilities themselves.

```python
from my_gmm import GMM

model = GMM(n_clusters=4, max_iterations=100)
labels = model.fit_predict(X)
```

**Synthetic data** (100 samples, 5 features, 3 blobs plus noise): adjusted Rand index of 0.9697.

**K-Means Clustering - XM** (same dataset as K-Means and DBSCAN), `n_clusters=4`:

| Model | Silhouette (train) | Kaggle score (adjusted Rand index) |
|-------|--------------------|-------------------------------------|
| Mine | 0.1790 | 0.55733 |
| scikit-learn `GaussianMixture` (random init, matched) | 0.10932 | 0.27206 |

Both are given the same random initialization style (`init_params='random'` on the scikit-learn side) rather than scikit-learn's usual k-means-seeded start, so this is a fair comparison of the EM updates themselves, and mine comes out ahead on both metrics. With that initialization, neither implementation reliably finds the true clusters on arbitrary data: across 20 synthetic datasets, mine recovered the true clusters 8 times and scikit-learn 9, so a few reruns with different `random_state` values are worth trying before trusting a single fit.

## Projects

Three end-to-end projects, one per task, each importing models from the folders above by path. [`SegmentIQ`](./Projects/03%20-%20SegmentIQ) (clustering) is scaffolded but empty so far.

### 01 - DemandIQ (regression)

[`data_preparation.ipynb`](./Projects/01%20-%20DemandIQ/data_preparation.ipynb) · [`model_training.ipynb`](./Projects/01%20-%20DemandIQ/model_training.ipynb)

Hourly bike-share demand ([UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)), modeled as two separate autoregressive targets, `casual` and `registered` riders, since they follow different weekly patterns and `cnt = casual + registered` always holds. Missing hours are filled, lag features (1-48 hours) are added and scaled, and categorical columns are one-hot encoded. A chronological 70/18/12 train/val/test split is used throughout, with `TimeSeriesSplit` for cross-validation during grid search.

A shared `MultiVariate` wrapper fits one model per target so any regressor from this repo can be dropped in and compared the same way. Linear regression, the decision tree, the random forest, and gradient boosting were all grid-searched; the best decision tree depth combined with more estimators in the random forest beat everything else:

| Model | Validation MSE |
|-------|-----------------|
| Linear Regression (gradient descent, grid-searched) | 1,034,657 |
| Random Forest (grid search best) | 16,423 |
| Gradient Boosting (grid search best) | 27,897 |
| Decision Tree (grid search best, `max_depth=3`) | 14,425 |
| **Random Forest, tuned further** (`max_depth=3`, `n_estimators=10`, `frac_features=0.4`, `frac_instances=0.4`) | **8,007** |

The final model was refit on train+val and scored **7,083.71** MSE on the untouched test set.

### 02 - ActivityIQ (classification)

[`data_preparation.ipynb`](./Projects/02%20-%20ActivityIQ/data_preparation.ipynb) · [`model_training.ipynb`](./Projects/02%20-%20ActivityIQ/model_training.ipynb)

Human activity recognition from phone accelerometer and gyroscope signals ([UCI HAR Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)), classifying 6 activities (walking, walking upstairs/downstairs, sitting, standing, laying) from 561 pre-extracted, pre-normalized features, reduced to 66 components (95% of the variance) with this repo's own `PCA`.

A generic `OvR` wrapper turns any binary classifier from this repo into a 6-class one, fitting one instance per class on a randomly under-sampled version of the data (traded a bit of precision for a lot less compute). Five models were compared this way on validation, before tuning:

| Model | Accuracy | Precision (macro) | Recall (macro) |
|-------|----------|--------------------|------------------|
| Logistic Regression | 0.9273 | 0.9287 | 0.9296 |
| SVM (gradient descent) | 0.8987 | 0.8998 | 0.9007 |
| Random Forest | 0.8273 | 0.8339 | 0.8259 |
| Decision Tree | 0.6343 | 0.6412 | 0.6435 |
| Gradient Boosting | 0.5874 | 0.6016 | 0.5880 |

Logistic regression won clearly and was tuned further (`epochs=5000`); refit on the full training set, it scored **0.9430** accuracy, **0.9439** precision, and **0.9420** recall on the untouched test set.

## Running the notebooks

Each notebook reads data from `../data` (now preferring the `preprocessed/` subfolder) and imports models by path, so run it from its own folder inside a full clone of the repo. On Colab, run this first (change the folder name to match):

```python
!git clone -q https://github.com/Sam50x/ML-from-Scratch.git
%cd "ML-from-Scratch/01 - Linear Regression"
```

Colab may need `!pip install -U numpy` and a runtime restart, because the code needs NumPy 2.1 or newer and Python 3.12 or newer.

| Model | Notebook | Colab |
|-------|----------|-------|
| Linear Regression | [`01 - Linear Regression/notebook.ipynb`](./01%20-%20Linear%20Regression/notebook.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/01%20-%20Linear%20Regression/notebook.ipynb) |
| Logistic Regression | [`02 - Logistic Regression/notebook.ipynb`](./02%20-%20Logistic%20Regression/notebook.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/02%20-%20Logistic%20Regression/notebook.ipynb) |
| KNN | [`03 - KNN/notebook.ipynb`](./03%20-%20KNN/notebook.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/03%20-%20KNN/notebook.ipynb) |
| Naive Bayes | [`04 - Naive Bayes/notebook.ipynb`](./04%20-%20Naive%20Bayes/notebook.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/04%20-%20Naive%20Bayes/notebook.ipynb) |
| SVM | [`05 - SVM/notebook.ipynb`](./05%20-%20SVM/notebook.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/05%20-%20SVM/notebook.ipynb) |
| Decision Tree (classifier) | [`06 - Decision Tree/notebook_classification.ipynb`](./06%20-%20Decision%20Tree/notebook_classification.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/06%20-%20Decision%20Tree/notebook_classification.ipynb) |
| Decision Tree (regressor) | [`06 - Decision Tree/notebook_regression.ipynb`](./06%20-%20Decision%20Tree/notebook_regression.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/06%20-%20Decision%20Tree/notebook_regression.ipynb) |
| Random Forest (classifier) | [`07 - Random Forest/notebook_classification.ipynb`](./07%20-%20Random%20Forest/notebook_classification.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/07%20-%20Random%20Forest/notebook_classification.ipynb) |
| Random Forest (regressor) | [`07 - Random Forest/notebook_regression.ipynb`](./07%20-%20Random%20Forest/notebook_regression.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/07%20-%20Random%20Forest/notebook_regression.ipynb) |
| Gradient Boosting (classifier) | [`08 - Gradient Boosting/notebook_classification.ipynb`](./08%20-%20Gradient%20Boosting/notebook_classification.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/08%20-%20Gradient%20Boosting/notebook_classification.ipynb) |
| Gradient Boosting (regressor) | [`08 - Gradient Boosting/notebook_regression.ipynb`](./08%20-%20Gradient%20Boosting/notebook_regression.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/08%20-%20Gradient%20Boosting/notebook_regression.ipynb) |
| PCA | [`09 - PCA/notebook.ipynb`](./09%20-%20PCA/notebook.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/09%20-%20PCA/notebook.ipynb) |
| K-Means | [`10 - KMeans/notebook.ipynb`](./10%20-%20KMeans/notebook.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/10%20-%20KMeans/notebook.ipynb) |
| DBSCAN | [`11 - DBSCAN/notebook.ipynb`](./11%20-%20DBSCAN/notebook.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/11%20-%20DBSCAN/notebook.ipynb) |
| GMM | [`12 - GMM/notebook.ipynb`](./12%20-%20GMM/notebook.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/12%20-%20GMM/notebook.ipynb) |
| DemandIQ (data preparation) | [`Projects/01 - DemandIQ/data_preparation.ipynb`](./Projects/01%20-%20DemandIQ/data_preparation.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/Projects/01%20-%20DemandIQ/data_preparation.ipynb) |
| DemandIQ (model training) | [`Projects/01 - DemandIQ/model_training.ipynb`](./Projects/01%20-%20DemandIQ/model_training.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/Projects/01%20-%20DemandIQ/model_training.ipynb) |
| ActivityIQ (data preparation) | [`Projects/02 - ActivityIQ/data_preparation.ipynb`](./Projects/02%20-%20ActivityIQ/data_preparation.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/Projects/02%20-%20ActivityIQ/data_preparation.ipynb) |
| ActivityIQ (model training) | [`Projects/02 - ActivityIQ/model_training.ipynb`](./Projects/02%20-%20ActivityIQ/model_training.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/Projects/02%20-%20ActivityIQ/model_training.ipynb) |
| SegmentIQ (data preparation) | [`Projects/03 - SegmentIQ/data_preparation.ipynb`](./Projects/03%20-%20SegmentIQ/data_preparation.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/Projects/03%20-%20SegmentIQ/data_preparation.ipynb) |
| SegmentIQ (model training) | [`Projects/03 - SegmentIQ/model_training.ipynb`](./Projects/03%20-%20SegmentIQ/model_training.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sam50x/ML-from-Scratch/blob/main/Projects/03%20-%20SegmentIQ/model_training.ipynb) |

## Repo structure

```
ML-from-Scratch/
├── README.md
├── requirements.txt
├── .gitignore
├── 01 - Linear Regression/
│   ├── my_linear_regression.py
│   └── notebook.ipynb
├── 02 - Logistic Regression/
│   ├── my_logistic_regression.py
│   └── notebook.ipynb
├── 03 - KNN/
│   ├── my_knn.py
│   └── notebook.ipynb
├── 04 - Naive Bayes/
│   ├── my_naive_bayes.py
│   └── notebook.ipynb
├── 05 - SVM/
│   ├── my_svm.py
│   └── notebook.ipynb
├── 06 - Decision Tree/
│   ├── my_decision_tree_classifier.py
│   ├── notebook_classification.ipynb
│   ├── my_decision_tree_regressor.py
│   └── notebook_regression.ipynb
├── 07 - Random Forest/
│   ├── my_random_forest_classifier.py
│   ├── notebook_classification.ipynb
│   ├── my_random_forest_regressor.py
│   └── notebook_regression.ipynb
├── 08 - Gradient Boosting/
│   ├── my_gradient_boosting_classifier.py
│   ├── notebook_classification.ipynb
│   ├── my_gradient_boosting_regressor.py
│   └── notebook_regression.ipynb
├── 09 - PCA/
│   ├── my_pca.py
│   └── notebook.ipynb
├── 10 - KMeans/
│   ├── my_kmeans.py
│   └── notebook.ipynb
├── 11 - DBSCAN/
│   ├── my_dbscan.py
│   └── notebook.ipynb
├── 12 - GMM/
│   ├── my_gmm.py
│   └── notebook.ipynb
├── Projects/
│   ├── 01 - DemandIQ/
│   │   ├── data_preparation.ipynb
│   │   ├── model_training.ipynb
│   │   └── data/
│   │       ├── raw/               # day.csv, hour.csv
│   │       └── preprocessed/
│   ├── 02 - ActivityIQ/
│   │   ├── data_preparation.ipynb
│   │   ├── model_training.ipynb
│   │   └── data/
│   │       ├── raw/               # UCI HAR Dataset (signals, train/test splits)
│   │       └── preprocessed/      # PCA-reduced features (95%/98% variance)
│   └── 03 - SegmentIQ/
│       ├── data_preparation.ipynb
│       └── model_training.ipynb
└── data/
    ├── house_prices/
    │   ├── preprocessed/          # full.csv, test.csv, y_full.csv
    │   └── submissions/
    ├── titanic/
    │   ├── preprocessed/
    │   └── submissions/
    ├── iris/
    ├── disaster_tweets/
    └── xm/
        ├── data.csv
        └── submissions/
```

## Requirements

Python 3.12 or newer, and the packages in [`requirements.txt`](./requirements.txt): `numpy` (2.1 or newer), `pandas`, `scipy`, `scikit-learn` (preprocessing and metrics only), `seaborn`, `matplotlib`. Install them with `pip install -r requirements.txt`.
