import sys
import pandas as pd
import numpy as np
from time import time
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import RFECV, VarianceThreshold, SelectPercentile, f_classif
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from joblib import parallel_backend
import pickle
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.base import clone
from itertools import product


def read_in_files(train, val):
    cols_t = train.columns.to_list()
    cols_v = val.columns.to_list()
    start = cols_t.index("flesch_kincaid_easiness")
    end = -1

    features = cols_t[start:end]
    label = cols_t[end]
    print("Used Features")
    print(features)
    assert features[0] == "flesch_kincaid_easiness"
    X_train = train[features]
    y_train = train[label]
    X_val = val[features]
    y_val = val[label]
    return X_train, y_train, X_val, y_val


def plot_features_vs_cvscore(rfecv_model, dataset):
    results = rfecv_model.cv_results_

    n_features = results["n_features"]
    mean_scores = results["mean_test_score"]
    std_scores = results["std_test_score"]

    # Optimal feature subset selected by RFECV
    best_n_features = rfecv_model.n_features_
    best_idx = np.where(n_features == best_n_features)[0][0]
    best_score = mean_scores[best_idx]

    plt.figure(figsize=(15, 10))

    plt.plot(
        n_features,
        mean_scores,
        label="Mean CV accuracy"
    )

    plt.fill_between(
        n_features,
        mean_scores - std_scores,
        mean_scores + std_scores,
        alpha=0.3,
        color="lightblue",
        label="±1 standard deviation"
    )

    plt.axvline(
        best_n_features,
        color="red",
        linestyle="--",
        label=f"Optimal features: {best_n_features}"
    )

    plt.scatter(
        best_n_features,
        best_score,
        color="red",
        s=100,
        zorder=5
    )

    plt.xlabel("Number of features selected")
    plt.ylabel("Mean CV accuracy")
    plt.title(f"RFECV – {dataset}")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(f"log_reg_{dataset}.png", dpi=300)

    # plt.show()
    # plt.close()

    print(f"Optimal number of features: {best_n_features}")
    print(f"Best CV accuracy: {best_score:.4f}")


class CorrelationSelector(BaseEstimator, TransformerMixin):

    def __init__(self, threshold=0.9):
        self.threshold = threshold

    def fit(self, X, y=None):
        """Remove highly correlated feature columns.

        Parameters
        -----------

        X : ndarray of shape (n_samples, n_features)

        threshold : float, default=.9

        rowvar: bool, default=False

        Returns
        --------

        X_reduced : ndarray of shape (n_samples, n_features_reduced)

        """
        self.n_features_in_ = X.shape[1]
        corr = np.abs(np.corrcoef(X, rowvar=False))
        upper = np.triu(np.atleast_2d(corr), k=1)
        # triu: Upper triangle of an array
        self.to_drop_ = np.where(
            np.any(upper >= self.threshold, axis=0)
        )[0]

        # drop the ones in the upper triangle with high correlation
        # X_reduced = np.delete(X, to_drop_, axis=1)

        return self  # X_reduced

    def transform(self, X):  # must be implemented
        return np.delete(X, self.to_drop_, axis=1)

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [
                f"x{i}" for i in range(self.n_features_in_)
            ]

        return np.delete(input_features, self.to_drop_)


def cumulative_gain_selection(model, X, y, threshold=0.99):
    """
    One iteration of cumulative feature importance.
    Train a tree based classifier and rank the features according to their importance.
    Retain the smallest subset of features that accounts for at least 99% of cumulative feature importance (99% standard).
    :param model:
    :param X:
    :param y:
    :param threshold:
    :return:
    """

    model.fit(X, y)

    importance = pd.Series(  # get the importance from XGBoost model and rank according to the feature importance
        model.feature_importances_,
        index=X.columns
    ).sort_values(ascending=False)

    if importance.sum() == 0:  # special case of zero importance
        return X.columns.tolist()

    # get the cumulative feature umportance
    cumulative = importance.cumsum() / importance.sum()
    """
    Cumsum: array([[1, 2, 3],
       [4, 5, 6]])
    np.cumsum(a)
    array([ 1,  3,  6, 10, 15, 21])
    """
    # search for the index where the cumulative importance exceeds the threshold
    cutoff = np.searchsorted(
        cumulative.to_numpy(), threshold
    ) + 1

    """
    np.searchsorted([11,12,13,14,15], 13)
    2   
    """

    return importance.index[:cutoff].tolist()


def recursive_gain_selection(estimator, classifier, X_train, X_val, y_train, y_val, threshold=0.99, n_iterations=10,
                             patience=3):
    selected_features = X_train.columns.tolist()

    # Original feature set
    classifier.fit(X_train, y_train)
    best_acc = classifier.score(X_val, y_val)
    best_features = selected_features.copy()

    history = [(selected_features.copy(), best_acc)]
    no_improvement = 0
    for iteration in range(n_iterations):
        new_features = cumulative_gain_selection(
            estimator,
            X_train[selected_features],
            y_train,
            threshold=threshold
        )

        if len(new_features) == len(selected_features):
            break

        selected_features = new_features

        # Eval on the reduced set
        classifier.fit(X_train[selected_features], y_train)
        acc = classifier.score(X_val[selected_features], y_val)

        history.append((selected_features.copy(), acc))
        # Check for improvement
        print(acc, best_acc)
        if acc > best_acc:
            best_acc = acc
            best_features = selected_features.copy()
            no_improvement = 0
        else:
            no_improvement += 1
        print(
            f"Iteration {iteration + 1} | "
            f"Features: {len(selected_features)} | "
            f"ACC: {acc:.4f} | "
            f"No improvement: {no_improvement}"
        )
        # Early stopping
        print(no_improvement, patience, iteration)
        if no_improvement >= patience:
            break

    return best_features, best_acc, history


if __name__ == "__main__":
    # Code taken from: https://scikit-learn.org/stable/auto_examples/feature_selection/plot_select_from_model_diabetes.html
    training = sys.argv[
        1]
    val = sys.argv[2]
    test_set = sys.argv[3]
    data_split = sys.argv[4]
    n_jobs = 32
    print(training)
    print(val)
    df_train = pd.read_csv(training, sep="\t")
    df_val = pd.read_csv(val, sep="\t")
    df_test = pd.read_csv(test_set, sep="\t")


    training = df_train.drop(columns=["Unnamed: 0"], errors="ignore")
    val = df_val.drop(columns=["Unnamed: 0"], errors="ignore")
    test = df_test.drop(columns=["Unnamed: 0"], errors="ignore")
    test = test.fillna(0)
    training = training.fillna(0)
    val = val.fillna(0)
    X_train, y_train, X_val, y_val = read_in_files(training, val)
    X_test, y_test, X_test, y_test = read_in_files(test, test)

    model = LogisticRegression(max_iter=5000)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    print("Initial Performance")
    print(f"ACC Val: {accuracy_score(y_val, y_pred):.3f}")

    print("Initial Feature size")
    print(X_train.shape)

    # p14





    # orig
    cor_thres = 0.8
    var_thres = 0.0
    threshold_features = 0.98

    cs = CorrelationSelector(threshold=cor_thres)
    cs.fit(X_train)
    remaining_features = cs.get_feature_names_out(
        X_train.columns
    ).tolist()

    X_train = X_train[remaining_features]
    X_val = X_val[remaining_features]
    X_test = X_test[remaining_features]

    print("VARIANCE: ", var_thres)
    sel = VarianceThreshold(threshold=var_thres)  # default is zero variance
    X_selected = sel.fit_transform(X_train)  # removes features with zero variance
    remaining_features = sel.get_feature_names_out().tolist()

    X_train = X_train[remaining_features]
    X_val = X_val[remaining_features]
    X_test = X_test[remaining_features]



    feature_names = X_train.columns.to_list()
    start = time()
    # estimator = LogisticRegression(max_iter=10000, random_state=42) #SVR(kernel='linear')


    estimator = GradientBoostingClassifier(
        n_estimators=100,
        max_depth=2,
        learning_rate=0.1,
        random_state=42
    )

    model = LogisticRegression(max_iter=5000)
    classifier = make_pipeline(
        StandardScaler(),
        # CorrelationSelector(),
        LogisticRegression(max_iter=10000, random_state=42, C=0.1)
    )


    best_features, best_acc, history = recursive_gain_selection(
        estimator,
        classifier,
        X_train,
        X_val,
        y_train,
        y_val,
        threshold=threshold_features,
        n_iterations=1000,
        patience=500)

    X_train_selected = X_train[best_features]
    X_val_selected = X_val[best_features]
    classifier.fit(X_train_selected, y_train)
    y_pred = classifier.predict(X_val_selected)
    print("Selected Features")
    print(best_features)
    print("Performance after Feature Selection")
    print(f"ACC Val: {accuracy_score(y_val, y_pred):.3f}")
    improved_scores = accuracy_score(y_val, y_pred)

    print("Test Scores")
    X_test_selected = X_test[best_features]
    y_pred = classifier.predict(X_test_selected)
    print("Performance after Feature Selection")
    print(f"Test Score: {accuracy_score(y_test, y_pred):.3f}")
    improved_scores = accuracy_score(y_test, y_pred)

    outputfile = f"log_reg_{data_split}_feature_list_corr_08_varianice_00.pickle"
    # with open(outputfile, "wb") as f:
    #    pickle.dump(best_features, f)
    print("#" * 30)
    print("\n")
