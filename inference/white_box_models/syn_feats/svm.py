import argparse
import pickle
import sys
import json
import sklearn
from sklearn.svm import SVC
import json
from numpy import mean
from numpy import std
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from collections import Counter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, classification_report, \
    confusion_matrix, roc_auc_score

from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
import csv
import random
from sklearn.inspection import permutation_importance
from sklearn.base import clone

random.seed(42)
np.random.seed(0)

FEATURE_INDICES = {
    "reading_easiness": [0, 5],
    "only_kw": [-27, -1],
    "without_kw": [1, -27]

}



def identify_classifications(y_true: list, y_pred: list) -> list:
    """
    Compare the predictions against the ground truth and retrieve the classifcation type
    :param y_true:
    :param y_pred:
    :return classifications:
    """
    classifications = []
    if len(y_true) != len(y_pred):
        raise ValueError("Lists do not have an equal length!")
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            classifications.append("TP")
        elif t == 0 and p == 1:
            classifications.append("FP")
        elif t == 1 and p == 0:
            classifications.append("FN")
        else:
            classifications.append("TN")
    return classifications



def read_in_files(train, val, features):
    ids_train = train["author_id"]
    ids_test = val["author_id"]

    print("Used Features")
    print(features)
    X_train = train[features]
    y_train = train["label"]
    X_val = val[features]
    y_val = val["label"]
    return  X_train, X_val, y_train, y_val, ids_train, ids_test

def inference(train, test, best_parameters, seed, features):

    """
    Read in the training and test folds.
    Initialize the models, get their stored hyperparameters
    Run Training, Predict, save predictions and calculate current binary metrics, confusion matrix and the
    classification report.


    """
    print("START FOR: ", parameters)
    print("Training: ", train)
    print("Test: ", test)
    print("Best parameters: ", best_parameters)

    training = pd.read_csv(train,
                           delimiter='\t', quotechar='"', escapechar='\\', quoting=csv.QUOTE_ALL,
                           lineterminator="\n", index_col=False)
    test = pd.read_csv(test,
                       delimiter='\t', quotechar='"', escapechar='\\', quoting=csv.QUOTE_ALL,
                       lineterminator="\n", index_col=False)

    training = training.drop(columns=["Unnamed: 0"], errors="ignore")
    test = test.drop(columns=["Unnamed: 0"], errors="ignore")
    test = test.sample(frac=1).reset_index(drop=True)

    training = training.fillna(0)
    test = test.fillna(0)


    X_train, X_test, y_train, y_test, train_ids, test_ids = read_in_files(training, test, features)



    X_test = X_test.reindex(columns=X_train.columns)
    #print(X_train.columns)
    #print(X_test.columns)


    #print("First ten Test labels: ", y_test)

    print("Current Model: SVM")

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="linear",random_state=seed))
         ]) #C=0.00005)) #C=0.0001


    print("Parameters: ", best_parameters)
    with open(best_parameters, "r") as f:
        result = json.load(f)

    best_params = result["best_params"]
    #print("Best params")
    #print(best_params)
    pipe.set_params(**best_params)


    pipe.fit(X_train, y_train)

    #print("TRAIN PRED")
    #train_pred = pipe.predict(X_train)

    #print(classification_report(y_train, train_pred))
    #print("\n")

    # predict
    y_pred = pipe.predict(X_test)
    y_pred = y_pred.tolist()
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average=None)
    rec = recall_score(y_test, y_pred, average=None)
    f1_sc = f1_score(y_test, y_pred, average=None)
    roc = roc_auc_score(y_test, y_pred)
    print("\n")
    print(classification_report(y_test, y_pred))
    print("\n")
    print(confusion_matrix(y_test, y_pred))

    print("Accuracy: ", acc, round(acc, 4))
    print("Precision Binary: ", prec, round(prec[0], 4), round(prec[0], 4))
    print("Recall Binary: ", rec, round(rec[0], 4), round(rec[0], 4))
    print("F1 Binary: ", f1_sc, round(f1_sc[0], 4), round(f1_sc[0], 4))
    print("AUC: ", roc, round(roc, 4))

    classifications = identify_classifications(y_test, y_pred)

    predictions = pd.DataFrame({
        "author_ids": test_ids,
        "y_true": y_test,
        "y_pred": y_pred,
        "classifications": classifications
    })

    predictions.to_csv(f"./svm_{seed}_{dataset_key}_predictions.csv", index=False)



data_set_indices = {
    "blog": [2, -1],
    "reddit": [1, -1]
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        prog='inference_log_reg.py',
        description='Inference for Log Reg',
        epilog='Produces prediction results and outputs the predictions')
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--train_file', type=str)
    parser.add_argument('--test_file', type=str)
    parser.add_argument('--parameters', type=str)
    parser.add_argument('--features', type=str)
    args = parser.parse_args()
    dataset_key = args.dataset
    seed = args.seed
    train_set = args.train_file
    test_set = args.test_file
    parameters = args.parameters
    features_file =args.features

    with open(features_file, "rb") as f:
        features = pickle.load(f)
    inference(train_set, test_set, parameters, seed, features)