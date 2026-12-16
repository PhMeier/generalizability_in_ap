import sys
import csv
import json
from datetime import datetime
import pickle
import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, PredefinedSplit
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, classification_report, confusion_matrix

data_with_60_20_20_split = [""]
data_with_80_20_split = [""]


def read_in_files(train, val, features):
    cols_t = train.columns.to_list()
    end = -1

    label = cols_t[end]
    print("Used Features")
    print(features)
    X_train = train[features]
    y_train = train["label"]
    X_val = val[features]
    y_val = val["label"]
    return  X_train, X_val, y_train, y_val


if __name__ == "__main__":
    n_jobs = int(sys.argv[1])
    filename = sys.argv[2]
    val_set = sys.argv[3]
    feature_file = sys.argv[4]
    data_name = sys.argv[5]
    outputfile = f"svm_str_{data_name}.json"

    with open(feature_file, "rb") as f:
        features = pickle.load(f)


    dataset = pd.read_csv(filename,
                          delimiter='\t',quotechar='"', escapechar='\\', quoting=csv.QUOTE_ALL,
                          lineterminator="\n", index_col=False)
    val_set = pd.read_csv(val_set,
                          delimiter='\t',quotechar='"', escapechar='\\', quoting=csv.QUOTE_ALL,
                          lineterminator="\n", index_col=False)


    dataset = dataset.drop("Unnamed: 0", errors="ignore")
    val_set = val_set.drop("Unnamed: 0", errors="ignore")
    #outputfile = f"svm_{data_name}.json"



    X_train, X_val, y_train, y_val = read_in_files(dataset, val_set, features)
    print("DATASET: ", filename)
    print("VAL: ", val_set)

    X = np.concatenate([X_train, X_val])
    y = np.concatenate([y_train, y_val])

    test_fold = [-1] * len(X_train) + [0] * len(X_val)
    #X,y = create_80_20_split(dataset)
    ps = PredefinedSplit(test_fold)

    param_grid = { # Stick with linear kernel, since this was used for the feature selection. Explore the C value instead
        "svc__C": [
            0.0001, 0.001, 0.005,
            0.01, 0.05, 0.1, 0.5,
            1, 5, 10, 50, 100
        ]
    }

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(random_state=42))
    ])
    grid = GridSearchCV(
        pipe,
        param_grid,
        scoring="accuracy",
        cv=ps,
        n_jobs=n_jobs,
        verbose=3 # the higher, the more messages, range from 1-3
    )
    with parallel_backend("loky"): # default is loky, single-host, process-based parallelism
        grid.fit(X,y)
        print(sorted(grid.cv_results_.keys()))
        print("Best parameters found: ", grid.best_params_)
        print("Best cross-validation score: ", grid.best_score_)
        best_params = {
            k: str(v)
            for k, v in grid.best_params_.items()
        }

        result = {
            "timestamp": datetime.now().isoformat(),
            "data": filename,
            "best_params": grid.best_params_,
            "best_score": grid.best_score_,
            "scoring": str(grid.scoring),
            "best_estimator": str(grid.best_estimator_),
        }
        with open(outputfile, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=4)

