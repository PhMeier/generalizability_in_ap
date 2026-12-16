import csv
import sys
import yaml
import numpy as np
import pandas as pd
import argparse
from datasets import Dataset
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, \
    DebertaV2ForSequenceClassification
from sklearn.metrics import (accuracy_score, f1_score, recall_score, precision_score, classification_report,
                             confusion_matrix, roc_auc_score)
from scipy.special import softmax
import os
os.environ["WANDB_DISABLED"] = "true"

parser = argparse.ArgumentParser(
                    prog='BERT Inference',
                    description='Uses a finetuned model for inference',
                    epilog='Text at the bottom of help')
parser.add_argument(
    "--config",
    required=True,
    help="Path to the config file"
)
parser.add_argument("--model_path", "--model_path")
parser.add_argument("--seed", "--seed")
parser.add_argument("--testfile", "-testfile")
parser.add_argument("--mask", "-mask")
parser.add_argument("--dataset", "-dataset")




def identify_classifications(y_true:list, y_pred:list) -> list:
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


#def compute_metrics(eval_pred):
#    return compute_metrics_author_level(eval_pred, val_doc_ids)


def compute_metrics_author_level(eval_pred, val_doc_ids):
    """
    New procedure:
    Get logits and labels, convert the logits to probabilities
    :param eval_pred:
    :return:
    """
    #print(eval_pred)
    #logits, labels = eval_pred
    #predictions = np.argmax(eval_pred.predictions, axis=-1)
    labels = eval_pred.label_ids
    #print(predictions)
    probabilities = softmax(eval_pred.predictions, axis=-1)  # convert to probabilities
    document_predictions = []
    document_labels = []
    # aggregate all chunks belonging to the same document
    for doc_id in np.unique(val_doc_ids):
        mask = val_doc_ids == doc_id
        #print(val_doc_ids)
        # get the probabilities of this chunk
        chunk_probs = probabilities[mask]

        #print("Chunk Probs")
        #print(chunk_probs)

        # soft voting: mean probability across chunks
        mean_probs = chunk_probs.mean(axis=0)
        #print("mean_probs")
        #print(mean_probs)

        # Final Document prediction
        prediction = np.argmax(mean_probs)
        #print("Pred: ", prediction)
        # all chunks belonging to a doc have the same label
        true_label = labels[mask][0] # true label of the author
        #print("True ", true_label)

        document_predictions.append(prediction)
        document_labels.append(true_label)
    #print(document_predictions)
    #print(document_labels)
    return document_predictions, document_labels
    #result = f1_score(document_labels, document_predictions, average="macro")
    #return {"f1": result}


def tokenize(batch, stride):
    """
    Truncation (Kürzen): If True, shorten the sequence to the maximum length accepted by the model.
    Define return_overflowing_tokens to handle the rest.
    return_overflowing_tokens: If a sequence is too long, do not throw it away.
    Stride introduces an overlap between the chunks in order to not separate the chunks from each other
    https://huggingface.co/docs/transformers/main/en/preprocessing#pad
    :param batch:
    :return:
    """
    encoded = tokenizer(
        batch[MASKING],
        truncation=True,  # shorten the sequence if its too long
        max_length=512,
        stride=stride,
        return_overflowing_tokens=True,
        padding="max_length"
    )
    #print(encoded)
    # warum?
    mapping = encoded.pop("overflow_to_sample_mapping")
    # Attach original document information to every chunk
    encoded["doc_id"] = [
        batch["doc_id"][i] for i in mapping
    ]
    encoded["author_id"] = [
        batch["author_id"][i] for i in mapping
    ]

    encoded["label"] = [
        batch["label"][i] for i in mapping
    ]

    return encoded



if __name__ == "__main__":
    args = parser.parse_args()
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    MODEL_PATH = args.model_path # provided by argparse, since this may change with seeds
    SEED = args.seed #
    MASKING = args.mask #config["masking_scheme"] # will be given by yaml
    DATASET = args.dataset #config["dataset_name"] # will be given by yaml
    testfile = args.testfile

    print("Model Path: ", MODEL_PATH)
    print("DATA: ", DATASET)
    print("TESTSET: ", testfile)
    print("MASKING: ", MASKING)

    outputfile = config["output_path"] + SEED + "_" + DATASET + "_" + MASKING +".csv"
    Path(config["output_path"]).mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(config["model_path"], max_len=512, use_fast=True)
    model = DebertaV2ForSequenceClassification.from_pretrained(MODEL_PATH, local_files_only=True)
    tokenizer.add_special_tokens(
        {"additional_special_tokens": ["[URL]"]}
    )
    model.resize_token_embeddings(len(tokenizer)) # saved tokenizer has an additional token


    stride = 128
    datasets_by_stride = {}
    dataset_test = pd.read_csv(testfile,
                          delimiter='\t',quotechar='"', escapechar='\\', quoting=csv.QUOTE_ALL,
                            lineterminator="\n")
    #dataset_test = dataset_test.head(5)
    #print(dataset_test)
    if DATASET == "p13":
        dataset_test = dataset_test.fillna('')
    dataset_test[MASKING] = dataset_test[MASKING].astype(str)
    test_dataset = Dataset.from_pandas(dataset_test)

    test_dataset = test_dataset.add_column(
        "doc_id",
        list(range(len(test_dataset)))
    )

    test_ds = test_dataset.map(
        lambda batch: tokenize(batch, stride),
        batched=True,
        remove_columns=test_dataset.column_names,
    )

    #print(test_ds["doc_id"])
    print(len(test_ds))

    datasets_by_stride[stride] = (
        test_ds,
        np.array(test_ds["doc_id"]),
    )

    #print(test_ds)

    training_args = TrainingArguments(output_dir="/", per_device_eval_batch_size=32, report_to=None)
    trainer = Trainer(
        model=model,
        args=training_args,
    )
    model.eval()
    res = trainer.predict(test_ds)
    predictions, y_true = compute_metrics_author_level(res, test_ds["doc_id"])
    #predictions = np.argmax(res.predictions, axis=-1)
    #predictions = predictions.tolist()

    print("Accuracy: ", accuracy_score(y_true, predictions), round(accuracy_score(y_true, predictions), 4))
    print("Precision Binary: ", precision_score(y_true, predictions, average=None))
    print("Recall Binary: ", recall_score(y_true, predictions, average=None))
    print("F1 Score Binary: ", f1_score(y_true, predictions, average=None))
    print("ROC AUC SCORE: ", roc_auc_score(y_true, predictions))
    #print("Predictions: \n", predictions)
    #print("True: \n", X_test["label"])
    label_mapping = {
        0: "Male",
        1: "Female"
    }
    y_true_named = [label_mapping[x] for x in y_true]
    y_pred_named = [label_mapping[x] for x in predictions]
    print(classification_report(y_true_named, y_pred_named, labels=["Male", "Female"]))
    print(confusion_matrix(y_true_named, y_pred_named, labels=["Male", "Female"]))
    classifications = identify_classifications(y_true, predictions)
    print(len(dataset_test["author_id"]))
    print(len(dataset_test["label"]))
    print(len(predictions))
    print(len(classifications))
    df = pd.DataFrame({
        "author_ids": dataset_test["author_id"],
        "y_true": dataset_test["label"],
        "y_pred": predictions,
        "classifications": classifications
    })
    df.to_csv(outputfile, index=False)
    print("#########################################################################################################\n")
    print("#########################################################################################################\n")
    # def write out predictions and error type