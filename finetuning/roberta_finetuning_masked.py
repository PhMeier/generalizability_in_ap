import csv
import ast
import sys
import json
import yaml
import numpy as np
import pandas as pd
import argparse
from datasets import Dataset
from pathlib import Path
from scipy.special import softmax
from transformers import AutoTokenizer, DebertaV2ForSequenceClassification, TrainingArguments, Trainer, PreTrainedTokenizerFast, AutoModelForSequenceClassification
from sklearn.metrics import f1_score

parser = argparse.ArgumentParser(
    description="Finetune RoBERTa"
)
parser.add_argument(
    "--config",
    required=True,
    help="Path to the config file"
)
parser.add_argument(
    "--seed",
    required=True,
    help="Seed for model"
)




def compute_metrics(eval_pred):
    return compute_metrics_author_level(eval_pred, val_doc_ids)


def compute_metrics_author_level(eval_pred, val_doc_ids):
    """
    New procedure:
    Get logits and labels, convert the logits to probabilities
    :param eval_pred:
    :return:
    """
    logits, labels = eval_pred
    probabilities = softmax(logits, axis=-1)  # convert to probabilities
    document_predictions = []
    document_labels = []
    # aggregate all chunks belonging to the same document
    for doc_id in np.unique(val_doc_ids):
        mask = val_doc_ids == doc_id

        # get the probabilities of this chunk
        chunk_probs = probabilities[mask]

        # print("Chunk Probs")
        # print(chunk_probs)

        # soft voting: mean probability across chunks
        mean_probs = chunk_probs.mean(axis=0)
        # print("mean_probs")
        # print(mean_probs)

        # Final Document prediction
        prediction = np.argmax(mean_probs)

        # all chunks belonging to a doc have the same label
        true_label = labels[mask][0]

        document_predictions.append(prediction)
        document_labels.append(true_label)

    result = f1_score(document_labels, document_predictions, average="macro")
    return {"f1": result}


def tokenize(batch, stride):
    """
    Truncation: If True, shorten the sequence to the maximum length accepted by the model.
    Define return_overflowing_tokens to handle the rest.
    return_overflowing_tokens: If a sequence is too long, do not throw it away.
    Stride introduces an overlap between the chunks in order to not separate the chunks from each other
    https://huggingface.co/docs/transformers/main/en/preprocessing#pad
    :param batch:
    :return:
    """
    encoded = tokenizer(
        batch["masked_text"],
        truncation=True,  # shorten the sequence if its too long
        max_length=512,
        stride=stride,
        return_overflowing_tokens=True,
        padding="max_length"
    )

    # warum?
    mapping = encoded.pop("overflow_to_sample_mapping")
    # Attach original document information to every chunk
    encoded["doc_id"] = [
        batch["doc_id"][i] for i in mapping
    ]

    encoded["label"] = [
        batch["label"][i] for i in mapping
    ]

    return encoded


if __name__ == "__main__":
    stride = 128
    assert stride == 128

    print(stride)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    SEED = int(args.seed)
    print("SEED: ", SEED)

    masking_type = config["mask"]
    print("Masking")
    print(masking_type)

    assert "roberta" in config["hyperparameter_file"].lower()  # check if everything is correct

    with open(config["hyperparameter_file"], "r") as f:
        best_params = json.load(f)
    OUTPUT_DIR = config["output_path"] + f"/roberta_{masking_type}_{SEED}/"
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


    LOG_DIR = f"/roberta_{SEED}/logs"
    assert "roberta" == config["model_name_or_path"].lower()  # check if everything is correct

    tokenizer = AutoTokenizer.from_pretrained(config["model_path"], max_length=512, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(config["model_path"])
    tokenizer.add_special_tokens(
        {"additional_special_tokens": ["[URL]"]}
    )
    model.resize_token_embeddings(len(tokenizer))  # saved tokenizer has an additional token

    assert isinstance(tokenizer, PreTrainedTokenizerFast)

    # check if we picked the correct training and val file
    assert "roberta" in config["train_file"].lower()
    assert "roberta" in config["val_file"].lower()

    dataset_train = pd.read_csv(config["train_file"],  # train.tsv",
                                delimiter='\t', quotechar='"', escapechar='\\', quoting=csv.QUOTE_ALL,
                                lineterminator="\n")

    dataset_val = pd.read_csv(config["val_file"],  # validation.tsv",
                              delimiter='\t', quotechar='"', escapechar='\\', quoting=csv.QUOTE_ALL,
                              lineterminator="\n")



    train_dataset = Dataset.from_pandas(dataset_train)
    val_dataset = Dataset.from_pandas(dataset_val)

    train_dataset = train_dataset.add_column(
        "doc_id",
        list(range(len(train_dataset)))
    )

    val_dataset = val_dataset.add_column(
        "doc_id",
        list(range(len(val_dataset)))
    )

    datasets_by_stride = {}


    train_ds = train_dataset.map(
        lambda batch: tokenize(batch, stride),
        batched=True,
        remove_columns=train_dataset.column_names,
    )

    val_ds = val_dataset.map(
        lambda batch: tokenize(batch, stride),
        batched=True,
        remove_columns=val_dataset.column_names,
    )

    val_doc_ids = np.array(val_ds["doc_id"])

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        logging_dir=LOG_DIR,
        report_to=["tensorboard"],
        per_device_train_batch_size=best_params["per_device_train_batch_size"],
        per_device_eval_batch_size=32,
        num_train_epochs=best_params["num_train_epochs"],
        do_eval=True,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        gradient_accumulation_steps=best_params["gradient_accumulation_steps"],
        save_total_limit=1,
        warmup_ratio=best_params["warmup_ratio"],
        weight_decay=best_params["weight_decay"],
        lr_scheduler_type=best_params["lr_scheduler_type"],
        learning_rate=best_params["learning_rate"],
        eval_strategy="epoch",
        save_strategy="epoch",
        seed=SEED,
        fp16=False,
        bf16=True
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)