from optuna.trial import TrialState
import csv
import numpy as np
import pandas as pd
import argparse
from datasets import Dataset
import optuna
from custom_pruning_callback import OptunaPruningCallback
import torch
from pathlib import Path
from scipy.special import softmax
import shutil
from transformers import set_seed
from custom_pruning_callback import OptunaPruningCallback
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, DebertaV2ForSequenceClassification, TrainingArguments, Trainer, EarlyStoppingCallback


MODEL_PATH = "eberta-v3-large"
parser = argparse.ArgumentParser(
    description="Finetune DeBERTa"
)


parser = argparse.ArgumentParser(
                    prog='Deberta Hyp',
                    description='Hyperparameter search for a dataset',
                    epilog='Text at the bottom of help')
parser.add_argument(
    "--n_trials",
    required=True,
    help="Path to the config file",
    type=int,
    default=60
)
parser.add_argument("--output_directory", "--output_directory")
parser.add_argument("--training_file", "--training_file")
parser.add_argument("--val_file", "--val_file")
parser.add_argument("--data_part", "--data_part")
parser.add_argument("--study", "--study")


def objective(trial):
    set_seed(42)  #
    # For small datasets
    parameters = {
        "learning_rate": trial.suggest_float("learning_rate", 5e-6, 3e-5, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-3, 0.1, log=True),
        "warmup_ratio": trial.suggest_float("warmup_ratio", 0.0, 0.10),
        "gradient_accumulation_steps": trial.suggest_categorical("gradient_accumulation_steps", [1,2]),
        "lr_scheduler_type": trial.suggest_categorical(
            "lr_scheduler_type", ["linear", "cosine"]
        ),
    }

    dataset_train = pd.read_csv(args.training_file, #train.tsv",
                          delimiter='\t',quotechar='"', escapechar='\\', quoting=csv.QUOTE_ALL,
                            lineterminator="\n")

    dataset_val = pd.read_csv(args.val_file, #validation.tsv",
                          delimiter='\t',quotechar='"', escapechar='\\', quoting=csv.QUOTE_ALL,
                            lineterminator="\n")

    train_dataset = Dataset.from_pandas(dataset_train)
    val_dataset = Dataset.from_pandas(dataset_val)
    stride = 128

    train_dataset = train_dataset.add_column(
        "doc_id",
        list(range(len(train_dataset)))
    )

    val_dataset = val_dataset.add_column(
        "doc_id",
        list(range(len(val_dataset)))
    )

    #val_doc_ids = np.array(val_dataset["doc_id"])

    def compute_metrics(eval_pred):
        return compute_metrics_author_level(eval_pred, val_doc_ids)

    print(dataset_train)
    print(dataset_train["document"])

    #print(dataset_train["document"].isnull().values.any()) # False

    dataset_train = train_dataset.map(
        lambda batch: tokenize(batch, stride),
        batched=True,
        remove_columns=train_dataset.column_names
    )

    dataset_val = val_dataset.map(
        lambda batch: tokenize(batch, stride),
        batched=True,
        remove_columns=val_dataset.column_names
    )

    val_doc_ids = np.array(dataset_val["doc_id"])
    # create a trail directory
    trial_dir = Path(
        Path(output_directory)
        / STUDY_NAME
        / "checkpoints"
        / f"trial_{trial.number:04d}"
    )
    trial_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=trial_dir,
        report_to="none",#["tensorboard"],
        per_device_train_batch_size=32,
        per_device_eval_batch_size=32,
        num_train_epochs=10, # parameters["num_train_epochs"],
        do_eval=True,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        gradient_accumulation_steps=parameters["gradient_accumulation_steps"],
        save_total_limit=2,
        warmup_ratio=parameters["warmup_ratio"],
        weight_decay=parameters["weight_decay"],
        lr_scheduler_type=parameters["lr_scheduler_type"],
        learning_rate=parameters["learning_rate"],
        eval_strategy="epoch",
        save_strategy="epoch",
        gradient_checkpointing=True,
        seed=42,
        fp16=False,
        bf16=True
    )

    trainer = Trainer(
        model_init=model_init,
        args=training_args,
        train_dataset=dataset_train,
        eval_dataset=dataset_val,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3,early_stopping_threshold=0.001), OptunaPruningCallback(trial)]
    )

    try:
        trainer.train()
        #metrics = trainer.evaluate()
        print("Best Metric: ", trainer.state.best_metric)
        return trainer.state.best_metric #metrics["eval_f1"]
    finally:
        shutil.rmtree(trial_dir, ignore_errors=True)


def compute_metrics_author_level(eval_pred, val_doc_ids):
    """
    New procedure:
    Get logits and labels, convert the logits to probabilities
    :param eval_pred:
    :return:
    """
    logits, labels = eval_pred
    probabilities = softmax(logits, axis=-1) # convert to probabilities
    #print("Probabilities: ")
    #print(probabilities)
    #print(val_doc_ids)
    #print(probabilities.shape)
    #print(val_doc_ids.shape)

    document_predictions = []
    document_labels = []
    # aggregate all chunks belonging to the same document
    for doc_id in np.unique(val_doc_ids):
        mask = val_doc_ids == doc_id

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

        # all chunks belonging to a doc have the same label
        true_label = labels[mask][0]

        document_predictions.append(prediction)
        document_labels.append(true_label)

    result = f1_score(document_labels, document_predictions, average="macro")
    return {"f1": result}


def tokenize(batch, stride=128):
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
        batch["document"],
        truncation=True, # shorten the sequence if its too long
        max_length=512,
        stride=128,
        return_overflowing_tokens=True,
        padding="max_length"
    )

    mapping = encoded.pop("overflow_to_sample_mapping")
    # Attach original document information to every chunk
    encoded["doc_id"] = [
        batch["doc_id"][i] for i in mapping
    ]

    encoded["label"] = [
        batch["label"][i] for i in mapping
    ]

    return encoded

# Init for hyperparameter search
def model_init():
    model = DebertaV2ForSequenceClassification.from_pretrained(
        MODEL_PATH,
        num_labels=2, local_files_only=True)
    model.resize_token_embeddings(len(tokenizer))
    return model



if __name__ == "__main__":
    print("CUDA available:", torch.cuda.is_available())
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(device)
    args = parser.parse_args()
    output_directory = args.output_directory
    training_file = args.training_file
    val_file = args.val_file
    data_partition = args.data_part
    study = args.study

    #STUDY_NAME = f"deberta_{data_partition}"
    #STORAGE = f"sqlite:///{study}.db" #{STUDY_NAME}_{data_partition}.db"


    assert "bert" in training_file # uses the same special tokens as bert
    assert "bert" in val_file
    N_TRIALS = args.n_trials #60
    OUTPUT_DIR = f"{output_directory}/"
    LOG_DIR = f"{output_directory}/logs"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, max_length=512, local_files_only=True, use_fast=True)
    tokenizer.add_special_tokens(
        {"additional_special_tokens": ["[URL]"]}
    )

    STUDY_NAME = study #f"deberta_{data_partition}"
    STORAGE = f"sqlite:////{study}.db"
    print(STORAGE)
    print(STUDY_NAME)

    study = optuna.load_study(
        study_name=STUDY_NAME,
        storage=STORAGE,
        pruner=optuna.pruners.MedianPruner(  # stops unpromising trials
            n_startup_trials=8,  # accounts for total gpus, so with 4 GPUS * 2 Trials = 8
            n_warmup_steps=2, # wait until epoch 2
            interval_steps=1,
            n_min_trials=4,
        ),
    )

    # Retrieve interrupted running trials
    running_trials = study.get_trials(
        deepcopy=False,
        states=[TrialState.RUNNING]
    )

    # Mark interrupted trials as failed and enqueue them again
    for trial in running_trials:
        study.tell(trial.number, state=TrialState.FAIL)
        study.enqueue_trial(trial.params)

        print(
            f"Re-enqueued trial {trial.number}: "
            f"{trial.params}"
        )


    study.optimize(
        objective,
        n_trials=N_TRIALS
    )

    print("Best Parameters and Best Values")
    print(study.best_params)
    print(study.best_value)

    # save best hyperparameters
    best_hyperparams = study.best_params
    with open(f"deberta_{data_partition}.json" "w") as f:
        json.dump(best_hyperparams, f, indent=4)