import random
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch

from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    AutoModel
)
import evaluate
from transformers import EarlyStoppingCallback
import os
from imblearn.over_sampling import SMOTE, ADASYN, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from collections import Counter
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# -------------------------
# Config (adjust as needed)
# -------------------------
MODEL_NAME = "avichr/heBERT"
TRAIN_XLSX = "train.xlsx"
TEST_XLSX  = "test.xlsx"
TEXT_COL   = "כותרת_מעובדת"
LABEL_COL  = "label"
OUTPUT_DIR = "hebert_106_finetuned"
SEED       = 42
LR         = 1e-5 #tried: #1e-6 #1e-4 ##2e-5
WEIGHT_DECAY = 0.01
EPOCHS     = 15 # more..
BATCH_SIZE = 16  # per device


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def freeze_layers(model: torch.nn.Module, num_layers_to_train: int = 3):
    """
    Freeze the first `num_layers_to_freeze` layers of the model and keep the last `num_layers_to_train` layers trainable.

    Args:
    - model: the Hugging Face model.
    - num_layers_to_freeze: number of layers to freeze (starting from the first layers).
    - num_layers_to_train: number of layers at the top to keep trainable.
    """
    total_layers = len(model.bert.encoder.layer)
    layers_to_freeze = total_layers - num_layers_to_train

    # Freeze the first `layers_to_freeze` layers (the lower layers)
    for i, layer in enumerate(model.bert.encoder.layer):
        if i < layers_to_freeze:
            for param in layer.parameters():
                param.requires_grad = False
        else:
            for param in layer.parameters():
                param.requires_grad = True

    print(f"Frozen {layers_to_freeze} layers, and the last {num_layers_to_train} layers are trainable.")
    return model

def _load_excel_as_datasets(
    train_xlsx: str, test_xlsx: str, text_col: str, label_col: str
) -> Tuple[DatasetDict, Dict[str, int], Dict[int, str]]:
    """Load Excel files, build label mapping from train, and return HF Datasets."""
    train_df = pd.read_excel(train_xlsx)
    test_df  = pd.read_excel(test_xlsx)

    # Basic checks
    for name, df in [("train", train_df), ("test", test_df)]:
        if text_col not in df.columns or label_col not in df.columns:
            raise ValueError(f"{name}.xlsx must contain columns '{text_col}' and '{label_col}'")

    # Drop NA rows and enforce str for text
    train_df = train_df[[text_col, label_col]].dropna().reset_index(drop=True)
    test_df  = test_df[[text_col, label_col]].dropna().reset_index(drop=True)
    train_df[text_col] = train_df[text_col].astype(str)
    test_df[text_col]  = test_df[text_col].astype(str)

    # Create label mapping from TRAIN labels only
    classes = sorted(train_df[label_col].astype(str).unique().tolist())
    label2id = {c: i for i, c in enumerate(classes)}
    id2label = {i: c for c, i in label2id.items()}

    # Map labels to ids; fail fast on unknown labels in test
    def map_labels(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df[label_col] = df[label_col].astype(str)
        unknown = sorted(set(df[label_col]) - set(label2id.keys()))
        if unknown:
            raise ValueError(f"Test set contains unseen labels: {unknown}")
        df["labels"] = df[label_col].map(label2id)
        df.rename(columns={text_col: "text"}, inplace=True)
        return df[["text", "labels"]]

    train_df = map_labels(train_df)
    test_df  = map_labels(test_df)

    # X_train = train_df['text'].values
    # y_train = train_df['labels'].values

    # # Perform oversampling
    # ros = RandomOverSampler(sampling_strategy='auto', random_state=42)
    # X_res, y_res = ros.fit_resample(X_train.reshape(-1, 1), y_train)

    # # Create a new balanced train_df
    # train_df_balanced = pd.DataFrame(X_res, columns=["text"])
    # train_df_balanced["labels"] = y_res

    dset = DatasetDict(
        {
            "train": Dataset.from_pandas(train_df, preserve_index=False),
            "test": Dataset.from_pandas(test_df, preserve_index=False),
        }
    )
    return dset, label2id, id2label

def _tokenize(dset: DatasetDict, tokenizer: AutoTokenizer) -> DatasetDict:
    def tok_fn(batch):
        return tokenizer(batch["text"], truncation=True)
    cols_to_remove = [c for c in dset["train"].column_names if c not in ("text", "labels")]
    return dset.map(tok_fn, batched=True, remove_columns=cols_to_remove)


def train(
    model_name: str = MODEL_NAME,
    train_xlsx: str = TRAIN_XLSX,
    test_xlsx: str = TEST_XLSX,
    output_dir: str = OUTPUT_DIR,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    weight_decay: float = WEIGHT_DECAY,
    num_epochs: int = EPOCHS,
    seed: int = SEED,
) -> Dict[str, float]:
    """
    Fine-tunes BERT on `train.xlsx`, evaluates on `test.xlsx`, saves model+tokenizer to `output_dir`.
    Returns final eval metrics.
    """
    set_seed(seed)

    # Load data
    raw, label2id, id2label = _load_excel_as_datasets(train_xlsx, test_xlsx, TEXT_COL, LABEL_COL)

    # Split out a small validation from train (10%)
    split = raw["train"].train_test_split(test_size=0.1, seed=seed)
    dsets = DatasetDict({"train": split["train"], "validation": split["test"], "test": raw["test"]})

    # Tokenizer
    tok = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokd = _tokenize(dsets, tok)
    collator = DataCollatorWithPadding(tok)

    # Model
    num_labels = len(label2id)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label={i: id2label[i] for i in range(num_labels)},
        label2id={v: k for k, v in id2label.items()},
    )

    # Freeze layers (freeze all but the last 3 layers)
    model = freeze_layers(model, num_layers_to_train=9)

    # Metrics
    acc = evaluate.load("accuracy")
    f1m = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)

        # חישוב מטריצת בלבול
        cm = confusion_matrix(labels, preds)
        
        # הדפסת גודל מטריצת הבלבול
        print(f"Confusion Matrix shape: {cm.shape}")
        
        # אם יש תוויות חסרות במטריצת הבלבול, נוסיף שורות ועמודות עם ערכים 0
        missing_labels = set(id2label.values()) - set(np.unique(labels))
        if missing_labels:
            # יצירת מטריצה בגודל 31x31
            cm_full = np.zeros((31, 31), dtype=int)
            cm_full[:cm.shape[0], :cm.shape[1]] = cm
            cm = cm_full
        
        # הצגת מטריצת הבלבול
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(id2label.values()))
        disp.plot(cmap="Blues")
        
        # הגדרת מיקומים על צירי ה-X ו-Y כך שתהיה תואמת ל-31 תוויות
        ticks = np.arange(31)
        plt.xticks(ticks=ticks, labels=list(id2label.values()), rotation=90)
        plt.yticks(ticks=ticks, labels=list(id2label.values()))
        
        # הצגת הגרף
        plt.show()

        return {
            "accuracy": acc.compute(predictions=preds, references=labels)["accuracy"],
            "f1_macro": f1m.compute(predictions=preds, references=labels, average="macro")["f1"],
        }

    # Mixed precision choice
    fp16 = torch.cuda.is_available()
    bf16 = False
    if torch.cuda.is_available():
        # If your GPU supports bfloat16 you could set bf16=True and fp16=False
        bf16 = False

    args = TrainingArguments(
        output_dir=output_dir,
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps = 4,
        num_train_epochs=num_epochs,
        weight_decay=weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        report_to="none",
        fp16=fp16,
        bf16=bf16,
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokd["train"],
        eval_dataset=tokd["validation"],
        tokenizer=tok,
        data_collator=collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    trainer.train()

    # Save final model + tokenizer (includes id2label/label2id in config)
    trainer.save_model(output_dir)
    tok.save_pretrained(output_dir)

    # Evaluate the best model on the held-out test set
    test_metrics = trainer.evaluate(eval_dataset=tokd["test"])
    print("Test metrics:", test_metrics)
    return test_metrics


def myevaluate(
    model_dir: str = OUTPUT_DIR,
    test_xlsx: str = TEST_XLSX,
) -> Dict[str, float]:
    """
    Loads a saved model from `model_dir` and evaluates on `test.xlsx`.
    """
    # Load label mapping from saved config
    tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)

    # Rebuild datasets using the saved label mapping to ensure consistency
    # Extract id2label from the saved config
    id2label = getattr(model.config, "id2label", None)
    if id2label is None:
        raise ValueError("Saved model is missing id2label in config; re-train with this script.")

    # Build label2id from id2label
    id2label = {int(k): v for k, v in id2label.items()} if isinstance(next(iter(id2label.keys())), str) else id2label
    label2id = {v: k for k, v in id2label.items()}

    # Load test and map labels with the saved mapping
    df = pd.read_excel(test_xlsx)[[TEXT_COL, LABEL_COL]].dropna().reset_index(drop=True)
    df[TEXT_COL] = df[TEXT_COL].astype(str)
    unknown = sorted(set(df[LABEL_COL].astype(str)) - set(label2id.keys()))
    if unknown:
        raise ValueError(f"Test set contains unseen labels relative to saved model: {unknown}")
    df["labels"] = df[LABEL_COL].astype(str).map(label2id)
    df.rename(columns={TEXT_COL: "text"}, inplace=True)
    test_ds = Dataset.from_pandas(df[["text", "labels"]], preserve_index=False)
    tokd = test_ds.map(lambda b: tok(b["text"], truncation=True), batched=True)

    acc = evaluate.load("accuracy")
    f1m = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": acc.compute(predictions=preds, references=labels)["accuracy"],
            "f1_macro": f1m.compute(predictions=preds, references=labels, average="macro")["f1"],
        }

    collator = DataCollatorWithPadding(tok)
    args = TrainingArguments(
        output_dir=os.path.join(model_dir, "eval_tmp"),
        per_device_eval_batch_size=32,
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        tokenizer=tok,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )
    metrics = trainer.evaluate(eval_dataset=tokd)
    print("Test metrics:", metrics)
    return metrics


if __name__ == "__main__":

    # Train and evaluate
    train()
    myevaluate()
