import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModel
)
# -------------------------
# Config (adjust as needed)
# -------------------------
MODEL_NAME = "avichr/heBERT"
TRAIN_XLSX = "train.xlsx"
TEST_XLSX  = "test.xlsx"
TEXT_COL   = "כותרת_מעובדת"
# -------------------------


def generate_cls_embedding(model, tokenizer, text: str):
    """
    מקבל טקסט ומחזיר CLS embedding מהשכבה האחרונה.
    """
    tokens = tokenizer(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        outputs = model(**tokens, output_hidden_states=False)
    cls_vector = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
    return cls_vector

def create_embeddings_excel(
    model_name: str,
    input_xlsx: str,
    text_col: str = TEXT_COL,
    output_xlsx: str = "with_embeddings.xlsx"
):
    """
    יוצרת CLS embedding לכל שורה בקובץ Excel ומוסיפה אותו כעמודה חדשה.
    """

    print(f"Loading model for embeddings: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    print(f"Loading Excel: {input_xlsx}")
    df = pd.read_excel(input_xlsx)
    df = df.dropna(subset=[text_col]).reset_index(drop=True)

    embeddings = []
    print("Generating embeddings...")

    for i, text in enumerate(df[text_col]):
        emb = generate_cls_embedding(model, tokenizer, text)
        embeddings.append(emb)

        if i % 200 == 0:
            print(f"Processed {i}/{len(df)} rows...")

    df["CLS_embedding"] = embeddings

    print(f"Saving output Excel to {output_xlsx} ...")
    df.to_excel(output_xlsx, index=False)
    print("Done:", output_xlsx)

if __name__ == "__main__":

    # Create embeddings for TRAIN
    create_embeddings_excel(
        MODEL_NAME,
        TRAIN_XLSX,
        TEXT_COL,
        "train_with_embeddings.xlsx"
    )

    # Create embeddings for TEST
    create_embeddings_excel(
        MODEL_NAME,
        TEST_XLSX,
        TEXT_COL,
        "test_with_embeddings.xlsx"
    )