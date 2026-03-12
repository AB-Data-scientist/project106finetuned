# -*- coding: utf-8 -*-
"""
Small CLI wrapper for the inference pipeline.

Usage examples:

# Single text (inline):
python inference_pipeline_run.py --bert-path hebert_106_finetuned --linear-models-dir linear_model_full --input "זו פניה לבדיקה" --verbose

# From Excel/CSV/TXT file:
python inference_pipeline_run.py --bert-path hebert_106_finetuned --linear-models-dir linear_model_full --input new_data.xlsx --text-column כותרת --output predictions_output.xlsx

The script will print a short summary for single texts and save an output file (with `כותרת_מעובדת` and prediction columns) for file inputs.
"""

import argparse
import os
import sys
from typing import Optional

import pandas as pd

from inference_pipeline import MultiLevelClassifier, batch_predict_from_excel, print_prediction_summary
from train_utils import preprocess_hebrew_text


def choose_text_column(df: pd.DataFrame, prefer: Optional[str] = None) -> str:
    candidates = [prefer] if prefer else []
    candidates += ['כותרת_מעובדת', 'כותרת', 'text', 'title']
    for c in candidates:
        if c and c in df.columns:
            return c
    raise ValueError(f"Could not find a text column in file. Tried: {candidates}")


def classify_single_text(pipeline: MultiLevelClassifier, text: str, verbose: bool = False):
    res = pipeline.predict(text, verbose=verbose)
    print_prediction_summary(res)
    # also print a short line
    if res.get('success'):
        print(f"\nRESULT: {res['main_category']} ({res['main_confidence']:.2%})  | {res['subcategory']} ({res.get('subcategory_confidence', res.get('sub_confidence',0)):.2%})  | {res['third_category']} ({res.get('third_category_confidence',0):.2%})")
    else:
        print(f"\nFAILED: {res.get('reason')}\n")


def classify_file(pipeline: MultiLevelClassifier, input_file: str, text_column: Optional[str], output_file: str):
    # choose action based on extension
    ext = os.path.splitext(input_file)[1].lower()

    if ext in {'.xlsx', '.xls'}:
        # reuse existing helper that already implements preprocess & saves
        tc = text_column if text_column else 'כותרת'
        print(f"Using Excel flow: reading column '{tc}' (if not present will error)")
        batch_predict_from_excel(pipeline=pipeline, input_file=input_file, text_column=tc, output_file=output_file)
        return

    # For CSV and TXT we'll implement similar logic
    df = None
    if ext == '.csv':
        df = pd.read_csv(input_file)
    elif ext == '.txt':
        # treat as single text file
        with open(input_file, 'r', encoding='utf-8') as f:
            txt = f.read().strip()
        classify_single_text(pipeline, txt, verbose=True)
        return
    else:
        # unknown extension, try to read as CSV first
        try:
            df = pd.read_csv(input_file)
        except Exception:
            raise ValueError("Unsupported file type and not readable as CSV or TXT. Use .xlsx, .csv or .txt or pass text directly.")

    # If we have a dataframe
    if df is None:
        raise RuntimeError("Failed to load input file")

    # determine text column
    tc = None
    try:
        tc = choose_text_column(df, prefer=text_column)
    except ValueError as e:
        print(str(e))
        sys.exit(1)

    print(f"Processing {len(df)} rows using column '{tc}'")

    # create `כותרת_מעובדת` if missing
    if 'כותרת_מעובדת' not in df.columns:
        df['כותרת_מעובדת'] = df[tc].fillna('').astype(str).apply(preprocess_hebrew_text)
        df = df[df['כותרת_מעובדת'].str.strip() != ''].reset_index(drop=True)

    texts = df['כותרת_מעובדת'].tolist()
    results = pipeline.predict_batch(texts, show_progress=True, is_preprocessed=True)

    results_df = pd.DataFrame(results)
    out_df = pd.concat([df, results_df], axis=1)

    # write output
    out_ext = os.path.splitext(output_file)[1].lower()
    if out_ext in ('.csv',):
        out_df.to_csv(output_file, index=False)
    else:
        out_df.to_excel(output_file, index=False)

    print(f"Saved predictions to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Run the inference pipeline from CLI")
    parser.add_argument('--bert-path', required=True, help='Path to fine-tuned BERT model directory')
    parser.add_argument('--linear-models-dir', required=True, help='Directory that contains linear_model_*.joblib')
    parser.add_argument('--input', required=True, help='Input to classify: either raw text or path to file (.xlsx/.csv/.txt)')
    parser.add_argument('--text-column', required=False, default=None, help="If input is a table file, name of the column containing text (default: 'כותרת' or 'כותרת_מעובדת')")
    parser.add_argument('--output', required=False, default='predictions_output.xlsx', help='Output file for batch predictions')
    parser.add_argument('--verbose', action='store_true', help='Verbose prints for single text')

    args = parser.parse_args()

    try:
        pipeline = MultiLevelClassifier(
            bert_model_dir=args.bert_path,
            linear_models_dir=args.linear_models_dir,
            confidence_threshold=0.3
        )
    except Exception as e:
        print(f"Failed to initialize pipeline: {e}")
        raise

    # decide whether args.input is a file or plain text
    if os.path.exists(args.input) and os.path.isfile(args.input):
        classify_file(pipeline, args.input, args.text_column, args.output)
    else:
        classify_single_text(pipeline, args.input, verbose=args.verbose)
    

# if __name__ == '__main__':
#     main()
main()
'''
# Example command to run:
python inference_pipeline_run.py --bert-path hebert_106_finetuned --linear-models-dir linear_model_full --input new_data.xlsx --text-column כותרת --output predictions_output.xlsx
'''
