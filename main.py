import argparse
import os
from labels_only_category import generate_labels_from_dataset, add_numeric_labels_to_dataset
from train_utils import train_test_split, analyze_data, preprocess_full_dataset

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 106 text classification pipeline")
    parser.add_argument("--data-path", type=str, required=False, help="Path to the dataset file", default="Consolidated_file.xlsx")
    # parser.add_argument("--labels-path", type=str, required=False, help="Path to the labels file", default="קטגוריות 08.2025 מעודכן.xlsx")
    print("started main.py")

    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(base_dir, args.data_path)
    # labels_path = os.path.join(base_dir, args.labels_path)

    df_labels = generate_labels_from_dataset(data_path)

   #לשנות שיקבל דטה במקום נתיב - שלא יטען פעמיים
    df_processed = add_numeric_labels_to_dataset(data_path)
   
    df_processed = train_test_split(df_processed, label_col='label')
    
    df_processed = analyze_data(df_processed)
    df_processed = preprocess_full_dataset(df_processed)
    
    df_train = df_processed[df_processed['split'] == 'train']
    df_test = df_processed[df_processed['split'] == 'test']
    #save train.xlsx and test.xlsx for deep model use
    
    train_labels = set(df_train['label'].unique())

    # לפני סינון:
    test_labels_before = set(df_test['label'].unique())
    unseen_before = sorted(list(test_labels_before - train_labels))
    print("Before:", len(unseen_before), unseen_before[:20])

    # סינון:
    df_test = df_test[df_test['label'].isin(train_labels)]

    # אחרי סינון — לחשב מחדש!
    test_labels_after = set(df_test['label'].unique())
    unseen_after = sorted(list(test_labels_after - train_labels))
    print("After:", len(unseen_after), unseen_after[:20])

   
    df_train.to_excel("train.xlsx", index=False)
    df_test.to_excel("test.xlsx", index=False)
    print(f'train label counts: {df_train['label'].value_counts()}')
    print(f'test label counts: {df_test['label'].value_counts()}')