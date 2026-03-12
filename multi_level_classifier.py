# %% [markdown]
# # Multi-Level Classification - תת קטגוריה + קטגוריה שלישית
# קידוד מספרי לצירופים של תת-קטגוריה וקטגוריה שלישית

# %% [markdown]
## 📦 Imports

# %%
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from sklearn.model_selection import train_test_split

# %% [markdown]
## 🛠️ Helper Functions

# %%
def parse_embedding(x):
    """המרת embedding מטקסט ל-numpy array"""
    if isinstance(x, str):
        return np.fromstring(x.strip("[]"), sep=" ")
    return np.array(x)

# %%
def create_combined_numeric_label(df, sublabel_col, third_label_col):
    """
    יוצר קידוד מספרי ייחודי לכל צירוף של תת-קטגוריה + קטגוריה שלישית
    מחזיר: (encoded_labels, mapping_dict)
    """
    # יצירת tuple לכל שורה
    df['_temp_tuple'] = list(zip(
        df[sublabel_col].fillna('MISSING'),
        df[third_label_col].fillna('MISSING')
    ))

    # מיפוי לייחודי למספרים
    unique_combinations = df['_temp_tuple'].unique()
    label_to_id = {combo: idx for idx, combo in enumerate(unique_combinations)}
    id_to_label = {idx: combo for combo, idx in label_to_id.items()}

    # קידוד
    df['combined_label_numeric'] = df['_temp_tuple'].map(label_to_id)

    # ניקוי עמודה זמנית
    df.drop('_temp_tuple', axis=1, inplace=True)

    return df, label_to_id, id_to_label

# %%
def run(X, y_true, model):
    """חישוב מטריקות על סט נתונים"""
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    try:
        auc = roc_auc_score(y_true, y_prob, multi_class="ovr")
    except:
        auc = np.nan

    print(f"accuracy : {acc:.3f}")
    print(f"precision: {prec:.3f}")
    print(f"recall   : {rec:.3f}")
    print(f"f1       : {f1:.3f}")
    print(f"AUC      : {auc:.3f}")

    return acc, prec, rec, f1, auc

# %% [markdown]
## ⚙️ Configuration

# %%
# הגדרות קבועות
TRAIN_XLSX = "train_with_embeddings.xlsx"
TEST_XLSX = "test_with_embeddings.xlsx"
LABEL_COL = "label"
SUBLABEL_COL = "תת קטגוריה"
THIRD_LABEL_COL = "קטגוריה שלישית"  
EMB_COL = "CLS_embedding"
MIN_SAMPLES_PER_SUBLABEL = 2

# %% [markdown]
## 📂 Load Data

# %%
print("📂 Loading data...")
df = pd.read_excel(TRAIN_XLSX)
df_test = pd.read_excel(TEST_XLSX)

print(f"✅ Train shape: {df.shape}")
print(f"✅ Test shape: {df_test.shape}")

# %%
# המרת embeddings
print("🔄 Converting embeddings...")
df[EMB_COL] = df[EMB_COL].apply(parse_embedding)
df_test[EMB_COL] = df_test[EMB_COL].apply(parse_embedding)
print("✅ Embeddings converted")

# %%
# הצגת עמודות
print("\n📋 Available columns:")
print(df.columns.tolist())

# %% [markdown]
## 🔢 Create Numeric Combined Labels

# %%
# בדיקה האם קיימת עמודה שלישית
if THIRD_LABEL_COL in df.columns:
    print(f"✅ נמצאה עמודה: {THIRD_LABEL_COL}")
    print("🔢 יוצר קידוד מספרי לצירופים...")
    
    # יצירת מיפוי גלובלי על כל הדאטה (train + test ביחד)
    df_combined = pd.concat([
        df[[SUBLABEL_COL, THIRD_LABEL_COL]],
        df_test[[SUBLABEL_COL, THIRD_LABEL_COL]]
    ], ignore_index=True)
    
    df_combined['_temp_tuple'] = list(zip(
        df_combined[SUBLABEL_COL].fillna('MISSING'),
        df_combined[THIRD_LABEL_COL].fillna('MISSING')
    ))
    
    unique_combinations = df_combined['_temp_tuple'].unique()
    global_label_to_id = {combo: idx for idx, combo in enumerate(unique_combinations)}
    global_id_to_label = {idx: combo for combo, idx in global_label_to_id.items()}
    
    print(f"📊 סך הכל {len(global_label_to_id)} צירופים ייחודיים")
    
    # יישום המיפוי על Train
    df['_temp_tuple'] = list(zip(
        df[SUBLABEL_COL].fillna('MISSING'),
        df[THIRD_LABEL_COL].fillna('MISSING')
    ))
    df['combined_label_numeric'] = df['_temp_tuple'].map(global_label_to_id)
    df.drop('_temp_tuple', axis=1, inplace=True)
    
    # יישום המיפוי על Test
    df_test['_temp_tuple'] = list(zip(
        df_test[SUBLABEL_COL].fillna('MISSING'),
        df_test[THIRD_LABEL_COL].fillna('MISSING')
    ))
    df_test['combined_label_numeric'] = df_test['_temp_tuple'].map(global_label_to_id)
    df_test.drop('_temp_tuple', axis=1, inplace=True)
    
    COMBINED_COL = 'combined_label_numeric'
    
else:
    print(f"⚠️ לא נמצאה עמודה {THIRD_LABEL_COL}, משתמש רק בתת-קטגוריה")
    le_sub = LabelEncoder()
    df['combined_label_numeric'] = le_sub.fit_transform(df[SUBLABEL_COL].fillna('MISSING'))
    df_test['combined_label_numeric'] = le_sub.transform(df_test[SUBLABEL_COL].fillna('MISSING'))
    COMBINED_COL = 'combined_label_numeric'

# %%
# הצגת דוגמאות מהמיפוי
if THIRD_LABEL_COL in df.columns:
    print("\n📝 דוגמאות מהמיפוי (5 ראשונים):")
    for i, (label_id, combo) in enumerate(list(global_id_to_label.items())[:5]):
        print(f"   {label_id}: {combo[0]} | {combo[1]}")

# %% [markdown]
## 📊 Data Overview

# %%
# הצגת קטגוריות ראשיות
label_counts = df[LABEL_COL].value_counts().reset_index()
label_counts.columns = ["label", "count"]
top_labels = label_counts["label"].tolist()

print("===== Top categories: =====")
print(label_counts.head(10))

# %%
# התפלגות של לייבלים משולבים
print("\n📊 Combined labels distribution (top 10):")
combined_dist = df[COMBINED_COL].value_counts().head(10)
for label_id, count in combined_dist.items():
    if THIRD_LABEL_COL in df.columns:
        original = global_id_to_label.get(label_id, 'Unknown')
        print(f"   ID {label_id}: {original} → {count} samples")
    else:
        print(f"   ID {label_id}: {count} samples")

# %% [markdown]
## 🤖 Training Loop

# %%
# אתחול רשימת תוצאות
results = []

# %% 
# לולאה על כל קטגוריה ראשית
for main_label in top_labels:
    print(f"\n{'='*60}")
    print(f"📂 Category: {main_label}")
    print(f"{'='*60}")

    # סינון לפי קטגוריה ראשית
    df_cat = df[df[LABEL_COL] == main_label].copy()
    df_cat_test = df_test[df_test[LABEL_COL] == main_label].copy()

    # בדיקת מספר דוגמאות לכל לייבל מספרי
    counts = df_cat[COMBINED_COL].value_counts()
    print(f"\n🔢 מספר לייבלים מספריים: {len(counts)}")
    print(f"📊 התפלגות (5 ראשונים):")
    for label_id, count in counts.head(5).items():
        if THIRD_LABEL_COL in df.columns:
            original = global_id_to_label.get(label_id, 'Unknown')
            print(f"   ID {label_id}: {original} → {count} דוגמאות")
        else:
            print(f"   ID {label_id}: {count} דוגמאות")

    # בדיקות תקינות
    if len(counts) == 1:
        print(f"⚠️ יש רק לייבל אחד")
        continue

    if counts.min() < MIN_SAMPLES_PER_SUBLABEL:
        print(f"⚠️ יש לייבלים עם פחות מ-{MIN_SAMPLES_PER_SUBLABEL} דוגמאות")
        valid_labels = counts[counts >= MIN_SAMPLES_PER_SUBLABEL].index
        df_cat = df_cat[df_cat[COMBINED_COL].isin(valid_labels)]
        df_cat_test = df_cat_test[df_cat_test[COMBINED_COL].isin(valid_labels)]
        print(f"✅ לאחר סינון: {len(valid_labels)} לייבלים")

    # הכנת X, y
    y = df_cat[COMBINED_COL].values
    X = np.vstack(df_cat[EMB_COL].values)

    # בדיקה לטסט
    test_labels_set = set(df_cat_test[COMBINED_COL].unique())
    train_labels_set = set(df_cat[COMBINED_COL].unique())
    
    unseen = test_labels_set - train_labels_set
    if unseen:
        print(f"⚠️ לייבלים בטסט שלא בטריין: {unseen}")
        df_cat_test = df_cat_test[df_cat_test[COMBINED_COL].isin(train_labels_set)]
    
    if len(df_cat_test) == 0:
        print("❌ אין דוגמאות טסט תקינות")
        continue

    y_test = df_cat_test[COMBINED_COL].values
    X_test = np.vstack(df_cat_test[EMB_COL].values)

    num_classes = len(np.unique(y))
    val_size = int(0.2 * len(y))

    if val_size < num_classes:
        print(
            f"⚠️ Validation קטן מדי: "
            f"{val_size} דוגמאות ל-{num_classes} classes – מדלג על קטגוריה"
        )
        continue

    # Train / validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\n📊 גדלי סטים:")
    print(f"   Train: {X_train.shape[0]}")
    print(f"   Val:   {X_val.shape[0]}")
    print(f"   Test:  {X_test.shape[0]}")
    print(f"   מספר classes: {len(np.unique(y))}")

    # Train model
    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42
    )

    model.fit(X_train, y_train)

    # הערכה על Validation
    print("\n📈 Validation Set:")
    val_acc, val_prec, val_rec, val_f1, val_auc = run(X_val, y_val, model)

    # הערכה על Test
    print("\n📈 Test Set:")
    test_acc, test_prec, test_rec, test_f1, test_auc = run(X_test, y_test, model)

    # שמירת מודל + מיפוי
    model_path = f"linear_model_{main_label}.joblib"
    save_dict = {
        "model": model,
        "label_mapping": global_id_to_label if THIRD_LABEL_COL in df.columns else None
    }
    joblib.dump(save_dict, model_path)
    print(f"\n💾 Model saved: {model_path}")

    # שמירת תוצאות
    results.append({
        "category": main_label,
        "num_combined_labels": len(np.unique(y)),
        "train_samples": X_train.shape[0],
        "val_samples": X_val.shape[0],
        "test_samples": X_test.shape[0],
        # Validation metrics
        "val_accuracy": val_acc,
        "val_precision": val_prec,
        "val_recall": val_rec,
        "val_f1": val_f1,
        "val_auc": val_auc,
        # Test metrics
        "test_accuracy": test_acc,
        "test_precision": test_prec,
        "test_recall": test_rec,
        "test_f1": test_f1,
        "test_auc": test_auc
    })

    # הגבלה לדוגמא (הסר את זה אם אתה רוצה לעבור על כל הקטגוריות)
    # if len(X) < 100:
    #     print("\n⚠️ פחות מ-100 דוגמאות, עוצר...")
    #     break

# %% [markdown]
## 📊 Results Summary

# %%
# יצירת DataFrame תוצאות
results_df = pd.DataFrame(results)

print("\n" + "="*60)
print("📊 SUMMARY - ALL RESULTS")
print("="*60)
print(results_df.to_string(index=False))

# %%
# שמירה לקובץ Excel
output_file = "model_results_validation_and_test.xlsx"
results_df.to_excel(output_file, index=False)
print(f"\n💾 Results saved to: {output_file}")

# %%
# שמירת מיפוי גלובלי
if THIRD_LABEL_COL in df.columns:
    mapping_df = pd.DataFrame([
        {
            'label_id': label_id,
            'sublabel': combo[0],
            'third_label': combo[1]
        }
        for label_id, combo in global_id_to_label.items()
    ])
    mapping_file = "label_mapping.xlsx"
    mapping_df.to_excel(mapping_file, index=False)
    print(f"💾 Label mapping saved to: {mapping_file}")

# %% [markdown]
## 🏆 Best Models

# %%
# סינון קטגוריות טובות
print("\n" + "="*60)
print("🏆 Categories with TEST accuracy >= 0.75:")
print("="*60)
good_categories = results_df[results_df["test_accuracy"] >= 0.75]
if len(good_categories) > 0:
    print(good_categories[["category", "test_accuracy", "test_f1"]].to_string(index=False))
else:
    print("❌ No categories with accuracy >= 0.75")

# %%
# הצגת הקטגוריה הטובה ביותר
if len(results_df) > 0:
    best_category = results_df.loc[results_df['test_accuracy'].idxmax()]
    print(f"\n🥇 Best performing category:")
    print(f"   Category: {best_category['category']}")
    print(f"   Test Accuracy: {best_category['test_accuracy']:.3f}")
    print(f"   Test F1: {best_category['test_f1']:.3f}")

# %% [markdown]
## 📈 Visualization (Optional)

# %%
# אם רוצים ויזואליזציה
import matplotlib.pyplot as plt

if len(results_df) > 0:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # השוואת Validation vs Test Accuracy
    categories = results_df['category']
    x = range(len(categories))
    
    axes[0].plot(x, results_df['val_accuracy'], 'o-', label='Validation', linewidth=2)
    axes[0].plot(x, results_df['test_accuracy'], 's-', label='Test', linewidth=2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(categories, rotation=45, ha='right')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Validation vs Test Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=0.75, color='r', linestyle='--', alpha=0.5, label='Target 0.75')
    
    # F1 Score comparison
    axes[1].plot(x, results_df['val_f1'], 'o-', label='Validation', linewidth=2)
    axes[1].plot(x, results_df['test_f1'], 's-', label='Test', linewidth=2)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(categories, rotation=45, ha='right')
    axes[1].set_ylabel('F1 Score')
    axes[1].set_title('Validation vs Test F1 Score')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("\n📊 Plot saved as: model_comparison.png")

# %%
