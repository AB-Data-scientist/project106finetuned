# 🚀 Multi-Level Classification Pipeline - מדריך שימוש

## 📋 תוכן עניינים
1. [קבצים נדרשים](#קבצים-נדרשים)
2. [התקנת ספריות](#התקנת-ספריות)
3. [מבנה תיקיות](#מבנה-תיקיות)
4. [שימוש בסיסי](#שימוש-בסיסי)
5. [דוגמאות מתקדמות](#דוגמאות-מתקדמות)
6. [פתרון בעיות](#פתרון-בעיות)

---

## 📦 קבצים נדרשים

### 1. מודל BERT Fine-tuned
נוצר על ידי הקובץ הראשון שלך (Fine-tuning):
```
hebert_106_finetuned/
├── config.json
├── pytorch_model.bin
├── tokenizer_config.json
├── vocab.txt
└── ...
```

**מה זה עושה?** מסווג את הקטגוריה הראשית (31 קטגוריות)

---

### 2. מודלים לינאריים
נוצרו על ידי הקובץ השני שלך (Training Linear Models):
```
linear_model_קטגוריה1.joblib
linear_model_קטגוריה2.joblib
linear_model_קטגוריה3.joblib
...
```

**מה זה עושה?** לכל קטגוריה ראשית - מסווג את התת-קטגוריה + קטגוריה שלישית

---

### 3. מיפוי לייבלים (אופציונלי אבל מומלץ)
```
label_mapping.xlsx
```

**מה זה עושה?** מאפשר להמיר את ה-ID המספרי בחזרה ללייבל המקורי

**דוגמה:**
| label_id | sublabel          | third_label        |
|----------|-------------------|--------------------|
| 0        | תת קטגוריה A     | קטגוריה שלישית 1  |
| 1        | תת קטגוריה A     | קטגוריה שלישית 2  |
| 2        | תת קטגוריה B     | קטגוריה שלישית 1  |

---

## 💻 התקנת ספריות

```bash
pip install torch transformers pandas openpyxl scikit-learn joblib numpy
```

או מקובץ requirements.txt:
```bash
# requirements.txt
torch>=2.0.0
transformers>=4.30.0
pandas>=2.0.0
openpyxl>=3.1.0
scikit-learn>=1.3.0
joblib>=1.3.0
numpy>=1.24.0
```

```bash
pip install -r requirements.txt
```

---

## 📁 מבנה תיקיות

```
project/
│
├── hebert_106_finetuned/           # מודל BERT
│   ├── config.json
│   ├── pytorch_model.bin
│   └── ...
│
├── linear_model_*.joblib           # מודלים לינאריים (מספר קבצים)
├── label_mapping.xlsx              # מיפוי
│
├── inference_pipeline.py           # 🔥 הקובץ החדש
│
└── new_data.xlsx                   # (אופציונלי) נתונים חדשים לחיזוי
```

---

## 🎯 שימוש בסיסי

### דוגמה 1: חיזוי על טקסט בודד

```python
from inference_pipeline import MultiLevelClassifier

# אתחול
pipeline = MultiLevelClassifier(
    bert_model_dir="hebert_106_finetuned",
    linear_models_dir=".",
    label_mapping_file="label_mapping.xlsx",
    confidence_threshold=0.3  # סף הסתברות מינימום
)

# חיזוי
text = "זה טקסט לדוגמה בעברית"
result = pipeline.predict(text, verbose=True)

# תוצאה
print(result)
# {
#     'success': True,
#     'text': 'זה טקסט לדוגמה...',
#     'main_category': 'קטגוריה ראשית',
#     'main_confidence': 0.95,
#     'subcategory': 'תת קטגוריה',
#     'third_category': 'קטגוריה שלישית',
#     'sub_confidence': 0.87,
#     ...
# }
```

---

### דוגמה 2: חיזוי על מספר טקסטים

```python
texts = [
    "טקסט ראשון",
    "טקסט שני",
    "טקסט שלישי"
]

results = pipeline.predict_batch(texts, show_progress=True)

for res in results:
    if res['success']:
        print(f"{res['text'][:30]} → {res['main_category']}")
    else:
        print(f"{res['text'][:30]} → Failed: {res['reason']}")
```

---

### דוגמה 3: חיזוי מקובץ Excel

```python
from inference_pipeline import batch_predict_from_excel

batch_predict_from_excel(
    pipeline=pipeline,
    input_file="new_data.xlsx",
    text_column="כותרת_מעובדת",  # שם העמודה עם הטקסט
    output_file="predictions_output.xlsx"
)
```

**קלט (new_data.xlsx):**
| כותרת_מעובדת | שדה נוסף |
|--------------|----------|
| טקסט 1      | מידע כלשהו |
| טקסט 2      | מידע נוסף |

**פלט (predictions_output.xlsx):**
| כותרת_מעובדת | שדה נוסף | success | main_category | subcategory | third_category | ... |
|--------------|----------|---------|---------------|-------------|----------------|-----|
| טקסט 1      | מידע כלשהו | True | קטגוריה 1 | תת 1 | שלישית 1 | ... |
| טקסט 2      | מידע נוסף | True | קטגוריה 2 | תת 3 | שלישית 2 | ... |

---

## 🔥 דוגמאות מתקדמות

### שימוש ב-API / Web Service

```python
from flask import Flask, request, jsonify
from inference_pipeline import MultiLevelClassifier

app = Flask(__name__)
pipeline = MultiLevelClassifier()

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    text = data.get('text', '')
    
    result = pipeline.predict(text, verbose=False)
    
    return jsonify(result)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

**שימוש:**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "טקסט לדוגמה"}'
```

---

### שינוי סף הסתברות

```python
# הסתברות גבוהה - רק חיזויים בטוחים
pipeline_strict = MultiLevelClassifier(
    confidence_threshold=0.7  # 70%
)

# הסתברות נמוכה - מקבל יותר חיזויים
pipeline_relaxed = MultiLevelClassifier(
    confidence_threshold=0.2  # 20%
)
```

---

### הצגת Top-K Predictions

```python
result = pipeline.predict(text, verbose=False)

print("Top 3 Main Categories:")
for pred in result['main_top_predictions'][:3]:
    print(f"  {pred['category']}: {pred['confidence']:.2%}")

print("\nTop 3 Subcategories:")
for pred in result['sub_top_predictions'][:3]:
    print(f"  {pred['subcategory']} / {pred['third_category']}: {pred['confidence']:.2%}")
```

---

## 🔧 פתרון בעיות

### בעיה 1: `FileNotFoundError: BERT model directory not found`

**פתרון:**
```python
# ודא שהנתיב נכון
import os
print(os.listdir('.'))  # בדוק מה יש בתיקייה

# אם המודל בתיקייה אחרת:
pipeline = MultiLevelClassifier(
    bert_model_dir="/path/to/hebert_106_finetuned"
)
```

---

### בעיה 2: `No linear models found`

**פתרון:**
```python
# בדוק שיש קבצים joblib
import glob
print(glob.glob("linear_model_*.joblib"))

# אם הם בתיקייה אחרת:
pipeline = MultiLevelClassifier(
    linear_models_dir="/path/to/models/"
)
```

---

### בעיה 3: `KeyError` במיפוי לייבלים

**סיבה:** המודל הלינארי החזיר ID שלא במיפוי

**פתרון:**
```python
# 1. בדוק את label_mapping.xlsx
df = pd.read_excel("label_mapping.xlsx")
print(df['label_id'].unique())  # כל ה-IDs במיפוי

# 2. אם המיפוי חסר - ה-Pipeline ישתמש ב-fallback:
# "sub_123" במקום השם האמיתי
```

---

### בעיה 4: זיכרון נגמר (GPU/CPU)

**פתרון:**
```python
# עבד על batches קטנים יותר
texts_large = [...]  # 10,000 טקסטים

batch_size = 100
for i in range(0, len(texts_large), batch_size):
    batch = texts_large[i:i+batch_size]
    results = pipeline.predict_batch(batch)
    # שמור כל batch בנפרד
```

---

### בעיה 5: חיזויים לא מדויקים

**אפשרויות:**
1. **העלה את סף ההסתברות:**
   ```python
   pipeline = MultiLevelClassifier(confidence_threshold=0.5)
   ```

2. **בדוק את התפלגות הדאטה המקורי:**
   ```python
   # האם יש קטגוריות עם מעט דוגמאות?
   ```

3. **אמן מחדש עם יותר דאטה או augmentation**

---

## 📊 פורמט התוצאה המלא

```python
{
    'success': True,  # האם החיזוי הצליח
    'text': 'הטקסט המקורי...',
    
    # קטגוריה ראשית
    'main_category': 'קטגוריה X',
    'main_confidence': 0.95,
    'main_top_predictions': [
        {'category': 'קטגוריה X', 'confidence': 0.95},
        {'category': 'קטגוריה Y', 'confidence': 0.03},
        ...
    ],
    
    # תת-קטגוריות
    'subcategory': 'תת קטגוריה A',
    'third_category': 'קטגוריה שלישית 1',
    'sub_confidence': 0.87,
    'sub_top_predictions': [
        {
            'subcategory': 'תת A',
            'third_category': 'שלישית 1',
            'confidence': 0.87
        },
        ...
    ]
}
```

---

## 🎓 טיפים למשתמשים מתקדמים

### 1. שמירת לוגים
```python
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

result = pipeline.predict(text)
logger.info(f"Predicted: {result['main_category']}")
```

### 2. Caching עבור ביצועים
```python
from functools import lru_cache

@lru_cache(maxsize=1000)
def cached_predict(text):
    return pipeline.predict(text, verbose=False)
```

### 3. Parallel Processing
```python
from concurrent.futures import ThreadPoolExecutor

def predict_parallel(texts, n_workers=4):
    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        results = list(executor.map(
            lambda t: pipeline.predict(t, verbose=False),
            texts
        ))
    return results
```

---

## 📞 צריך עזרה?

1. בדוק את הקונסול לשגיאות מפורטות
2. וודא שכל הקבצים במקום
3. נסה להריץ על דוגמה קטנה קודם
4. בדוק את גרסאות הספריות

---

**בהצלחה! 🚀**
