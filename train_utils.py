import re
import pandas as pd
from sklearn.model_selection import train_test_split as sk_train_test_split
import gc
import warnings
warnings.filterwarnings('ignore')
import unicodedata
import time

# =================================================================
# הגדרת קבועים ומילות עצירה בעברית
# =================================================================

# מילות עצירה בעברית - רשימה מקצועית ומעודכנת
HEBREW_STOPWORDS: set[str] = {
    # מילות יחס וקישור
    'של', 'את', 'על', 'אל', 'מן', 'עם', 'בין', 'אצל', 'לפני', 'אחרי',
    'תחת', 'מעל', 'ליד', 'בתוך', 'מתוך', 'כנגד', 'נגד', 'עבור', 'בעד',

    # מילות חיבור
    'ו', 'או', 'אבל', 'כי', 'אם', 'לכן', 'בגלל', 'למרות', 'אלא', 'רק',

    # כינויי גוף והצבעה
    'אני', 'אתה', 'את', 'הוא', 'היא', 'אנחנו', 'אתם', 'אתן', 'הם', 'הן',
    'זה', 'זאת', 'זו', 'אלה', 'אלו', 'כזה', 'כזאת', 'כאלה',

    # פועלי עזר ומילות קיום
    'יש', 'אין', 'היה', 'הייתה', 'יהיה', 'תהיה', 'להיות',

    # מילות שאלה
    'מה', 'מי', 'איך', 'למה', 'מתי', 'איפה', 'כמה', 'איזה', 'איזו',

    # תארי פועל נפוצים
    'גם', 'עוד', 'כבר', 'לא', 'לו', 'אז', 'כך', 'ככה', 'שם', 'פה', 'כאן',

    #מילות נימוסין
    'שלום', 'תודה', 'בבקשה','אבקש'
}

# תבניות regex לניקוי טקסט עברי
PATTERNS = {
    'english_letters': re.compile(r'[a-zA-Z]+'),        # אותיות באנגלית
    'numbers': re.compile(r'\d+'),                      # מספרים
    'punctuation': re.compile(r'[^\w\s]'),             # סימני פיסוק
    'extra_spaces': re.compile(r'\s+'),                 # רווחים מיותרים
    'non_hebrew': re.compile(r'[^\u0590-\u05FF\s]+'),  # כל מה שלא עברית או רווח
    'hebrew_vowels': re.compile(r'[\u05B0-\u05BD\u05BF-\u05C2\u05C4-\u05C5\u05C7]')  # נקודות בעברית
}


#Professional data loading with resource optimization
def analyze_data(df_processed: pd.DataFrame,
                          required_columns=['כותרת', 'קטגוריה שלישית', 'תת קטגוריה', 'קטגוריה', 'split', 'label'])-> pd.DataFrame:
    # הגדרת קונפיגורציה למשאבים
    pd.set_option('display.max_columns', None)  # הצגה מלאה של עמודות
    pd.set_option('display.max_rows', 100)     # הגבלת שורות לתצוגה

    print("🔄 מתחיל טעינת הנתונים...")
    print("=" * 60)

    print(f"📊 עמודות זמינות: {list(df_processed.columns)}")

    # וידוא שהעמודות הנדרשות קיימות
    missing_columns = [col for col in required_columns if col not in df_processed.columns]

    if missing_columns:
        print(f"❌ עמודות חסרות: {missing_columns}")
        print("💡 אנא ודא שהעמודות 'כותרת' ו'קטגוריה' קיימות בקובץ")
    else:
        # טעינה מלאה ויעילה - רק העמודות הרלוונטיות
        df = df_processed[required_columns].copy()
        df = df.astype({'כותרת': 'string', 'קטגוריה': 'category', 'split': 'string'})
        

        # =================================================================
        # ניתוח ראשוני של הנתונים
        # =================================================================

        print("\n📈 ניתוח ראשוני של הנתונים:")
        print("-" * 40)

        # מידע כללי על הדאטה
        total_rows = len(df)
        memory_usage = df.memory_usage(deep=True).sum() / 1024**2  # MB

        print(f"📏 סך השורות: {total_rows:,}")
        print(f"💾 צריכת זיכרון: {memory_usage:.2f} MB")

        # בדיקת missing values
        missing_info = df.isnull().sum()
        print(f"\n🔍 Missing Values:")
        for col, missing_count in missing_info.items():
            percentage = (missing_count / total_rows) * 100
            print(f"   {col}: {missing_count} ({percentage:.1f}%)")

        # ניתוח התפלגות הקטגוריות
        print(f"\n📊 התפלגות הקטגוריות:")
        category_counts = df['קטגוריה'].value_counts()
        print(f"   סך הקטגוריות: {len(category_counts)}")

        for category, count in category_counts.head(10).items():  # 10 הנפוצות ביותר
            percentage = (count / total_rows) * 100
            print(f"   '{category}': {count} ({percentage:.1f}%)")

        if len(category_counts) > 10:
            print(f"   ... ועוד {len(category_counts) - 10} קטגוריות")

        # ניתוח בסיסי של הטקסטים
        print(f"\n📝 ניתוח הטקסטים:")
        text_lengths = df['כותרת'].str.len()
        print(f"   אורך ממוצע: {text_lengths.mean():.1f} תווים")
        print(f"   אורך מינימלי: {text_lengths.min()} תווים")
        print(f"   אורך מקסימלי: {text_lengths.max()} תווים")
        print(f"   חציון אורך: {text_lengths.median():.1f} תווים")

        # דוגמאות מהטקסט
        print(f"\n📋 דוגמאות מהטקסטים:")
        print("-" * 40)

        # הצגת דוגמאות מכל קטגוריה (עד 3 דוגמאות לקטגוריה)
        for category in category_counts.head(3).index:
            samples = df[df['קטגוריה'] == category]['כותרת'].head(2)
            print(f"\n🏷️  קטגוריה: '{category}'")
            for i, text in enumerate(samples, 1):
                text_preview = text[:100] + "..." if len(text) > 100 else text
                print(f"   דוגמה {i}: {text_preview}")

        print("\n" + "=" * 60)
        print("✅ שלב 1 הושלם בהצלחה!")
        print("📊 הנתונים מוכנים לעיבוד קדם")


        print('Data distribution:')
        print(len(df[df['split'] == 'train']))
        print(len(df[df['split'] == 'test']))

        return df


# =================================================================
# פונקציות עיבוד טקסט מתקדמות
# =================================================================
def clean_hebrew_text(text: str) -> str:
    """
    ניקוי מתקדם של טקסט עברי
    מסיר תווים מיותרים ומנרמל את הטקסט
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # המרה לאותיות קטנות (במידת הצורך)
    cleaned = text.strip()

    # הסרת נקודות בעברית (ניקוד)
    cleaned = PATTERNS['hebrew_vowels'].sub('', cleaned)

    # הסרת אותיות באנגלית
    cleaned = PATTERNS['english_letters'].sub(' ', cleaned)

    # הסרת מספרים
    cleaned = PATTERNS['numbers'].sub(' ', cleaned)

    # הסרת סימני פיסוק
    cleaned = PATTERNS['punctuation'].sub(' ', cleaned)

    # נרמול רווחים
    cleaned = PATTERNS['extra_spaces'].sub(' ', cleaned).strip()

    # נרמול Unicode לעברית
    cleaned = unicodedata.normalize('NFKC', cleaned)

    return cleaned

def tokenize_hebrew_text(text: str) -> list[str]:
    """
    טוקניזציה מתחכמת לטקסט עברי
    משתמש בספרייה המותאמת לעברית אם זמינה
    """
    import tokenize
    if not isinstance(text, str) or not text.strip():
        return []

    if tokenize is not None:  # אם הספרייה זמינה
        try:
            # השתמש בtokenizer המותאם לעברית
            tokens = [token for token in tokenize(text) if token.strip()]
            return tokens
        except Exception:
            pass  # נעבור לטוקניזציה בסיסית

    # טוקניזציה בסיסית - פיצול לפי רווחים
    tokens = text.split()

    # סינון מילים קצרות מדי (פחות מ-2 תווים)
    tokens = [token for token in tokens if len(token) >= 2]

    return tokens

def remove_stopwords(tokens: list[str]) -> list[str]:
    """
    הסרת מילות עצירה בעברית
    מסיר מילים נפוצות שלא תורמות לסיווג
    """
    return [token for token in tokens if token not in HEBREW_STOPWORDS]

def filter_meaningful_tokens(tokens: list[str], min_length: int = 2) -> list[str]:
    """
    סינון מתקדם של טוקנים
    מסיר מילים קצרות מדי ולא משמעותיות
    """
    filtered = []

    for token in tokens:
        # בדיקת אורך מינימלי
        if len(token) < min_length:
            continue

        # וידוא שהמילה מכילה אותיות עבריות
        if not re.search(r'[\u0590-\u05FF]', token):
            continue

        filtered.append(token)

    return filtered


# =================================================================
# פונקציה מרכזית לעיבוד טקסט
# =================================================================
def preprocess_hebrew_text(text: str,
                          remove_stopwords_flag: bool = True,
                          min_token_length: int = 2) -> str:
    """
    פונקציה מרכזית לעיבוד קדם של טקסט עברי - ללא הדפסות מפריעות

    Args:
        text: הטקסט המקורי
        remove_stopwords_flag: האם להסיר מילות עצירה
        min_token_length: אורך מינימלי למילים

    Returns:
        טקסט מעובד ומנוקה
    """

    # שלב 1: ניקוי הטקסט
    cleaned = clean_hebrew_text(text)

    if not cleaned:
        return ""

    # שלב 2: טוקניזציה
    tokens = tokenize_hebrew_text(cleaned)

    if not tokens:
        return ""

    # שלב 3: סינון מילים משמעותיות
    tokens = filter_meaningful_tokens(tokens, min_token_length)

    # שלב 4: הסרת מילות עצירה (אופציונלי)
    if remove_stopwords_flag:
        tokens = remove_stopwords(tokens)

    # החזרת הטקסט המעובד
    return ' '.join(tokens)
# =================================================================
# עיבוד הדאטה המלא
# =================================================================
# TODO: שיקבל את הכותרת ואת הכותרת המעובדת
def preprocess_full_dataset(df: pd.DataFrame) -> pd.DataFrame:
    print("\n🔄 מתחיל עיבוד טקסט עברי...")
    print("=" * 60)

    # בדיקה שהדאטה קיימת (מהשלב הקודם)
    if 'df' not in locals():
        print("❌ לא נמצא DataFrame. אנא הרץ קודם את השלב הראשון")
    else:
        # יצירת עותק לעבודה
        df_processed = df.copy()

        print(f"📊 מעבד {len(df_processed)} טקסטים...")

        # עיבוד הטקסטים עם מעקב התקדמות
        start_time = time.time()
        processed_texts = []

        for i, text in enumerate(df_processed['כותרת']):
            # עיבוד הטקסט
            processed_text = preprocess_hebrew_text(text)
            processed_texts.append(processed_text)

            # מעקב התקדמות
            if (i + 1) % 1000 == 0 or (i + 1) == len(df_processed):
                progress = ((i + 1) / len(df_processed)) * 100
                print(f"   📈 התקדמות: {progress:.1f}% ({i + 1}/{len(df_processed)})")

        # הוספת העמודה המעובדת
        df_processed['כותרת_מעובדת'] = processed_texts

        # ניקוי טקסטים ריקים
        empty_texts_before = df_processed['כותרת_מעובדת'].str.strip().eq('').sum()
        df_processed = df_processed[df_processed['כותרת_מעובדת'].str.strip() != '']

        processing_time = time.time() - start_time

        print(f"\n✅ עיבוד הושלם!")
        # print(f"⏱️  זמן עיבוד: {processing_time:.2f} שניות")
        print(f"🗑️  טקסטים ריקים שהוסרו: {empty_texts_before}")
        print(f"📊 טקסטים שנותרו: {len(df_processed)}")
        report_preprocessing_quality(df_processed, empty_texts_before, processing_time,df)
        return df_processed
# =================================================================
# דוח איכות העיבוד
# =================================================================
def report_preprocessing_quality(df_processed: pd.DataFrame,
                                 empty_texts_before: int,
                                 processing_time: float,
                                 df: pd.DataFrame) -> None:
    print(f"\n📈 דוח איכות העיבוד:")
    print("-" * 40)

    # השוואת אורכים לפני ואחרי
    original_lengths = df_processed['כותרת'].str.len()
    processed_lengths = df_processed['כותרת_מעובדת'].str.len()

    print(f"📏 אורך ממוצע לפני עיבוד: {original_lengths.mean():.1f} תווים")
    print(f"📏 אורך ממוצע אחרי עיבוד: {processed_lengths.mean():.1f} תווים")
    print(f"📉 הפחתה ממוצעת: {((original_lengths.mean() - processed_lengths.mean()) / original_lengths.mean() * 100):.1f}%")

    # ספירת מילים
    word_counts_processed = df_processed['כותרת_מעובדת'].str.split().str.len()
    print(f"💬 ממוצע מילים לטקסט מעובד: {word_counts_processed.mean():.1f}")

    # דוגמאות לפני ואחרי העיבוד
    print(f"\n📋 דוגמאות לפני ואחרי העיבוד:")
    print("-" * 50)

    for i in range(min(3, len(df_processed))):
        original = df_processed.iloc[i]['כותרת']
        processed = df_processed.iloc[i]['כותרת_מעובדת']

        print(f"\n🔹 דוגמה {i+1}:")
        print(f"   לפני: {original[:100]}{'...' if len(original) > 100 else ''}")
        print(f"   אחרי: {processed[:100]}{'...' if len(processed) > 100 else ''}")

        # ניתוח השיפור בדוגמה זו
        original_words = len(original.split())
        processed_words = len(processed.split()) if processed else 0
        reduction = ((original_words - processed_words) / original_words * 100) if original_words > 0 else 0
        print(f"   🎯 הפחתת מילים: {original_words} → {processed_words} ({reduction:.1f}% פחות)")

    # ניקוי זיכרון
    gc.collect()

    print(f"\n" + "=" * 60)
    print("✅ שלב 2 הושלם בהצלחה!")
    print("🎯 הטקסט מוכן ליצירת BOW מטריקס")

    # שמירת סטטיסטיקות לשלב הבא
    preprocessing_stats = {
        'original_count': len(df),
        'processed_count': len(df_processed),
        'removed_empty': empty_texts_before,
        'avg_words_per_text': word_counts_processed.mean(),
        'processing_time': processing_time
    }

    print(f"💾 סטטיסטיקות נשמרו למעקב")

    
def train_test_split(    df: pd.DataFrame,
                                    label_col: str,
                                    test_size: float = 0.2,
                                    random_state: int = 42,
                                    split_col: str = "split",
                                    rare_strategy: str = "merge",  # "merge" | "drop" | "error"
                                    rare_min_count: int = 2,
                                    rare_label: str = "__OTHER__",
                                ) -> pd.DataFrame:
    if label_col not in df.columns:
        raise ValueError(f"label_col '{label_col}' not in DataFrame")

    out = df.copy()
    out[split_col] = "unassigned"

    # Handle rare classes
    counts = out[label_col].value_counts(dropna=False)
    rare_classes = counts[counts < rare_min_count].index

    if len(rare_classes) > 0:
        if rare_strategy == "drop":
            keep_mask = ~out[label_col].isin(rare_classes)
            out = out.loc[keep_mask].copy()
        elif rare_strategy == "merge":
            out[label_col] = out[label_col].where(~out[label_col].isin(rare_classes), rare_label)
        elif rare_strategy == "error":
            raise ValueError(
                f"Classes with < {rare_min_count} samples: {list(map(str, rare_classes))}. "
                f"Choose rare_strategy='merge' or 'drop'."
            )
        else:
            raise ValueError("rare_strategy must be one of 'merge' | 'drop' | 'error'")

    # Recompute counts after rare handling
    counts = out[label_col].value_counts(dropna=False)
    n_min = counts.min()

    # Ensure test_size won't starve smallest class in either split
    # Need at least 1 sample in test AND train for the smallest class:
    # test_size >= 1/n_min and test_size <= 1 - 1/n_min
    '''
    Problematic since there are many classes with only a few samples
    
    lower = 1 / n_min
    upper = 1 - 1 / n_min
    if not (lower <= test_size <= upper):
        # Clip into feasible range
        adj_test_size = min(max(test_size, lower), upper)
    else:
        adj_test_size = test_size

    # Perform stratified split on labeled rows
    '''
    labeled_mask = out[label_col].notna()
    labeled_idx = out.index[labeled_mask]
    y = out.loc[labeled_idx, label_col]

    train_idx, test_idx = sk_train_test_split(
        labeled_idx,
        test_size=test_size,
        random_state=random_state,
        #stratify=y,
        shuffle=True
    )

    out.loc[train_idx, split_col] = "train"
    out.loc[test_idx,  split_col] = "test"
    return out

