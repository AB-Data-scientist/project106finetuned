import pandas as pd

#
def generate_labels_from_dataset(file_name="Consolidated_file.xlsx",
                                 target_column="קטגוריה",
                                 label_column="label") -> pd.DataFrame:
    # ===============================================
    # 1. קריאת הקובץ
    # ===============================================
    print("📂 קורא את קובץ ה-Excel...")

    # קריאת הקובץ עם pandas (תומך ב-xlsx)
    df = pd.read_excel(file_name)

    print(f"✅ הקובץ נקרא בהצלחה!")
    print(f"📊 מספר שורות: {len(df)}")
    print(f"📊 מספר עמודות: {len(df.columns)}\n")

    # ===============================================
    # 2. הצגת מבנה הנתונים הראשוני
    # ===============================================
    print("=" * 60)
    print("🔍 מבנה הנתונים:")
    print("=" * 60)
    print(f"שמות עמודות: {list(df.columns)}\n")
    print("5 שורות ראשונות:")
    print(df.head())
    print("\n")

    # ===============================================
    # 3. זיהוי העמודה הרלוונטית
    # ===============================================
    print("=" * 60)
    print("🎯 מחפש את העמודה הרלוונטית...")
    print("=" * 60)

    # בדיקה אם העמודה קיימת בקובץ
    if target_column in df.columns:
        print(f"✅ נמצא: '{target_column}'")
    else:
        print(f"❌ לא נמצא: '{target_column}'")
        return df  # אם העמודה לא נמצאה, לא ממשיכים

    # ===============================================
    # 4. קבלת ערכים ייחודיים בעמודה 'קטגוריה'
    # ===============================================
    print("=" * 60)
    print("🔍 בודק את הערכים הייחודיים בעמודה 'קטגוריה'...")
    print("=" * 60)

    # קבלת הערכים הייחודיים בעמודת היעד, ללא ערכים ריקים וללא "none"
    unique_df = df[[target_column]].dropna()
    unique_df = unique_df[unique_df[target_column].str.lower() != "none"]
    unique_df = unique_df.drop_duplicates().reset_index(drop=True)
    unique_values = unique_df[target_column]

    # יצירת עמודת label לכל ערך ייחודי
    unique_df[label_column] = range(len(unique_df))

    # ===============================================
    # 5. הצגת דוגמאות עם הלייבלים החדשים
    # ===============================================
    print("=" * 60)
    print("📝 דוגמאות לנתונים עם הלייבלים:")
    print("=" * 60)

    print(unique_df.head(10))
    print("\n")

    # ===============================================
    # 6. שמירת הקובץ המעודכן עם שתי עמודות בלבד
    # ===============================================
    print("=" * 60)
    print("💾 שומר את הקובץ המעודכן...")
    print("=" * 60)

    # שמירה של הקובץ רק עם עמודות 'קטגוריה' ו-'label'
    output_df = unique_df[[target_column, label_column]]  # נשמור רק את העמודות האלו

    # יצירת שם קובץ חדש
    output_file = file_name.replace('.xlsx', '_unique_with_labels_from_dataset.xlsx')

    # שמירת הקובץ
    output_df.to_excel(output_file, index=False, engine='openpyxl')

    print(f"✅ הקובץ נשמר בהצלחה!")
    print(f"📁 שם הקובץ החדש: {output_file}\n")

    # ===============================================
    # 7. סיכום סופי
    # ===============================================
    print("=" * 60)
    print("🎉 סיכום:")
    print("=" * 60)
    print(f"✓ נוספה עמודת {label_column} עם {len(unique_df)} לייבלים")
    print(f"העמודות שנשמרו: {list(output_df.columns)}")
    print(f"✓ הקובץ המקורי נשמר בנפרד")
    print(f"✓ הקובץ החדש: {output_file}")
    print(f"✓ עמודה שסומנה: {target_column}")
    print("\n🚀 המערכת מוכנה לשלב הבא - אימון מודל הסיווג!")
    print("=" * 60)
    
    return output_df

def add_numeric_labels_to_dataset(file_name = "Consolidated_file.xlsx",
                                labels_file = "Consolidated_file_unique_with_labels_from_dataset.xlsx",
                                target_column="קטגוריה",
                                label_column="label") -> pd.DataFrame:
    print("📂 קורא את קובץ ה-Excel לעדכון הלייבלים...")

    # קריאת קובץ הנתונים עם pandas (תומך ב-xlsx) עמודות "קטגוריה" ו "כותרת"
    df = pd.read_excel(file_name)
    columns_to_load = [target_column, "כותרת", "תת קטגוריה", "קטגוריה שלישית"]
    df = df[columns_to_load]
    print(f"✅ הקובץ נקרא בהצלחה!")
    print(f"📊 מספר שורות: {len(df)}")
    print(f"📊 מספר עמודות: {len(df.columns)}\n")

    # קריאת קובץ הלייבלים כ-DataFrame
    df_labels = pd.read_excel(labels_file)
    print(f"✅ קובץ הלייבלים נקרא בהצלחה!")
    print(f"📊 מספר שורות בלייבלים: {len(df_labels)}")
    print(f"📊 מספר עמודות בלייבלים: {len(df_labels.columns)}\n")

    print("=" * 60)
    print("🔍 מצרף את הלייבלים למערכת...")
    print("=" * 60)

    # מיזוג הנתונים עם טבלת הלייבלים על בסיס עמודת היעד
    df_merged = pd.merge(df, df_labels, how='left', left_on=target_column, right_on=target_column)

    print(f"✅ הלייבלים צורפו בהצלחה!")
    print(f"📊 מספר שורות לאחר המיזוג: {len(df_merged)}")
    print(f"📊 מספר עמודות לאחר המיזוג: {len(df_merged.columns)}\n")

    print("=" * 60)
    print("📝 דוגמאות לנתונים לאחר הוספת הלייבלים:")
    print("=" * 60)

    print(df_merged.head(10))
    print("\n")

    return df_merged
