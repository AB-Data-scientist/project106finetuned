import pandas as pd

# טעינת הקובץ
df = pd.read_excel("test_with_embeddings.xlsx")

# הצגת שמות העמודות
# print(df.columns)
# print(df['קטגוריה'][0])
# result = df.loc[df["label"] == 26, "קטגוריה"]
# print(result.unique())

# label_to_category = (
#     df.groupby("label")["קטגוריה"]
#     .unique()
# )

# print(label_to_category)



# טעינת הקובץ
df = pd.read_excel("train.xlsx")

# בחירת העמודות הרצויות + הסרת כפילויות
unique_df = df[
    ["קטגוריה", "תת קטגוריה", "קטגוריה שלישית", "label"]
].drop_duplicates()

# שמירה לקובץ אקסל חדש
unique_df.to_excel("unique_categories_labels.xlsx", index=False)

print("הקובץ unique_categories_labels.xlsx נוצר בהצלחה")
