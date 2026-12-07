# Завантажує РЕАЛЬНИЙ датасет (Hugging Face) і зберігає ai_vs_human_real.csv (text,label) для ноутбука.
# pip install datasets pandas ; потім: python get_real_dataset.py
import pandas as pd
from datasets import load_dataset
ds = load_dataset("inokusan/human_ai_text_classification")
df = pd.concat([ds[k].to_pandas() for k in ds.keys()], ignore_index=True)       # колонки: text, label (0 = Human, 1 = AI)
df = df.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), 12000), random_state=42))
df.to_csv("ai_vs_human_real.csv", index=False); print(df.label.value_counts(), df.shape)
