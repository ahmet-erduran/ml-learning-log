import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

# ---------- 2.1: Veri setini oluştur ----------
rng = np.random.default_rng(42)
n = 200

df = pd.DataFrame(
    {
        "yas": rng.integers(18, 70, n).astype(float),
        "gelir": rng.normal(30000, 8000, n).round(),
        "sehir": rng.choice(["Ankara", "İstanbul", "İzmir"], n),
        "deneyim": rng.integers(0, 30, n).astype(float),
    }
)
df["kredi_onay"] = (df["gelir"] + df["deneyim"] * 500 > 35000).astype(int)

# Yapay eksik değerler
df.loc[rng.choice(n, 20, replace=False), "yas"] = np.nan
df.loc[rng.choice(n, 40, replace=False), "gelir"] = np.nan
df.loc[rng.choice(n, 10, replace=False), "sehir"] = np.nan
df.loc[rng.choice(n, 150, replace=False), "deneyim"] = np.nan

print("Eksik sayıları:\n", df.isna().sum(), "\n")

# ---------- 2.4: Böl + doldur ----------
X = df.drop(columns=["kredi_onay", "deneyim"])
y = df["kredi_onay"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

num_cols = ["yas", "gelir"]
cat_cols = ["sehir"]

num_imputer = SimpleImputer(strategy="median", add_indicator=True)
cat_imputer = SimpleImputer(strategy="most_frequent")

X_train_num = num_imputer.fit_transform(X_train[num_cols])
X_test_num = num_imputer.transform(X_test[num_cols])

X_train_cat = cat_imputer.fit_transform(X_train[cat_cols])
X_test_cat = cat_imputer.transform(X_test[cat_cols])

print("Öğrenilen medyanlar:", num_imputer.statistics_)
print("Öğrenilen mod:", cat_imputer.statistics_)
print(X_train_num[:5])
