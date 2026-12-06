import pandas as pd
from sklearn.datasets import fetch_openml

titanic = fetch_openml("titanic", version=1, as_frame=True)
df = titanic.frame

# print(df.shape)  # kaç satır, kaç sütun
# print(df.head())  # ilk 5 satır
# print(df.isna().sum())  # her sütunda kaç eksik
# print(df["survived"].value_counts())  # kaç kişi kurtuldu / kurtulamadı

from sklearn.model_selection import train_test_split

# Kullanacağımız sütunlar
ozellikler = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]

X = df[ozellikler]
y = df["survived"].astype(int)  # "0"/"1" yazı olarak geliyor, sayıya çeviriyoruz

# Önce test (%20), sonra kalanı train/validation (%75/%25) → 60/20/20
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

print("Train:", X_train.shape, " Val:", X_val.shape, " Test:", X_test.shape)
print(
    "Kurtulma oranı → train:",
    round(y_train.mean(), 3),
    " val:",
    round(y_val.mean(), 3),
    " test:",
    round(y_test.mean(), 3),
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

sayisal = ["pclass", "age", "sibsp", "parch", "fare"]
kategorik = ["sex", "embarked"]

sayisal_islem = make_pipeline(
    SimpleImputer(strategy="median"), StandardScaler()  # Adım 2: eksik doldur
)  # Adım 4: ölçekle

kategorik_islem = make_pipeline(
    SimpleImputer(strategy="most_frequent"),  # Adım 2: eksik doldur
    OneHotEncoder(handle_unknown="ignore"),
)  # Adım 3: encode et

on_isleme = ColumnTransformer(
    [
        ("sayi", sayisal_islem, sayisal),
        ("kat", kategorik_islem, kategorik),
    ]
)

# Kontrol amaçlı: sadece train'den öğren, train'e uygula
# X_train_hazir = on_isleme.fit_transform(X_train)

# print("Hazır veri boyutu:", X_train_hazir.shape)
# print("Yeni sütunlar:", on_isleme.get_feature_names_out())
# print("İlk satır:", X_train_hazir[0].round(2))
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

model = make_pipeline(on_isleme, LogisticRegression())

model.fit(X_train, y_train)  # sadece train'den öğren

val_tahmin = model.predict(X_val)  # validation'da dene

print("Validation doğruluğu:", round(accuracy_score(y_val, val_tahmin), 3))
print("Baz çizgi (herkese 'öldü' demek):", round(1 - y_val.mean(), 3))
print(confusion_matrix(y_val, val_tahmin))
print(classification_report(y_val, val_tahmin))

print("\n--- C denemesi ---")
for c in [0.001, 0.01, 0.1, 1, 10, 100]:
    m = make_pipeline(on_isleme, LogisticRegression(C=c))
    m.fit(X_train, y_train)
    print(
        f"C={c:<6}  train: {m.score(X_train, y_train):.3f}   val: {m.score(X_val, y_val):.3f}"
    )
print("\n--- FİNAL ---")
X_tam = pd.concat([X_train, X_val])
y_tam = pd.concat([y_train, y_val])

final = make_pipeline(on_isleme, LogisticRegression(C=0.1))
final.fit(X_tam, y_tam)

test_tahmin = final.predict(X_test)
print("TEST doğruluğu:", round(accuracy_score(y_test, test_tahmin), 3))
print(confusion_matrix(y_test, test_tahmin))

# Model neyi önemli buldu?
isimler = final[0].get_feature_names_out()
katsayilar = final[-1].coef_[0]
for isim, w in sorted(zip(isimler, katsayilar), key=lambda t: t[1]):
    print(f"{isim:20s} {w:+.2f}")


from sklearn.tree import DecisionTreeClassifier, export_text

print("\n--- KARAR AĞACI ---")
for d in [1, 2, 3, 5, 10, None]:
    agac = make_pipeline(
        on_isleme, DecisionTreeClassifier(max_depth=d, random_state=42)
    )
    agac.fit(X_train, y_train)
    print(
        f"max_depth={str(d):<5} train: {agac.score(X_train, y_train):.3f}  val: {agac.score(X_val, y_val):.3f}"
    )

# Derinliği 2 olan ağacın sorularını yazdır
kucuk = make_pipeline(on_isleme, DecisionTreeClassifier(max_depth=2, random_state=42))
kucuk.fit(X_train, y_train)
print(export_text(kucuk[-1], feature_names=list(kucuk[0].get_feature_names_out())))

from sklearn.neighbors import KNeighborsClassifier

print("\n--- kNN ---")
for k in [1, 3, 5, 11, 21, 51, 201]:
    knn = make_pipeline(on_isleme, KNeighborsClassifier(n_neighbors=k))
    knn.fit(X_train, y_train)
    print(
        f"K={k:<4} train: {knn.score(X_train, y_train):.3f}  val: {knn.score(X_val, y_val):.3f}"
    )
from sklearn.svm import SVC

print("\n--- SVM ---")
for kernel in ["linear", "rbf"]:
    for c in [0.1, 1, 10, 100]:
        svm = make_pipeline(on_isleme, SVC(kernel=kernel, C=c))
        svm.fit(X_train, y_train)
        print(
            f"{kernel:<6} C={c:<5} train: {svm.score(X_train, y_train):.3f}  val: {svm.score(X_val, y_val):.3f}"
        )
import numpy as np
from sklearn.metrics import log_loss

print("\n--- LOSS ---")
for p in [0.99, 0.9, 0.5, 0.1, 0.01]:
    print(f"Gerçek=1, tahmin={p:<5} → log loss: {-np.log(p):.2f}   MSE: {(1-p)**2:.2f}")

# Titanic modelimizin validation log loss'u
lr = make_pipeline(on_isleme, LogisticRegression(C=0.1)).fit(X_train, y_train)
olasiliklar = lr.predict_proba(X_val)
print("LR validation log loss:", round(log_loss(y_val, olasiliklar), 3))
