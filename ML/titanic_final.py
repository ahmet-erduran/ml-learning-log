import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

# ---------- Veri ----------
df = fetch_openml("titanic", version=1, as_frame=True).frame

# ---------- Feature engineering (satır bazlı, sızıntı yok) ----------
# 1) Unvan: "Soyad, Unvan. İsim" yapısından virgül ile nokta arasını al
df["unvan"] = df["name"].astype(str).str.extract(r",\s*([^\.]+)\.")[0]

# Nadir unvanları tek grupta topla
df["unvan"] = df["unvan"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
yaygin = ["Mr", "Mrs", "Miss", "Master"]
df["unvan"] = df["unvan"].where(df["unvan"].isin(yaygin), "Nadir")

# 2) Aile büyüklüğü
df["aile_boyu"] = df["sibsp"] + df["parch"] + 1

# 3) Aile grubu (LR'nin ters-U şeklini yakalayabilmesi için)
df["aile_grubu"] = pd.cut(
    df["aile_boyu"], bins=[0, 1, 4, 20], labels=["yalniz", "kucuk", "buyuk"]
).astype(str)

# ---------- İnceleme ----------
y_tum = df["survived"].astype(int)
print("Unvanlara göre kişi sayısı ve kurtulma oranı:")
print(
    df.assign(kurtuldu=y_tum)
    .groupby("unvan")["kurtuldu"]
    .agg(["count", "mean"])
    .round(2)
)

print("\nAile büyüklüğüne göre kurtulma oranı:")
print(
    df.assign(kurtuldu=y_tum)
    .groupby("aile_boyu")["kurtuldu"]
    .agg(["count", "mean"])
    .round(2)
)

# ---------- Özellik seçimi + test ayırma ----------
ozellikler = [
    "pclass",
    "sex",
    "age",
    "fare",
    "embarked",
    "unvan",
    "aile_boyu",
    "aile_grubu",
]
X = df[ozellikler]
y = y_tum

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("\nTrain:", X_train.shape, " Test:", X_test.shape)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

sayisal = ["pclass", "age", "fare", "aile_boyu"]
kategorik = ["sex", "embarked", "unvan", "aile_grubu"]

on_isleme = ColumnTransformer(
    [
        (
            "sayi",
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
            sayisal,
        ),
        (
            "kat",
            make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(handle_unknown="ignore"),
            ),
            kategorik,
        ),
    ]
)

# Hızlı kontrol: Yeni özellikler işe yaradı mı?
eski = ["pclass", "sex", "age", "fare", "embarked"]
lr_eski = make_pipeline(
    ColumnTransformer(
        [
            (
                "sayi",
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                ["pclass", "age", "fare"],
            ),
            (
                "kat",
                make_pipeline(
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                ["sex", "embarked"],
            ),
        ]
    ),
    LogisticRegression(max_iter=1000),
)
lr_yeni = make_pipeline(on_isleme, LogisticRegression(max_iter=1000))

s_eski = cross_val_score(lr_eski, X_train[eski], y_train, cv=5)
s_yeni = cross_val_score(lr_yeni, X_train, y_train, cv=5)
print(f"\nLR - eski özellikler: {s_eski.mean():.3f} ± {s_eski.std():.3f}")
print(f"LR - yeni özellikler: {s_yeni.mean():.3f} ± {s_yeni.std():.3f}")


print("Fold fold fark:", (s_yeni - s_eski).round(3))

from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

modeller = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "kNN (K=7)": KNeighborsClassifier(n_neighbors=7),
    "SVM (rbf)": SVC(),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
    "Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
}

print("\n--- MODEL KARŞILAŞTIRMASI (5-fold CV) ---")
for isim, model in modeller.items():
    pipe = make_pipeline(on_isleme, model)
    s = cross_validate(pipe, X_train, y_train, cv=5, return_train_score=True)
    tr, cv, sd = s["train_score"].mean(), s["test_score"].mean(), s["test_score"].std()
    print(
        f"{isim:20s} train: {tr:.3f}   CV: {cv:.3f} ± {sd:.3f}   makas: {tr - cv:.3f}"
    )


from sklearn.model_selection import GridSearchCV

print("\n--- GRID SEARCH ---")

# 1) SVM: C (marj ne kadar katı) ve gamma (sınır ne kadar kıvrımlı)
svm_grid = GridSearchCV(
    make_pipeline(on_isleme, SVC()),
    param_grid={
        "svc__C": [0.1, 0.5, 1, 3, 10],
        "svc__gamma": ["scale", 0.01, 0.05, 0.1],
    },
    cv=5,
    n_jobs=-1,
    return_train_score=True,
)
svm_grid.fit(X_train, y_train)

i = svm_grid.best_index_
print("SVM en iyi ayar:", svm_grid.best_params_)
print(
    f"   train: {svm_grid.cv_results_['mean_train_score'][i]:.3f}   "
    f"CV: {svm_grid.best_score_:.3f} ± {svm_grid.cv_results_['std_test_score'][i]:.3f}"
)

# 2) Gradient Boosting: ezberi frenleyen ayarlar
gb_grid = GridSearchCV(
    make_pipeline(on_isleme, HistGradientBoostingClassifier(random_state=42)),
    param_grid={
        "histgradientboostingclassifier__max_depth": [1, 2, 3, 5],
        "histgradientboostingclassifier__learning_rate": [0.03, 0.1],
        "histgradientboostingclassifier__min_samples_leaf": [10, 30, 60],
        "histgradientboostingclassifier__max_iter": [50, 100, 200, 300],
    },
    cv=5,
    n_jobs=-1,
    return_train_score=True,
)
gb_grid.fit(X_train, y_train)

i = gb_grid.best_index_
print("GB en iyi ayar:", gb_grid.best_params_)
print(
    f"   train: {gb_grid.cv_results_['mean_train_score'][i]:.3f}   "
    f"CV: {gb_grid.best_score_:.3f} ± {gb_grid.cv_results_['std_test_score'][i]:.3f}"
)

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

print("\n--- FİNAL TEST (bir kez) ---")

# GridSearchCV en iyi ayarla modeli tüm train'de zaten yeniden eğitti
final_model = gb_grid.best_estimator_
tahmin = final_model.predict(X_test)

print("Final model: Gradient Boosting (ayarlı)")
print("TEST doğruluğu:", round(accuracy_score(y_test, tahmin), 3))
print(confusion_matrix(y_test, tahmin))
print(classification_report(y_test, tahmin, target_names=["öldü", "kurtuldu"]))

# Referans: Logistic Regression (karar zaten verildi, sadece kıyas için)
lr_yeni.fit(X_train, y_train)
print("Referans LR test doğruluğu:", round(lr_yeni.score(X_test, y_test), 3))
print("İlk proje test doğruluğu:   0.813")
