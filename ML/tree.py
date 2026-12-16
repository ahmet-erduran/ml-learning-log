import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.datasets import make_moons
from sklearn.model_selection import cross_validate

# 1) Elle hesapladığımız 10 yolcu
df = pd.DataFrame(
    {
        "kadin": [1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
        "sinif": [1, 1, 3, 3, 1, 1, 1, 3, 3, 3],
        "kurtuldu": [1, 1, 1, 0, 1, 0, 0, 0, 0, 0],
    }
)


def gini(grup):
    p = grup.mean()  # kurtulma oranı
    return 1 - (p**2 + (1 - p) ** 2)


def bolme_gini(sutun):
    toplam = 0
    for deger, grup in df.groupby(sutun)["kurtuldu"]:
        agirlik = len(grup) / len(df)
        print(
            f"   {sutun}={deger}: {len(grup)} kişi, kurtulma {grup.mean():.2f}, Gini {gini(grup):.3f}"
        )
        toplam += agirlik * gini(grup)
    return toplam


print("Başlangıç Gini:", round(gini(df["kurtuldu"]), 3))
for s in ["kadin", "sinif"]:
    print(f"\n'{s}' ile bölünce:")
    g = bolme_gini(s)
    print(f"   Ağırlıklı Gini: {g:.3f}   Kazanç: {gini(df['kurtuldu']) - g:.3f}")

# 2) scikit-learn da aynı soruyu mu seçiyor?
agac = DecisionTreeClassifier(random_state=0).fit(
    df[["kadin", "sinif"]], df["kurtuldu"]
)
print("\n--- scikit-learn'ün ağacı ---")
print(export_text(agac, feature_names=["kadin", "sinif"]))

# 3) Derinlik ve ezber (resimdeki hilal verisi)
X, y = make_moons(n_samples=400, noise=0.3, random_state=0)
print("--- Derinlik ---")
for d in [1, 3, 5, 10, None]:
    s = cross_validate(
        DecisionTreeClassifier(max_depth=d, random_state=0),
        X,
        y,
        cv=5,
        return_train_score=True,
    )
    print(
        f"max_depth={str(d):<5} train: {s['train_score'].mean():.3f}   CV: {s['test_score'].mean():.3f}"
    )
