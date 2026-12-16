import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score

# 1) Boy ve kilo: iki sütun ama neredeyse aynı bilgiyi taşıyor
rng = np.random.default_rng(0)
boy = rng.normal(175, 8, 300)
kilo = 0.9 * (boy - 175) + 72 + rng.normal(0, 3, 300)
X = np.column_stack([boy, kilo])
pca = PCA().fit(StandardScaler().fit_transform(X))
print("--- Boy & kilo ---")
print(
    "Her yeni eksenin taşıdığı bilgi (varyans) oranı:",
    pca.explained_variance_ratio_.round(3),
)

# 2) Rakam resimleri: 8x8 = 64 piksel = 64 sütun
Xd, yd = load_digits(return_X_y=True)
print("\n--- Rakamlar ---")
print("Veri boyutu:", Xd.shape)
pca_d = PCA().fit(Xd)
kumulatif = np.cumsum(pca_d.explained_variance_ratio_)
for k in [2, 5, 10, 20, 30, 64]:
    print(f"İlk {k:>2} bileşen bilginin %{kumulatif[k-1]*100:.1f}'ini taşıyor")

# 3) 64 sütun yerine birkaç bileşenle sınıflandırma
print("\n--- kNN: 64 piksel vs PCA ---")
print(
    "64 piksel        CV:",
    round(cross_val_score(KNeighborsClassifier(5), Xd, yd, cv=5).mean(), 3),
)
for k in [2, 10, 20]:
    m = make_pipeline(PCA(n_components=k), KNeighborsClassifier(5))
    print(
        f"PCA {k:>2} bileşen   CV:", round(cross_val_score(m, Xd, yd, cv=5).mean(), 3)
    )
