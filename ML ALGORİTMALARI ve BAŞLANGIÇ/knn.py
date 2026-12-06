import numpy as np
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, cross_validate

# 1) Mesafe elle: iki yolcu
a = np.array([25, 30000])  # yaş, gelir
b = np.array([50, 32000])
print("Yaş farkı:", 50 - 25, "  Gelir farkı:", 32000 - 30000)
print("Öklid mesafesi:", round(np.sqrt(((a - b) ** 2).sum()), 1))

# 2) K'nın etkisi
X, y = make_moons(n_samples=400, noise=0.3, random_state=0)
print("\n--- K ---")
for k in [1, 5, 15, 51, 201]:
    s = cross_validate(
        KNeighborsClassifier(n_neighbors=k), X, y, cv=5, return_train_score=True
    )
    print(
        f"K={k:<4} train: {s['train_score'].mean():.3f}   CV: {s['test_score'].mean():.3f}"
    )

# 3) Ölçekleme: ikinci sütunu 1000 ile çarp (gelir gibi büyük sayılar)
X_bozuk = X.copy()
X_bozuk[:, 1] = X_bozuk[:, 1] * 1000
olceksiz = KNeighborsClassifier(n_neighbors=15)
olcekli = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15))
print("\n--- Ölçekleme (ikinci sütun x1000) ---")
print("Ölçeklemesiz:", round(cross_val_score(olceksiz, X_bozuk, y, cv=5).mean(), 3))
print("Ölçeklemeli :", round(cross_val_score(olcekli, X_bozuk, y, cv=5).mean(), 3))

# 4) Boyutluluk laneti: işe yaramaz rastgele sütunlar ekle
rng = np.random.default_rng(0)
print("\n--- Gürültü sütunları ---")
for n in [0, 5, 20, 100]:
    Xg = np.hstack([X, rng.normal(size=(len(X), n))])
    s = cross_val_score(
        make_pipeline(StandardScaler(), KNeighborsClassifier(15)), Xg, y, cv=5
    ).mean()
    print(f"+{n:<3} gürültü sütunu → CV: {s:.3f}")
