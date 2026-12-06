import numpy as np
from sklearn.datasets import make_blobs, make_moons
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

# Etiketsiz veri: 3 grup var ama modele SÖYLEMİYORUZ
X, gercek = make_blobs(
    n_samples=300, centers=[[-4, -2], [0, 4], [4, -1]], cluster_std=1.3, random_state=7
)

# 1) K-Means'i elle yaz
rng = np.random.default_rng(3)
merkez = X[rng.choice(len(X), 3, replace=False)]  # rastgele 3 nokta merkez olsun
print("--- Elle K-Means (K=3) ---")
for adim in range(1, 8):
    uzaklik = ((X[:, None, :] - merkez[None, :, :]) ** 2).sum(
        axis=2
    )  # her nokta-merkez uzaklığı²
    kume = uzaklik.argmin(axis=1)  # en yakın merkeze ata
    inertia = uzaklik.min(axis=1).sum()  # toplam uzaklık² (loss)
    yeni = np.array(
        [X[kume == k].mean(axis=0) for k in range(3)]
    )  # merkezi ortalamaya taşı
    print(
        f"adım {adim}: inertia = {inertia:8.1f}   merkezler = {np.round(yeni, 1).tolist()}"
    )
    if np.allclose(yeni, merkez):
        print("Merkezler artık oynamıyor → bitti")
        break
    merkez = yeni

# 2) K'yı nasıl seçeriz? Dirsek ve silhouette
print("\n--- K seçimi ---")
for k in range(1, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
    sil = silhouette_score(X, km.labels_) if k > 1 else float("nan")
    print(f"K={k}  inertia: {km.inertia_:8.1f}   silhouette: {sil:.3f}")

# 3) Yuvarlak olmayan kümeler: hilal verisi
Xm, ym = make_moons(n_samples=300, noise=0.06, random_state=0)
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(Xm)
print("\n--- Hilal verisi ---")
print(
    "Kümeler gerçek gruplarla ne kadar örtüşüyor (1 = mükemmel, 0 = rastgele):",
    round(adjusted_rand_score(ym, km.labels_), 3),
)
