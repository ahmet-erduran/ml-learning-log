import numpy as np
from scipy.stats import binom
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import mean_squared_error

# 1) Kalabalığın bilgeliği: her "uzman" %60 doğru, oylama yapıyorlar
print("--- Oylama (her uzman %60 doğru) ---")
for n in [1, 11, 101, 1001]:
    cogunluk_dogru = 1 - binom.cdf(
        n // 2, n, 0.6
    )  # yarıdan fazlasının doğru olma ihtimali
    print(f"{n:>5} bağımsız uzman → çoğunluk doğru: %{cogunluk_dogru*100:.1f}")

# 2) Bootstrap: iadeli seçimle her ağaç verinin ne kadarını görüyor?
rng = np.random.default_rng(0)
secilen = rng.integers(0, 1000, 1000)  # 1000 satırdan iadeli 1000 seçim
print(
    f"\n--- Bootstrap ---\nFarklı satır oranı: %{len(np.unique(secilen)) / 10:.1f}  (geri kalanı hiç görülmedi)"
)

# 3) Tek ağaç vs orman + OOB
X, y = make_moons(n_samples=400, noise=0.3, random_state=0)
print("\n--- Tek ağaç vs orman (hilal verisi) ---")
print(
    "Tek ağaç (sınırsız) CV:",
    round(
        cross_val_score(DecisionTreeClassifier(random_state=0), X, y, cv=5).mean(), 3
    ),
)
rf = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=0)
print("Random Forest       CV:", round(cross_val_score(rf, X, y, cv=5).mean(), 3))
rf.fit(X, y)
print(
    "Random Forest      OOB:",
    round(rf.oob_score_, 3),
    " (CV yapmadan, görülmeyen satırlarla ölçüm)",
)

# 4) Boosting adım adım: her ağaç öncekilerin hatasını düzeltiyor
Xr = rng.uniform(-3, 3, 200).reshape(-1, 1)
yr = np.sin(Xr).ravel() + rng.normal(0, 0.3, 200)
Xtr, Xte, ytr, yte = train_test_split(Xr, yr, test_size=0.3, random_state=0)
print("\n--- Boosting: ağaç sayısı arttıkça (MSE, küçük = iyi) ---")
for lr in [0.1, 1.0]:
    gb = GradientBoostingRegressor(
        n_estimators=500, learning_rate=lr, max_depth=2, random_state=0
    ).fit(Xtr, ytr)
    tr = [mean_squared_error(ytr, p) for p in gb.staged_predict(Xtr)]
    te = [mean_squared_error(yte, p) for p in gb.staged_predict(Xte)]
    print(f"learning_rate={lr}")
    for n in [1, 5, 20, 100, 500]:
        print(f"   {n:>3} ağaç → train: {tr[n-1]:.3f}   test: {te[n-1]:.3f}")
    print(f"   En iyi test {int(np.argmin(te)) + 1}. ağaçta: {min(te):.3f}")
