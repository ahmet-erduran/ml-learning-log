import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_validate, KFold

# 1) Elle hesabı doğrula
x = np.array([1, 2, 3, 4]).reshape(-1, 1)
y = np.array([2, 4, 5, 7])
lr = LinearRegression().fit(x, y)
print("w:", lr.coef_[0], "  b:", lr.intercept_)
print("Tahminler:", lr.predict(x))
print("R²:", round(lr.score(x, y), 3))

# 2) Eğri veri (sinüs + gürültü): polinom derecesi
rng = np.random.default_rng(0)
X = rng.uniform(-3, 3, 60).reshape(-1, 1)
y = np.sin(X).ravel() + rng.normal(0, 0.2, 60)
cv = KFold(5, shuffle=True, random_state=42)

print("\n--- Polinom derecesi ---")
for d in [1, 3, 5, 9, 15]:
    m = make_pipeline(
        PolynomialFeatures(d, include_bias=False), StandardScaler(), LinearRegression()
    )
    s = cross_validate(m, X, y, cv=cv, scoring="r2", return_train_score=True)
    print(
        f"derece={d:<3} train R²: {s['train_score'].mean():.3f}   CV R²: {s['test_score'].mean():.3f}"
    )

# 3) Derece 15 + Ridge: fren ile kurtarılabilir mi?
print("\n--- Derece 15 + Ridge ---")
for a in [0.0001, 0.01, 0.1, 1, 10, 100]:
    m = make_pipeline(
        PolynomialFeatures(15, include_bias=False), StandardScaler(), Ridge(alpha=a)
    )
    s = cross_validate(m, X, y, cv=cv, scoring="r2", return_train_score=True)
    print(
        f"alpha={a:<7} train R²: {s['train_score'].mean():.3f}   CV R²: {s['test_score'].mean():.3f}"
    )

# 4) Lasso: kaç katsayıyı sıfırlıyor?
print("\n--- Derece 15 + Lasso ---")
for a in [0.001, 0.01, 0.1]:
    m = make_pipeline(
        PolynomialFeatures(15, include_bias=False),
        StandardScaler(),
        Lasso(alpha=a, max_iter=100000),
    )
    m.fit(X, y)
    w = m[-1].coef_
    print(f"alpha={a:<6} sıfır olan katsayı: {(np.abs(w) < 1e-8).sum()} / {len(w)}")
