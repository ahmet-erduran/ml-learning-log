import numpy as np
from sklearn.datasets import make_circles, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score

# 1) Sigmoid: her sayıyı 0-1 arasına sıkıştırır
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

print("--- Sigmoid ---")
for z in [-4, -2, -1.5, 0, 0.5, 1, 2, 3, 4]:
    print(f"z = {z:>4}  →  olasılık = {sigmoid(z):.3f}")

# 2) Daire şeklindeki veri: düz çizgi yetiyor mu?
X, y = make_circles(n_samples=400, noise=0.1, factor=0.4, random_state=0)
duz = make_pipeline(StandardScaler(), LogisticRegression())
egri = make_pipeline(PolynomialFeatures(2), StandardScaler(), LogisticRegression())
print("\n--- Daire verisi (baz çizgi 0.50) ---")
print("Düz LR       CV doğruluk:", round(cross_val_score(duz, X, y, cv=5).mean(), 3))
print("LR + x², y²  CV doğruluk:", round(cross_val_score(egri, X, y, cv=5).mean(), 3))

# 3) Softmax: 3 sınıflı problem
def softmax(puanlar):
    e = np.exp(puanlar)
    return e / e.sum()

print("\n--- Softmax (elle) ---")
p = softmax(np.array([2.0, 1.0, 0.0]))
print("Puanlar [2, 1, 0] → olasılıklar:", p.round(3), " toplam:", p.sum().round(3))

# Gerçek veri: iris çiçeği, 3 tür
Xi, yi = load_iris(return_X_y=True)
iris = make_pipeline(StandardScaler(), LogisticRegression()).fit(Xi, yi)
print("\nİlk çiçek için 3 türün olasılıkları:", iris.predict_proba(Xi[:1]).round(3))
print("Toplamı:", iris.predict_proba(Xi[:1]).sum().round(3))