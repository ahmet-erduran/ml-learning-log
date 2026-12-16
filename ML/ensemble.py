from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

X, y = load_breast_cancer(return_X_y=True)

modeller = {
    "Tek ağaç (sınırsız)": DecisionTreeClassifier(random_state=42),
    "Random Forest (300)": RandomForestClassifier(n_estimators=300, random_state=42),
    "Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
}

for isim, model in modeller.items():
    sonuc = cross_validate(model, X, y, cv=5, return_train_score=True)
    print(
        f"{isim:22s} train: {sonuc['train_score'].mean():.3f}   "
        f"CV: {sonuc['test_score'].mean():.3f} ± {sonuc['test_score'].std():.3f}"
    )

# Random Forest'ta ağaç sayısı arttıkça ne oluyor?
print("\n--- Ağaç sayısı ---")
for n in [1, 5, 20, 100, 300]:
    rf = RandomForestClassifier(n_estimators=n, random_state=42)
    s = cross_validate(rf, X, y, cv=5)["test_score"]
    print(f"n_estimators={n:<4} CV: {s.mean():.3f} ± {s.std():.3f}")
