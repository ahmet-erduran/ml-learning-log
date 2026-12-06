from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

X, y = load_breast_cancer(return_X_y=True)
X_trval, X_test, y_trval, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)  # test en başta ayrıldı

# --- 1) Tek bölme vs cross-validation ---
model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
skorlar = cross_val_score(model, X_trval, y_trval, cv=5)
print("5 fold skorları:", skorlar.round(3))
print(f"Ortalama: {skorlar.mean():.3f} ± {skorlar.std():.3f}")

# --- 2) Grid Search: K'yı CV ile seç ---
pipe = make_pipeline(StandardScaler(), KNeighborsClassifier())
grid = GridSearchCV(
    pipe,
    param_grid={"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 11, 21, 51]},
    cv=5,
)
grid.fit(X_trval, y_trval)

for k, ort, std in zip(
    grid.cv_results_["param_kneighborsclassifier__n_neighbors"],
    grid.cv_results_["mean_test_score"],
    grid.cv_results_["std_test_score"],
):
    print(f"K={k:<3} CV: {ort:.3f} ± {std:.3f}")

print("En iyi K:", grid.best_params_)
print("TEST skoru (bir kez):", round(grid.score(X_test, y_test), 3))
