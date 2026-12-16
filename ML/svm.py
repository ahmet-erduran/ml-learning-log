from sklearn.datasets import make_blobs, make_circles, make_moons
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, cross_validate

# 1) C: yol ne kadar katı? Kaç nokta destek vektörü?
X, y = make_blobs(
    n_samples=200, centers=[[-1.5, -1], [1.5, 1]], cluster_std=1.2, random_state=1
)
print("--- C ve destek vektörleri (200 nokta) ---")
for c in [0.01, 0.1, 1, 10, 100]:
    m = SVC(kernel="linear", C=c).fit(X, y)
    cv = cross_val_score(SVC(kernel="linear", C=c), X, y, cv=5).mean()
    print(f"C={c:<5} destek vektörü sayısı: {len(m.support_):<4} CV: {cv:.3f}")

# 2) Kernel: daire verisi
Xc, yc = make_circles(n_samples=400, noise=0.1, factor=0.4, random_state=0)
print("\n--- Daire verisi (baz çizgi 0.50) ---")
for k in ["linear", "rbf"]:
    print(
        f"kernel={k:<7} CV: {cross_val_score(SVC(kernel=k), Xc, yc, cv=5).mean():.3f}"
    )

# 3) gamma: sınır ne kadar kıvrımlı?
Xm, ym = make_moons(n_samples=400, noise=0.3, random_state=0)
print("\n--- gamma (hilal verisi) ---")
for g in [0.01, 0.1, 1, 10, 100]:
    s = cross_validate(
        make_pipeline(StandardScaler(), SVC(kernel="rbf", gamma=g)),
        Xm,
        ym,
        cv=5,
        return_train_score=True,
    )
    print(
        f"gamma={g:<5} train: {s['train_score'].mean():.3f}   CV: {s['test_score'].mean():.3f}"
    )
