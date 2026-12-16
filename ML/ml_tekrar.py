"""
KLASİK ML TEKRAR DOSYASI
Bir gün unutursan baştan sona çalıştır, çıktıyı ve yorumları oku.
Bölümler:
  0) Veri, bölme, baz çizgi
  1) Ön işleme + Pipeline (sızıntısız)
  2) Regresyon: Linear, polinom, Ridge, Lasso
  3) Sınıflandırma: 7 modeli aynı veride CV ile yarıştır
  4) Grid Search ile hiperparametre ayarı
  5) Final test: bir kez, confusion matrix, precision/recall
  6) Unsupervised: K-Means ve PCA
Kullanılan veriler scikit-learn'ün içinde, internet gerekmez.
"""

import numpy as np
import warnings

warnings.filterwarnings("ignore")

from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits
from sklearn.model_selection import (
    train_test_split,
    cross_validate,
    GridSearchCV,
    KFold,
)
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


def baslik(metin):
    print("\n" + "=" * 70 + f"\n{metin}\n" + "=" * 70)


# =====================================================================
# 0) VERİ, BÖLME, BAZ ÇİZGİ
# =====================================================================
# Göğüs kanseri verisi: 569 hasta, 30 sayısal ölçüm. Hedef: 0 = kötü huylu, 1 = iyi huylu.
# Problem türü: ikili SINIFLANDIRMA.
baslik("0) VERİ, BÖLME, BAZ ÇİZGİ")
X, y = load_breast_cancer(return_X_y=True)
print("Veri boyutu:", X.shape, "  Sınıf oranları:", np.bincount(y))

# Test setini EN BAŞTA ayır, en sona kadar DOKUNMA.
# stratify=y  → train ve test'te sınıf oranı aynı kalsın
# random_state → her çalıştırmada aynı bölme (tekrarlanabilirlik)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Train:", X_train.shape, "  Test:", X_test.shape)

# Baz çizgi: hiç düşünmeden herkese çoğunluk sınıfını söyleyen model.
# Her modelin bunu belirgin şekilde geçmesi gerekir.
baz = max(np.mean(y_train), 1 - np.mean(y_train))
print(f"Baz çizgi (herkese çoğunluk sınıfı): {baz:.3f}")


# =====================================================================
# 1) ÖN İŞLEME + PIPELINE
# =====================================================================
# Kural: medyan, ortalama, std, kategori listesi... HER ŞEY sadece train'den öğrenilir.
#   fit      → öğren
#   transform → uygula
# Pipeline bunu otomatik yapar; CV'nin her turunda bile ön işleme temiz kalır.
# (Bu veride eksik değer ve kategorik sütun yok; Titanic'te ColumnTransformer ile
#  sayısal → medyan + StandardScaler, kategorik → en sık + OneHotEncoder yapmıştık.)
baslik("1) ÖN İŞLEME + PIPELINE")
on_isleme = [SimpleImputer(strategy="median"), StandardScaler()]
print("Her modelin önüne eklenecek adımlar:", [type(a).__name__ for a in on_isleme])
print(
    "Ölçekleme ŞART olanlar: LR, kNN, SVM, sinir ağı (çarpar/toplar ya da mesafe ölçer)"
)
print("Gereksiz olanlar: ağaç, RF, boosting (sadece 'eşikten büyük mü?' diye sorar)")


# =====================================================================
# 2) REGRESYON: sayı tahmini
# =====================================================================
# Linear Regression: ŷ = w·x + b, MSE'yi küçültür.
# Polinom: x², x³... ekleyerek eğri çizer. Derece fazla → ezber.
# Ridge (L2): katsayıları küçültür.  Lasso (L1): bazılarını tam sıfırlar.
# DİKKAT: Ridge/Lasso'da BÜYÜK alpha = sert fren. LR/SVM'de KÜÇÜK C = sert fren.
# Metrik: R² (1 = mükemmel, 0 = ortalamayı söylemek kadar, eksi = ondan da kötü)
baslik("2) REGRESYON (diyabet verisi, 1 yıl sonraki hastalık ilerlemesi)")
Xr, yr = load_diabetes(return_X_y=True)
cv_r = KFold(5, shuffle=True, random_state=0)
reg_modeller = {
    "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    "Polinom 3 (fren yok)": make_pipeline(
        PolynomialFeatures(3), StandardScaler(), LinearRegression()
    ),
    "Polinom 3 + Ridge": make_pipeline(
        PolynomialFeatures(3), StandardScaler(), Ridge(alpha=100)
    ),
    "Polinom 3 + Lasso": make_pipeline(
        PolynomialFeatures(3), StandardScaler(), Lasso(alpha=1, max_iter=20000)
    ),
}
for isim, m in reg_modeller.items():
    s = cross_validate(m, Xr, yr, cv=cv_r, scoring="r2", return_train_score=True)
    print(
        f"{isim:24s} train R²: {s['train_score'].mean():6.3f}   CV R²: {s['test_score'].mean():7.3f}"
    )
print("→ Fren olmadan polinom ezberler (CV eksiye düşer). Ridge/Lasso kurtarır,")
print(
    "  ama bu veride düz Linear Regression yine en iyisi: ek karmaşıklığa gerek yokmuş."
)


# =====================================================================
# 3) SINIFLANDIRMA: 7 model, aynı veri, aynı ön işleme, 5-fold CV
# =====================================================================
# Neden CV? Tek validation seti şansa bağlıdır. 5 parçanın her biri sırayla validation olur.
# Okuma:
#   train  → bildiği veride başarı
#   CV     → görmediği veride başarı (asıl önemli olan)
#   ±      → oynaklık (güvenilirlik)
#   makas  → train - CV = ezber miktarı
# Fark ± değerinden küçükse modeller BERABERE sayılır.
baslik("3) SINIFLANDIRMA: 7 MODEL")
modeller = {
    # Puan hesapla + sigmoid. Sınır her zaman düz. Fren: C (küçük = sert)
    "Logistic Regression": LogisticRegression(max_iter=5000),
    # Gini'yi en çok düşüren soruyu sor. Kutu kutu böler. Fren: max_depth, min_samples_leaf
    "Decision Tree": DecisionTreeClassifier(random_state=0),
    # En yakın K komşunun çoğunluğu. Eğitim yok. Küçük K = ezber, büyük K = kaba
    "kNN (K=7)": KNeighborsClassifier(n_neighbors=7),
    # En geniş yol. Sınırı destek vektörleri çizer. rbf kernel eğri çizer. Fren: C, gamma
    "SVM (rbf)": SVC(),
    # Say, çarp, karşılaştır. Özellikleri bağımsız sanar. Çok hızlı
    "Naive Bayes": GaussianNB(),
    # Farklı veri + farklı sütunlarla eğitilmiş ağaçların oylaması → variance azalır
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=0),
    # Sığ ağaçlar sırayla öncekinin hatasını düzeltir → bias azalır. Çok ağaç = ezber
    "Gradient Boosting": HistGradientBoostingClassifier(random_state=0),
}
print(f"{'Model':22s} {'train':>7} {'CV':>7} {'±':>6} {'makas':>7}")
for isim, model in modeller.items():
    pipe = make_pipeline(*on_isleme, model)
    s = cross_validate(pipe, X_train, y_train, cv=5, return_train_score=True)
    tr, cv, sd = s["train_score"].mean(), s["test_score"].mean(), s["test_score"].std()
    print(f"{isim:22s} {tr:7.3f} {cv:7.3f} {sd:6.3f} {tr - cv:7.3f}")
print(
    "→ Makası büyük olanlar ezberliyor. En iyi model veriye göre değişir (No Free Lunch)."
)


# =====================================================================
# 4) GRID SEARCH: hiperparametreyi CV ile seç
# =====================================================================
# Parametre: modelin kendi öğrendiği (katsayılar). Hiperparametre: senin seçtiğin (C, K, depth).
# İsim kuralı: pipeline_adımı__parametre  (ör. svc__C)
# En iyi değer ızgaranın KENARINDA çıkarsa aralığı o yöne genişlet.
# refit=True (varsayılan): en iyi ayarla tüm train'de yeniden eğitir → best_estimator_
baslik("4) GRID SEARCH (SVM)")
grid = GridSearchCV(
    make_pipeline(*on_isleme, SVC(probability=True, random_state=0)),
    param_grid={"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.001, 0.01, 0.1]},
    cv=5,
    n_jobs=-1,
)
grid.fit(X_train, y_train)
print("En iyi ayar:", grid.best_params_, f"  CV: {grid.best_score_:.3f}")


# =====================================================================
# 5) FİNAL TEST: kararı TESTE BAKMADAN ver, test'e BİR KEZ bak
# =====================================================================
# Confusion matrix (satır = gerçek, sütun = tahmin):
#   [[TN FP]
#    [FN TP]]
# Precision = TP / (TP + FP) → "evet dediklerime güvenilir mi?"   (yanlış alarm pahalıysa: spam)
# Recall    = TP / (TP + FN) → "gerçek pozitiflerin kaçını yakaladım?" (kaçırmak pahalıysa: kanser)
# F1        = ikisinin harmonik ortalaması
# Test skoru CV'ye yakınsa: sızıntı yok, CV güvenilir.
baslik("5) FİNAL TEST")
final = grid.best_estimator_
olasilik = final.predict_proba(X_test)[:, 1]  # her hasta için "iyi huylu" olasılığı
tahmin = (olasilik >= 0.5).astype(int)  # varsayılan eşik 0.5
print(f"CV: {grid.best_score_:.3f}   TEST: {accuracy_score(y_test, tahmin):.3f}")
print(confusion_matrix(y_test, tahmin))
print(classification_report(y_test, tahmin, target_names=["kötü huylu", "iyi huylu"]))

# Karar eşiği: model olasılık verir, varsayılan eşik 0.5.
# Kanserde "kötü huylu"yu kaçırmamak için eşiği oynatabilirsin (eşiği de CV ile seçmelisin).
for esik in [0.5, 0.9, 0.99]:
    t = (olasilik >= esik).astype(int)
    kacan = ((y_test == 0) & (t == 1)).sum()  # FN açısından kötü: kanseri kaçırdık
    alarm = ((y_test == 1) & (t == 0)).sum()  # gereksiz tetkik
    print(
        f"Eşik {esik}: kaçırılan kötü huylu = {kacan}   gereksiz tetkiğe gönderilen iyi huylu = {alarm}"
    )


# =====================================================================
# 6) UNSUPERVISED: cevap anahtarı YOK
# =====================================================================
# K-Means: K merkez seç → her nokta en yakın merkeze → merkez kendi noktalarının ortasına
#          → değişmeyene kadar tekrar. Loss: inertia. K'yı dirsek + silhouette ile seç.
#          Zayıf yanı: kümeleri yuvarlak sanar, başlangıca bağlı (n_init).
# PCA:     en çok yayılımın olduğu yönleri bulur, ilk birkaçını tutar.
#          "Bilgi" = varyans. Görselleştirme, hız, sıkıştırma. Etiketi bilmez.
baslik("6) UNSUPERVISED (rakam resimleri, 64 piksel)")
Xd, yd = load_digits(return_X_y=True)
Xd_s = StandardScaler().fit_transform(Xd)

pca = PCA().fit(Xd)
kum = np.cumsum(pca.explained_variance_ratio_)
for k in [2, 10, 20, 30]:
    print(f"PCA: ilk {k:>2} bileşen bilginin %{kum[k-1]*100:.1f}'ini taşıyor")

print()
for k in [5, 10, 15]:
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Xd_s)
    print(
        f"K-Means K={k:<2} inertia: {km.inertia_:9.0f}   silhouette: {silhouette_score(Xd_s, km.labels_):.3f}"
    )

print("\nBitti. Hatırlanacak tek cümle: Her modelin bir esneklik düğmesi var;")
print("fazla esnekse ezberler, fazla katıysa öğrenemez. Doğru ayarı CV söyler.")
