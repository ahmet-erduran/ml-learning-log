from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# 1) Elle hesap: 10 mail (4 spam, 6 normal)
# Kelimenin geçtiği mail sayısı
spam = {"bedava": 3, "tıkla": 3, "toplantı": 1}
normal = {"bedava": 1, "tıkla": 1, "toplantı": 4}
n_spam, n_normal = 4, 6


def skor(kelimeler):
    s = n_spam / 10  # önsel: mailin spam olma ihtimali
    n = n_normal / 10
    for k in kelimeler:
        s *= spam[k] / n_spam
        n *= normal[k] / n_normal
    return s / (s + n)  # iki puanı olasılığa çevir


print("--- Elle hesap ---")
for mail in [["bedava", "tıkla"], ["bedava", "toplantı"], ["toplantı"]]:
    print(f"{' '.join(mail):<18} → spam olasılığı: %{skor(mail)*100:.1f}")

# 2) scikit-learn: gerçek metinlerle
mailler = [
    "bedava hediye kazandınız hemen tıkla",
    "bedava ödül için tıkla",
    "son fırsat bedava indirim tıkla",
    "tebrikler ödül kazandınız",
    "yarın saat onda toplantı var",
    "toplantı notlarını ekte gönderiyorum",
    "proje raporu ektedir",
    "yarınki toplantı ertelendi",
    "ödev teslim tarihi cuma",
    "proje toplantısı için oda ayırdım",
]
etiket = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]  # 1 = spam

model = make_pipeline(CountVectorizer(), MultinomialNB())
model.fit(mailler, etiket)

yeni = [
    "bedava ödül kazandınız",
    "yarın proje toplantı",
    "bedava toplantı",
    "kedim çok tatlı",
]
print("\n--- scikit-learn ---")
for m, p in zip(yeni, model.predict_proba(yeni)[:, 1]):
    print(f"{m:<24} → spam olasılığı: %{p*100:.1f}")

# 3) Sıfır problemi: "kazandınız" 4 spam'in 2'sinde, 6 normalin HİÇBİRİNDE geçmiyor
spam["kazandınız"], normal["kazandınız"] = 2, 0
mail = ["toplantı", "kazandınız"]


def skor_duzeltilmis(kelimeler):
    s, n = n_spam / 10, n_normal / 10
    for k in kelimeler:
        s *= (spam[k] + 1) / (n_spam + 2)  # Laplace: her sayıya +1
        n *= (normal[k] + 1) / (n_normal + 2)
    return s / (s + n)


print("\n--- Sıfır problemi: 'toplantı kazandınız' ---")
print(f"Düzeltmesiz      → spam olasılığı: %{skor(mail)*100:.1f}")
print(f"Laplace (+1) ile → spam olasılığı: %{skor_duzeltilmis(mail)*100:.1f}")
