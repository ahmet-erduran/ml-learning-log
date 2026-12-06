"""
def selamla(isim):
    return f"Merhaba {isim}"


# fonksiyonu bir değişkene atama
f = selamla

# print(f("amad"))
# print(type(f))
print(f.__name__)


def iki_kez_calistir(fonk, deger):
    return fonk(deger) + " | " + fonk(deger)


print(iki_kez_calistir(selamla, "amad"))



def carpan_uret(n):
    def carp(x):
        return x * n

    return carp


uc_kat = carpan_uret(3)
print(uc_kat(10))
"""


def ekleyici_uret(n):
    def ekle(x):
        return x + n

    return ekle


on_ekle = ekleyici_uret(10)
print(on_ekle.__closure__[0].cell_contents)  # 10
