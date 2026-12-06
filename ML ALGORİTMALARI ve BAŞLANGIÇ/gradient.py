import numpy as np

rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, 100)
y_gercek = 3 * x + 2 + rng.normal(0, 0.1, 100)  # gerçek kural + biraz gürültü

w, b = 0.0, 0.0  # hiçbir şey bilmeden başla
ogrenme_hizi = 1.5


for adim in range(101):
    tahmin = w * x + b  # 1) tahmin et
    hata = tahmin - y_gercek
    loss = (hata**2).mean()  # 2) loss'u ölç (MSE)

    grad_w = 2 * (hata * x).mean()  # 3) gradient'i hesapla
    grad_b = 2 * hata.mean()

    w = w - ogrenme_hizi * grad_w  # 4) ters yöne adım at
    b = b - ogrenme_hizi * grad_b

    if adim % 10 == 0:
        print(f"adım {adim:3d}  loss={loss:.4f}  w={w:.3f}  b={b:.3f}")
