# %% [markdown]
# # Bölüm 10 — Zaman Serisini Denetimli Öğrenmeye Dönüştürme: Kayan Pencere ve Özellikler
# Ders notu: notlar/10_yapay_zeka_ile_zaman_serisi_analizine_giris.md (giriş, 10.1 ve 10.4 laboratuvarı).
# Bu dosya bölümün ana Python kodlarını içerir.
# Çalıştırma: depo kök dizininden `python Codes/python/ch10_kayan_pencere.py`
# veya VS Code'da hücre hücre (# %%) ya da Colab'da notebook sürümü.

# %%
import numpy as np
import pandas as pd
from pathlib import Path

DATA_URL = "https://raw.githubusercontent.com/erkanozhan/AI_Based_Time_Series-Data_Analytics/main/data/"

def veri_yolu(dosya):
    """Veriyi önce yerel data/ klasöründe arar; bulamazsa GitHub'dan okur (Colab için)."""
    for aday in (Path("data") / dosya, Path("../data") / dosya, Path("../../data") / dosya):
        if aday.exists():
            return str(aday)
    return DATA_URL + dosya

# Veriyi yükleyelim: tarih sütununu indeks yapıyoruz
df = pd.read_csv(veri_yolu('AirPassengers.csv'), parse_dates=['Month'], index_col='Month')
seri = df['Passengers']

# %% [markdown]
# ## Giriş: Önce sonucu görelim
# Seriyi iki sütunluk bir tabloya çevirip hazır regresyon algoritmalarına veriyoruz.

# %%
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

tablo0 = pd.DataFrame({"y": seri,                     # hedef: bu ay
                       "lag_1": seri.shift(1),        # özellik: geçen ay
                       "lag_12": seri.shift(12)})     # özellik: geçen yılın aynı ayı
tablo0 = tablo0.dropna()
X0, y0 = tablo0[["lag_1", "lag_12"]], tablo0["y"]
for model in [LinearRegression(), RandomForestRegressor(random_state=0)]:
    model.fit(X0.loc[:"1959-12"], y0.loc[:"1959-12"])  # eğitim: 1950-1959 (karıştırma yok)
    mae = (y0.loc["1960"] - model.predict(X0.loc["1960"])).abs().mean()
    print(type(model).__name__, round(mae, 2))
print("Mevsimsel naive", round((y0.loc["1960"] - X0.loc["1960", "lag_12"]).abs().mean(), 2))
# LinearRegression 15.64 · RandomForestRegressor 23.66 · Mevsimsel naive 47.83

# %% [markdown]
# ## 10.1.1 Kayan pencere (sliding window)
# Son `p` gözlem girdi (`X`), hemen sonraki gözlem hedef (`y`) olur.

# %%
# 1) Kayan pencere: son p gözlem -> bir sonraki gözlem
def kayan_pencere(dizi, p):
    X, y = [], []
    for i in range(len(dizi) - p):
        X.append(dizi[i:i + p])   # girdi: p uzunluğunda pencere
        y.append(dizi[i + p])     # hedef: pencereden hemen sonraki değer
    return np.array(X), np.array(y)

X, y = kayan_pencere(seri.values, p=3)
print(X.shape, y.shape)   # 144 gözlemden 144 - 3 = 141 örnek
print(X[:3], y[:3])

# %% [markdown]
# ## 10.1.2 Gecikme ve takvim özellikleri
# `shift(k)` ile gecikmeler, `shift(1).rolling(...)` ile sızıntısız hareketli ortalama, indeksten takvim özellikleri.

# %%
# 2) Aynı fikir pandas ile: gecikme ve takvim özellikleri
tablo = pd.DataFrame({'y': seri})
for k in [1, 2, 3, 12]:                     # y_{t-1}, y_{t-2}, y_{t-3} ve geçen yılın aynı ayı
    tablo[f'lag_{k}'] = seri.shift(k)
# Hareketli ortalama yalnızca GEÇMİŞ değerlerden hesaplanır: shift(1) sızıntıyı önler
tablo['ort_3'] = seri.shift(1).rolling(window=3).mean()
tablo['ay'] = tablo.index.month             # takvim özelliği: 1-12
tablo['ceyrek'] = tablo.index.quarter       # takvim özelliği: 1-4
tablo = tablo.dropna()                      # geçmişi eksik ilk 12 satır atılır

print(tablo.head(3))

# %% [markdown]
# ## Zamansal ayrım (bkz. 10.1.5 veri sızıntısı)
# Son 12 ay test seti; satırlar karıştırılmaz.

# %%
# 3) Zamansal ayrım: son 12 ay test, veri KARIŞTIRILMAZ
X_train, X_test = tablo.drop(columns='y').iloc[:-12], tablo.drop(columns='y').iloc[-12:]
y_train, y_test = tablo['y'].iloc[:-12], tablo['y'].iloc[-12:]
print(X_train.shape, X_test.shape)

# %% [markdown]
# ## 10.4 Laboratuvar: Tek adımlı skor sizi kandırmasın
# Aynı modeli iki yolla ölçüyoruz: tek adımlı (gerçek geçmiş bilinir) ve 12 ay ileri (özyinelemeli).

# %%
egitim, test = seri[:"1959-12"], seri["1960"]

def dene(gecikmeler):
    t = pd.DataFrame({f"lag_{k}": seri.shift(k) for k in gecikmeler})
    t["y"] = seri
    t = t.dropna()
    X, y = t.drop(columns="y"), t["y"]
    model = LinearRegression().fit(X.loc[:"1959-12"], y.loc[:"1959-12"])
    tek = (test - model.predict(X.loc["1960"])).abs().mean()        # tek adım: gerçek geçmiş bilinir
    gecmis = list(egitim.values)                                      # 12 ay ileri: özyinelemeli
    for h in range(12):
        girdi = pd.DataFrame([[gecmis[-k] for k in gecikmeler]], columns=X.columns)
        gecmis.append(model.predict(girdi)[0])                        # tahmin geçmişe eklenir
    coklu = np.abs(test.values - np.array(gecmis[-12:])).mean()
    print(f"{str(gecikmeler):10s} tek adım MAE = {tek:6.2f}   12 ay ileri MAE = {coklu:6.2f}")
    return np.array(gecmis[-12:])

print("mevsimsel naive 12 ay ileri MAE =", round(np.abs(test.values - egitim.values[-12:]).mean(), 2))
yakin = dene([1, 2, 3])          # yalnızca son üç ay
dene([1, 12])                    # girişteki model
dene([12])                       # yalnızca geçen yılın aynı ayı
print(yakin.round(0))            # [1, 2, 3] modelinin 12 aylık tahmini
print(test.values)               # 1960'ın gerçek değerleri

# %%
# Şimdi siz (cevap)
dene([1, 2, 3, 12])
dene([12, 24])
dene(list(range(1, 13)))
