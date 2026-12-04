# %% [markdown]
# # Bölüm 17.7 — Eğitimsiz tahmin: hazır bir temel modelle (Chronos-2)
# Ders notu: notlar/17_ileri_konular_ve_donem_projesi.md, Bölüm 17.7 (İsteğe bağlı laboratuvar).
# Çalıştırma: Colab'da notebook sürümü önerilir (model ağırlıkları ilk çalıştırmada indirilir:
# chronos-2 yaklaşık 480 MB, chronos-bolt-small yaklaşık 190 MB). Yerelde:
# `pip install chronos-forecasting` ve depo kök dizininden `python Codes/python/ch17_chronos.py`.
# Denendiği ortam: Colab, chronos-forecasting 2.3.2, torch 2.14 (yalnızca işlemci).

# %%
# COLAB: pip install -q chronos-forecasting
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import BaseChronosPipeline

DATA_URL = "https://raw.githubusercontent.com/erkanozhan/AI_Based_Time_Series-Data_Analytics/main/data/"


def veri_yolu(dosya):
    """Veriyi önce yerel data/ klasöründe arar; bulamazsa GitHub'dan okur (Colab için)."""
    for aday in (Path("data") / dosya, Path("../data") / dosya, Path("../../data") / dosya):
        if aday.exists():
            return str(aday)
    return DATA_URL + dosya


seri = pd.read_csv(veri_yolu("AirPassengers.csv"))["Passengers"].to_numpy(dtype="float32")

# %% [markdown]
# ## Uygulama 17.7: Beş tahmin başlangıcında Chronos-2 (Bölüm 8.6 ile aynı düzen)
# Model hiç eğitilmez: her yıl için o yıldan önceki bütün aylar bağlam olarak verilir,
# 12 aylık %10, %50 ve %90 kantilleri istenir. Medyan nokta tahmini, %10-%90 aralığı %80'lik banttır.

# %%
def deney(ad, baglam=None):
    model = BaseChronosPipeline.from_pretrained(ad, device_map="cpu")   # ilk seferde indirilir
    satirlar = []
    for yil in range(1956, 1961):                        # Bölüm 8.6'daki beş tahmin başlangıcı
        son = (yil - 1949) * 12                          # o yıldan önceki ay sayısı
        gecmis, gercek = seri[:son], seri[son:son + 12]
        girdi = gecmis if baglam is None else gecmis[-baglam:]
        q, _ = model.predict_quantiles([torch.tensor(girdi)], prediction_length=12,
                                       quantile_levels=[0.1, 0.5, 0.9])
        alt, medyan, ust = q[0].reshape(-1, 3).numpy().T  # %10, %50 ve %90 kantilleri
        satirlar.append({"yil": yil,
                         "Chronos": float(np.abs(gercek - medyan).mean()),
                         "Snaive": float(np.abs(gercek - gecmis[-12:]).mean()),
                         "kapsama": float(np.mean((gercek >= alt) & (gercek <= ust)))})
    tablo = pd.DataFrame(satirlar).set_index("yil")
    print(tablo.round(2))
    print(tablo.mean().round(2))


deney("amazon/chronos-2")
# Colab çıktısı: Chronos 10.25, 15.89, 23.45, 30.56, 13.45 (ortalama 18.72);
# Snaive ortalaması 38.43; kapsama ortalaması 0.75.

# %% [markdown]
# ### Şimdi siz (cevap 1): yalnızca son 24 ay bağlam olarak verilirse

# %%
deney("amazon/chronos-2", baglam=24)
# Colab çıktısı: 34.53, 31.10, 13.76, 49.01, 39.35 (ortalama 33.55); kapsama ortalaması 0.87.

# %% [markdown]
# ### Şimdi siz (cevap 2): daha küçük ve hızlı bir model, Chronos-Bolt (small)

# %%
deney("amazon/chronos-bolt-small")
# Colab çıktısı: 16.11, 19.36, 27.09, 18.67, 18.88 (ortalama 20.02); kapsama ortalaması 0.78.
