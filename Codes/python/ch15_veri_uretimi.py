# %% [markdown]
# # Bölüm 15 — Anomali Tespiti için Sentetik Veri Üretimi
# Ders notu: notlar/15_anomali_tespiti_ve_optuna.md, Bölüm 15.2.
# Bu dosya, bölümde kullanılan iki veri setini sabit tohumla üretir ve data/ klasörüne yazar:
#
# - `data/ag_trafigi.csv`: Bir web sunucusunun 5 dakikalık istek sayısı ve giden veri miktarı
#   (4 hafta, 8064 satır). Etiketli saldırı ve arıza olayları içerir.
# - `data/makine_sensor.csv`: Bir pompanın saatlik sıcaklık ve titreşim ölçümleri
#   (1401 satır). Bir sensör hatası, yavaş bir bozulma ve sonunda arıza içerir.
#
# Veri setleri depoda hazır durur; bu dosya yalnızca nasıl üretildiklerini göstermek ve
# öğrencinin kendi senaryosunu kurabilmesi için verilmiştir.
# Çalıştırma: depo kök dizininden `python Codes/python/ch15_veri_uretimi.py`

# %%
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)          # sabit tohum: herkes aynı veriyi üretir

# %% [markdown]
# ## 1. Ağ trafiği
# Olağan davranış: gündüz yüksek, gece düşük trafik (günlük mevsimsellik); hafta sonu
# trafiği hafta içinin yaklaşık %65'i (haftalık mevsimsellik); dört haftada hafif büyüme.
# İstek sayısı Poisson dağılımından çekilir; giden veri, istek başına yaklaşık 40 KB'tır.

# %%
zaman = pd.date_range("2025-03-03 00:00", periods=28 * 288, freq="5min")   # 3 Mart 2025 Pazartesi
saat = np.asarray(zaman.hour + zaman.minute / 60)
gun = np.asarray((zaman - zaman[0]).days)
hafta_sonu = np.asarray(zaman.dayofweek >= 5)

profil = (0.15 + 0.60 * np.exp(-((saat - 11) / 3.5) ** 2)       # öğle tepesi
          + 0.45 * np.exp(-((saat - 20.5) / 2.5) ** 2))          # akşam tepesi
lam = 1000 * profil * np.where(hafta_sonu, 0.65, 1.0) * (1 + 0.003 * gun)
lam = lam * rng.lognormal(0, 0.08, len(zaman))                    # Poisson'dan biraz daha oynak
istek = rng.poisson(lam).astype(float)
bayt = istek * 0.04 * rng.lognormal(0, 0.10, len(zaman))          # MB, istek başına ~40 KB

ag = pd.DataFrame({"zaman": zaman, "istek": istek, "giden_mb": bayt})
ag["olay"] = ""

def olay_ekle(tur, baslangic, dakika):
    """Etiketli bir olayı seriye işler. Satırlar 5 dakikalıktır."""
    i = ag.index[ag["zaman"] == pd.Timestamp(baslangic)][0]
    j = i + dakika // 5
    s = slice(i, j - 1)                                   # .loc uç noktayı dahil eder
    n = j - i
    if tur == "ddos":            # çok sayıda küçük istek: istek katlanır, istek başına bayt düşer
        kat = {"2025-03-07 14:00": 5, "2025-03-19 19:30": 4,
               "2025-03-25 13:00": 3, "2025-03-29 21:00": 6}[baslangic]
        ag.loc[s, "istek"] = rng.poisson(ag.loc[s, "istek"] * kat)
        ag.loc[s, "giden_mb"] = ag.loc[s, "istek"] * 0.012 * rng.lognormal(0, 0.1, n)
    elif tur == "tarama":        # gece yarısı gündüz düzeyinde istek, neredeyse sıfır veri
        ag.loc[s, "istek"] = rng.poisson(800, n)
        ag.loc[s, "giden_mb"] = ag.loc[s, "istek"] * 0.002 * rng.lognormal(0, 0.1, n)
    elif tur == "sizdirma":      # istek olağan, giden veri birkaç kat (gece, uzun süre)
        ek = {"2025-03-22 01:00": 25, "2025-03-28 00:30": 18}[baslangic]
        ag.loc[s, "giden_mb"] = ag.loc[s, "giden_mb"] + ek * rng.lognormal(0, 0.1, n)
    elif tur == "kesinti":       # hizmet kesintisi: trafik neredeyse sıfıra iner
        ag.loc[s, "istek"] = rng.poisson(ag.loc[s, "istek"] * 0.03)
        ag.loc[s, "giden_mb"] = ag.loc[s, "istek"] * 0.04
    ag.loc[s, "olay"] = tur

OLAYLAR = [  # (tür, başlangıç, süre dk)   dönem
    ("ddos",     "2025-03-07 14:00", 40),   # eğitim (1-14 gün)
    ("kesinti",  "2025-03-12 10:30", 25),   # eğitim
    ("kesinti",  "2025-03-18 15:00", 20),   # doğrulama (15-21 gün)
    ("ddos",     "2025-03-19 19:30", 30),   # doğrulama
    ("tarama",   "2025-03-21 02:30", 45),   # doğrulama
    ("sizdirma", "2025-03-22 01:00", 150),  # doğrulama (Cumartesi gecesi)
    ("ddos",     "2025-03-25 13:00", 35),   # test (22-28 gün)
    ("kesinti",  "2025-03-26 11:00", 15),   # test
    ("tarama",   "2025-03-27 03:10", 40),   # test
    ("sizdirma", "2025-03-28 00:30", 180),  # test
    ("ddos",     "2025-03-29 21:00", 25),   # test (Cumartesi akşamı)
]
for tur, bas, dk in OLAYLAR:
    olay_ekle(tur, bas, dk)

ag["etiket"] = (ag["olay"] != "").astype(int)
ag["istek"] = ag["istek"].astype(int)
ag["giden_mb"] = ag["giden_mb"].round(3)
print(ag.groupby("olay").size())

# %% [markdown]
# ## 2. Makine sensörü
# Bir pompanın saatlik ölçümleri. Olağan dönemde sıcaklık günlük yükle birlikte 4 °C kadar
# salınır, titreşim (mm/s RMS) 2.2 civarındadır. 20. gün tek bir saatlik sensör hatası
# (sıçrama) vardır; bu bir arıza **değildir**. 47. günden itibaren rulman aşınmasıyla
# titreşim üstel olarak artar, sıcaklık da yükselir; 1400. saatte pompa arızalanır.

# %%
n = 1401
mz = pd.date_range("2025-01-06 00:00", periods=n, freq="h")
h = np.arange(n)
gunluk = np.sin(2 * np.pi * (np.asarray(mz.hour) - 9) / 24)
bozulma_bas, ariza = 1128, 1400
x = np.clip(h - bozulma_bas, 0, None)
asinma = 0.073 * (np.exp(x / 70) - 1)                       # 0'dan ~3.5 mm/s'ye üstel artış
titresim = 2.2 + 0.15 * gunluk + rng.normal(0, 0.12, n) + asinma
sicaklik = 55 + 4 * gunluk + rng.normal(0, 0.6, n) + 1.7 * asinma
titresim[20 * 24 + 13] = 6.5                                   # sensör hatası (tek ölçüm)

durum = np.array(["normal"] * n, dtype=object)
durum[20 * 24 + 13] = "sensor_hatasi"
durum[bozulma_bas:ariza] = "bozulma"
durum[ariza] = "ariza"
makine = pd.DataFrame({"zaman": mz, "sicaklik_c": sicaklik.round(2),
                       "titresim_mm_s": titresim.round(3), "durum": durum})
print(makine["durum"].value_counts())

# %%
klasor = Path("data")
klasor.mkdir(exist_ok=True)
ag.to_csv(klasor / "ag_trafigi.csv", index=False)
makine.to_csv(klasor / "makine_sensor.csv", index=False)
print("Yazıldı:", klasor / "ag_trafigi.csv", klasor / "makine_sensor.csv")
