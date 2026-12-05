# %% [markdown]
# # Bölüm 15 — Anomali Tespiti ve Optuna ile Hiperparametre Optimizasyonu
# Ders notu: notlar/15_anomali_tespiti_ve_optuna.md. Bu dosya bölümdeki Python kodlarının tamamını içerir.
# Çalıştırma: depo kök dizininden `python Codes/python/ch15_anomali_tespiti.py`
# veya VS Code'da hücre hücre (# %%) ya da Colab'da notebook sürümü.
# Kurulum: `pip install prophet optuna` (Colab'da prophet genellikle hazırdır).
# Veri: data/ag_trafigi.csv ve data/makine_sensor.csv (üretimi: ch15_veri_uretimi.py).

# %%
# COLAB: pip install -q optuna
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA_URL = "https://raw.githubusercontent.com/erkanozhan/AI_Based_Time_Series-Data_Analytics/main/data/"

def veri_yolu(dosya):
    """Veriyi önce yerel data/ klasöründe arar; bulamazsa GitHub'dan okur (Colab için)."""
    for aday in (Path("data") / dosya, Path("../data") / dosya, Path("../../data") / dosya):
        if aday.exists():
            return str(aday)
    return DATA_URL + dosya

# %% [markdown]
# ## Giriş: Önce sonucu görelim
# Klasik üç sigma kuralı test haftasındaki beş olayın kaçını yakalar?

# %%
ag0 = pd.read_csv(veri_yolu("ag_trafigi.csv"), parse_dates=["zaman"])
egitim0, test0 = ag0["zaman"] < "2025-03-17", ag0["zaman"] >= "2025-03-24"
ort0, ss0 = ag0.loc[egitim0, "istek"].mean(), ag0.loc[egitim0, "istek"].std()
ag0["alarm"] = ((ag0["istek"] - ort0) / ss0).abs() > 3        # klasik üç sigma kuralı
t0 = ag0[test0]
olaylar0 = t0[t0["etiket"] == 1]
print(olaylar0.groupby([olaylar0["zaman"].dt.strftime("%d.%m"), "olay"])["alarm"].any())   # olayda en az bir alarm?
print("yanlış alarm (dilim):", int((t0["alarm"] & (t0["etiket"] == 0)).sum()))
# Beklenen: yalnızca iki DDoS True; yanlış alarm (dilim): 2

# %% [markdown]
# ## 15.2 Veri: ağ trafiği ve dönemler
# 4 hafta, 5 dakikalık ölçüm. 1-14. günler eğitim, 15-21. günler doğrulama, 22-28. günler test.
# Eğitim dönemi de birkaç olay içerir: Gerçek hayatta "temiz" bir geçmiş nadiren bulunur.

# %%
ag = pd.read_csv(veri_yolu("ag_trafigi.csv"), parse_dates=["zaman"])
ag["olay"] = ag["olay"].fillna("")
egitim = ag["zaman"] < "2025-03-17"
dogrulama = (ag["zaman"] >= "2025-03-17") & (ag["zaman"] < "2025-03-24")
test = ag["zaman"] >= "2025-03-24"
print(ag.head())
print("satır:", len(ag), "| eğitim/doğrulama/test:", egitim.sum(), dogrulama.sum(), test.sum())
print(ag[ag["etiket"] == 1].groupby("olay")["zaman"].agg(["min", "count"]))

# %%
fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
ax[0].plot(ag["zaman"], ag["istek"], lw=0.5)
ax[1].plot(ag["zaman"], ag["giden_mb"], lw=0.5, color="tab:green")
for a in ax:
    for _, r in ag[ag["etiket"] == 1].iterrows():
        a.axvspan(r["zaman"], r["zaman"] + pd.Timedelta("5min"), color="red", alpha=0.3, lw=0)
ax[0].set_ylabel("istek / 5 dk"); ax[1].set_ylabel("giden MB / 5 dk")
plt.suptitle("Ağ trafiği (kırmızı: etiketli olaylar)"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## 15.3 Değerlendirme: nokta bazlı ve olay bazlı ölçüler
# Nokta bazlı: her 5 dakikalık satır ayrı bir örnek (precision, recall, F1).
# Olay bazlı: bir olayın içindeki satırlardan en az biri alarm verdiyse olay yakalanmıştır;
# gecikme, olayın başlangıcından ilk alarma kadar geçen süredir.

# %%
def olaylar(etiket):
    """Ardışık 1'lerden oluşan blokları (başlangıç, bitiş) indeks çiftleri olarak döndürür."""
    e = np.r_[0, np.asarray(etiket), 0]
    d = np.diff(e)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))   # bitiş hariç

def degerlendir(etiket, alarm, adim_dk=5):
    y, a = np.asarray(etiket).astype(bool), np.asarray(alarm).astype(bool)
    tp, fp, fn = (y & a).sum(), (~y & a).sum(), (y & ~a).sum()
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    yakalanan, gecikme = 0, []
    for b, s in olaylar(y):
        ilk = np.where(a[b:s])[0]
        if len(ilk):
            yakalanan += 1
            gecikme.append(ilk[0] * adim_dk)
    yanlis = sum(1 for b, s in olaylar(a) if not y[b:s].any())          # hiçbir olaya değmeyen alarm blokları
    return {"precision": round(float(p), 3), "recall": round(float(r), 3), "F1": round(float(f1), 3),
            "olay": f"{yakalanan}/{len(olaylar(y))}", "yanlis_alarm": yanlis,
            "gecikme_dk": round(float(np.mean(gecikme)), 1) if gecikme else None}

# Küçük örnek: 10 satır, iki olay
ornek_etiket = [0, 0, 1, 1, 1, 0, 0, 0, 1, 0]
ornek_alarm  = [0, 0, 0, 1, 1, 0, 1, 0, 0, 0]
print(degerlendir(ornek_etiket, ornek_alarm))

# %% [markdown]
# ## 15.4 İstatistiksel yöntemler
# ### 15.4.1 Küresel z-skoru: tüm eğitim döneminin ortalaması ve standart sapması

# %%
ort, ss = ag.loc[egitim, "istek"].mean(), ag.loc[egitim, "istek"].std()
z_kuresel = (ag["istek"] - ort) / ss
alarm_kuresel = z_kuresel.abs() > 3
print(f"eğitim ortalaması {ort:.1f}, standart sapma {ss:.1f}")
print("Küresel z  doğrulama:", degerlendir(ag.loc[dogrulama, "etiket"], alarm_kuresel[dogrulama]))

# %% [markdown]
# ### 15.4.2 Kayan z-skoru: yalnızca son 1 saat (12 ölçüm) referans alınır
# `shift(1)`: o anki ölçüm kendi referansına girmez; yalnızca geçmiş kullanılır.

# %%
gecmis = ag["istek"].shift(1).rolling(12)
z_kayan = (ag["istek"] - gecmis.mean()) / gecmis.std()
alarm_kayan = z_kayan.abs() > 3
print("Kayan z    doğrulama:", degerlendir(ag.loc[dogrulama, "etiket"], alarm_kayan[dogrulama]))

# %% [markdown]
# ### 15.4.3 Mevsimsel profil ve dayanıklı z-skoru
# Her (hafta içi/hafta sonu, günün yarım saati) dilimi için eğitim döneminden medyan ve MAD
# hesaplanır. Dayanıklı z = (x − medyan) / (1.4826 · MAD). Hem istek hem giden veri için
# hesaplanır; ikisinden biri eşiği aşarsa alarm verilir.

# %%
def profil_z(veri, sutun, egitim_maskesi, dilim_dk=30):
    anahtar = pd.DataFrame({"hs": veri["zaman"].dt.dayofweek >= 5,
                            "dilim": (veri["zaman"].dt.hour * 60 + veri["zaman"].dt.minute) // dilim_dk})
    x = np.log1p(veri[sutun])                                     # sayımlarda oynaklık düzeyle büyür
    tablo = pd.DataFrame({"x": x, **anahtar})[egitim_maskesi]
    med = tablo.groupby(["hs", "dilim"])["x"].median().rename("med")
    mad = tablo.groupby(["hs", "dilim"])["x"].apply(lambda v: (v - v.median()).abs().median()).rename("mad")
    birlesik = anahtar.join(med, on=["hs", "dilim"]).join(mad, on=["hs", "dilim"])
    return (x - birlesik["med"]) / (1.4826 * birlesik["mad"])

z_istek = profil_z(ag, "istek", egitim)
z_bayt = profil_z(ag, "giden_mb", egitim)
alarm_profil = (z_istek.abs() > 4) | (z_bayt.abs() > 4)
print("Profil z   doğrulama:", degerlendir(ag.loc[dogrulama, "etiket"], alarm_profil[dogrulama]))
for ad, al in [("yalnız istek", z_istek.abs() > 4), ("yalnız bayt", z_bayt.abs() > 4)]:
    print(f"  {ad:13s}", degerlendir(ag.loc[dogrulama, "etiket"], al[dogrulama]))

# %% [markdown]
# ### 15.4.4 Analistin ekranı: alarm listesi
# Ardışık alarmlar tek bir vaka olarak birleştirilir. z-skorlarının işareti olayın türünü ele verir:
# kesintide ikisi de negatif, DDoS'ta istek pozitif, taramada istek pozitif/bayt negatif,
# sızdırmada bayt pozitif.

# %%
d = ag[dogrulama].assign(alarm=alarm_profil, z_istek=z_istek, z_bayt=z_bayt)
d["blok"] = (d["alarm"] != d["alarm"].shift()).cumsum()          # ardışık alarmlar aynı blok numarasını alır
en_uc = lambda v: v.iloc[v.abs().argmax()]                        # bloktaki mutlak değerce en büyük z (işaretiyle)
liste = (d[d["alarm"]].groupby("blok")
         .agg(baslangic=("zaman", "min"), dilim=("zaman", "size"),
              z_istek=("z_istek", en_uc), z_bayt=("z_bayt", en_uc), olay=("olay", "max")))
liste["olay"] = liste["olay"].replace("", "— yanlış alarm")
print(liste.round(1).to_string(index=False))

# %% [markdown]
# ## 15.5 Tahmine dayalı tespit: Prophet tahmin aralığı
# Prophet eğitim dönemiyle kurulur, doğrulama ve test dönemi için tahmin aralığı üretir.
# Gözlem aralığın dışına düşerse alarm verilir. Model log ölçekte kurulur (Bölüm 9.1.4).
# n_changepoints=0: trend kırılması aranmaz; aksi hâlde trend belirsizliği ufukla büyür ve
# aralık birkaç gün sonra her şeyi içine alacak kadar genişler.
# Hafta sonu etkisi, Fourier terimleri yerine 0/1 dışsal değişkenle (add_regressor) verilir.

# %%
import logging
from prophet import Prophet
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.ERROR)

df_p = pd.DataFrame({"ds": ag["zaman"], "y": np.log1p(ag["istek"]),
                     "hafta_sonu": (ag["zaman"].dt.dayofweek >= 5).astype(int)})
m = Prophet(n_changepoints=0, daily_seasonality=15, weekly_seasonality=False,
            yearly_seasonality=False, interval_width=0.99)
m.add_regressor("hafta_sonu")
m.fit(df_p[egitim])
np.random.seed(0)                                   # aralık örneklemeyle hesaplanır; tekrarlanabilirlik
tahmin = m.predict(df_p.drop(columns="y"))
alarm_prophet = (df_p["y"] < tahmin["yhat_lower"]) | (df_p["y"] > tahmin["yhat_upper"])
print("Prophet    doğrulama:", degerlendir(ag.loc[dogrulama, "etiket"], alarm_prophet[dogrulama]))

# %% [markdown]
# ## 15.6 Isolation Forest: çok değişkenli, gözetimsiz tespit
# Özellikler: log istek, log giden veri, istek başına veri ve günün saati (sinüs/kosinüs).
# Model yalnızca eğitim döneminde kurulur; etiket kullanılmaz.

# %%
from sklearn.ensemble import IsolationForest

dakika = ag["zaman"].dt.hour * 60 + ag["zaman"].dt.minute
X = pd.DataFrame({"log_istek": np.log1p(ag["istek"]),
                  "log_bayt": np.log1p(ag["giden_mb"]),
                  "bayt_istek": np.log1p(ag["giden_mb"] / (ag["istek"] + 1) * 1000),
                  "saat_sin": np.sin(2 * np.pi * dakika / 1440),
                  "saat_cos": np.cos(2 * np.pi * dakika / 1440),
                  "hafta_sonu": (ag["zaman"].dt.dayofweek >= 5).astype(int)})
iforest = IsolationForest(n_estimators=200, contamination="auto", random_state=42).fit(X[egitim])
skor = -iforest.score_samples(X)                    # büyük skor = daha olağan dışı
esik_varsayilan = np.quantile(skor[egitim], 0.99)  # eğitimin en olağan dışı %1'i
alarm_if = skor > esik_varsayilan
print("IForest    doğrulama:", degerlendir(ag.loc[dogrulama, "etiket"], alarm_if[dogrulama]))

# %% [markdown]
# ## 15.7 Optuna ile hiperparametre optimizasyonu
# ### 15.7.2 İlk adım: kayan z-skorunun penceresi ve eşiği
# Amaç fonksiyonu bir ayar kümesi alır ve doğrulama haftasındaki F1'i döndürür.
# Test haftası aramaya hiç girmez.

# %%
import optuna
from sklearn.metrics import f1_score
optuna.logging.set_verbosity(optuna.logging.WARNING)

def amac(trial):
    w = trial.suggest_int("pencere", 6, 288)            # 30 dk ile 1 gün arası
    k = trial.suggest_float("k", 2.0, 8.0)
    gecmis = ag["istek"].shift(1).rolling(w)
    alarm = ((ag["istek"] - gecmis.mean()) / gecmis.std()).abs() > k
    return f1_score(ag.loc[dogrulama, "etiket"], alarm[dogrulama])

calisma = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
calisma.optimize(amac, n_trials=40)
print("en iyi:", calisma.best_params, "F1:", round(calisma.best_value, 3))
# Sonuç küresel z-skoruyla aynıdır (F1 0.218): 18 saatlik pencere gece ile gündüzü birlikte içerir.

# %% [markdown]
# ### 15.7.3 Profil yönteminin ayarları
# Arama uzayı: eşik k, dilim uzunluğu, ardışık alarm sayısı. Amaç: doğrulama dönemindeki F1.

# %%
def ardisik(alarm, en_az):
    """En az `en_az` ölçüm boyunca süren alarmları bırakır (tek ölçümlük sıçramaları eler)."""
    a = pd.Series(np.asarray(alarm).astype(int))
    return a.rolling(en_az, min_periods=en_az).min().fillna(0).astype(bool).values if en_az > 1 else a.astype(bool).values

def profil_alarm(k, dilim_dk, en_az):
    zi = profil_z(ag, "istek", egitim, dilim_dk)
    zb = profil_z(ag, "giden_mb", egitim, dilim_dk)
    return ardisik((zi.abs() > k) | (zb.abs() > k), en_az)

def amac_profil(trial):
    k = trial.suggest_float("k", 2.0, 10.0)
    dilim = trial.suggest_categorical("dilim_dk", [15, 30, 60])
    en_az = trial.suggest_int("en_az", 1, 3)
    alarm = profil_alarm(k, dilim, en_az)
    return degerlendir(ag.loc[dogrulama, "etiket"], alarm[dogrulama.values])["F1"]

calisma_profil = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
calisma_profil.optimize(amac_profil, n_trials=60)
print("En iyi ayar:", calisma_profil.best_params, "doğrulama F1:", round(calisma_profil.best_value, 3))

# %% [markdown]
# Denemelerin geçmişi bir tablo olarak alınabilir; paralel koordinat grafiği her denemeyi bir
# çizgi olarak gösterir (renk: amaç değeri).

# %%
gecmis_tablo = calisma_profil.trials_dataframe()[["number", "value", "params_k", "params_dilim_dk", "params_en_az"]]
print(gecmis_tablo.sort_values("value", ascending=False).head(8).round(3))
optuna.visualization.matplotlib.plot_parallel_coordinate(calisma_profil)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### 15.7.4 Isolation Forest ayarları (doğrulamaya aşırı uyum)

# %%
def amac_if(trial):
    model = IsolationForest(n_estimators=trial.suggest_int("n_estimators", 50, 400, step=50),
                            max_samples=trial.suggest_int("max_samples", 64, 1024, log=True),
                            max_features=trial.suggest_float("max_features", 0.5, 1.0),
                            random_state=42).fit(X[egitim])
    s = -model.score_samples(X)
    esik = np.quantile(s[egitim], trial.suggest_float("yuzdelik", 0.95, 0.999))
    return degerlendir(ag.loc[dogrulama, "etiket"], (s > esik)[dogrulama.values])["F1"]

calisma_if = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
calisma_if.optimize(amac_if, n_trials=40)
print("En iyi ayar:", {k: round(v, 3) for k, v in calisma_if.best_params.items()},
      "doğrulama F1:", round(calisma_if.best_value, 3))

# %% [markdown]
# ### 15.7.5 Test dönemi: ayarlar sabitlendikten sonra bir kez bakılır

# %%
bp = calisma_profil.best_params
alarm_profil_opt = profil_alarm(bp["k"], bp["dilim_dk"], bp["en_az"])
bi = calisma_if.best_params
if_opt = IsolationForest(n_estimators=bi["n_estimators"], max_samples=bi["max_samples"],
                         max_features=bi["max_features"], random_state=42).fit(X[egitim])
s_opt = -if_opt.score_samples(X)
alarm_if_opt = s_opt > np.quantile(s_opt[egitim], bi["yuzdelik"])

yontemler = {"Küresel z (|z|>3)": alarm_kuresel, "Kayan z (|z|>3)": alarm_kayan,
             "Profil z (k=4)": alarm_profil, "Profil z (Optuna)": alarm_profil_opt,
             "Prophet aralığı": alarm_prophet, "IForest (%99)": alarm_if, "IForest (Optuna)": alarm_if_opt}
sonuc = pd.DataFrame({ad: degerlendir(ag.loc[test, "etiket"], np.asarray(al)[test.values])
                      for ad, al in yontemler.items()}).T
print(sonuc)

# %%
# Hangi olay hangi yöntemle yakalandı? (test dönemi)
satirlar = []
for b, s in olaylar(ag["etiket"].values):
    if not test.values[b]:
        continue
    satir = {"olay": ag["olay"].iloc[b], "başlangıç": ag["zaman"].iloc[b].strftime("%d.%m %H:%M")}
    for ad, al in yontemler.items():
        satir[ad] = "✓" if np.asarray(al)[b:s].any() else "–"
    satirlar.append(satir)
print(pd.DataFrame(satirlar).to_string(index=False))

# %% [markdown]
# ### 15.7.6 Optuna ile Prophet ayarı (AirPassengers, Bölüm 9'a dönüş)
# Uygulama 9.3b'de `changepoint_prior_scale` test yılına bakarak seçilmişti. Burada ayarlar
# 1957, 1958 ve 1959 yıllarını sırayla doğrulama yılı yapan genişleyen pencereyle seçilir;
# 1960 yalnızca en sonda bir kez kullanılır.

# %%
hava = pd.read_csv(veri_yolu("AirPassengers.csv"))
hava.columns = ["ds", "y"]
hava["ds"] = pd.to_datetime(hava["ds"])
gelistirme, test_1960 = hava[hava["ds"] < "1960-01-01"], hava[hava["ds"] >= "1960-01-01"]

def prophet_mae(egit, dogr, cps, sps, mod):
    m = Prophet(changepoint_prior_scale=cps, seasonality_prior_scale=sps,
                seasonality_mode=mod, daily_seasonality=False, weekly_seasonality=False)
    m.fit(egit)
    return np.mean(np.abs(dogr["y"].values - m.predict(dogr[["ds"]])["yhat"].values))

def amac_prophet(trial):
    cps = trial.suggest_float("changepoint_prior_scale", 0.001, 0.5, log=True)
    sps = trial.suggest_float("seasonality_prior_scale", 0.01, 10, log=True)
    mod = trial.suggest_categorical("seasonality_mode", ["additive", "multiplicative"])
    hatalar = []
    for yil in [1957, 1958, 1959]:                                  # genişleyen pencere
        egit = gelistirme[gelistirme["ds"] < f"{yil}-01-01"]
        dogr = gelistirme[gelistirme["ds"].dt.year == yil]
        hatalar.append(prophet_mae(egit, dogr, cps, sps, mod))
    return float(np.mean(hatalar))

calisma_prophet = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
calisma_prophet.optimize(amac_prophet, n_trials=30)
bp2 = calisma_prophet.best_params
print("En iyi ayar:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in bp2.items()},
      "| doğrulama MAE:", round(calisma_prophet.best_value, 2))
print("1960 test MAE (Optuna ayarı):", round(prophet_mae(gelistirme, test_1960, bp2["changepoint_prior_scale"],
      bp2["seasonality_prior_scale"], bp2["seasonality_mode"]), 2))
print("1960 test MAE (varsayılan, çarpımsal):", round(prophet_mae(gelistirme, test_1960, 0.05, 10, "multiplicative"), 2))

# %% [markdown]
# ## 15.8 Makine arızası ve erken uyarı
# Referans dönem: ilk 30 gün (içinde 20. günün sensör hatası da var). Günlük yük salınımını
# çıkarmak için her saat dilimi için referans medyanı alınır; ölçek dayanıklı MAD ile bulunur
# (15.4.3). Üç alarm kuralı karşılaştırılır: tek ölçümde |z| > 4, üç saat üst üste z > 4 ve
# tek yönlü CUSUM (Bölüm 17.6).

# %%
mk = pd.read_csv(veri_yolu("makine_sensor.csv"), parse_dates=["zaman"])
ref = mk.index < 30 * 24
ariza_saati = int(np.where(mk["durum"] == "ariza")[0][0])
saat_m = mk["zaman"].dt.hour

def ilk_alarm(alarm):
    i = np.where(np.asarray(alarm))[0]
    return int(i[0]) if len(i) else None

x = mk["titresim_mm_s"]
artik = x - saat_m.map(x[ref].groupby(saat_m[ref]).median())   # günlük salınım çıkarılır
olcek = 1.4826 * (artik[ref] - artik[ref].median()).abs().median()
z_m = artik / olcek
print(f"referans ölçeği (MAD): {olcek:.3f} | klasik std: {artik[ref].std():.3f}")

def cusum(z, k=0.5):
    s, c = np.zeros(len(z)), 0.0
    for t, zt in enumerate(np.asarray(z)):
        c = max(0.0, c + zt - k)                                 # yalnızca yukarı yönlü sapmalar birikir
        s[t] = c
    return s

S = cusum(z_m.clip(-4, 4))                                       # tek bir sıçrama en fazla 4 katkı yapar
print("normal dönemde en büyük CUSUM:", round(S[mk["durum"] == "normal"].max(), 2))
kurallar = {"tek ölçüm |z| > 4": z_m.abs() > 4,
            "3 saat üst üste z > 4": (z_m > 4).rolling(3).min() == 1,
            "CUSUM > 10": S > 10}
for ad, al in kurallar.items():
    i = ilk_alarm(al)
    print(f"{ad:22s} ilk alarm: {mk['zaman'][i]:%d.%m %H:%M}  durum: {mk['durum'][i]:13s}"
          f" arızaya kalan: {ariza_saati - i} saat")

# %%
fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
ax[0].plot(mk["zaman"], x, lw=0.6, label="titreşim (mm/s)")
ax[1].plot(mk["zaman"], S, color="tab:red"); ax[1].axhline(10, ls="--", color="gray")
for a in ax:
    a.axvline(mk["zaman"][ariza_saati], color="black", ls=":")
ax[0].legend(); ax[0].set_ylabel("mm/s"); ax[1].set_ylabel("CUSUM")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## 15.9 Laboratuvar: kendi saldırınızı ekleyin
# Test haftasına "alçaktan ve yavaş" bir saldırı eklenir ve iki profil ayarı sınanır:
# elle seçilen k=4 ve Optuna'nın seçtiği k=8.3 (60 dk). Profil yalnızca eğitim haftalarından
# öğrenildiği için test haftasına eklenen saldırı onu etkilemez.

# %%
def saldiri_ekle(veri, baslangic, saat, istek_kat=1.0, ek_mb=0.0):
    """İstekleri `istek_kat` ile çarpar ve her 5 dakikalık dilime `ek_mb` MB giden veri ekler."""
    v = veri.copy()
    s = (v["zaman"] >= baslangic) & (v["zaman"] < pd.Timestamp(baslangic) + pd.Timedelta(hours=saat))
    v.loc[s, "istek"] = (v.loc[s, "istek"] * istek_kat).round()
    v.loc[s, "giden_mb"] = v.loc[s, "giden_mb"] * istek_kat + ek_mb
    v["yeni"] = s                                       # eklenen saldırının dilimleri
    return v

AYARLAR = [("Profil k=4, 30 dk", 4, 30), ("Profil Optuna k=8.3, 60 dk", 8.28, 60), ("Profil k=5, 30 dk", 5, 30)]

def dene(v):
    for ad, k, dilim in AYARLAR:
        alarm = (profil_z(v, "istek", egitim, dilim).abs() > k) | (profil_z(v, "giden_mb", egitim, dilim).abs() > k)
        ilk = v.loc[v["yeni"] & alarm, "zaman"].min()
        print(f"{ad:27s} alarm: {int(alarm[v['yeni']].sum()):2d}/{int(v['yeni'].sum())} dilim   ilk alarm: {ilk}")

print("Yavaş DDoS (26 Mart 14.00, 3 saat, trafik x1.5)")
dene(saldiri_ekle(ag, "2025-03-26 14:00", saat=3, istek_kat=1.5))
print("Gece sızdırması (30 Mart 01.00, 6 saat, her dilime +3 MB)")
dene(saldiri_ekle(ag, "2025-03-30 01:00", saat=6, ek_mb=3))
