# %% [markdown]
# # Bölüm 11 — XGBoost ile Zaman Serisi Tahmini
# Ders notu: notlar/11_xgboost_ile_zaman_serisi_tahmini.md (giriş örneği, 11.4 Python ile XGBoost Uygulaması,
# 11.4.2 Fark Üzerinden Tahmin, 11.4.3 LightGBM notu ve 11.6 Laboratuvar).
# Bu dosya bölümdeki Python kodlarının tamamını içerir.
# Çalıştırma: depo kök dizininden `python Codes/python/ch11_xgboost.py`
# veya VS Code'da hücre hücre (# %%) ya da Colab'da notebook sürümü.
#
# Gerekli paketler: numpy, pandas, matplotlib, scikit-learn, xgboost, lightgbm (11.4.3), statsmodels (11.6); Colab'da hepsi kurulu.

# %%
import numpy as np
import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt

from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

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
# Aynı XGBoost modeli iki hedefle: seviye (yolcu sayısı) ve yıllık fark (y - lag_12). Test yılı 1960.

# %%
df0 = pd.read_csv(veri_yolu("AirPassengers.csv"), parse_dates=["Month"], index_col="Month")
t0 = pd.DataFrame({"y": df0["Passengers"]})
for k in range(1, 13):
    t0[f"lag_{k}"] = t0["y"].shift(k)              # 12 gecikme: seriyi tabloya çevir
t0["ay"] = t0.index.month
t0 = t0.dropna()
X0, y0 = t0.drop(columns="y"), t0["y"]
X0_tr, X0_te, y0_tr, y0_te = X0.iloc[:-12], X0.iloc[-12:], y0.iloc[:-12], y0.iloc[-12:]   # 1960 test
ayar0 = dict(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
p1 = xgb.XGBRegressor(**ayar0).fit(X0_tr, y0_tr).predict(X0_te)                         # hedef: seviye
p2 = X0_te["lag_12"].values + xgb.XGBRegressor(**ayar0).fit(X0_tr, y0_tr - X0_tr["lag_12"]).predict(X0_te)   # hedef: yıllık fark
for ad, p in [("Seviye hedefi", p1), ("Yıllık fark hedefi", p2)]:
    print(f"{ad:18s}  MAE: {(y0_te - p).abs().mean():5.2f}   en büyük tahmin: {p.max():.0f}")
# Beklenen: seviye 31.02 / 545, yıllık fark 19.29 / 596

# %% [markdown]
# ## 11.4 Python ile XGBoost Uygulaması
# ### Tekrarlanabilirlik
# Rastgele örnekleme içeren adımlar için tohum sabitlenir.

# %%
# =============================================================
# 0) TEKRARLANABİLİRLİK
# =============================================================
#
# XGBoost içinde rastgele işlemler vardır (satır ve sütun örnekleme).
# Aynı sonuçları elde etmek için seed ayarlamak gerekir.

SEED = 42
np.random.seed(SEED)

# %% [markdown]
# ### 1) Veri yükleme ve inceleme
# AirPassengers: 1949–1960 aylık yolcu sayıları (144 gözlem).

# %%
# =============================================================
# 1) VERİ YÜKLEME VE İNCELEME
# =============================================================

df = pd.read_csv(veri_yolu('AirPassengers.csv'))

# Sütun adını düzeltelim (bazı sürümlerde '#Passengers' olarak gelir)
if '#Passengers' in df.columns:
    df.rename(columns={'#Passengers': 'Passengers'}, inplace=True)

# Tarih indeksini ayarlayalım
df['Month'] = pd.to_datetime(df['Month'])
df.set_index('Month', inplace=True)

print("Veri seti özeti:")
print(f"  Gözlem sayısı: {len(df)}")
print(f"  Tarih aralığı: {df.index.min()} - {df.index.max()}")
print(f"\n{df.head()}")

# %% [markdown]
# ### 2) Özellik mühendisliği (11.2)
# Gecikmeler, hareketli istatistikler, yıllık değişim ve takvim özellikleri. Her özellik yalnızca geçmiş bilgiden üretilir.

# %%
# =============================================================
# 2) ÖZELLİK MÜHENDİSLİĞİ
# =============================================================
#
# XGBoost zaman serisini doğrudan işleyemez. Veriyi şu formata
# dönüştürmemiz gerekir (bkz. Bölüm 10):
#
#   Özellikler (X)              →  Hedef (y)
#   [lag_1, lag_2, ..., ay]     →  Passengers
#
# ALTIN KURAL: t anındaki bir özellik, yalnızca t anından ÖNCE
# bilinen bilgilerle hesaplanmalıdır. Aksi hâlde model cevabı
# "kopya çeker" (veri sızıntısı, data leakage).

df_features = df.copy()

# ---------------------------------------------------------
# Gecikme (Lag) Özellikleri
# ---------------------------------------------------------
# Geçmiş değerler en önemli özelliklerdir. Mevsimsel veri için
# en az bir tam döngü (12 ay) geriye bakmak faydalıdır.

for lag in range(1, 13):
    df_features[f'lag_{lag}'] = df_features['Passengers'].shift(lag)

# ---------------------------------------------------------
# Hareketli İstatistikler
# ---------------------------------------------------------
# Hareketli ortalama trendi, hareketli standart sapma
# volatiliteyi (dalgalanmayı) yakalar.
#
# shift(1) ile bir dönem kaydırıyoruz çünkü tahmin anında
# o anın değerini bilemeyiz.

df_features['rolling_mean_3'] = df_features['Passengers'].shift(1).rolling(3).mean()
df_features['rolling_mean_6'] = df_features['Passengers'].shift(1).rolling(6).mean()
df_features['rolling_mean_12'] = df_features['Passengers'].shift(1).rolling(12).mean()

df_features['rolling_std_3'] = df_features['Passengers'].shift(1).rolling(3).std()
df_features['rolling_std_12'] = df_features['Passengers'].shift(1).rolling(12).std()

# ---------------------------------------------------------
# Yıllık Değişim (gecikmeli mevsimsel fark)
# ---------------------------------------------------------
# Son bilinen ayın (t-1), bir yıl önceki aynı aya (t-13) göre
# değişimi. Yıllık büyüme hızını yakalar.
# DİKKAT: Passengers(t) - Passengers(t-12) yazsaydık hedef değeri
# özelliğin içine gizlemiş olurduk (veri sızıntısı).

df_features['seasonal_diff'] = (
    df_features['Passengers'].shift(1) - df_features['Passengers'].shift(13)
)

# ---------------------------------------------------------
# Takvim Özellikleri
# ---------------------------------------------------------
# Ay ve çeyrek bilgisi mevsimselliği yakalamaya yardımcı olur.

df_features['month'] = df_features.index.month
df_features['quarter'] = df_features.index.quarter

# Yıl bilgisini normalize edelim (trend için).
# Not: Ağaçlar bu özelliğin eğitimde görmediği değerlerine
# ekstrapolasyon yapamaz (bkz. 11.3).
df_features['year_normalized'] = (
    (df_features.index.year - df_features.index.year.min()) /
    (df_features.index.year.max() - df_features.index.year.min())
)

# ---------------------------------------------------------
# Eksik Değerleri Temizleme
# ---------------------------------------------------------
# Gecikme ve hareketli ortalamalar nedeniyle ilk satırlarda
# NaN oluşur. Bunları çıkarıyoruz.

df_features = df_features.dropna()

print(f"\nÖzellik mühendisliği sonrası:")
print(f"  Gözlem sayısı: {len(df_features)}")
print(f"  Özellik sayısı: {len(df_features.columns) - 1}")

# Özellik ve hedef değişkenleri ayıralım
feature_cols = [col for col in df_features.columns if col != 'Passengers']
X = df_features[feature_cols]
y = df_features['Passengers']

print(f"\nKullanılan özellikler:\n  {feature_cols}")

# %% [markdown]
# ### 3) Eğitim / doğrulama / test ayrımı
# Kronolojik: son 12 ay test, eğitimin son 12 ayı erken durdurma için doğrulama.

# %%
# =============================================================
# 3) EĞİTİM / DOĞRULAMA / TEST AYIRIMI
# =============================================================
#
# Zaman serilerinde kronolojik sıra korunmalıdır (bkz. Bölüm 8).
# Son 12 ay: test. Eğitimin son 12 ayı: erken durdurma için
# doğrulama. Test seti model seçiminde KULLANILMAZ.

test_size = 12
val_size = 12
split_point = len(X) - test_size

X_train, X_test = X.iloc[:split_point], X.iloc[split_point:]
y_train, y_test = y.iloc[:split_point], y.iloc[split_point:]

X_tr_in, X_val = X_train.iloc[:-val_size], X_train.iloc[-val_size:]
y_tr_in, y_val = y_train.iloc[:-val_size], y_train.iloc[-val_size:]

print(f"\nVeri bölümü:")
print(f"  Eğitim: {len(X_train)} gözlem ({y_train.index.min()} - {y_train.index.max()})")
print(f"    (bunun son {val_size} ayı erken durdurma için doğrulama)")
print(f"  Test: {len(X_test)} gözlem ({y_test.index.min()} - {y_test.index.max()})")

# %% [markdown]
# ### 4) Modelin kurulması: erken durdurma ve yeniden eğitim

# %%
# =============================================================
# 4) XGBOOST MODELİNİN KURULMASI VE EĞİTİLMESİ
# =============================================================
#
# Hiperparametrelerin anlamı için 11.1.4'teki tabloya bakınız.
#
# Adım 1: Doğrulama seti üzerinde erken durdurma ile uygun
#         ağaç sayısını bul.
# Adım 2: Bu ağaç sayısıyla modeli tüm eğitim verisinde yeniden eğit.

params = dict(
    learning_rate=0.05,       # Öğrenme oranı (eta)
    max_depth=4,              # Ağaç derinliği
    # subsample ve colsample_bytree kullanılmaz: model rastgelelik içermez ve
    # aynı xgboost sürümüyle her çalıştırmada aynı sonucu verir.
    random_state=SEED,
)

print("\nXGBoost modeli eğitiliyor (erken durdurma)...")
# Not: xgboost 1.6'dan beri early_stopping_rounds kurucuya (XGBRegressor) yazılır;
# eski kodlardaki fit(..., early_stopping_rounds=50) biçimi 2.0'da uyarı,
# 2.1 ve sonrasında TypeError verir.
es_model = xgb.XGBRegressor(n_estimators=1000, early_stopping_rounds=50, **params)
es_model.fit(X_tr_in, y_tr_in, eval_set=[(X_val, y_val)], verbose=False)

best_n = es_model.best_iteration + 1   # best_iteration 0'dan sayar: ağaç sayısı = +1
print(f"Seçilen ağaç sayısı: {best_n}")

model = xgb.XGBRegressor(n_estimators=best_n, **params)
model.fit(X_train, y_train)

# %% [markdown]
# ### 5) Tahmin ve performans değerlendirmesi (11.4.1)
# Ekstrapolasyon kontrolü: testteki en büyük tahmin (552) eğitimdeki tavanın (559) bile altında kalır.

# %%
# =============================================================
# 5) TAHMİN VE PERFORMANS DEĞERLENDİRMESİ
# =============================================================

# Tahminler
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# ---------------------------------------------------------
# Performans metrikleri (tanımlar için bkz. Bölüm 8)
# ---------------------------------------------------------

def calculate_metrics(y_true, y_pred, set_name=""):
    """
    Tahmin performans metriklerini hesaplar.

    MAE: Ortalama mutlak hata - tüm hatalara eşit ağırlık
    RMSE: Kök ortalama kare hata - büyük hataları cezalandırır
    MAPE: Ortalama mutlak yüzde hata - ölçekten bağımsız
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    print(f"\n{set_name} Performansı:")
    print(f"  MAE:  {mae:.2f}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAPE: {mape:.2f}%")

    return mae, rmse, mape

print("\n" + "=" * 50)
print("XGBOOST MODEL PERFORMANSI")
print("=" * 50)

train_mae, train_rmse, train_mape = calculate_metrics(
    y_train, y_train_pred, "Eğitim Seti"
)
test_mae, test_rmse, test_mape = calculate_metrics(
    y_test, y_test_pred, "Test Seti"
)

# Ekstrapolasyon kontrolü: test dönemindeki gerçek değerler
# eğitimde görülen en büyük değeri aşıyor mu?
print(f"\nEğitimdeki en büyük değer : {y_train.max():.0f}")
print(f"Testteki en büyük değer   : {y_test.max():.0f}")
print(f"Testteki en büyük tahmin  : {y_test_pred.max():.0f}")

# %% [markdown]
# ### 6) Özellik önemi

# %%
# =============================================================
# 6) ÖZELLİK ÖNEMİ ANALİZİ
# =============================================================
#
# XGBoost'un avantajlarından biri yorumlanabilirliğidir.
# Hangi özelliklerin tahmine en çok katkı sağladığını görebiliriz.
#
# Bu bilgi şu sorulara yanıt verir:
#   - Hangi gecikmeler daha önemli?
#   - Mevsimsellik mi trend mi baskın?
#   - Gereksiz özellikler var mı?

feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=True)

plt.figure(figsize=(10, 8))
plt.barh(feature_importance['feature'], feature_importance['importance'])
plt.xlabel('Önem Skoru')
plt.title('XGBoost Özellik Önemi')
plt.tight_layout()
plt.show()

print("\nEn önemli 5 özellik:")
print(feature_importance.iloc[::-1].head(5).to_string(index=False))  # en önemliden başlayarak

# %% [markdown]
# ### 7) Tahminlerin görselleştirilmesi

# %%
# =============================================================
# 7) TAHMİNLERİN GÖRSELLEŞTİRİLMESİ
# =============================================================

plt.figure(figsize=(12, 5))

# Tüm gerçek değerler
plt.plot(df.index, df['Passengers'], 'b-', label='Gerçek Değerler', alpha=0.7)

# Eğitim tahminleri
plt.plot(y_train.index, y_train_pred, 'g--', label='Eğitim Tahminleri', alpha=0.5)

# Test tahminleri
plt.plot(y_test.index, y_test_pred, 'r--', label='Test Tahminleri', linewidth=2)

# Test dönemini işaretle
plt.axvline(x=y_test.index[0], color='gray', linestyle=':', alpha=0.7)

plt.xlabel('Tarih')
plt.ylabel('Yolcu Sayısı (bin)')
plt.title(f'XGBoost Tahminleri (Test RMSE: {test_rmse:.2f})')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Test dönemi detaylı görünüm
plt.figure(figsize=(10, 5))
plt.plot(y_test.index, y_test.values, 'b-o', label='Gerçek Değerler', linewidth=2)
plt.plot(y_test.index, y_test_pred, 'r--s', label='XGBoost Tahminleri', linewidth=2)
plt.axhline(y=y_train.max(), color='gray', linestyle=':', label='Eğitimdeki en büyük değer')
plt.xlabel('Tarih')
plt.ylabel('Yolcu Sayısı (bin)')
plt.title('Test Dönemi Detaylı Görünüm')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 8) Zaman serisi çapraz doğrulaması (TimeSeriesSplit, ayrıntısı Bölüm 14)

# %%
# =============================================================
# 8) ÇAPRAZ DOĞRULAMA (TIMESERIESSPLIT)
# =============================================================
#
# Tek bir eğitim/test bölümü yanıltıcı olabilir; test dönemi
# şanslı veya şanssız bir dönem olabilir. TimeSeriesSplit ile
# birden fazla kronolojik bölüm oluşturup modelin tutarlılığını
# ölçeriz (ayrıntısı Bölüm 14'te).
#
# Katlarda erken durdurma yapmıyoruz; doğrulama katını model
# seçiminde kullanmak skorları iyimser gösterir. Bunun yerine
# yukarıda bulunan ağaç sayısını (best_n) sabit tutuyoruz.

print("\n" + "=" * 50)
print("ÇAPRAZ DOĞRULAMA (TimeSeriesSplit)")
print("=" * 50)

tscv = TimeSeriesSplit(n_splits=5)
cv_scores = {'rmse': [], 'mae': [], 'mape': []}

for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train), start=1):
    X_tr, X_va = X_train.iloc[train_idx], X_train.iloc[val_idx]
    y_tr, y_va = y_train.iloc[train_idx], y_train.iloc[val_idx]

    cv_model = xgb.XGBRegressor(n_estimators=best_n, **params)
    cv_model.fit(X_tr, y_tr)
    y_va_pred = cv_model.predict(X_va)

    # Metrikler
    rmse = np.sqrt(mean_squared_error(y_va, y_va_pred))
    mae = mean_absolute_error(y_va, y_va_pred)
    mape = np.mean(np.abs((y_va - y_va_pred) / y_va)) * 100

    cv_scores['rmse'].append(rmse)
    cv_scores['mae'].append(mae)
    cv_scores['mape'].append(mape)

    print(f"Fold {fold}: RMSE={rmse:.2f}, MAE={mae:.2f}, MAPE={mape:.2f}%")

print(f"\nOrtalama Sonuçlar:")
print(f"  RMSE: {np.mean(cv_scores['rmse']):.2f} ± {np.std(cv_scores['rmse']):.2f}")
print(f"  MAE:  {np.mean(cv_scores['mae']):.2f} ± {np.std(cv_scores['mae']):.2f}")
print(f"  MAPE: {np.mean(cv_scores['mape']):.2f}% ± {np.std(cv_scores['mape']):.2f}%")

# %% [markdown]
# ## 11.4.2 Ekstrapolasyon Sorununa Çözüm: Fark Üzerinden Tahmin
# Hedef seviye yerine aylık değişim; tahmin `lag_1` ile toplanarak seviyeye döner.

# %%
# =============================================================
# 9) EKSTRAPOLASYON SORUNUNA ÇÖZÜM: FARK ÜZERİNDEN TAHMİN
# =============================================================
#
# Seviyeyi (Passengers) değil, bir önceki aya göre DEĞİŞİMİ
# tahmin edelim. Değişimin aralığı eğitim ve test döneminde
# benzer olduğundan ağaçlar bu hedefte sınır sorunu yaşamaz.
#
#   hedef:          d(t) = y(t) - y(t-1)
#   geri dönüşüm:   ŷ(t) = y(t-1) + d̂(t)      (y(t-1) = lag_1)

d_train = y_train - X_train['lag_1']

diff_model = xgb.XGBRegressor(n_estimators=best_n, **params)
diff_model.fit(X_train, d_train)

y_test_pred_diff = X_test['lag_1'].values + diff_model.predict(X_test)

print("\n" + "=" * 50)
print("SEVİYE MODELİ vs FARK MODELİ (Test)")
print("=" * 50)
calculate_metrics(y_test, y_test_pred, "Seviye modeli")
calculate_metrics(y_test, y_test_pred_diff, "Fark modeli")
print(f"\nFark modelinin testteki en büyük tahmini: {y_test_pred_diff.max():.0f}")


# %% [markdown]
# ## 11.4.3 Not: LightGBM ile aynı deney
# Bölüm girişindeki seviye / yıllık fark deneyi XGBoost ve LightGBM ile (ortak ayarlar aynı).

# %%
import lightgbm as lgb

ortak = dict(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
for msl in [20, 5]:                                   # 20: LightGBM varsayılanı; 5: Şimdi siz (cevap)
    modeller = {"XGBoost": lambda: xgb.XGBRegressor(**ortak),
                "LightGBM": lambda: lgb.LGBMRegressor(**ortak, min_child_samples=msl, verbose=-1)}
    print("min_child_samples =", msl)
    for ad, kur in modeller.items():
        p1 = kur().fit(X0_tr, y0_tr).predict(X0_te)                                          # hedef: seviye
        p2 = X0_te["lag_12"].values + kur().fit(X0_tr, y0_tr - X0_tr["lag_12"]).predict(X0_te)   # hedef: yıllık fark
        print(f"{ad:8s}  seviye MAE: {(y0_te - p1).abs().mean():5.2f} (en büyük {p1.max():.0f})"
              f"   fark MAE: {(y0_te - p2).abs().mean():5.2f} (en büyük {p2.max():.0f})")
# Beklenen (LightGBM 4.6, XGBoost 3.2):
# 20 -> XGBoost 31.02 (545) / 19.29 (596); LightGBM 50.16 (474) / 15.46 (604)
# 5  -> LightGBM 42.02 (544) / 21.07 (620)

# %% [markdown]
# ## 11.6 Laboratuvar: Tavanı başka bir seride yakalayın
# Mauna Loa CO2 (statsmodels), aylık. Son 5 yıl (1997-2001) test: seviye modeli, iki fark modeli ve mevsimsel naive.
# Şimdi siz: h = 24 ve h = 120 deneyin.

# %%
import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb

co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()   # aylık; 5 eksik ay doldurulur
t = pd.DataFrame({"y": co2})
for k in range(1, 13):
    t[f"lag_{k}"] = t["y"].shift(k)                       # 12 gecikme (Uygulama 11.1.4'teki düzen)
t["ay"] = t.index.month
t = t.dropna()
X, y = t.drop(columns="y"), t["y"]
h = 60                                                    # son 5 yıl (1997-2001) test
X_tr, X_te, y_tr, y_te = X.iloc[:-h], X.iloc[-h:], y.iloc[:-h], y.iloc[-h:]
ayar = dict(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

def fark_modeli(baz):                                     # hedef: y - baz; geri dönüş: baz + tahmin
    m = xgb.XGBRegressor(**ayar).fit(X_tr, y_tr - X_tr[baz])
    return X_te[baz].values + m.predict(X_te)

tahminler = {"Seviye hedefi": xgb.XGBRegressor(**ayar).fit(X_tr, y_tr).predict(X_te),
             "Yıllık fark (lag_12)": fark_modeli("lag_12"),
             "Aylık fark (lag_1)": fark_modeli("lag_1"),
             "Mevsimsel naive": X_te["lag_12"].values}    # geçen yılın aynı ayı
print("eğitimdeki en büyük değer:", round(y_tr.max(), 2), " testteki:", round(y_te.max(), 2))
for ad, p in tahminler.items():
    print(f"{ad:21s} MAE: {np.mean(np.abs(y_te.values - p)):.2f}   en büyük tahmin: {p.max():.2f}")
# Beklenen (Colab, h = 60): seviye 3.55 (en büyük 364.83), yıllık fark 0.67, aylık fark 0.26, mevsimsel naive 1.65
# h = 24: 1.16 / 0.68 / 0.25 / 1.31     h = 120: 6.03 / 0.61 / 0.29 / 1.53
