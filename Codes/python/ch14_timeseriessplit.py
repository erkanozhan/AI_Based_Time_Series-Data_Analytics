# %% [markdown]
# # Bölüm 14 — TimeSeriesSplit: Zaman Serisinde Çapraz Doğrulama
# Ders notu: notlar/14_timeseriessplit_zaman_serisinde_capraz_dogrulama.md (giriş: önce sonucu görelim, 14.3 parametre demosu,
# 14.4 fold içinde ön işleme, 14.5 kapsamlı örnek, 14.6 tahminleri birleştirmek, 14.7 tahmin aralığı, 14.8 laboratuvar).
# Bu dosya bölümdeki Python kodlarının tamamını içerir.
# Çalıştırma: depo kök dizininden `python Codes/python/ch14_timeseriessplit.py`
# veya VS Code'da hücre hücre (# %%) ya da Colab'da notebook sürümü.
#
# Gerekli paketler: numpy, pandas, matplotlib, scikit-learn, statsmodels, tensorflow, xgboost (Colab'da hepsi kurulu).
# Not: 14.4 ve 14.5'te her biri 5 fold'luk GRU eğitimleri yapılır; CPU'da birkaç dakika sürebilir.
# 14.6 ve 14.7 GRU sonuçlarını kullanmaz; 14.5'teki XGBoost ve mevsimsel naive tahminleri (6. adım) yeterlidir.

# %%
# Veri yükleme yardımcısı (tüm bölüm dosyalarında aynı)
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
# Aynı model, aynı veri, aynı metrik; yalnızca bölme biçimi değişiyor.

# %%
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score

seri0 = pd.read_csv(veri_yolu("AirPassengers.csv"))["Passengers"]
X0 = pd.DataFrame({f"lag_{l}": seri0.shift(l) for l in range(1, 13)}).dropna()   # 12 gecikme
y0 = seri0.loc[X0.index]
model0 = RandomForestRegressor(random_state=0)
for ad, cv in [("Rastgele KFold ", KFold(n_splits=5, shuffle=True, random_state=0)),
               ("TimeSeriesSplit", TimeSeriesSplit(n_splits=5, test_size=12))]:
    mae = -cross_val_score(model0, X0, y0, cv=cv, scoring="neg_mean_absolute_error")
    print(f"{ad}  fold MAE'leri {mae.round(1)}  ortalama {mae.mean():.2f}")
# Rastgele KFold   fold MAE'leri [14.4 14.1 15.3 15.3 16. ]  ortalama 15.02
# TimeSeriesSplit  fold MAE'leri [21.  29.9 45.4 30.2 26.3]  ortalama 30.57

# %% [markdown]
# ## 14.3 `TimeSeriesSplit` Parametreleri
# 24 gözlemlik bir dizide üç farklı ayarın fold'ları (Şekil 14.1).

# %%
import numpy as np
from sklearn.model_selection import TimeSeriesSplit

X = np.arange(24).reshape(-1, 1)   # 24 ardışık gözlem (ör. 2 yıllık aylık veri)

def show_folds(tscv, title):
    print(title)
    for k, (tr, te) in enumerate(tscv.split(X), 1):
        print(f"  Fold {k}: eğitim {tr.min():>2}-{tr.max():>2} ({len(tr):>2} gözlem)  "
              f"doğrulama {te.min():>2}-{te.max():>2}")

show_folds(TimeSeriesSplit(n_splits=5), "Genişleyen pencere (varsayılan):")
show_folds(TimeSeriesSplit(n_splits=3, test_size=4, gap=2), "Genişleyen pencere + gap=2:")
show_folds(TimeSeriesSplit(n_splits=4, test_size=4, max_train_size=6, gap=2),
           "Kayan pencere (max_train_size=6) + gap=2:")

# %% [markdown]
# ## 14.4 Her Fold'da Ön İşleme Yalnızca Eğitim Verisiyle Fit Edilmeli
# GRU (Bölüm 13.3) ile 5 fold'lu çapraz doğrulama; her fold'da `MinMaxScaler` yalnızca o fold'un eğitim gözlemleriyle fit edilir ve model sıfırdan kurulur.

# %%
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, GRU, Dense

SEED = 42
tf.keras.utils.set_random_seed(SEED)   # Python, NumPy ve TensorFlow tohumları

df = pd.read_csv(veri_yolu('AirPassengers.csv'), parse_dates=['Month'], index_col='Month')
if '#Passengers' in df.columns:
    df.rename(columns={'#Passengers': 'Passengers'}, inplace=True)
values = df['Passengers'].values.astype('float32').reshape(-1, 1)

look_back = 12

def create_dataset(sequence, look_back=1):
    """Kayan pencere (Bölüm 13.1): look_back geçmiş değer girdi, sonraki değer hedef."""
    X, y = [], []
    for i in range(len(sequence) - look_back):
        X.append(sequence[i:(i + look_back), 0])
        y.append(sequence[i + look_back, 0])
    return np.array(X), np.array(y)

tscv = TimeSeriesSplit(n_splits=5, test_size=12)
fold_rmse = []

for k, (train_idx, val_idx) in enumerate(tscv.split(values), 1):
    # 1) Ölçekleyici YALNIZCA bu fold'un eğitim gözlemleriyle fit edilir
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(values[train_idx])
    scaled = scaler.transform(values)   # dönüşüm tüm seriye uygulanabilir; öğrenilen min/max yalnızca eğitimden

    # 2) Pencereler: i. örneğin hedefi serinin (i + look_back). gözlemidir
    X_all, y_all = create_dataset(scaled, look_back)
    target_idx = np.arange(look_back, len(values))
    tr_mask = target_idx <= train_idx[-1]      # hedefi eğitim döneminde olanlar
    va_mask = np.isin(target_idx, val_idx)     # hedefi doğrulama döneminde olanlar
    X_tr = X_all[tr_mask].reshape(-1, look_back, 1)
    X_va = X_all[va_mask].reshape(-1, look_back, 1)
    y_tr, y_va = y_all[tr_mask], y_all[va_mask]

    # 3) Her fold'da SIFIRDAN yeni bir model (önceki fold'un ağırlıkları taşınmaz)
    model = Sequential([Input(shape=(look_back, 1)), GRU(50), Dense(1)])
    model.compile(loss='mean_squared_error', optimizer='adam')
    model.fit(X_tr, y_tr, epochs=100, batch_size=8, verbose=0)

    # 4) Tahmini orijinal ölçeğe döndürüp hatayı hesapla
    pred = scaler.inverse_transform(model.predict(X_va, verbose=0))
    true = scaler.inverse_transform(y_va.reshape(-1, 1))
    rmse = np.sqrt(mean_squared_error(true, pred))
    fold_rmse.append(rmse)
    print(f"Fold {k}: eğitim {df.index[train_idx[0]]:%Y-%m} - {df.index[train_idx[-1]]:%Y-%m}, "
          f"doğrulama {df.index[val_idx[0]]:%Y-%m} - {df.index[val_idx[-1]]:%Y-%m}, RMSE = {rmse:.2f}")

print(f"\nGRU çapraz doğrulama RMSE: {np.mean(fold_rmse):.2f} ± {np.std(fold_rmse):.2f}")

# %% [markdown]
# ## 14.5 Uygulama: GRU ve XGBoost'u Aynı Fold'larda Karşılaştırmak
# İki model ve bir referans (mevsimsel naive) 14.4'teki beş fold'da (1956-1960'ın her yılı) değerlendirilir.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

import xgboost as xgb

# %% [markdown]
# ### 0) Tekrarlanabilirlik

# %%
# =============================================================
# 0) TEKRARLANABİLİRLİK
# =============================================================
# Ağırlıkların başlangıç değerleri ve alt örneklemler rastgeledir;
# tohumları sabitleyerek sonuçları karşılaştırılabilir kılıyoruz.
SEED = 42
tf.keras.utils.set_random_seed(SEED)   # Python, NumPy ve TensorFlow tohumları
# GPU kullanılıyorsa tam deterministik işlemler için:
# tf.config.experimental.enable_op_determinism()

# %% [markdown]
# ### 1) Veri setini yükleme

# %%
# =============================================================
# 1) VERİ SETİNİ YÜKLEME
# =============================================================
# AirPassengers: 1949-1960 aylık uluslararası havayolu yolcu sayıları (144 gözlem).
# Hem trend hem güçlü mevsimsellik içerdiği için klasik bir karşılaştırma verisidir.
df = pd.read_csv(veri_yolu('AirPassengers.csv'))
df['Month'] = pd.to_datetime(df['Month'])
df.set_index('Month', inplace=True)
if '#Passengers' in df.columns:           # bazı sürümlerde sütun adı farklıdır
    df.rename(columns={'#Passengers': 'Passengers'}, inplace=True)

values = df['Passengers'].values.astype('float32').reshape(-1, 1)
print(f"Toplam gözlem sayısı: {len(df)}")
print(df.describe())

# %% [markdown]
# ### 2) Veriyi görselleştirme

# %%
# =============================================================
# 2) VERİYİ GÖRSELLEŞTİRME
# =============================================================
# Yukarı yönlü trend, 12 aylık mevsimsellik ve zamanla artan varyans
# (Bölüm 2.4: çarpımsal yapı) grafikte açıkça görülür.
plt.figure(figsize=(12, 4))
plt.plot(df.index, df['Passengers'], linewidth=1)
plt.title('Aylık Havayolu Yolcu Sayısı (1949-1960)')
plt.xlabel('Tarih')
plt.ylabel('Yolcu Sayısı (bin)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 3) Ortak fold'lar
# Fold'lar ayların sıra numaraları üzerinden BİR KEZ belirlenir; üç yöntem de aynı listeyi kullanır.

# %%
# =============================================================
# 3) ORTAK FOLD'LAR (14.4 ile aynı)
# =============================================================
tscv = TimeSeriesSplit(n_splits=5, test_size=12)
folds = list(tscv.split(values))          # [(train_idx, val_idx), ...] ay numaraları
for k, (train_idx, val_idx) in enumerate(folds, 1):
    print(f"Fold {k}: eğitim {df.index[train_idx[0]]:%Y-%m} - {df.index[train_idx[-1]]:%Y-%m}, "
          f"doğrulama {df.index[val_idx[0]]:%Y-%m} - {df.index[val_idx[-1]]:%Y-%m}")

def calculate_metrics(y_true, y_pred):
    """RMSE, MAE ve MAPE (tanımlar için Bölüm 8)."""
    y_true, y_pred = np.ravel(y_true), np.ravel(y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return rmse, mae, mape

# %% [markdown]
# ### 4) GRU: her fold'da en iyi epoch'u bul, sonra yeniden eğit
# Erken durdurma, fold'un EĞİTİM kısmının son 12 ayıyla yapılır; fold'un doğrulama yılı hiç kullanılmaz (14.4, Not).

# %%
# =============================================================
# 4) GRU İLE ÇAPRAZ DOĞRULAMA
# =============================================================
look_back = 12     # bir tam mevsimsel döngü
inner_val = 12     # erken durdurma için fold eğitiminin son 12 ayı

def create_dataset(sequence, look_back=1):
    """Kayan pencere (Bölüm 13.1): look_back geçmiş değer girdi, sonraki değer hedef."""
    X, y = [], []
    for i in range(len(sequence) - look_back):
        X.append(sequence[i:(i + look_back), 0])
        y.append(sequence[i + look_back, 0])
    return np.array(X), np.array(y)

# GRU: 2 kapı (güncelleme z, sıfırlama r) + gizli durum; LSTM'den daha az parametre.
def build_gru_model(look_back, units=50, dropout_rate=0.2):
    model = Sequential([
        Input(shape=(look_back, 1)),               # (12 zaman adımı, 1 özellik)
        GRU(units),                                # units: gizli durumun boyutu
        Dropout(dropout_rate),                     # aşırı öğrenmeye karşı
        Dense(1)                                   # tek değerli tahmin
    ])
    model.compile(loss='mean_squared_error', optimizer='adam')
    return model

target_idx = np.arange(look_back, len(values))     # her pencerenin hedef ayı
gru_pred, best_epochs = {}, []

for k, (train_idx, val_idx) in enumerate(folds, 1):
    # Epoch seçimi için doğrulama ayları ölçekleyiciye girmez.
    inner_scaler = MinMaxScaler().fit(values[train_idx[:-inner_val]])
    inner_X, inner_y = create_dataset(inner_scaler.transform(values[train_idx]), look_back)
    inner_X = inner_X.reshape(-1, look_back, 1)

    tf.keras.utils.set_random_seed(SEED)
    model = build_gru_model(look_back)
    early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
    history = model.fit(inner_X[:-inner_val], inner_y[:-inner_val], epochs=200, batch_size=8,
                        validation_data=(inner_X[-inner_val:], inner_y[-inner_val:]),
                        callbacks=[early_stop], verbose=0)
    best_epoch = int(np.argmin(history.history['val_loss'])) + 1
    best_epochs.append(best_epoch)

    # c) Aynı mimari SIFIRDAN, fold'un bütün eğitim verisiyle best_epoch kadar eğitilir
    # a) Ölçekleyici YALNIZCA bu fold'un eğitim aylarıyla fit edilir (14.4)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(values[train_idx])
    X_all, y_all = create_dataset(scaler.transform(values), look_back)
    X_all = X_all.reshape(-1, look_back, 1)        # [örnek, zaman adımı, özellik]
    tr_mask = np.isin(target_idx, train_idx)
    va_mask = np.isin(target_idx, val_idx)
    X_tr, y_tr = X_all[tr_mask], y_all[tr_mask]
    X_va = X_all[va_mask]

    tf.keras.utils.set_random_seed(SEED)
    model = build_gru_model(look_back)
    model.fit(X_tr, y_tr, epochs=best_epoch, batch_size=8, verbose=0)

    # d) Doğrulama yılının tahmini, yolcu sayısı ölçeğinde
    gru_pred[k] = scaler.inverse_transform(model.predict(X_va, verbose=0)).ravel()
    print(f"Fold {k}: {len(X_tr)} eğitim penceresi, "
          f"{len(history.history['loss'])} epoch sürdü, en iyi epoch {best_epoch}")

# %% [markdown]
# ### 5) XGBoost için özellik mühendisliği (Bölüm 11)

# %%
# =============================================================
# 5) XGBOOST İÇİN ÖZELLİK MÜHENDİSLİĞİ (Bölüm 11)
# =============================================================
# Ağaç modelleri seriyi doğrudan işleyemez; geçmişi özelliklere çeviririz.
# KURAL: t anındaki satırın özellikleri yalnızca t-1 ve öncesinden gelmelidir.
def tahmin_ozellikleri(seri):
    past = seri.shift(1)
    features = pd.DataFrame(index=seri.index)
    for lag in range(1, 13):
        features[f'lag_{lag}'] = seri.shift(lag)
    for period in (3, 6, 12):
        features[f'rolling_mean_{period}'] = past.rolling(period).mean()
    for period in (3, 12):
        features[f'rolling_std_{period}'] = past.rolling(period).std()
    features['seasonal_diff'] = past - past.shift(12)
    features['month'] = seri.index.month
    features['quarter'] = seri.index.quarter
    features['year'] = seri.index.year
    return features


df_features = tahmin_ozellikleri(df['Passengers'])
df_features.insert(0, 'Passengers', df['Passengers'])

# Gecikmeler nedeniyle ilk satırlarda oluşan eksik değerleri at
df_features = df_features.dropna()
feature_cols = [col for col in df_features.columns if col != 'Passengers']
print(f"\nÖzellik mühendisliği sonrası gözlem sayısı: {len(df_features)}")
print(f"Özellik sayısı: {len(feature_cols)}")

X = df_features[feature_cols]
y = df_features['Passengers']

# %% [markdown]
# ### 6) XGBoost ve mevsimsel naive: aynı fold'lar
# Satırlar tarihle seçilir; böylece XGBoost'un doğrulama ayları GRU'nunkilerle birebir aynıdır.

# %%
# =============================================================
# 6) XGBOOST VE MEVSİMSEL NAIVE İLE ÇAPRAZ DOĞRULAMA
# =============================================================
# Ağaç modelleri ölçekleme gerektirmez; bu yüzden fold içinde fit edilecek
# bir ön işleme adımı yoktur. Erken durdurma da kullanmıyoruz.
xgb_pred, naive_pred, xgb_models = {}, {}, {}

for k, (train_idx, val_idx) in enumerate(folds, 1):
    train_end = df.index[train_idx[-1]]                  # eğitimin son ayı
    val_dates = df.index[val_idx]                        # doğrulama yılının ayları
    X_tr, y_tr = X.loc[:train_end], y.loc[:train_end]

    # Her fold'da sıfırdan yeni model
    model_xgb = xgb.XGBRegressor(
        n_estimators=500,        # ağaç sayısı
        learning_rate=0.05,      # her ağacın katkı oranı
        max_depth=4,             # ağaç derinliği
        # subsample/colsample_bytree kullanılmaz: sonuçlar rastgelelik içermez
        random_state=SEED
    )
    model_xgb.fit(X_tr, y_tr)
    xgb_models[k] = model_xgb
    xgb_pred[k] = model_xgb.predict(X.loc[val_dates])

    # Mevsimsel naive: "bu ay = geçen yılın aynı ayı" (model gerekmez)
    naive_pred[k] = values[val_idx - 12].ravel()
    print(f"Fold {k}: XGBoost eğitimi {len(X_tr)} gözlem "
          f"({X_tr.index[0]:%Y-%m} - {X_tr.index[-1]:%Y-%m})")

# %% [markdown]
# ### 7) Fold fold sonuçlar ve ortalama ± standart sapma

# %%
# =============================================================
# 7) SONUÇ TABLOSU
# =============================================================
models = {'GRU': gru_pred, 'XGBoost': xgb_pred, 'Mevsimsel naive': naive_pred}
rows = []
for k, (train_idx, val_idx) in enumerate(folds, 1):
    y_true = values[val_idx].ravel()
    for name, pred in models.items():
        rmse, mae, mape = calculate_metrics(y_true, pred[k])
        rows.append({'fold': k, 'yıl': df.index[val_idx[0]].year, 'model': name,
                     'RMSE': rmse, 'MAE': mae, 'MAPE': mape})
results = pd.DataFrame(rows)

rmse_table = results.pivot(index='yıl', columns='model', values='RMSE')[list(models)]
rmse_table['GRU - XGBoost'] = rmse_table['GRU'] - rmse_table['XGBoost']
print("\nFOLD BAŞINA RMSE")
print(rmse_table.round(2).to_string())

print(f"\n{'Model':<16} {'RMSE':>15} {'MAE':>15} {'MAPE':>16}")
for name in models:
    r = results[results['model'] == name]
    print(f"{name:<16} " + " ".join(
        f"{r[m].mean():>7.2f} ± {r[m].std(ddof=0):<5.2f}" for m in ['RMSE', 'MAE']) +
        f"  {r['MAPE'].mean():>5.2f}% ± {r['MAPE'].std(ddof=0):.2f}%")

diff = rmse_table['GRU - XGBoost']
print(f"\nGRU, XGBoost'tan {int((diff < 0).sum())} fold'da daha iyi, "
      f"{int((diff > 0).sum())} fold'da daha kötü; fark ortalaması {diff.mean():.2f}")
print(f"GRU fold'larındaki en iyi epoch'lar: {best_epochs}")

# %% [markdown]
# ### 8) Grafikler: fold başına RMSE ve doğrulama yıllarının tahminleri

# %%
# =============================================================
# 8) GRAFİKLER
# =============================================================
# Doğrulama yılları ardışık olduğu için beş fold'un tahminleri
# 1956-1960 boyunca kesintisiz bir "fold dışı tahmin" çizgisi oluşturur.
val_all = np.concatenate([val_idx for _, val_idx in folds])

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
rmse_table[list(models)].plot.bar(ax=axes[0], rot=0)
axes[0].set_title('Fold başına RMSE (doğrulama yılı)')
axes[0].set_ylabel('RMSE')
axes[1].plot(df.index[val_all], values[val_all], 'k-', label='Gerçek', linewidth=2)
for name, pred in models.items():
    axes[1].plot(df.index[val_all], np.concatenate([pred[k] for k in pred]), '--', label=name)
axes[1].set_title('Fold dışı tahminler (1956-1960)')
axes[1].set_ylabel('Yolcu Sayısı')
for ax in axes:
    ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# ### 9) Özellik önemi (son fold'un XGBoost modeli)

# %%
# =============================================================
# 9) ÖZELLİK ÖNEMİ
# =============================================================
# model_xgb, döngünün son turunda (eğitim 1950-02 - 1959-12) eğitilen modeldir.
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': model_xgb.feature_importances_
}).sort_values('importance', ascending=True)

plt.figure(figsize=(10, 8))
plt.barh(feature_importance['feature'], feature_importance['importance'])
plt.xlabel('Önem Skoru'); plt.title('XGBoost Özellik Önemi (Fold 5)')
plt.tight_layout()
plt.show()

print("\nEn önemli 5 özellik:")
print(feature_importance.iloc[::-1].head(5).to_string(index=False))  # en önemliden başlayarak

# %% [markdown]
# ## 14.6 Tahminleri Birleştirmek
# XGBoost (yukarıdaki 6. adım), mevsimsel naive ve Holt-Winters aynı beş fold'da; ardından basit ortalama ve medyan birleşimleri.
# Her bileşen fold başında 12 ayı birden tahmin eder.

# %%
# =============================================================
# 14.6 TAHMİNLERİ BİRLEŞTİRMEK
# =============================================================
from statsmodels.tsa.holtwinters import ExponentialSmoothing

seri = df['Passengers'].values.astype(float)
hw_pred, xgb_sabit = {}, {}
for k, (train_idx, val_idx) in enumerate(folds, 1):
    # Holt-Winters (Bölüm 7.8): toplamsal trend, çarpımsal mevsimsellik.
    # Parametreler YALNIZCA fold'un eğitim aylarıyla kestirilir; doğrulama yılı 12 adım ileri tahmin edilir.
    hw = ExponentialSmoothing(seri[train_idx], trend='add', seasonal='mul', seasonal_periods=12,
                              initialization_method='estimated').fit()
    hw_pred[k] = hw.forecast(len(val_idx))

    gecmis = df['Passengers'].iloc[train_idx[-13:]].astype(float).copy()
    for tarih in df.index[val_idx]:
        gecmis.loc[tarih] = np.nan
        girdi = tahmin_ozellikleri(gecmis.iloc[-14:]).iloc[[-1]]
        gecmis.loc[tarih] = xgb_models[k].predict(girdi)[0]
    xgb_sabit[k] = gecmis.iloc[-len(val_idx):].to_numpy()

birlesik = {}
for k in hw_pred:
    uc = np.vstack([xgb_sabit[k], naive_pred[k], hw_pred[k]])   # 3 x 12: her satır bir model
    birlesik[k] = {'XGBoost': xgb_sabit[k], 'Mevs. naive': naive_pred[k], 'Holt-Winters': hw_pred[k],
                   'Ort(XGB, HW)': (xgb_sabit[k] + hw_pred[k]) / 2,      # basit ortalama
                   'Ort(3 model)': uc.mean(axis=0),
                   'Medyan(3 model)': np.median(uc, axis=0)}

mae_rows = {}
for k, (train_idx, val_idx) in enumerate(folds, 1):
    y_true = values[val_idx].ravel()
    mae_rows[df.index[val_idx[0]].year] = {ad: np.mean(np.abs(y_true - p)) for ad, p in birlesik[k].items()}
mae_table = pd.DataFrame(mae_rows).T
mae_table.loc['ortalama'] = mae_table.iloc[:5].mean()
mae_table.loc['std'] = mae_table.iloc[:5].std(ddof=0)
print("SABİT BAŞLANGIÇ: FOLD BAŞINA MAE")
print(mae_table.round(2).to_string())

# Hatalar ne kadar birbirini götürüyor? (ters işaretli aylar ve hata korelasyonu)
e_xgb = np.concatenate([values[v].ravel() - xgb_sabit[k] for k, (_, v) in enumerate(folds, 1)])
e_hw = np.concatenate([values[v].ravel() - hw_pred[k] for k, (_, v) in enumerate(folds, 1)])
print(f"\nXGBoost ve HW hatalarının ters işaretli olduğu ay: {np.sum(np.sign(e_xgb) != np.sign(e_hw))} / 60, "
      f"hata korelasyonu: {np.corrcoef(e_xgb, e_hw)[0, 1]:.2f}")
print(f"Ortalama hata (yanlılık): XGBoost {e_xgb.mean():.2f}, HW {e_hw.mean():.2f}")

# %% [markdown]
# ## 14.7 Makine Öğrenmesi Modellerinde Tahmin Aralığı
# ### a) Bölünmüş konformal tahmin
# Kalibrasyon kümesi: 1956-1959 fold'larının fold dışı hataları (her ay, onu görmemiş bir modelle tahmin edildi).
# Test: 1960 (Fold 5'in modeli, eğitim 1950-02 - 1959-12).

# %%
# =============================================================
# 14.7a BÖLÜNMÜŞ KONFORMAL TAHMİN
# =============================================================
y_val = {k: values[val_idx].ravel() for k, (_, val_idx) in enumerate(folds, 1)}

def konformal_q(skor, alpha):
    """Skorların ceil((n+1)(1-alpha)). en küçüğü; n yetmezse sonsuz."""
    n = len(skor)
    r = int(np.ceil((n + 1) * (1 - alpha)))
    return np.sort(skor)[r - 1] if r <= n else np.inf

def aralik_ozeti(y_true, alt, ust):
    """Kapsama (aralığın içine düşen ay sayısı) ve ortalama genişlik."""
    icinde = (y_true >= alt) & (y_true <= ust)
    return int(icinde.sum()), float(np.mean(ust - alt))

def ortalama_aralik_skoru(y_true, alt, ust, alpha):
    disari = np.maximum(alt - y_true, 0) + np.maximum(y_true - ust, 0)
    return np.mean(ust - alt + 2 / alpha * disari)

# Sabit modelle 1956–1959 kalibrasyonu ve 1960 testi.
kal_tarihleri = df.index[np.concatenate([v for _, v in folds[:-1]])]
test_tarihleri = df.index[folds[-1][1]]
sabit_model = xgb_models[1]
sabit_kal = np.abs(y.loc[kal_tarihleri] - sabit_model.predict(X.loc[kal_tarihleri]))
sabit_tahmin = sabit_model.predict(X.loc[test_tarihleri])
q = konformal_q(sabit_kal.to_numpy(), 0.2)
kap, gen = aralik_ozeti(y_val[5], sabit_tahmin - q, sabit_tahmin + q)
skor = ortalama_aralik_skoru(y_val[5], sabit_tahmin - q, sabit_tahmin + q, 0.2)
print(f"Sabit model, %80 nominal: 1960 kapsama {kap}/12, genişlik {gen:.2f}, aralık skoru {skor:.2f}")

# Kayan ampirik örnekte model yenilenir. Kapsama testte ölçülür.
kal = np.concatenate([y_val[k] - xgb_pred[k] for k in range(1, 5)])   # 48 fold dışı hata
print(f"Kalibrasyon: {len(kal)} hata (1956-1959)")
for alpha in [0.2, 0.1, 0.05]:
    q = konformal_q(np.abs(kal), alpha)
    alt, ust = xgb_pred[5] - q, xgb_pred[5] + q
    kap, gen = aralik_ozeti(y_val[5], alt, ust)
    skor = ortalama_aralik_skoru(y_val[5], alt, ust, alpha)
    print(f"%{100 * (1 - alpha):.0f} aralık: q = {q:6.2f}  1960 kapsama {kap}/12  "
          f"genişlik {gen:6.2f}  aralık skoru {skor:6.2f}")

# Kayan kalibrasyon: 1959'u yalnızca 1956-1958 hatalarıyla kalibre et
q59 = konformal_q(np.abs(np.concatenate([y_val[k] - xgb_pred[k] for k in range(1, 4)])), 0.2)
kap, gen = aralik_ozeti(y_val[4], xgb_pred[4] - q59, xgb_pred[4] + q59)
print(f"\n1959 (%80, kalibrasyon 1956-1958): q = {q59:.2f}  kapsama {kap}/12  genişlik {gen:.2f}")
print("1959 hataları (gerçek - tahmin):", np.round(y_val[4] - xgb_pred[4], 1))

# Göreli skor: |hata| / tahmin -> aralık tahminle orantılı genişler
for test_k in [4, 5]:
    rel = np.concatenate([np.abs(y_val[k] - xgb_pred[k]) / xgb_pred[k] for k in range(1, test_k)])
    qr = konformal_q(rel, 0.2)
    kap, gen = aralik_ozeti(y_val[test_k], xgb_pred[test_k] * (1 - qr), xgb_pred[test_k] * (1 + qr))
    print(f"Göreli skor, %80, {1955 + test_k}: q = {qr:.4f}  kapsama {kap}/12  ortalama genişlik {gen:.2f}")

# Yanlış kalibrasyon: eğitim (örneklem içi) artıkları
train_end = df.index[folds[-1][0][-1]]                 # 1959-12
model_son = xgb.XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=4, random_state=SEED)
model_son.fit(X.loc[:train_end], y.loc[:train_end])
ic_artik = np.abs(y.loc[:train_end].values - model_son.predict(X.loc[:train_end]))
q_ic = konformal_q(ic_artik, 0.2)
kap, gen = aralik_ozeti(y_val[5], xgb_pred[5] - q_ic, xgb_pred[5] + q_ic)
print(f"\nEğitim artıklarıyla (YANLIŞ) %80: q = {q_ic:.2f}  1960 kapsama {kap}/12")

# %% [markdown]
# ### b) Kantil (pinball) kaybıyla aralık: %10 ve %90 kantilleri için iki ayrı model
# scikit-learn `GradientBoostingRegressor(loss='quantile')`; ayarlar 14.5'teki XGBoost ile aynı. Eğitim 1950-02 - 1959-12, test 1960.

# %%
# =============================================================
# 14.7b KANTİL REGRESYONU
# =============================================================
from sklearn.ensemble import GradientBoostingRegressor

X_tr, y_tr = X.loc[:train_end], y.loc[:train_end]
X_1960 = X.loc[df.index[folds[-1][1]]]
kantil = {}
for tau in [0.1, 0.9]:
    m = GradientBoostingRegressor(loss='quantile', alpha=tau, n_estimators=500,
                                  learning_rate=0.05, max_depth=4, random_state=SEED)
    m.fit(X_tr, y_tr)
    kantil[tau] = (m.predict(X_tr), m.predict(X_1960))      # (eğitim, 1960)

kap_tr = np.mean((y_tr.values >= kantil[0.1][0]) & (y_tr.values <= kantil[0.9][0]))
print(f"Eğitim döneminde kapsama: %{100 * kap_tr:.1f}  genişlik {np.mean(kantil[0.9][0] - kantil[0.1][0]):.2f}")
kap, gen = aralik_ozeti(y_val[5], kantil[0.1][1], kantil[0.9][1])
print(f"1960 kapsama: {kap}/12  ortalama genişlik {gen:.2f}  "
      f"(altında kalan {np.sum(y_val[5] < kantil[0.1][1])}, üstüne çıkan {np.sum(y_val[5] > kantil[0.9][1])})")
print("Alt sınır:", np.round(kantil[0.1][1], 1))
print("Üst sınır:", np.round(kantil[0.9][1], 1))
print("Gerçek   :", y_val[5])

# Aynı deney XGBoost'un kantil amacıyla (aynı ayarlar, iki ayrı model)
xq = {tau: xgb.XGBRegressor(objective='reg:quantileerror', quantile_alpha=tau, n_estimators=500,
                            learning_rate=0.05, max_depth=4, random_state=SEED).fit(X_tr, y_tr).predict(X_1960)
      for tau in [0.1, 0.9]}
alt, ust = np.minimum(xq[0.1], xq[0.9]), np.maximum(xq[0.1], xq[0.9])
kap, gen = aralik_ozeti(y_val[5], alt, ust)
print(f"\nXGBoost kantil: 1960 kapsama {kap}/12  ortalama genişlik {gen:.2f}  "
      f"alt > üst olan ay (kantil çaprazlaması): {np.sum(xq[0.1] > xq[0.9])}")

# %% [markdown]
# ### c) 1960: iki aralık yan yana

# %%
q80 = konformal_q(np.abs(kal), 0.2)
tarih = df.index[folds[-1][1]]
plt.figure(figsize=(10, 4))
plt.plot(tarih, y_val[5], 'k-o', label='Gerçek')
plt.plot(tarih, xgb_pred[5], 'C0--', label='XGBoost tahmini')
plt.fill_between(tarih, xgb_pred[5] - q80, xgb_pred[5] + q80, color='C0', alpha=0.2, label='Kayan kalibrasyon %80')
plt.plot(tarih, kantil[0.1][1], 'C3:', label='Kantil %10 / %90')
plt.plot(tarih, kantil[0.9][1], 'C3:')
plt.title('1960: kayan kalibrasyon ve kantil regresyonu')
plt.ylabel('Yolcu Sayısı'); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 14.8 Laboratuvar: Bir Karşılaştırma Raporu Hazırlayın
# Ridge (Pipeline içinde ölçekli), rastgele orman ve mevsimsel naive aynı beş fold'da; fold fold MAE ve eşleşmiş fark.

# %%
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

seri8 = pd.read_csv(veri_yolu("AirPassengers.csv"), parse_dates=["Month"], index_col="Month")["Passengers"]
X8 = pd.DataFrame({f"lag_{l}": seri8.shift(l) for l in range(1, 13)}).dropna()   # 12 gecikme
y8 = seri8.loc[X8.index]

def karsilastirma_raporu(cv):
    modeller = {"Ridge": make_pipeline(StandardScaler(), Ridge()),
                "RF": RandomForestRegressor(random_state=0)}
    satirlar = []
    for tr, va in cv.split(X8):
        satir = {"yil": y8.index[va[0]].year,                                    # doğrulama yılı
                 "Snaive": (y8.iloc[va] - X8["lag_12"].iloc[va]).abs().mean()}  # referans
        for ad, m in modeller.items():
            m.fit(X8.iloc[tr], y8.iloc[tr])                                       # her fold'da sıfırdan
            satir[ad] = (y8.iloc[va] - m.predict(X8.iloc[va])).abs().mean()       # MAE
        satirlar.append(satir)
    rapor = pd.DataFrame(satirlar).set_index("yil")
    rapor["Ridge-RF"] = rapor["Ridge"] - rapor["RF"]       # eşleşmiş fark: eksiyse Ridge kazanır
    print(rapor.round(2))
    print(rapor.mean().round(2))
    print("Ridge'in RF'yi yendiği yıl:", (rapor["Ridge-RF"] < 0).sum(), "/", len(rapor))
    return rapor

rapor = karsilastirma_raporu(TimeSeriesSplit(n_splits=5, test_size=12))
# Ortalamalar: Snaive 38.43, Ridge 15.13, RF 30.57; Ridge 5 yılın 5'inde kazanır.

# %% [markdown]
# ### Şimdi siz (cevap): kayan pencere (son 24 ay) ve 10 fold

# %%
_ = karsilastirma_raporu(TimeSeriesSplit(n_splits=5, test_size=12, max_train_size=24))
# Ortalamalar: Ridge 32.08, RF 32.95; Ridge yalnızca 2 yılda kazanır.
_ = karsilastirma_raporu(TimeSeriesSplit(n_splits=10, test_size=12))
# Ortalamalar: Snaive 33.93, Ridge 15.30, RF 26.91; Ridge 10 yılın 9'unda kazanır.
