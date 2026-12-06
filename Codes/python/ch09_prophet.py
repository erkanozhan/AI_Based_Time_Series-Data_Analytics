# %% [markdown]
# # Bölüm 9 — Facebook Prophet ile `AirPassengers` Tahmini
# Ders notu: notlar/09_facebook_prophet.md, Bölüm 9. Bu dosya bölümdeki Python kodlarının tamamını içerir
# (giriş örneği, 9.1-9.3 ve 9.5 Laboratuvar).
# Çalıştırma: depo kök dizininden `python Codes/python/ch09_prophet.py`
# veya VS Code'da hücre hücre (# %%) ya da Colab'da notebook sürümü.
# Kurulum: `pip install prophet` (Colab'da genellikle hazır kuruludur).

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_URL = "https://raw.githubusercontent.com/erkanozhan/AI_Based_Time_Series-Data_Analytics/main/data/"

def veri_yolu(dosya):
    """Veriyi önce yerel data/ klasöründe arar; bulamazsa GitHub'dan okur (Colab için)."""
    for aday in (Path("data") / dosya, Path("../data") / dosya, Path("../../data") / dosya):
        if aday.exists():
            return str(aday)
    return DATA_URL + dosya

# %% [markdown]
# ## Giriş: Önce sonucu görelim
# Model 1949-1959'u görüyor, 1960'ın 12 ayını tahmin ediyor (Bölüm 8'deki deneyin Prophet'lı hâli).

# %%
import logging; logging.getLogger("cmdstanpy").disabled = True   # Stan'in bilgi satırlarını gizler

df0 = pd.read_csv(veri_yolu("AirPassengers.csv"))
df0.columns = ["ds", "y"]                       # Prophet'ın beklediği sütun adları
df0["ds"] = pd.to_datetime(df0["ds"])
train0, test0 = df0.iloc[:-12], df0.iloc[-12:]  # 1949-1959 eğitim, 1960 test
m0 = Prophet(seasonality_mode="multiplicative").fit(train0)
fc0 = m0.predict(test0[["ds"]])                 # 1960'ın 12 ayı
print("Prophet MAE:", round(np.mean(np.abs(test0["y"].values - fc0["yhat"].values)), 2))   # Colab: 21.68
print(fc0[["ds", "trend", "yhat"]].iloc[[6]].round(1))   # Temmuz 1960 (Colab): trend 462.5, yhat 569.6

# %% [markdown]
# ## 9.1.1 Lojistik büyüme trendi (kısa örnek)
# Varsayımsal 700 bin yolcu üst sınırı; `cap` sütunu hem eğitim hem gelecek tablosunda olmalıdır.

# %%
df = pd.read_csv(veri_yolu('AirPassengers.csv'))
df.columns = ['ds', 'y']
df['ds'] = pd.to_datetime(df['ds'])
df['cap'] = 700                                   # üst sınır, eğitim tablosunda
m = Prophet(growth='logistic', seasonality_mode='multiplicative', daily_seasonality=False)
m.fit(df)
future = m.make_future_dataframe(periods=240, freq='MS')   # 20 yıl ileri (1980 sonuna kadar)
future['cap'] = 700                               # ... ve gelecek tablosunda
fc = m.predict(future).set_index('ds')
print(fc['trend'].iloc[[0, 143, 263, 383]].round(1))
print("en büyük yhat:", round(fc['yhat'].max(), 1))

# %% [markdown]
# ## 9.2 Python ile uygulama
# Prophet, tarih sütununun `ds`, değer sütununun `y` adını taşımasını bekler.
# Önce varsayılan (toplamsal) modeli tüm veriyle eğitip 12 ay ileriye tahmin yapıyoruz.

# %%
# Veri setini yükleyelim. Orijinal CSV dosyasında sütun isimleri 'Month' ve 'Passengers'.
df = pd.read_csv(veri_yolu('AirPassengers.csv'))

# Prophet'ın gerektirdiği şekilde sütun isimlerini 'ds' ve 'y' olarak değiştirelim.
df.columns = ['ds', 'y']

# Prophet, 'ds' sütununun tarih-zaman nesneleri içerdiğinden emin olmak ister.
# Bu yüzden pandas'ın to_datetime fonksiyonu ile bu dönüşümü yapıyoruz.
df['ds'] = pd.to_datetime(df['ds'])

# Şimdi modelimizi oluşturalım.
# AirPassengers verisi aylık olduğu ve yıllık bir döngüye sahip olduğu için
# yearly_seasonality=True parametresini kullanıyoruz.
# Günlük döngüyü açıkça kapatıyoruz; haftalık döngüyü Prophet aylık veride zaten
# kendiliğinden kapatır (varsayılan ayar 'auto').
m = Prophet(yearly_seasonality=True, daily_seasonality=False)

# fit() metodu ile modelimizi hazırladığımız veri setine eğitiyoruz.
# Bu aşamada Prophet, veriden trendi ve mevsimsel desenleri öğrenir.
m.fit(df)

# Tahmin yapabilmek için gelecekteki tarihleri içeren bir veri çerçevesine ihtiyacımız var.
# Prophet bu işlemi make_future_dataframe metodu ile bizim için kolaylaştırır.
# periods=12 ile 12 dönem (ay) ileriye, freq='MS' ile de her ayın başına
# denk gelecek şekilde tarihler oluşturmasını söylüyoruz.
future = m.make_future_dataframe(periods=12, freq='MS')

# predict() metodu, oluşturduğumuz bu gelecek tarihleri alır ve her bir tarih için
# bir tahmin üretir. Belirsizlik aralığı rastgele simülasyonla hesaplandığı için
# aynı sonuçları almak üzere rastgele sayı üretecini sabitliyoruz.
np.random.seed(42)
forecast = m.predict(future)

# Tahmin sonuçları oldukça detaylı bir veri çerçevesi olarak döner.
# Bizi en çok ilgilendiren sütunlar şunlardır:
# 'ds': Tarih
# 'yhat': Modelin yaptığı tahmin
# 'yhat_lower' ve 'yhat_upper': Tahminin belirsizlik aralığı. Model, gerçek değerin
# büyük olasılıkla bu iki sınır arasında olacağını öngörür.
print("--- Tahmin Sonuçları (Son 12 Ay) ---")
print(forecast.set_index('ds')[['yhat', 'yhat_lower', 'yhat_upper']].tail(12).round(1))

# %%
# Prophet'ın en güzel yanlarından biri, sonuçları görselleştirmek için
# kendi içerisinde hazır fonksiyonlar sunmasıdır.
# plot() fonksiyonu, geçmiş verileri, tahminleri ve belirsizlik aralığını çizer.
fig1 = m.plot(forecast)
plt.title('Prophet ile Yolcu Sayısı Tahmini')
plt.xlabel('Tarih')
plt.ylabel('Yolcu Sayısı')
plt.show()

# plot_components() fonksiyonu ise modelin öğrendiği bileşenleri ayrı ayrı görmemizi sağlar.
# Bu, serinin yapısını anlamak için çok değerlidir.
# Trend grafiği, yolcu sayısındaki genel artışı gösterir.
# Yıllık mevsimsellik grafiği ise hangi aylarda artış, hangilerinde azalış olduğunu net bir şekilde ortaya koyar.
fig2 = m.plot_components(forecast)
plt.show()

# %% [markdown]
# ## 9.3 Test setiyle değerlendirme
# Son 12 ay (1960) test seti; toplamsal ve çarpımsal modeller MAE, RMSE ve MAPE ile karşılaştırılır.

# %%
df = pd.read_csv(veri_yolu('AirPassengers.csv'))
df.columns = ['ds', 'y']
df['ds'] = pd.to_datetime(df['ds'])

# Zamansal ayrım: son 12 ay (1960) test seti. Veri KARIŞTIRILMAZ.
train = df.iloc[:-12]
test = df.iloc[-12:]

sonuclar = {}
for mod in ['additive', 'multiplicative']:
    model = Prophet(seasonality_mode=mod,
                    yearly_seasonality=True,
                    weekly_seasonality=False,
                    daily_seasonality=False)
    model.fit(train)  # Model test dönemini hiç görmez

    # Eğitim verisinin sonundan itibaren 12 ay ileriye tahmin
    future = model.make_future_dataframe(periods=12, freq='MS')
    forecast = model.predict(future)
    tahmin = forecast['yhat'].iloc[-12:].values

    gercek = test['y'].values
    mae = mean_absolute_error(gercek, tahmin)
    rmse = np.sqrt(mean_squared_error(gercek, tahmin))
    mape = np.mean(np.abs((gercek - tahmin) / gercek)) * 100
    sonuclar[mod] = {'MAE': mae, 'RMSE': rmse, 'MAPE (%)': mape}

# İki modelin metriklerini tablo hâlinde yazdıralım
print(pd.DataFrame(sonuclar).T.round(2))

# %% [markdown]
# ### Kayan test penceresi: `cross_validation()`
# Çarpımsal model 1958, 1959 ve 1960 yıllarında ayrı ayrı sınanır.
# Not: `performance_metrics()` mape sütununu oran olarak verir (0.0575 = %5.75).

# %%
from prophet.diagnostics import cross_validation, performance_metrics

m = Prophet(seasonality_mode='multiplicative', daily_seasonality=False)
m.fit(df)                                    # df: 1949-1960, 144 ay
df_cv = cross_validation(m, initial='2922 days', period='365 days', horizon='365 days')
print(df_cv.groupby('cutoff').size())        # her kesim noktası için 12 test ayı
print(performance_metrics(df_cv, rolling_window=1)[['mae', 'rmse', 'mape']])
mae_yil = (df_cv['y'] - df_cv['yhat']).abs().groupby(df_cv['cutoff']).mean()
print(mae_yil.round(2))                      # her test yılının MAE'si


# %% [markdown]
# ## 9.5 Laboratuvar: Prophet'ı saatlik veride ayarlayın
# Sentetik ağ trafiği (data/ag_trafigi.csv) saatliğe çevrilir; son 7 gün (168 saat) test edilir.
# Üç adım: varsayılan model, hafta içi/hafta sonu için koşullu günlük desen, olay saatlerini eğitimden çıkarmak.
# Referans: haftalık naive (her saat = geçen haftanın aynı saati).

# %%
import numpy as np
import pandas as pd
from prophet import Prophet
import logging; logging.getLogger("cmdstanpy").disabled = True

v = pd.read_csv(veri_yolu("ag_trafigi.csv"), parse_dates=["zaman"])
saat = v.set_index("zaman").resample("h").agg({"istek": "sum", "etiket": "max"})   # 5 dk -> saatlik
df = saat.reset_index().rename(columns={"zaman": "ds", "istek": "y"})
df["hafta_sonu"] = df["ds"].dt.dayofweek >= 5              # Cumartesi ve Pazar
df["hafta_ici"] = ~df["hafta_sonu"]                        # ~: "değil"
train, test = df.iloc[:-168], df.iloc[-168:]               # son 7 gün (168 saat) test

def mae(tahmin):
    return round(np.mean(np.abs(test["y"].values - np.asarray(tahmin))), 1)

def kosullu_model():                                       # hafta içi ve hafta sonu için ayrı günlük desen
    m = Prophet(daily_seasonality=False)
    m.add_seasonality(name="gunluk_ici", period=1, fourier_order=10, condition_name="hafta_ici")
    m.add_seasonality(name="gunluk_sonu", period=1, fourier_order=10, condition_name="hafta_sonu")
    return m

m1 = Prophet().fit(train[["ds", "y"]])                     # 1) varsayılan: günlük + haftalık
m2 = kosullu_model().fit(train)                            # 2) koşullu günlük desen
temiz = train.copy()
temiz.loc[temiz["etiket"] == 1, "y"] = np.nan              # 3) olay saatlerini eğitimden çıkar
m3 = kosullu_model().fit(temiz)

tahminler = {"1) Varsayılan Prophet": m1.predict(test[["ds"]])["yhat"],
             "2) Koşullu günlük desen": m2.predict(test)["yhat"],
             "3) + olaylar çıkarılmış": m3.predict(test)["yhat"],
             "Haftalık naive": train["y"].iloc[-168:]}       # her saat = geçen haftanın aynı saati
for ad, t in tahminler.items():
    print(f"{ad:25s} MAE: {mae(t)}")
# Beklenen (Colab): 543.5, 443.1, 412.1 ve haftalık naive 393.5

# %% [markdown]
# ### Şimdi siz (cevap): yalnızca olaysız saatlerde MAE

# %%
normal = (test["etiket"] == 0).values                       # test haftasındaki 8 olay saati hariç
for ad, t in tahminler.items():
    print(f"{ad:25s} olaysız MAE: {round(np.abs(test['y'].values - np.asarray(t))[normal].mean(), 1)}")
# Beklenen (Colab): 409.5, 299.6, 273.0 ve 223.7
