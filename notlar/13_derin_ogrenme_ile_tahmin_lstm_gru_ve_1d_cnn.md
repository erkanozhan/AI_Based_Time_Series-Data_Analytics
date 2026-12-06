[İçindekiler](../Course_notes.md) · [← 12. Weka Zaman Serisi Tahmin Modülü (Forecast Sekmesi)](12_weka_zaman_serisi_tahmin_modulu_forecast_sekmesi.md) · [14. TimeSeriesSplit: Zaman Serisinde Çapraz Doğrulama →](14_timeseriessplit_zaman_serisinde_capraz_dogrulama.md)

## 13. Derin Öğrenme ile Tahmin: LSTM, GRU ve 1D-CNN

Bölüm 10'da yapay zekanın zaman serisine nasıl uygulandığını kavramsal olarak gördük: seriyi kayan bir pencereyle denetimli öğrenme problemine dönüştürmek ve LSTM hücresinin kapılar aracılığıyla "neyi hatırlayıp neyi unutacağına" karar vermesi. Bölüm 11'de aynı dönüşümü ağaç tabanlı XGBoost ile kullandık. Bu bölümde üç derin öğrenme mimarisini AirPassengers verisi üzerinde, Keras ile adım adım uyguluyoruz:

| Mimari | Temel fikir | Seriye nasıl bakar? |
| --- | --- | --- |
| **LSTM** | Kapılı tekrarlayan ağ, ayrı bir uzun süreli hafıza (hücre durumu) taşır | Pencereyi baştan sona adım adım "okur" |
| **GRU** | LSTM'in sadeleştirilmiş hâli, daha az kapı ve parametre | LSTM gibi adım adım okur |
| **1D-CNN** | Evrişimli ağ, kısa desenleri filtrelerle arar | Pencerenin üzerinde küçük bir filtre gezdirir |

Üç sinir ağı ortak pencere yapısını kullanır. CNN ölçeklemesi, erken durdurma (early stopping) için ayrılan 1955 yılını dışarıda bırakır. Bölüm 13.5, SARIMA ve XGBoost dahil tüm yöntemleri aynı tek adımlı test düzeninde RMSE ile karşılaştırır.

Nöron, ağırlık, yanlılık, aktivasyon (ReLU, sigmoid, tanh), katman ve gradyan inişi kavramları 10.2.1'de anlatıldı; bu bölüm onları doğrudan kullanır.

**Önce sonucu görelim.** Bölümün sonunda (13.5) bütün yöntemleri aynı 60 aylık test döneminde (1956–1960) karşılaştıracağız. Her yöntem her ay bir sonraki ayı tahmin edecek. Tablonun derin öğrenme gerektirmeyen üç satırını şimdiden hesaplayalım:

```python
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

seri = pd.read_csv("data/AirPassengers.csv", parse_dates=["Month"], index_col="Month")["Passengers"].astype(float)
seri.index.freq = "MS"
egitim, test = seri.iloc[:84], seri.iloc[84:]            # 1949-1955 eğitim, 1956-1960 test (60 ay)
sarima = SARIMAX(egitim, order=(1, 0, 0), seasonal_order=(0, 1, 1, 12), trend="c").fit(disp=False)
tahminler = {"SARIMA": sarima.extend(test).fittedvalues,  # her ay, bir önceki aya kadarki bilgiyle
             "Mevsimsel naive": seri.shift(12).iloc[84:],  # geçen yılın aynı ayı
             "Naive": seri.shift(1).iloc[84:]}             # geçen ay
for ad, p in tahminler.items():
    print(f"{ad:16s} RMSE: {((test - p) ** 2).mean() ** 0.5:.2f}")
```

```text
SARIMA           RMSE: 13.96
Mevsimsel naive  RMSE: 42.54
Naive            RMSE: 45.57
```

Bu bölümde kuracağımız üç sinir ağı aynı testte şu sonuçları verdi (13.5; sinir ağı sayıları tohuma bağlıdır):

| Yöntem | Tek adımlı test RMSE |
| --- | ---: |
| SARIMA | 13.96 |
| 1D-CNN | 31.21 |
| Mevsimsel naive | 42.54 |
| Naive | 45.57 |
| LSTM | 46.19 |
| GRU | 183.64 |

Yani derin bir model kendiliğinden kazanmaz. LSTM, "geçen ayı kopyala" diyen naive yöntemle aynı düzeydedir; GRU ise ondan dört kat kötüdür. Bölüm bunun nedenlerini adım adım açıklıyor:

1. Seri, sinir ağının beklediği üç boyutlu biçime nasıl getirilir? (13.1)
2. LSTM ve GRU nasıl kurulur, sonuçları neden tohuma bu kadar duyarlıdır? (13.2 ve 13.3)
3. 1D-CNN seriye nasıl bakar? (13.4)
4. Yöntemler adil biçimde nasıl karşılaştırılır? (13.5)

Sondaki laboratuvarda (13.6) aynı küçük GRU'yu farklar üzerinden eğitip SARIMA ile yarışır hâle getireceksiniz.

### 13.1. Ortak Veri Hazırlığı

> **Kod dosyası:** [`Codes/python/ch13_derin_ogrenme.py`](../Codes/python/ch13_derin_ogrenme.py) · [Notebook](../Codes/notebooks/ch13_derin_ogrenme.ipynb) · [![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch13_derin_ogrenme.ipynb)
>
> Bu bölümdeki kodların tamamı bu dosyada. Bilgisayarınızda çalıştırmak için depo kök dizininde `python Codes/python/ch13_derin_ogrenme.py` komutunu kullanın ya da dosyayı VS Code'da açıp hücre hücre çalıştırın. Kurulum yapmadan denemek için Colab bağlantısını kullanabilirsiniz.
>
> Dosya 13.1–13.5 sırasıyla çalışır. 13.5'te SARIMA katsayıları eğitim dönemiyle kestirilir ve tahmin başlangıcı ilerledikçe filtre yeni gözlemlerle güncellenir.

Bu alt bölümdeki kod, 13.2–13.5'teki bütün modellerin başlangıç noktasıdır. Burada üç şey yapıyoruz: veriyi eğitim ve test olarak ayırmak, ölçeklemek ve kayan pencereyle Keras'ın beklediği üç boyutlu şekle getirmek. **Keras**, Python'da sinir ağı kurmayı birkaç satıra indiren bir kütüphanedir ve **TensorFlow** kütüphanesinin içinde gelir (`tensorflow.keras`).

#### 13.1.1. Veri, Eğitim-Test Ayrımı ve Ölçekleme

Ölçeklemenin nedeni ve `MinMaxScaler` formülü 10.1.4'te anlatıldı. Bu bölümün ayrımında eğitim dönemi 1949–1955'tir (ilk 84 ay): en küçük değer 104, en büyük 364, aralık 260. Ocak 1949 (112) ≈ 0.03'e, test dönemindeki Temmuz 1960 (622) ise $(622 - 104) / 260 \approx 1.99$ değerine gider. Ölçekleyici yalnızca bu 84 ayla fit edilir. Tüm seriyle fit edilseydi 622 tam 1'e, eğitimin tepesi 364 ise ≈ 0.50'ye düşer ve model serinin ileride büyüyeceğini ölçekten sezerdi (10.1.4, 14.4).

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from pmdarima.datasets import load_airpassengers
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

# Tekrarlanabilirlik: ağırlıkların başlangıç değerleri rastgele atanır.
# set_random_seed, Python'un, NumPy'ın ve TensorFlow'un rastgele sayı
# üreteçlerini tek satırda aynı tohuma sabitler.
SEED = 42
tf.keras.utils.set_random_seed(SEED)

# Bölüm 7'deki Python uygulamasıyla aynı veri: 1949-1960 aylık yolcu sayıları (144 gözlem)
data = load_airpassengers(as_series=True)
dates = pd.date_range(start='1949-01-01', periods=len(data), freq='MS')  # grafikler için tarih ekseni

# Ölçekleyici 2 boyutlu dizi bekler: (gözlem sayısı, 1)
dataset = data.values.astype('float32').reshape(-1, 1)

# Bölüm 7'deki ARIMA ile aynı ayrım: son 60 ay (1956-1960) test dönemi
test_horizon = 60
train_size = len(dataset) - test_horizon   # 84 ay eğitim

# Ölçekleyici YALNIZCA eğitim dönemiyle fit edilir; test dönemine sadece dönüşüm uygulanır.
scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(dataset[:train_size])
dataset_scaled = scaler.transform(dataset)

print(f"Eğitim: {train_size} ay, Test: {test_horizon} ay")
print(f"Ölçeklenmiş eğitim aralığı: {dataset_scaled[:train_size].min():.2f} - {dataset_scaled[:train_size].max():.2f}")
print(f"Ölçeklenmiş test üst değeri: {dataset_scaled[train_size:].max():.2f}")
```

Çıktı:

```text
Eğitim: 84 ay, Test: 60 ay
Ölçeklenmiş eğitim aralığı: 0.00 - 1.00
Ölçeklenmiş test üst değeri: 1.99
```

Kısaca: Tohum sabitlenir, 144 aylık seri tek sütunlu bir tabloya çevrilir, ilk 84 ay eğitim olarak ayrılır ve ölçekleyici yalnızca bu 84 ayla öğrenilip bütün seriye uygulanır.

<details><summary>Kodu satır satır okuyalım</summary>

1. `import numpy as np` satırı NumPy kütüphanesini yükler ve ona kısa bir takma ad (`np`) verir; bundan sonra `np.array(...)` yazmak yeterlidir. `from sklearn.preprocessing import MinMaxScaler` ise kütüphanenin tamamını değil, yalnızca adı geçen aracı getirir.
2. `tf.keras.utils.set_random_seed(SEED)` rastgele sayı üreteçlerini sabit bir başlangıç değerine (**tohum**, *seed*) bağlar. Sinir ağının ağırlıkları başta rastgele seçildiği için tohum sabitlenmezse her çalıştırmada farklı bir model elde edilir. Tohum aynı makinede sonuçları büyük ölçüde tekrarlanabilir kılar. Yine de işletim sistemi, işlemci ve TensorFlow sürümü değiştiğinde sayılar biraz farklı çıkabilir; bu bölümde verdiğimiz derin öğrenme sonuçlarını bu yüzden "yaklaşık" olarak okuyun. GPU'da çalışırken bazı işlemler tohum sabit olsa bile her seferinde biraz farklı sonuç verebilir; aynı makinede birebir aynı sayılar gerekiyorsa tohumdan sonra `tf.config.experimental.enable_op_determinism()` satırı eklenir, karşılığında eğitim yavaşlar.
3. `load_airpassengers(as_series=True)` 144 aylık yolcu sayısını bir pandas serisi olarak getirir. `pd.date_range(start='1949-01-01', periods=144, freq='MS')` ise grafiklerin yatay ekseni için 144 tarih üretir (`'MS'`: her ayın ilk günü, *month start*).
4. `data.values.astype('float32').reshape(-1, 1)` üç iş yapar: değerleri NumPy dizisine çevirir, sinir ağlarının kullandığı 32 bitlik ondalık sayı türüne dönüştürür ve diziyi tek sütunlu bir tabloya çevirir. Örneğin `[112, 118, 132]` listesi `reshape(-1, 1)` ile `[[112], [118], [132]]` hâline gelir; şekli `(3, 1)`, yani 3 satır ve 1 sütundur. `-1` "satır sayısını sen hesapla" demektir. `MinMaxScaler` girdiyi bu tablo biçiminde ister.
5. `train_size = 144 - 60 = 84`. `dataset[:train_size]` köşeli parantez içindeki **dilimleme** ile ilk 84 satırı (Python'da 0'dan 83'e kadar olan sıra numaraları) seçer.
6. `scaler.fit(...)` yalnızca eğitim dönemine bakarak en küçük (104) ve en büyük (364) değeri **öğrenir**; `scaler.transform(dataset)` formülü serinin tamamına **uygular** (fit ile transform ayrımı: 10.1.4'teki not).
7. Son üç `print` satırı birer f-string'dir: `f"...{değişken:.2f}..."` küme parantezindeki değeri metnin içine, virgülden sonra 2 basamakla yazar.

</details>

**Çıktının yorumu:** Eğitim döneminin ölçeklenmiş değerleri tam olarak 0–1 aralığındadır; test döneminin üst değeri ise yukarıda hesapladığımız 1.99'dur. 10.1.4'te gördüğümüz gibi bu bir hata değildir: Model, eğitimde hiç görmediği büyüklükte değerleri tahmin etmek zorundadır.

> **Not —** Güçlü trend içeren serilerde sinir ağları eğitim aralığının dışına **ekstrapolasyon** (bilinen aralığın dışına taşma) yapmakta zorlanır ve tahminler sistematik olarak düşük kalabilir. Bunu hafifletmek için seriye önce log dönüşümü ve/veya fark alma (Bölüm 2.4 ve 7.6.3) uygulanıp model farklar üzerinde eğitilebilir; aynı fikrin XGBoost'taki uygulaması Bölüm 11.4.2'dedir. Bu bölümde kodu sade tutmak için ham seriyle çalışıyoruz; farklar üzerinden eğitimi 13.6'daki laboratuvarda deneyeceğiz.

#### 13.1.2. Kayan Pencere: Seriden Girdi-Hedef Çiftlerine

Bölüm 10.1.1'deki kayan pencereyi (Şekil 10.1) burada `look_back` adıyla kullanıyoruz; `look_back`, 10.1.1'deki pencere boyu $p$'dir: Son `look_back` gözlem girdi, hemen sonraki gözlem hedef olur ve $n$ gözlemli seriden `n - look_back` örnek elde edilir.

10.1.1'de önerildiği gibi aylık mevsimsel seride `look_back = 12` seçiyoruz: Model her tahminde tam bir yıllık döngüyü görür. Pencere çok büyürse örnek sayısı azalır ve aşırı öğrenme (modelin genel deseni değil eğitim verisinin ayrıntılarını ezberlemesi) riski artar. AirPassengers'ta $144 - 12 = 132$ örnek elde ederiz.

```python
def create_dataset(series, look_back=1):
    """
    Kayan pencere: her örnekte look_back geçmiş değer girdi,
    hemen sonraki değer hedef olur.

    series   : ölçeklenmiş seri, boyut (n, 1)
    Döndürür : X boyutu (n - look_back, look_back), y boyutu (n - look_back,)
    """
    X, y = [], []
    for i in range(len(series) - look_back):
        X.append(series[i:(i + look_back), 0])   # girdi penceresi
        y.append(series[i + look_back, 0])       # pencerenin hemen sonraki değeri
    return np.array(X), np.array(y)

look_back = 12
X_all, y_all = create_dataset(dataset_scaled, look_back)   # (132, 12) ve (132,)

# i. örneğin hedefi serinin (i + look_back). gözlemidir.
# Hedefi test dönemine (son 60 ay) düşen örnekler test kümesine gider.
split = train_size - look_back   # 84 - 12 = 72
trainX, trainY = X_all[:split], y_all[:split]
testX, testY = X_all[split:], y_all[split:]

# Keras'ın tekrarlayan ve evrişimli katmanları 3 boyutlu girdi bekler:
# [örnek sayısı, zaman adımı sayısı, özellik sayısı]
trainX = trainX.reshape(trainX.shape[0], look_back, 1)
testX = testX.reshape(testX.shape[0], look_back, 1)
print("trainX:", trainX.shape, " testX:", testX.shape)   # (72, 12, 1)  (60, 12, 1)

# Karşılaştırmalarda kullanacağımız gerçek test değerleri (orijinal ölçek) ve tarihleri
testY_inv = scaler.inverse_transform(testY.reshape(-1, 1)).ravel()
test_dates = dates[train_size:]
```

Çıktı:

```text
trainX: (72, 12, 1)  testX: (60, 12, 1)
```

`create_dataset`, 10.1.2'deki `kayan_pencere` fonksiyonunun aynısıdır (satır satır açıklaması orada). `look_back=1` varsayılan değerdir, yani çağırırken başka değer verilmezse 1 kullanılır; üç tırnak arasındaki metin (*docstring*) fonksiyonun ne aldığını ve ne döndürdüğünü anlatır. Tek fark, girdinin `(n, 1)` biçiminde tek sütunlu bir tablo olmasıdır: Bu yüzden dilimlerde `, 0` ile 0. sütun seçilir (`series[i:(i + look_back), 0]` girdi penceresi, `series[i + look_back, 0]` hedef). 144 gözlem ve `look_back = 12` için döngü 132 tur atar; `X`'in şekli `(132, 12)`, `y`'ninki `(132,)` olur.

Ardından örnekler eğitim ve test olarak ayrılır. `i`. örneğin hedefi serinin `i + 12` numaralı gözlemidir. Eğitim dönemi 0–83 numaralı gözlemlerdir; hedefi bu aralıkta kalan örnekler `i + 12 ≤ 83`, yani `i ≤ 71` olanlardır. Bu da $0$'dan $71$'e kadar $72$ örnek eder: `split = 84 - 12 = 72`. Kalan $132 - 72 = 60$ örneğin hedefleri tam olarak test dönemindeki 60 aydır. `X_all[:split]` ilk 72 satırı, `X_all[split:]` 72. satırdan sonuna kadar olanları seçer.

`trainX.reshape(trainX.shape[0], look_back, 1)` satırı tabloyu Keras'ın istediği üç boyutlu şekle getirir (13.1.3). `trainX.shape[0]` şeklin ilk sayısıdır, yani 72. Son iki satırda test hedefleri `inverse_transform` ile (ters dönüşüm, 10.1.4) orijinal ölçeğe geri çevrilir. `.ravel()` `(60, 1)` şeklindeki tek sütunlu tabloyu düz bir 60 sayılık diziye çevirir. `dates[train_size:]` ise 84. sıradan başlayan 60 tarihi, yani Ocak 1956–Aralık 1960'ı verir.

**Açıklama:** İlk test örneğinin girdisi, eğitim döneminin son 12 ayıdır (1955). Bu bir sızıntı değildir; çünkü 1956 Ocak'ı tahmin ederken 1955'in değerlerini bilmek gerçekçidir. Her test tahmininde model, bir önceki ayların **gerçek** değerlerini görür. Buna **tek adımlı (one-step-ahead) tahmin** denir (Bölüm 10.1.3). 13.5'teki karşılaştırmada bu ayrıntı önemli olacak.

Eski sürümlerde sık görülen `range(len(dataset) - look_back - 1)` döngüsü gereksiz yere son gözlemi kaybettiriyordu. Yukarıdaki fonksiyon tüm gözlemleri kullanır.

> **Uygulama 13.1.2 · Pencere boyunu değiştirip şekli tahmin edin** (Python, ~4 dk)
>
> `create_dataset` fonksiyonunu 8 gözlemlik küçük bir seride deneyin.
>
> ```python
> import numpy as np
>
> def create_dataset(series, look_back=1):        # 13.1.2'deki fonksiyonun aynısı
>     X, y = [], []
>     for i in range(len(series) - look_back):
>         X.append(series[i:(i + look_back), 0])
>         y.append(series[i + look_back, 0])
>     return np.array(X), np.array(y)
>
> seri = np.array([10, 20, 30, 40, 50, 60, 70, 80]).reshape(-1, 1)   # 8 gözlem
> X, y = create_dataset(seri, look_back=3)
> print(X)
> print("y:", y, "  X şekli:", X.shape)
> ```
>
> **Ne göreceksiniz:**
>
> ```text
> [[10 20 30]
>  [20 30 40]
>  [30 40 50]
>  [40 50 60]
>  [50 60 70]]
> y: [40 50 60 70 80]   X şekli: (5, 3)
> ```
>
> Kural tutuyor: $8 - 3 = 5$ örnek, her biri 3 değerlik bir pencere. Her satırın hedefi, pencerenin hemen sağındaki sayıdır.
>
> **Şimdi siz:** (1) `look_back=5` yapmadan önce `X.shape`'i ve `y`'yi tahmin edin. (2) 13.1'deki kodu çalıştırdıysanız aynı oturumda `create_dataset(dataset_scaled, 24)` ile AirPassengers'ta `look_back = 24` deneyin: kaç örnek çıkar, `split = train_size - 24` kaç olur, eğitim ve test tensörlerinin şekli ne olur?
>
> <details><summary>Cevap</summary>
>
> (1) $8 - 5 = 3$ örnek: `X şekli: (3, 5)`, `y: [60 70 80]`. (2) $144 - 24 = 120$ örnek, yani `(120, 24)`. `split = 84 - 24 = 60`; eğitim `(60, 24, 1)`, test `(60, 24, 1)`. Test hâlâ son 60 aydır, ama eğitim örneği 72'den 60'a düştü: pencere büyüdükçe örnek sayısı azalır.
>
> </details>

#### 13.1.3. Girdi Tensörünün Şekli

**Tensör**, sayıların belirli bir düzende yerleştirildiği çok boyutlu bir kaptır. Tek bir sayı sıfır boyutlu, bir liste tek boyutlu, satır ve sütunlardan oluşan bir tablo iki boyutlu bir tensördür. Üç boyutlu tensörü, üst üste konmuş tablolardan oluşan bir yığın ya da "listelerin listelerinin listesi" gibi düşünebilirsiniz. Bir tensörün **şekli (shape)**, her boyutta kaç eleman olduğunu söyleyen sayılardır: `(72, 12, 1)` "72 tane, her biri 12 satır ve 1 sütundan oluşan tablo" demektir.

Keras'ta `LSTM`, `GRU` ve `Conv1D` katmanları girdiyi üç boyutlu bir tensör olarak ister:

- **Örnek (sample):** Kaç pencere var? Bizde eğitimde 72, testte 60.
- **Zaman adımı (time step):** Her pencerede kaç ardışık gözlem var? Bizde `look_back = 12`.
- **Özellik (feature):** Her zaman adımında kaç değişken ölçülüyor? Tek değişkenli seride 1. Yolcu sayısının yanına yakıt fiyatı ve tatil bilgisi eklenseydi 3 olurdu.

Küçük bir örnekle görelim. Seri 10, 20, 30, 40, 50 ve `look_back = 3` ise `create_dataset` iki pencere üretir. `reshape` öncesi ve sonrası:

```text
reshape öncesi, şekil (2, 3):        reshape(2, 3, 1) sonrası, şekil (2, 3, 1):
[[10, 20, 30],                       [[[10], [20], [30]],
 [20, 30, 40]]                        [[20], [30], [40]]]
```

Sayılar ve sıraları değişmez; değişen yalnızca kabın düzenidir. Sağdaki yapıda her sayı kendi küçük listesine (`[10]`) girmiştir: Bu iç liste o zaman adımındaki **özellikler** listesidir ve tek değişkenli seride tek elemanlıdır. Bir eleman üç sıra numarasıyla bulunur: `X[1, 2, 0]` "2. örneğin 3. zaman adımındaki 1. özelliği" demektir ve değeri 40'tır (Python saymaya 0'dan başladığı için 1 ikinci, 2 üçüncü elemanı gösterir). Her ay için yolcu sayısıyla birlikte yakıt fiyatı da olsaydı iç listeler iki elemanlı olurdu, örneğin `[10, 3.2]`, ve şekil `(2, 3, 2)` olurdu.

![Girdi tensörünün şekli](../images/ch13_tensor_sekli.svg)

*Şekil 13.1 — Kayan pencereyle oluşturulan 2B tablo (72 × 12), `reshape` ile [örnek × zaman adımı × özellik] biçiminde 3B tensöre dönüşür. Modelin girişine yazılan `Input(shape=(12, 1))` yalnızca son iki boyutu içerir; örnek sayısı yazılmaz.*

> **Uygulama 13.1.3 · Tensörü `reshape` ile kurup içinde gezinin** (Python, ~3 dk)
>
> Metindeki iki pencereyi üç boyutlu tensöre çevirin, sonra ikinci bir özellik (yakıt fiyatı) ekleyin.
>
> ```python
> import numpy as np
> X = np.array([[10, 20, 30],
>               [20, 30, 40]])          # 2 pencere, her biri 3 zaman adımı
> X3 = X.reshape(2, 3, 1)               # (örnek, zaman adımı, özellik)
> print(X3.shape, "boyut sayısı:", X3.ndim)
> print(X3[1, 2, 0])                    # 2. örnek, 3. zaman adımı, 1. özellik
>
> yakit = np.array([[3.1, 3.2, 3.3],
>                   [3.2, 3.3, 3.5]])   # aynı aylar için ikinci bir değişken
> X_cok = np.stack([X, yakit], axis=-1) # iki tabloyu en iç boyutta yan yana koy
> print(X_cok.shape)
> print(X_cok[1, 2])                    # 2. örneğin 3. zaman adımındaki özellik listesi
> ```
>
> `ndim` boyut sayısını verir. `np.stack(..., axis=-1)` iki tabloyu üst üste değil, her hücreyi yan yana gelecek biçimde birleştirir: her zaman adımında artık iki sayı vardır.
>
> **Ne göreceksiniz:**
>
> ```text
> (2, 3, 1) boyut sayısı: 3
> 40
> (2, 3, 2)
> [40.   3.5]
> ```
>
> `X3[1, 2, 0]` metindeki gibi 40'tır. İkinci özellik eklenince şekil `(2, 3, 2)` olur ve aynı konumdaki iç liste `[40, 3.5]`: o ayın yolcu sayısı ve yakıt fiyatı. (NumPy, tamsayı ile ondalığı aynı dizide tuttuğu için 40'ı `40.` diye yazar.)
>
> **Şimdi siz:** `X_cok[0, :, 1]` ve `X_cok[:, 0, 0]` neyi verir? Önce tahmin edin. Ayrıca yolcu, yakıt ve tatil bilgisiyle 72 pencere ve `look_back = 12` için tensörün şekli ne olurdu?
>
> <details><summary>Cevap</summary>
>
> `X_cok[0, :, 1]` → `[3.1 3.2 3.3]` (1. örneğin bütün zaman adımlarındaki 2. özellik, yani yakıt fiyatları). `X_cok[:, 0, 0]` → `[18. 20.]` (her iki örneğin ilk zaman adımındaki yolcu sayısı). Üç değişkenle şekil `(72, 12, 3)` olurdu; modelin girişi de `Input(shape=(12, 3))` olurdu.
>
> </details>

### 13.2. LSTM ile Tahmin

LSTM'in iç yapısını Bölüm 10.2.3'te kavramsal olarak gördük: Hücre, uzun süreli bilgiyi taşıyan bir **hücre durumu** $C_t$ (defter) ve her adımda dışarıya verilen bir **gizli durum** $h_t$ tutar; 0 ile 1 arasında değer alan üç **kapı** (vana) bu iki durum arasındaki bilgi akışını denetler.

LSTM hücresinin denklemleri ve sayısal örneği 10.2.3'tedir. Orada her kapı birleşik yazımla, örneğin $f_t = \sigma(W_f [h_{t-1}, x_t] + b_f)$ biçiminde verildi ve bu yazımın $W_{f,h} h_{t-1} + W_{f,x} x_t$ ile aynı olduğu gösterildi. Keras ağırlıkları bu ayrık biçimde, girdi ve gizli durum için iki ayrı tablo olarak saklar. Bu bölümde yaygın kaynaklardaki kısa gösterimi kullanıyoruz:

| 10.2.3'teki yazım | Bu bölümdeki yazım | Neyi çarpar? |
| --- | --- | --- |
| $`W_{f,x}`$ | $`W_f`$ | bugünkü girdi $`x_t`$ |
| $`W_{f,h}`$ | $`U_f`$ | önceki gizli durum $`h_{t-1}`$ |

Böylece unutma kapısı $f_t = \sigma(W_f x_t + U_f h_{t-1} + b_f)$ biçiminde yazılır. Bu yazım, aşağıdaki parametre sayımını (dört ağırlık seti, her birinde $W$, $U$ ve $b$) ve 13.3'teki GRU denklemlerini okumayı kolaylaştırır. 50 birimli bir katmanda her harf 50 sayılık bir listeyi, $W$ ve $U$ de ağırlık tablolarını temsil eder.

**Dikkat:** 10.2.2'deki basit RNN'de $W_h$ önceki gizli durumu çarpan tabloydu. Bu bölümde ise $W$ her zaman girdiyi, $U$ önceki gizli durumu çarpar; 13.3'teki $W_h$ ve $U_h$'nin alt indisindeki $h$, bu tabloların aday durum $\tilde{h}_t$'ye ait olduğunu gösterir.

Diğer kapılar ($i_t$, $o_t$) ve aday bilgi $\tilde{C}_t$ aynı kalıpla, kendi $W$, $U$ ve $b$'leriyle yazılır; açıklamalı gösterimi ve okunuşu 10.2.3'tedir. Aşağıdaki "dört ağırlık seti" bu dört satırın ağırlıklarıdır.

Modelimiz tek bir LSTM katmanı (50 birim) ve tek nöronlu bir çıktı katmanından (`Dense(1)`) oluşuyor. Keras'ta bir model dört adımda hazırlanır: (1) katmanlar sırayla dizilir, (2) `compile` ile hatanın nasıl ölçüleceği ve ağırlıkların nasıl düzeltileceği seçilir, (3) `fit` ile model eğitilir, (4) `predict` ile tahmin üretilir.

```python
# 13.1'de hazırlanan trainX, trainY, testX, testY, scaler, dates, test_dates,
# testY_inv ve look_back değişkenlerini kullanır.
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense

model_lstm = Sequential()
# Girdi şekli: (zaman adımı sayısı, özellik sayısı) = (12, 1); örnek sayısı yazılmaz
model_lstm.add(Input(shape=(look_back, 1)))
# 50: katmandaki hafıza birimi (gizli durum boyutu) sayısı
model_lstm.add(LSTM(50))
# Tek nöronlu çıktı katmanı: bir sonraki ayın (ölçeklenmiş) değeri
model_lstm.add(Dense(1))

# Kayıp fonksiyonu: ortalama kare hata; optimizasyon: Adam
model_lstm.compile(loss='mean_squared_error', optimizer='adam')
model_lstm.summary()

# epochs: eğitim verisinin model üzerinden kaç kez geçirileceği
# batch_size=1: her örnekten sonra ağırlıklar güncellenir (küçük veri için uygun, ama yavaş)
# verbose=2: her epoch için tek satır bilgi
model_lstm.fit(trainX, trainY, epochs=100, batch_size=1, verbose=2)

# Tahminler ve orijinal ölçeğe geri dönüş
train_predict = scaler.inverse_transform(model_lstm.predict(trainX, verbose=0))
test_predict = scaler.inverse_transform(model_lstm.predict(testX, verbose=0))

rmse_lstm = np.sqrt(mean_squared_error(testY_inv, test_predict[:, 0]))
print(f'LSTM Modeli RMSE Değeri: {rmse_lstm:.2f}')

# Görselleştirme: eğitim tahminlerinin hedefleri look_back. aydan başlar
plt.figure(figsize=(15, 7))
plt.plot(dates, dataset[:, 0], label='Orijinal Veri')
plt.plot(dates[look_back:train_size], train_predict[:, 0], label='Eğitim Tahminleri (LSTM)')
plt.plot(test_dates, test_predict[:, 0], label='Test Tahminleri (LSTM)', color='orange')
plt.axvline(test_dates[0], color='gray', linestyle=':', label='Test başlangıcı')
plt.title('LSTM Modeli ile Yolcu Sayısı Tahmini')
plt.xlabel('Tarih')
plt.ylabel('Yolcu Sayısı')
plt.legend()
plt.show()
```

Kısaca: Katmanlar sırayla dizilir (girdi → LSTM → Dense), `compile` ile kayıp ve optimizasyon yöntemi seçilir, `fit` ile 72 eğitim penceresi 100 kez modelden geçirilir, `predict` ve `inverse_transform` ile tahminler yolcu sayısına çevrilir.

<details><summary>Kodu satır satır okuyalım</summary>

1. **`Sequential()`** boş bir model açar; `add(...)` ile eklenen katmanlar verinin içinden sırayla geçeceği bir hat oluşturur: girdi → LSTM → Dense → tahmin.
2. **`Input(shape=(look_back, 1))`** modele her örneğin şeklini bildirir: 12 zaman adımı, her adımda 1 özellik. Örnek sayısı (72) yazılmaz, çünkü model aynı şekildeki istediği sayıda örneği işleyebilir. (Eski Keras sürümlerinde bu bilgi `LSTM(50, input_shape=(12, 1))` biçiminde katmanın içine yazılırdı. Keras 3 bu yazımda uyarı verir ve ayrı bir `Input` satırını önerir.)
3. **`LSTM(50)`** 50 birimli bir LSTM katmanıdır. Katman, penceredeki 12 değeri Ocak'tan Aralık'a sırayla okur ve her adımda 10.2.3'teki denklemleri işletir. Okuma bitince son adımın gizli durumunu, yani 50 sayılık bir özeti verir. 50, bu özetin ne kadar "geniş" olduğunu belirleyen bir tasarım seçimidir; daha büyük sayı daha fazla öğrenme kapasitesi, ama aynı zamanda daha fazla ezberleme riski demektir.
4. **`Dense(1)`** 50 sayılık özeti tek bir sayıya, bir sonraki ayın ölçeklenmiş tahminine çevirir. Aktivasyon verilmediği için çıktı herhangi bir değeri alabilir; regresyon problemleri (sayı tahmini) için doğru seçim budur.
5. **`compile(loss='mean_squared_error', optimizer='adam')`** eğitimin kurallarını belirler. **Kayıp fonksiyonu** olarak ortalama kare hata (MSE) kullanılır: Gerçek değerler 0.2 ve 0.4, tahminler 0.1 ve 0.5 ise hatalar 0.1 ve −0.1, kareleri 0.01 ve 0.01, ortalamaları 0.01 olur. **Optimizasyon algoritması** Adam ise her güncellemede her ağırlığı, kaybı azaltan yöne doğru küçük bir adım kaydırır (gradyan inişi, 10.2.1). Adımın büyüklüğünü **öğrenme oranı** (Adam'da varsayılan 0.001) belirler. Adam, her ağırlık için adımı geçmiş güncellemelere bakarak kendisi ayarladığı için çoğu problemde iyi bir varsayılan seçimdir.
6. **`summary()`** katmanları, çıktı şekillerini ve öğrenilecek **parametre** (ağırlık ve yanlılık) sayısını tablo olarak yazdırır.
7. **`fit(trainX, trainY, epochs=100, batch_size=1, verbose=2)`** eğitimi başlatır. **Batch** (yığın), ağırlıklar bir kez güncellenmeden önce birlikte işlenen örnek sayısıdır. **Epoch** ise eğitim verisinin tamamının modelden bir kez geçmesidir. `batch_size=1` ile 72 örneğin her birinden sonra güncelleme yapılır: bir epoch'ta 72 güncelleme, 100 epoch'ta $72 \cdot 100 = 7200$ güncelleme. `batch_size=16` seçilseydi bir epoch $72 / 16 = 4.5$, yani 5 yığın (dört tane 16'lık, bir tane 8'lik) ve 5 güncelleme olurdu. Küçük yığın daha çok ve daha "gürültülü" adım, büyük yığın daha az ve daha düzgün adım demektir. `verbose=2` her epoch için kaybı tek satırda yazdırır; bu satırlarda kaybın giderek küçüldüğünü görmeniz beklenir.

   **Günlük hayattan bir örnek:** Bir ders kitabını baştan sona bir kez okumak bir epoch'tur. Her sayfadan sonra özet notlarınızı düzeltirseniz `batch_size=1` gibi çalışırsınız: çok sayıda ama telaşlı düzeltme. Her 16 sayfada bir düzeltirseniz `batch_size=16` olur: daha az ama daha olgun düzeltme.

   **Not —** `fit` eğitim pencerelerinin sırasını her epoch'ta varsayılan olarak karıştırır (`shuffle=True`). Bu bir sızıntı değildir: Her pencere kendi geçmişini içinde taşır ve test dönemi zaten ayrı tutulmuştur. 8.1.1'deki rastgele bölme yasağı eğitim-test ayrımıyla ilgilidir.

8. **`predict(trainX, verbose=0)`** her örnek için bir tahmin üretir; sonuç `(72, 1)` şeklinde, 0–1 ölçeğinde bir tablodur. `inverse_transform` tahminleri yolcu sayısına geri çevirir. `test_predict[:, 0]` "bütün satırlar, 0. sütun" demektir ve tabloyu düz bir diziye indirir.
9. **RMSE** (kök ortalama kare hata, Bölüm 8.2.2): `mean_squared_error` hataların karelerinin ortalamasını, `np.sqrt` bunun karekökünü alır. Böylece hata yeniden yolcu biriminde okunur.
10. Grafikte eğitim tahminleri `dates[look_back:train_size]`, yani 12. ile 83. sıradaki 72 tarihe çizilir: İlk 12 ay hiçbir örneğin hedefi olmadığı için bu ayların tahmini yoktur. `plt.axvline` test döneminin başladığı yere dikey bir çizgi koyar.

</details>

**Çıktının yorumu:**

- `model_lstm.summary()` LSTM katmanı için 10400 parametre gösterir. Dört ağırlık seti ($f, i, o, \tilde{C}$) vardır. Her set, her birim için 1 girdi ağırlığı, önceki gizli durumdaki 50 değer için 50 ağırlık ve 1 yanlılık, yani 52 sayı içerir: $50 \cdot (1 + 50) + 50 = 2550 + 50 = 2600$. Dört set için $4 \cdot 2600 = 10\,400$ olur. Buna `Dense` katmanının $50 + 1 = 51$ parametresi eklenir; toplam 10451.
- Eğitim tahminleri gerçek seriyi yakından izliyorsa ama test tahminleri özellikle 1959–1960 tepelerinde gerçek değerlerin altında kalıyorsa bu, 13.1.1'deki ekstrapolasyon sorununun işaretidir.
- `rmse_lstm` yolcu sayısıyla aynı birimdedir (bin yolcu). Bizim çalıştırmamızda 46.19 çıktı. Sizin değeriniz 13.1.1'de (2. madde) belirttiğimiz nedenlerle farklı olabilir. Farkın ne kadar büyük olabileceğini 13.3'te göreceğiz. 13.5'te diğer modellerle bu değer üzerinden karşılaştıracağız.

```math
\text{LSTM parametre sayısı} = \underbrace{4}_{\substack{\text{ağırlık seti}\\(f,\ i,\ o,\ \tilde{C})}} \cdot \big[\underbrace{m \cdot (m + d)}_{\substack{W\text{ ve }U\\\text{ağırlıkları}}} + \underbrace{m}_{\text{yanlılıklar}}\big]
```

**Ne anlatıyor?** LSTM'deki dört ağırlık setinin her biri, girdi ve önceki gizli durum için ağırlıklar ile birim başına bir yanlılık içerir; toplam parametre sayısı bir setin dört katıdır. Burada $m$ birim sayısı (bizde 50), $d$ her zaman adımındaki özellik sayısıdır (bizde 1); gizli durum $h_t$ ve girdi $x_t$ ile karışmasın diye bu sayılar için ayrı harfler kullanıyoruz. $m \cdot (m + d) = m \cdot d + m \cdot m$ eşitliğinde ilk terim girdiyi çarpan $W$ tablosunun, ikincisi önceki gizli durumu çarpan $U$ tablosunun eleman sayısıdır.

> **Uygulama 13.2 · Parametre sayısını formülle doğrulayın** (Python, ~4 dk)
>
> Küçük bir LSTM kurun (eğitmeden) ve `summary()`'deki parametre sayısını formülle karşılaştırın. $m$ birim ve $d$ özellik için LSTM katmanı $4 \cdot [m \cdot (m + d) + m]$ parametre taşır (kodda $m$ yerine `h`, $d$ yerine `x` değişkeni kullanılır).
>
> ```python
> from tensorflow.keras.models import Sequential
> from tensorflow.keras.layers import Input, LSTM, Dense
>
> h, x = 8, 1                                  # h: birim sayısı, x: özellik sayısı
> model = Sequential([Input(shape=(12, x)), LSTM(h), Dense(1)])
> model.summary()
> print("Formül:", 4 * (h * (h + x) + h))      # 4 ağırlık seti x [h·(h+x) ağırlık + h yanlılık]
> ```
>
> **Ne göreceksiniz:** Tabloda `lstm (LSTM)` satırında `320`, `dense (Dense)` satırında `9`, altta `Total params: 329` ve en sonda `Formül: 320`. Hesap: $4 \cdot [8 \cdot 9 + 8] = 4 \cdot 80 = 320$; `Dense(1)` için $8 + 1 = 9$. (Katman adlarının sonunda `_1`, `_2` gibi ekler görebilirsiniz; aynı oturumda birden çok model kurduğunuzda Keras adları numaralandırır.)
>
> **Şimdi siz:** Çalıştırmadan önce tahmin edin: (1) `x = 3` (üç değişkenli seri) olursa LSTM katmanı kaç parametre taşır? (2) `x = 1`'e dönüp `Input(shape=(24, x))` ile pencereyi 24 aya çıkarırsanız toplam değişir mi? (3) `LSTM(h)` yerine `GRU(h)` yazarsanız (13.3'teki formül: $3 \cdot [m \cdot (m + d) + 2m]$) kaç olur? (4) `print([w.shape for w in model.layers[0].get_weights()])` satırı katmanın ağırlık tablolarının şekillerini yazdırır (`model.layers[0]` modelin ilk katmanı, yani LSTM'dir; `Input` katman listesinde yer almaz). `x = 1` iken LSTM ve GRU için hangi şekilleri beklersiniz?
>
> <details><summary>Cevap</summary>
>
> (1) $4 \cdot [8 \cdot 11 + 8] = 384$; Keras da 384 gösterir (toplam 393). (2) Değişmez, toplam yine 329: aynı ağırlıklar her zaman adımında tekrar kullanılır, pencere uzunluğu parametre sayısını etkilemez. (3) $3 \cdot [8 \cdot 9 + 16] = 264$; Keras'ta GRU katmanı 264 parametre gösterir (aynı boyutlu LSTM'den 56 az). (4) Keras ağırlık setlerini yan yana, tek bir tabloda saklar. LSTM için `[(1, 32), (8, 32), (32,)]` beklenir: girdi ağırlıkları $W$ (1 özellik × $4 \cdot 8 = 32$ sütun), gizli durum ağırlıkları $U$ (8 × 32) ve 32 yanlılık; $32 + 256 + 32 = 320$. GRU için `[(1, 24), (8, 24), (2, 24)]` beklenir: üç set ($3 \cdot 8 = 24$ sütun) ve **iki satırlık** bir yanlılık tablosu. İkinci satır, 13.3'teki notta anlatılan ek yanlılıklardır; $24 + 192 + 48 = 264$.
>
> </details>

### 13.3. GRU: Zaman Bağımlılıklarını Daha Sade Bir Yapıyla Öğrenmek

LSTM güçlüdür ama biraz ağırdır: iki ayrı durum vektörü, üç kapı ve dört ağırlık seti taşır. **GRU (Gated Recurrent Unit)** aynı fikri daha sade bir yapıyla uygular. Ayrı bir hücre durumu yoktur; hafıza doğrudan gizli durum $h_t$ üzerinde tutulur ve iki kapı yeterlidir:

- **Güncelleme kapısı (update gate)** $z_t$: Ne kadar yeni bilgi alınacağını ve eski bilginin ne kadarının korunacağını tek bir düğmeyle ayarlar. LSTM'deki unutma ve giriş kapılarının birleşmiş hâli gibidir.
- **Sıfırlama kapısı (reset gate)** $r_t$: Aday bilgi hesaplanırken geçmiş bilginin ne ölçüde devre dışı bırakılacağını belirler.

![LSTM ve GRU hücre karşılaştırması](../images/ch13_lstm_gru.svg)

*Şekil 13.2 — LSTM hücresinde turuncu hücre durumu bandı $`C_t`$ ve üç kapı (f, i, o) vardır. GRU'da tek bir durum $`h_t`$ vardır; güncelleme kapısı z eski durumla aday durumu $`(1-z)`$ ve $`z`$ oranlarında karıştırır, sıfırlama kapısı r ise adayın hesaplanmasında geçmişin etkisini ayarlar.*

GRU'nun bir zaman adımındaki hesaplaması:

```math
\begin{aligned}
z_t &= \sigma\left(W_z x_t + U_z h_{t-1} + b_z\right) &&\text{(güncelleme kapısı)}\\
r_t &= \sigma\left(W_r x_t + U_r h_{t-1} + b_r\right) &&\text{(sıfırlama kapısı)}\\
\tilde{h}_t &= \tanh\big(W_h x_t + U_h \underbrace{\left(r_t \odot h_{t-1}\right)}_{\substack{\text{sıfırlama kapısından}\\\text{geçen geçmiş}}} + b_h\big) &&\text{(aday durum)}\\
h_t &= \underbrace{\left(1 - z_t\right) \odot h_{t-1}}_{\substack{\text{eski durumdan}\\\text{alınan pay}}} + \underbrace{z_t \odot \tilde{h}_t}_{\substack{\text{adaydan}\\\text{alınan pay}}} &&\text{(yeni durum)}
\end{aligned}
```

**Ne anlatıyor?** Güncelleme ve sıfırlama kapıları, bugünkü girdi ile önceki gizli durumdan aynı kalıpla, kendi ağırlıklarıyla hesaplanır. Aday durum, sıfırlama kapısından geçen geçmiş ile bugünkü girdiden üretilir; yeni durum ise eski durum ile aday durumun güncelleme kapısının belirlediği oranlarda karıştırılmasıdır.

Burada $z_t$ ve $r_t$ iki kapının 0–1 arasındaki çıktılarıdır; $\tilde{h}_t$ (*h tilda*) aday gizli durumdur, yani bu ayın girdisinden ve sıfırlama kapısından geçen geçmişten hesaplanan "yeni durum önerisi". Diğer harfler ($\sigma$, $\tanh$, $W$, $U$, $b$, $\odot$) 10.2.3 ve 13.2'dekiyle aynı anlamdadır.

**Açıklama:** Son denklem bir **ağırlıklı ortalamadır**: Eski durumdan $1 - z_t$ kadar, yeni adaydan $z_t$ kadar alınır ve iki pay her zaman 1'e tamamlanır. $z_t$ sıfıra yakınsa model eski durumu olduğu gibi korur, yani "bu ay önemli bir şey olmadı" der. Bire yakınsa durumu büyük ölçüde yeni adayla değiştirir. $r_t$ sıfıra yakınsa aday durum geçmişi neredeyse yok sayar ve yalnızca yeni girdiye bakar. Bu, serideki ani bir kırılmadan sonra "baştan başlamak" için kullanışlıdır.

**Günlük hayattan bir örnek:** LSTM'in unutma ve giriş kapıları iki ayrı musluk gibiyse (10.2.3'teki vana benzetmesi), GRU'nun güncelleme kapısı tek kollu bir mutfak bataryasıdır. Kolu bir yöne çevirdikçe yeni adaydan gelen pay artarken eski durumdan gelen pay aynı oranda azalır; iki payın toplamı hep 1'dir. Sıfırlama kapısı ise yeni karışımı hazırlarken eski suyu hesaba katıp katmayacağınızı belirler. Benzetmenin sınırı: Bu "kol" her birim için ayrıdır ve her adımda girdiye bakılarak yeniden hesaplanır.

**Sayısal örnek (tek birim):** Eski durum $h_{t-1} = 0.8$, aday durum $\tilde{h}_ t = 0.2$ olsun.

- Güncelleme kapısı neredeyse kapalı, $z_t = 0.1$: $h_t = 0.9 \cdot 0.8 + 0.1 \cdot 0.2 = 0.72 + 0.02 = 0.74$. Yeni durum eskisine çok yakın kaldı.
- Güncelleme kapısı neredeyse açık, $z_t = 0.9$: $h_t = 0.1 \cdot 0.8 + 0.9 \cdot 0.2 = 0.08 + 0.18 = 0.26$. Yeni durum adaya yaklaştı.

Sıfırlama kapısının etkisini görmek için adayın hesabına bakalım. Basitlik için $W_h = 1$, $U_h = 1$, $b_h = 0$ ve bu ayın girdisi $x_t = 0.3$ olsun. $r_t = 1$ iken geçmiş tam olarak hesaba girer: $\tilde{h}_ t = \tanh(0.3 + 1 \cdot 0.8) = \tanh(1.1) \approx 0.80$. $r_t = 0$ iken geçmiş tamamen devre dışı kalır: $\tilde{h}_ t = \tanh(0.3 + 0 \cdot 0.8) = \tanh(0.3) \approx 0.29$. Gerçek modelde $z_t$ ve $r_t$ sabit değildir; her ay, o ayın girdisine ve önceki duruma bakılarak yeniden hesaplanır ve bunları üreten ağırlıklar eğitimle öğrenilir.

Keras'ın GRU'su bu denklemleri iki küçük gösterim farkıyla uygular; aşağıdaki parametre sayımında görülen "her ağırlık seti için iki yanlılık" bu farklardan gelir.

<details><summary>Matematiğini merak edenler için: Keras'ın GRU'su bu yazımdan nasıl ayrılır?</summary>

(1) Kaynaklarda son denklemde $`z_t`$ ile $`1-z_t`$ bazen yer değiştirmiş olarak yazılır; Keras'ın uygulaması da $`h_t = z_t \odot h_{t-1} + (1-z_t) \odot \tilde{h}_t`$ biçimindedir. Bu yalnızca kapının neyi "açık" saydığıyla ilgili bir gösterim farkıdır; model aynı şeyi öğrenir. (2) Keras'ın varsayılan ayarında (`reset_after=True`) sıfırlama kapısı, önceki gizli durum $`U_h`$ ile çarpıldıktan **sonra** uygulanır ve bu çarpıma ayrı bir yanlılık $`b'_h`$ eklenir:

```math
\tilde{h}_t = \tanh\big(W_h x_t + b_h + r_t \odot (U_h h_{t-1} + b'_h)\big)
```

Yukarıdaki aday durum denklemi ise GRU'nun özgün yazımıdır (Keras'ta `reset_after=False`). Keras, $`z_t`$ ve $`r_t`$ kapılarında da girdi tarafı ve gizli durum tarafı için ayrı birer yanlılık tutar; aşağıdaki parametre sayımında görülen "her ağırlık seti için iki yanlılık" buradan gelir.

</details>

Böylece GRU, LSTM'e göre:

- daha az parametre kullanır (üç ağırlık seti),
- daha hızlı eğitilir,
- küçük veri kümelerinde ezberlemeye biraz daha az eğilim gösterebilir.

Zaman serisi söz konusu olduğunda GRU da tıpkı LSTM gibi belirli sayıda önceki adımı (son 12 ay) girdi olarak alır ve bir sonraki adımı tahmin etmeye çalışır. Aşağıdaki kodda LSTM'le **birebir aynı** veri hazırlığını, aynı `look_back = 12` değerini ve aynı eğitim ayarlarını kullanıyoruz. Böylece iki model arasındaki fark, rastgele başlangıç ağırlıkları dışında, yalnızca hücre yapısından kaynaklanır.

```python
# 13.1'de hazırlanan trainX, trainY, testX, testY, scaler, dates, test_dates,
# testY_inv ve look_back değişkenlerini kullanır.
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, GRU, Dense

# Aynı başlangıç koşulları için tohumu yeniden sabitliyoruz
tf.keras.utils.set_random_seed(SEED)

model_gru = Sequential()
# Girdi şekli LSTM'dekiyle aynı: (12 zaman adımı, 1 özellik)
model_gru.add(Input(shape=(look_back, 1)))
# 50 birimli GRU katmanı
model_gru.add(GRU(50))
model_gru.add(Dense(1))

model_gru.compile(loss='mean_squared_error', optimizer='adam')
model_gru.summary()   # GRU katmanı: 7950 parametre (LSTM'de 10400)

# LSTM ile aynı eğitim ayarları: adil karşılaştırma için
model_gru.fit(trainX, trainY, epochs=100, batch_size=1, verbose=2)

# Tahminler ve orijinal ölçeğe dönüş
train_predict_gru = scaler.inverse_transform(model_gru.predict(trainX, verbose=0))
test_predict_gru = scaler.inverse_transform(model_gru.predict(testX, verbose=0))

rmse_gru = np.sqrt(mean_squared_error(testY_inv, test_predict_gru[:, 0]))
print(f'GRU Modeli RMSE Değeri: {rmse_gru:.2f}')

# Görselleştirme
plt.figure(figsize=(15, 7))
plt.plot(dates, dataset[:, 0], label='Orijinal Veri')
plt.plot(dates[look_back:train_size], train_predict_gru[:, 0], label='Eğitim Tahminleri (GRU)')
plt.plot(test_dates, test_predict_gru[:, 0], label='Test Tahminleri (GRU)', color='green')
plt.axvline(test_dates[0], color='gray', linestyle=':', label='Test başlangıcı')
plt.title('GRU Modeli ile Yolcu Sayısı Tahmini')
plt.xlabel('Tarih')
plt.ylabel('Yolcu Sayısı')
plt.legend()
plt.show()
```

Kod, LSTM kodunun neredeyse aynısıdır; değişen iki şey vardır. Birincisi, `LSTM(50)` yerine `GRU(50)` katmanı kullanılır. İkincisi, model kurulmadan önce `tf.keras.utils.set_random_seed(SEED)` yeniden çağrılır. Böylece GRU'nun ağırlıkları, LSTM eğitimi sırasında üretilen rastgele sayılardan etkilenmeden, aynı tohumdan başlar ve kodu tek başına çalıştırdığınızda da aynı sonucu verir. `compile`, `fit`, `predict` ve `inverse_transform` satırları 13.2'de anlattığımız gibi çalışır.

**Çıktının yorumu:** Keras'ın varsayılan GRU uygulaması (`reset_after=True`) her ağırlık seti için iki yanlılık tutar (13.3'teki not). Bu yüzden parametre sayısı $3 \cdot [50 \cdot (1 + 50) + 2 \cdot 50] = 3 \cdot [2550 + 100] = 3 \cdot 2650 = 7950$ olur. LSTM'in 10400 parametresine göre fark $10\,400 - 7950 = 2450$, yani yaklaşık %24'tür ($2450 / 10\,400 \approx 0.236$).

Bizim bilgisayarımızda `SEED = 42` ile GRU'nun test RMSE'si **183.64** çıktı; LSTM'in 46.19'unun yaklaşık dört katı. Eğitim hatası ise iki modelde de benzer ve küçüktü (yaklaşık 13–15 bin yolcu). Sorun eğitimde değil, test döneminde ortaya çıkıyor. Bunun bir model hatası mı yoksa şanssız bir başlangıç mı olduğunu anlamak için aynı kodu yalnızca tohumu değiştirerek yeniden çalıştırdık:

| Tohum (`SEED`) | LSTM test RMSE | GRU test RMSE |
| --- | --- | --- |
| 42 | 46.19 | 183.64 |
| 1 | 50.10 | 47.31 |
| 7 | 93.20 | 52.66 |

![Aynı GRU modelinin iki farklı tohumla test tahminleri](../images/ch13_gru_tohum.svg)

*Şekil 13.3 — Aynı GRU mimarisi, aynı veri ve aynı eğitim ayarlarıyla, yalnızca tohum değiştirilerek eğitildi. `SEED = 1` ile tahminler (mavi, kesikli) gerçek seriyi izler; `SEED = 42` ile tahminler (kırmızı) girdiler eğitim döneminin en büyük değerini (gri kesikli çizgi) aşmaya başladıktan sonra dağılır ve 1959–1960'ta sıfıra kadar düşer.*

Tablo ve Şekil 13.3 bu bölümün belki de en önemli dersini veriyor: Küçük bir veri setinde, eğitim aralığının dışına çıkmak zorunda kalan bir sinir ağının sonucu **başlangıç ağırlıklarına çok duyarlıdır**. Test girdileri ölçeklenmiş değerde 1.99'a kadar çıkar (13.1.1) ve modelin bu bölgedeki davranışını eğitim verisi hiç belirlememiştir. Bir tohumda ağırlıklar bu bölgede "makul" bir davranış üretir, diğerinde üretmez. LSTM de bu sorundan muaf değildir (`SEED = 7` ile 93.20). Bu yüzden iki modeli tek bir çalıştırmayla karşılaştırıp "LSTM GRU'dan iyidir" ya da tersini söylemek yanlış olur. Doğru yaklaşım, her modeli birkaç tohumla ve birkaç zaman dilimiyle (Bölüm 14'teki zaman serisi çapraz doğrulaması) değerlendirip ortalamaya bakmaktır. Sorunun kendisini hafifletmenin yolu ise seriyi farklar üzerinden modellemektir (13.1.1'deki not): Farklar eğitim aralığının dışına çok daha az taşar. 13.6'daki laboratuvarda bunu sınayacağız.

> **Uygulama 13.3 · Küçük bir GRU, üç tohum** (Python, ~4 dk; eğitim yaklaşık 15 sn)
>
> Tohum duyarlılığını GPU'suz, kısa bir eğitimle kendiniz görün. Bu kod 13.1'deki değişkenleri (`trainX`, `trainY`, `testX`, `scaler`, `testY_inv`, `look_back`) kullanır; 13.1'in kodunu aynı oturumda (Colab/Jupyter'de önceki hücrelerde) çalıştırdıktan sonra yeni bir hücreye yazın.
>
> ```python
> # 13.1'deki kodu çalıştırdıktan sonra (trainX, trainY, testX, scaler, testY_inv hazır olmalı)
> from tensorflow.keras.models import Sequential
> from tensorflow.keras.layers import Input, GRU, Dense
>
> birim = 16                                     # GRU'daki birim (hafıza) sayısı
> for tohum in [1, 7, 42]:
>     tf.keras.utils.set_random_seed(tohum)
>     model = Sequential([Input(shape=(look_back, 1)), GRU(birim), Dense(1)])
>     model.compile(loss='mean_squared_error', optimizer='adam')
>     model.fit(trainX, trainY, epochs=50, batch_size=8, verbose=0)   # kısa eğitim
>     tahmin = scaler.inverse_transform(model.predict(testX, verbose=0))[:, 0]
>     print(f"Tohum {tohum:2d}: test RMSE = {np.sqrt(mean_squared_error(testY_inv, tahmin)):.2f}")
> ```
>
> **Ne göreceksiniz:** Bizim bilgisayarımızda (Windows, TensorFlow 2.21, yalnızca işlemci) `Tohum  1: test RMSE = 53.74`, `Tohum  7: test RMSE = 54.93`, `Tohum 42: test RMSE = 56.03` çıktı ve aynı bilgisayarda tekrar çalıştırınca aynı sayılar geldi. Sizin değerleriniz birkaç birim farklı olabilir. Önemli olan üçünün birbirine yakın (yaklaşık 50–60) olmasıdır. Ekranda içinde `retracing` geçen uyarılar görebilirsiniz; döngüde model yeniden kurulduğu için çıkar ve zararsızdır.
>
> **Şimdi siz:** `birim = 4` yapıp yeniden çalıştırın. Üç tohumun sonuçları birbirine yine yakın mı? Neden?
>
> <details><summary>Cevap</summary>
>
> Bizde `115.70`, `72.19`, `112.79` çıktı: hem hata büyüdü hem de tohumlar arasındaki fark 40 birimi aştı. 4 birimlik bir GRU deseni öğrenmeye yetecek kapasiteye sahip değil (yetersiz öğrenme, Bölüm 8.4.3); nereye varacağı da büyük ölçüde başlangıç ağırlıklarına bağlı. Sayılarınız farklı olabilir, ama "küçük model, geniş yayılım" deseni genelde görülür. Ders: Bir modeli tek tohumla değerlendirmeyin; birim sayısı gibi ayarları değiştirirken de her ayarı birkaç tohumla deneyin.
>
> </details>

### 13.4. 1D-CNN: Desen Tabanlı Yaklaşım

Şimdiye kadar zaman serilerine üç temel felsefeyle yaklaştık: seriyi istatistiksel bir modelle açıklamak (ARIMA), geçmişi hatırlamak (LSTM, GRU) ve kurallar oluşturmak (XGBoost); Prophet ise seriyi bileşenlere ayırıp eğri uydurur. Yapay zeka literatüründe, genellikle görüntü işlemeyle özdeşleşmiş olsa da zaman serilerinde de başarılı sonuçlar veren bir yöntem daha vardır: **1D-CNN (bir boyutlu evrişimli sinir ağı)**.

CNN'leri çoğunlukla "bu resimde kedi var mı?" sorusuyla duyarız. Orada ağ, resmin üzerinde küçük pencereler gezdirerek kenarları ve köşeleri öğrenir. Zaman serisinde mantık aynıdır; yalnızca pencere iki boyutlu bir resim yerine tek boyutlu bir dizi üzerinde kayar. Filtreler, verinin içindeki yükseliş eğilimini, ani düşüşü veya tepe noktasını birer **desen** olarak tanımayı öğrenir.

LSTM veriyi bir hikâye gibi baştan sona okuyup aklında tutmaya çalışır; CNN ise veriye desen taraması gibi yaklaşır. "Geçen ay ne oldu?" sorusundan çok "Son üç aydaki hareketin şekli neye benziyor?" sorusuna odaklanır. Bu özellik gürültüyü süzmede ve kısa vadeli desenleri yakalamada etkilidir.

#### 13.4.1. Evrişim, Filtre, `kernel_size` ve Havuzlama

Evrişimin fikri basittir: Birkaç sayıdan oluşan küçük bir **filtre** (ağırlık listesi) serinin üzerine konur, altında kalan değerlerle eleman eleman çarpılır, çarpımlar toplanır ve tek bir sayı elde edilir. Sonra filtre bir adım sağa kaydırılır ve aynı işlem tekrarlanır. Sonuçta seri boyunca "bu konumda filtrenin aradığı desen ne kadar güçlü?" sorusunun cevaplarından oluşan yeni bir dizi çıkar. Bu diziye **özellik haritası (feature map)** denir.

**Günlük hayattan bir örnek:** Bir filtre, üzerine küçük bir şekil çizilmiş şeffaf bir şablona benzer (ör. üç kare boyunca "yukarı çıkan çizgi"). Şablonu grafik kâğıdının üzerinde soldan sağa kaydırırsınız; her konumda alttaki eğri şablona ne kadar benziyorsa o kadar yüksek bir puan yazarsınız. Puanların dizisi özellik haritasıdır. Benzetmenin sınırı: Gerçek ağda şablonlar elle çizilmez, eğitimle öğrenilir.

**Tanım (1D evrişim):** Uzunluğu $K$ olan bir filtrenin ağırlıkları $w_0, \dots, w_{K-1}$ ve yanlılığı $b$ olsun. Filtrenin $t$ konumundaki çıktısı:

```math
\underbrace{a_t}_{\substack{t\text{ konumundaki}\\\text{çıktı}}} = \underbrace{g}_{\text{aktivasyon}}\Big(\overbrace{\sum_{k=0}^{K-1} w_k x_{t+k}}^{\substack{\text{filtre altındaki }K\text{ değerin}\\\text{ağırlıklı toplamı}}} + \underbrace{b}_{\text{yanlılık}}\Big)
```

**Ne anlatıyor?** Filtre, serinin $t$ konumundan başlayan $K$ değerinin üzerine konur; her değer filtrenin karşılık gelen ağırlığıyla çarpılır, çarpımlar toplanır, yanlılık eklenir ve sonuç aktivasyon fonksiyonundan geçirilir. Elde edilen sayı, filtrenin aradığı desenin o konumda ne kadar güçlü olduğunu gösterir.

Burada $K$ filtre uzunluğudur (Keras'ta `kernel_size`), $w_k$ filtrenin eğitimle öğrenilen ağırlıklarıdır, $g$ aktivasyon fonksiyonudur (burada ReLU, 10.2.1). Toplam sembolü $K = 3$ için yalnızca $w_0 x_t + w_1 x_{t+1} + w_2 x_{t+2}$ demektir.

**Sayısal örnek:** Şekil 13.4'teki elle seçilmiş filtrenin ağırlıkları $w_0 = -1$, $w_1 = 0$, $w_2 = +1$, yanlılığı $b = 0$ olsun. Seri 1949'un ilk ayları: 112, 118, 132, 129, 121, 135, … Filtre ilk üç aya oturduğunda:

```math
\begin{aligned}
a_1 &= (-1) \cdot 112 + 0 \cdot 118 + (+1) \cdot 132 = -112 + 0 + 132 = 20 &&\Rightarrow \text{ReLU: } 20\\
a_2 &= (-1) \cdot 118 + 0 \cdot 132 + (+1) \cdot 129 = -118 + 0 + 129 = 11 &&\Rightarrow \text{ReLU: } 11\\
a_3 &= (-1) \cdot 132 + 0 \cdot 129 + (+1) \cdot 121 = -132 + 0 + 121 = -11 &&\Rightarrow \text{ReLU: } 0
\end{aligned}
```

Bu filtre aslında $a_t = x_{t+2} - x_t$ farkını, yani "iki ay sonraki değer bugünküne göre ne kadar yüksek?" sorusunu hesaplar. Pozitif sonuç üç aylık bir yükselişi, negatif sonuç düşüşü gösterir; ReLU düşüşleri 0'a çevirir ve yalnızca yükselişleri bırakır. 12 aylık seride filtre 10 farklı konuma oturabilir ($12 - 3 + 1 = 10$), bu yüzden 10 çıktı oluşur: 20, 11, 0, 6, 27, 13, 0, 0, 0, 0.

**Havuzlama (pooling):** `MaxPooling1D(pool_size=2)` bu diziyi ikişerli gruplara ayırır ve her gruptan yalnızca en büyüğünü tutar: (20, 11) → 20, (0, 6) → 6, (27, 13) → 27, (0, 0) → 0, (0, 0) → 0. 10 değer 5'e iner. Havuzlama hem hesabı küçültür hem de desenin bir ay erken ya da geç görülmesini önemsiz kılar: Yükseliş grubun birinci ya da ikinci ayında olsun, sonuç aynıdır.

**Günlük hayattan bir örnek:** Havuzlama, her iki günlük dilimden yalnızca en yüksek sıcaklığı deftere yazmaya benzer. Defter yarı yarıya incelir ve sıcak dalganın pazartesi mi salı mı başladığı önemsizleşir, ama "bu iki günde sıcak bir gün vardı" bilgisi korunur. Benzetmenin sınırı: Hangi günün sıcak olduğu bilgisi kaybolur.

**Açıklama:** Filtre, serinin üzerinde birer adım kayarak (`strides=1`) her konumda ardışık $K$ değerin ağırlıklı toplamını hesaplar. Aynı ağırlıklar serinin her yerinde kullanılır (**ağırlık paylaşımı**, *weight sharing*). Bu yüzden "Şubat–Mart yükselişi" deseni hangi yılda görülürse görülsün aynı filtre tarafından yakalanır. Yukarıdaki $[-1, 0, +1]$ filtresini biz seçtik; gerçek modelde 64 filtrenin her birinin ağırlıkları eğitim sırasında öğrenilir ve her filtre kendine farklı bir desen (yükseliş, düşüş, tepe, çukur …) bulur.

![1D evrişim filtresinin kayması](../images/ch13_conv1d.svg)

*Şekil 13.4 — Üç elemanlı bir filtre 1949 yılının 12 ayı üzerinde kayar. Her konumda bir çıktı üretilir, ReLU negatifleri sıfırlar, `MaxPooling1D(pool_size=2)` ise uzunluğu yarıya indirerek her çiftteki en güçlü sinyali tutar.*

> **Uygulama 13.4.1a · Evrişimi elle yapın, Keras'la karşılaştırın** (Python, ~5 dk)
>
> $[-1, 0, +1]$ filtresini 1949'un 12 ayı üzerinde önce kendiniz gezdirin, sonra aynı ağırlıkları bir Keras `Conv1D` katmanına yerleştirip sonucu karşılaştırın.
>
> ```python
> import numpy as np
> import tensorflow as tf
>
> x = np.array([112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118], dtype="float32")  # 1949
> w = np.array([-1, 0, 1], dtype="float32")                    # filtre
> elle = np.array([np.sum(w * x[t:t + 3]) for t in range(10)])  # 10 konumda çarp-topla
> elle = np.maximum(elle, 0)                                    # ReLU: negatifleri 0 yap
> print("Elle        :", elle)
> print("Elle havuz  :", elle.reshape(5, 2).max(axis=1))        # 5 çift, her çiftin en büyüğü
>
> conv = tf.keras.layers.Conv1D(filters=1, kernel_size=3, activation="relu")  # padding='valid'
> conv.build((None, 12, 1))                                     # ağırlık yerlerini oluştur
> conv.set_weights([w.reshape(3, 1, 1), np.zeros(1)])           # bizim filtremiz ve b = 0
> y = conv(x.reshape(1, 12, 1))                                 # (örnek, zaman adımı, özellik)
> print("Keras       :", y.numpy().ravel())
> print("Keras havuz :", tf.keras.layers.MaxPooling1D(pool_size=2)(y).numpy().ravel())
> ```
>
> `[... for t in range(10)]` her `t` konumu için köşeli parantezdeki hesabı yapıp sonuçları bir listede toplar. `reshape(5, 2)` 10 değeri 5 satır, 2 sütunluk tabloya dizer; `max(axis=1)` her satırın en büyüğünü alır. `set_weights` katmanın rastgele ağırlıklarını bizim seçtiğimiz sayılarla değiştirir.
>
> **Ne göreceksiniz:**
>
> ```text
> Elle        : [20. 11.  0.  6. 27. 13.  0.  0.  0.  0.]
> Elle havuz  : [20.  6. 27.  0.  0.]
> Keras       : [20. 11.  0.  6. 27. 13.  0.  0.  0.  0.]
> Keras havuz : [20.  6. 27.  0.  0.]
> ```
>
> Elle hesap, Keras ve metindeki sayılar birebir aynıdır: `Conv1D` gerçekten "kaydır, çarp, topla, ReLU uygula" işini yapar.
>
> **Şimdi siz:** (1) Filtreyi `[1, 0, -1]` yapın. Hangi ayları "yakalar"? Çıktıyı tahmin edin. (2) Filtreyi eski hâline getirip Keras katmanına `padding="same"` ekleyin. Keras çıktısı kaç değerlik olur ve ilk değeri neden 118'dir?
>
> <details><summary>Cevap</summary>
>
> (1) Bu filtre $x_t - x_{t+2}$'yi, yani düşüşleri ölçer: `[0. 0. 11. 0. 0. 0. 12. 29. 32. 1.]`, havuzlama sonrası `[0. 11. 0. 29. 32.]`. En güçlü sinyaller yaz sonrasındaki düşüştedir: Ağustos → Ekim ($148 - 119 = 29$) ve Eylül → Kasım ($136 - 104 = 32$). (2) 12 değer: `[118. 20. 11. 0. 6. 27. 13. 0. 0. 0. 0. 0.]`. `'same'` serinin başına ve sonuna birer 0 eklediği için ilk konumda hesap $(-1) \cdot 0 + 0 \cdot 112 + 1 \cdot 118 = 118$ olur. Bu kenar etkisi gerçek bir yükseliş değildir; dolgunun yan etkisidir.
>
> </details>

Keras'taki `Conv1D` ve ilgili katmanların parametreleri:

| Parametre / katman | Anlamı |
| --- | --- |
| `filters` | Kaç farklı desen aranacağı; her filtre ayrı bir özellik haritası üretir |
| `kernel_size` | Filtrenin aynı anda kaç zaman adımına baktığı |
| `padding` | `'valid'`: kenar eklenmez, çıktı $`n-K+1`$ uzunluğundadır; `'same'`: kenarlara sıfır eklenir, çıktı uzunluğu girdiyle aynı kalır; `'causal'`: $`K-1`$ sıfır yalnızca başa eklenir, uzunluk yine korunur ve $`t`$ konumundaki çıktı yalnızca $`t`$ ve öncesine bakar (1949 örneğinde `[112. 118. 20. 11. 0. …]`) |
| `MaxPooling1D(pool_size=2)` | Ardışık iki değerin en büyüğünü alır: uzunluk yarıya iner, küçük kaymalara karşı dayanıklılık artar |
| `Flatten` + `Dense` | Özellik haritalarını tek bir sayı listesine açıp tahmine dönüştürür |

Bizim modelimizdeki sayıları birlikte izleyelim. Girdi 12 aylık penceredir. `padding='same'` serinin iki ucuna birer 0 ekler; 14 değerlik dizide 3'lük filtre $14 - 3 + 1 = 12$ konuma oturur ve uzunluk 12 olarak kalır (`'valid'` olsaydı yukarıdaki örnekteki gibi 10'a inerdi). Sağ uca eklenen 0 bir sızıntı değildir: Pencerenin tamamı tahmin edilen aydan önceki aylardır, eklenen 0 da gelecekten gelen bir değer değil, yapay bir dolgudur. `'causal'` dolgu ise pencerenin içinde bile her konumun yalnızca geçmişe bakmasını gerektiren mimarilerde (ör. genişletilmiş evrişimle kurulan derin modellerde) kullanılır. İlk evrişim katmanındaki 64 filtrenin her biri ayrı bir 12 değerlik özellik haritası üretir; çıktının şekli `(12, 64)` olur. Havuzlama uzunluğu $12 / 2 = 6$'ya indirir. İkinci evrişim katmanı 128 filtreyle `(6, 128)`, ikinci havuzlama `(3, 128)` verir. `Flatten` bu $3 \cdot 128 = 384$ sayıyı tek bir uzun listeye dizer; `Dense(50)` bunları 50 sayıya, `Dense(1)` de tek tahmine indirir.

Birden fazla evrişim katmanı üst üste konduğunda ikinci katmandaki bir filtre, ilk katmanın desenlerinin birleşimine bakar. Havuzlamayla birlikte her katman serinin daha uzun bir bölümünü "görür". Buna filtrenin **alıcı alanı (receptive field)** denir. Örneğin ilk katmandaki bir filtre 3 ayı görür. Havuzlamadan sonra ikinci katmandaki 3'lük bir filtre, her biri iki ilk-katman çıktısını özetleyen 3 değere, yani 6 ilk-katman çıktısına bakar; bu 6 çıktının her biri 3 aylık, birbirine bir ay kaydırılmış dilimlerden geldiği için toplamda $6 + 2 = 8$ aylık bir dilimi kapsar.

> **Uygulama 13.4.1b · `padding` ve havuzlama şekli nasıl değiştirir?** (Python, ~3 dk)
>
> 13.4.2'deki iki evrişim bloğunu (eğitmeden) kurun ve her katmanın çıktı şeklini yazdırın.
>
> ```python
> from tensorflow.keras.models import Sequential
> from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Flatten
>
> dolgu = "same"                                # sonra "valid" deneyin
> model = Sequential([Input(shape=(12, 1)),
>                     Conv1D(64, kernel_size=3, padding=dolgu), MaxPooling1D(2),
>                     Conv1D(128, kernel_size=3, padding=dolgu), MaxPooling1D(2),
>                     Flatten()])
> for katman in model.layers:
>     print(f"{katman.name:16s} {katman.output.shape}")   # her katmanın çıktı şekli
> ```
>
> **Ne göreceksiniz:**
>
> ```text
> conv1d           (None, 12, 64)
> max_pooling1d    (None, 6, 64)
> conv1d_1         (None, 6, 128)
> max_pooling1d_1  (None, 3, 128)
> flatten          (None, 384)
> ```
>
> Metindeki hesabın aynısı: 12 → 6 → 3 ve $3 \cdot 128 = 384$. `None` örnek sayısıdır; model her sayıda örneği kabul ettiği için boş bırakılır.
>
> **Şimdi siz:** (1) `dolgu = "valid"` yapın. Her satırdaki uzunluğu önce $n - K + 1$ ve "ikiye böl, küsuratı at" kurallarıyla tahmin edin. (2) `"valid"` iken iki `kernel_size`'ı da 5 yapın. Ne olur?
>
> <details><summary>Cevap</summary>
>
> (1) $12 - 3 + 1 = 10$ → havuz 5 → $5 - 3 + 1 = 3$ → havuz 1 (3/2'nin tam kısmı) → `Flatten` 128. Çıktı: `(None, 10, 64)`, `(None, 5, 64)`, `(None, 3, 128)`, `(None, 1, 128)`, `(None, 128)`. (2) Hata alırsınız: `ValueError: Computed output size would be zero or negative...`. $12 - 5 + 1 = 8$ → havuz 4 → 4 uzunluğundaki diziye 5'lik filtre sığmaz. Kısa pencerelerde büyük `kernel_size` ile `'valid'` birlikte kullanılamaz.
>
> </details>

#### 13.4.2. 1D-CNN Uygulaması

Aşağıdaki kod 13.1'deki ortak veriyi kullanır. Evrişimli model LSTM'den çok daha fazla parametre taşır (44261; LSTM'de 10451) ve 60 örnekle eğitildiğinde genel deseni öğrenmek yerine eğitim verisini ezberleyebilir. Bunu izlemek için XGBoost'ta olduğu gibi eğitim kümesinin son 12 ayını **doğrulama** kümesi olarak ayırıyor ve **erken durdurma** kullanıyoruz (bkz. 11.4 ve 8.1.1): Doğrulama hatası iyileşmeyi bırakınca eğitim kesilir.

1D-CNN bölümünün tam kodu (yaklaşık 260 satır) kod dosyasındadır; aşağıda kilit satırlar yer alıyor. Dosyada katmanlar tek tek, açıklamalı olarak alt alta yazılmıştır.

```python
# 1D-CNN — kilit satırlar (tam kod: Codes/python/ch13_derin_ogrenme.py)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Flatten, Conv1D, MaxPooling1D, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

val_size = 12
cnn_scaler = MinMaxScaler().fit(dataset[:train_size - val_size])
cnn_X, cnn_y = create_dataset(cnn_scaler.transform(dataset), look_back)
cnn_X = cnn_X.reshape(-1, look_back, 1)
train_end = train_size - look_back - val_size
val_end = train_size - look_back
X_train, y_train = cnn_X[:train_end], cnn_y[:train_end]
X_val, y_val = cnn_X[train_end:val_end], cnn_y[train_end:val_end]
X_test, y_test = cnn_X[val_end:], cnn_y[val_end:]

def build_cnn_model(look_back, filters=64, kernel_size=3, dropout_rate=0.2):
    model = Sequential([
        Input(shape=(look_back, 1)),
        Conv1D(filters=filters, kernel_size=kernel_size, activation='relu', padding='same'),
        MaxPooling1D(pool_size=2), Dropout(dropout_rate),
        Conv1D(filters=filters * 2, kernel_size=kernel_size, activation='relu', padding='same'),
        MaxPooling1D(pool_size=2), Dropout(dropout_rate),
        Flatten(), Dense(50, activation='relu'), Dropout(dropout_rate),
        Dense(1)                                    # regresyon çıktısı
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

model_cnn = build_cnn_model(look_back, filters=64, kernel_size=3, dropout_rate=0.2)
early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=1)
history = model_cnn.fit(X_train, y_train, epochs=300, batch_size=16,
                        validation_data=(X_val, y_val), callbacks=[early_stop], verbose=1)

test_pred_inv = cnn_scaler.inverse_transform(model_cnn.predict(X_test, verbose=0))
y_test_inv = cnn_scaler.inverse_transform(y_test.reshape(-1, 1))
rmse_cnn = np.sqrt(mean_squared_error(y_test_inv, test_pred_inv))   # 13.5'te kullanılır
```

Kısaca: 1955 yılı erken durdurma için doğrulamaya ayrılır, model iki evrişim–havuzlama bloğu ve iki yoğun katmandan kurulur, eğitim doğrulama hatası 20 epoch boyunca iyileşmeyince durur ve en iyi epoch'un ağırlıklarına dönülür.

<details><summary>Kodu satır satır okuyalım</summary>

- **Ölçekleme ve iç doğrulama.** 1955 yılı, CNN için epoch seçimine ayrılır. `cnn_scaler` yalnızca 1949–1954 ölçümlerinden öğrenir. Eğitim hedefleri için 60 pencere, iç doğrulama için 12 pencere ve test için 60 pencere vardır. Her tahmin penceresi hedef aydan önceki 12 ayı içerir. İlk doğrulama ve test pencerelerinin geçmiş bağlamı bir önceki dilimden gelir.

- **`def build_cnn_model(look_back, filters=64, kernel_size=3, dropout_rate=0.2)`:** Modeli bir fonksiyonun içinde kurmak, aynı mimariyi farklı ayarlarla (ör. `filters=32`) tek satırda yeniden üretmeyi sağlar; dosyadaki hiperparametre karşılaştırması bunu kullanır. `Sequential([...])` katmanları `add` yerine köşeli parantez içinde bir liste olarak alır; iki yazım aynı modeli kurar.
- **`Conv1D(filters, kernel_size, activation='relu', padding='same')`:** 13.4.1'de anlatılan evrişim katmanıdır: 64 farklı 3'lük filtre, ReLU aktivasyonu, uzunluğu koruyan kenar dolgusu.
- **`MaxPooling1D(pool_size=2)`:** İkişerli gruplardan en büyüğünü tutar ve uzunluğu yarıya indirir (13.4.1'deki örnek).
- **`Dropout(0.2)`:** Seyreltme (dropout) katmanıdır; eğitimin her adımında katmandaki nöronların rastgele seçilmiş yüzde 20'sini geçici olarak kapatır (çıktılarını 0 yapar). Her gün rastgele birkaç üyesi izinli olan bir ekip düşünün: Ekip tek bir kişiye bağımlı kalamaz ve işi paylaşmayı öğrenir. Ağ da böylece tek tek nöronlara dayanmak yerine daha genel desenler öğrenir. Eğitimde açık kalan değerler $1 / (1 - 0.2) = 1.25$ ile çarpılarak büyütülür; böylece katmanın çıktısının ortalama büyüklüğü değişmez. Tahmin sırasında (`predict`) dropout kapanır, bütün nöronlar çalışır ve büyütme yapılmaz.
- **`Flatten()`, `Dense(50, activation='relu')` ve `Dense(1)`:** Özellik haritalarını tek bir listeye açıp önce 50 sayıya, sonra tek tahmine indirir (şekiller 13.4.1'deki hesapta).
- **`compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])`:** Kayıp yine ortalama kare hatadır (`'mse'`, `'mean_squared_error'` yazımının kısaltması). Öğrenme oranı açıkça 0.001 olarak verilmiştir. `metrics=['mae']` ortalama mutlak hatayı da izler; MAE eğitimi etkilemez, yalnızca raporlanır.
- **`EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)`:** Her epoch sonunda doğrulama kaybını (`val_loss`) izler. **Sabır (patience)**, iyileşme olmadan kaç epoch bekleneceğidir. Örneğin doğrulama kaybı en düşük değerine 35. epoch'ta ulaşmış ve sonraki 20 epoch boyunca bu değerin altına hiç inememişse eğitim 55. epoch'un sonunda durur. `restore_best_weights=True` modelin ağırlıklarını 55. epoch'taki hâlinden 35. epoch'taki en iyi hâline geri çevirir.

  **Günlük hayattan bir örnek:** Erken durdurma, fotoğraf makinesinde elle netlik ayarlamaya benzer. Halkayı çevirdikçe görüntü netleşir (doğrulama hatası düşer), bir noktadan sonra yeniden bulanıklaşır (hata yükselir). Sabır (`patience`), "belki yine netleşir" diye kaç tık daha çevireceğinizdir; bulanıklık sürerse en net olduğu konuma geri dönersiniz (`restore_best_weights=True`).

- **`fit(..., epochs=300, batch_size=16, validation_data=(X_val, y_val), callbacks=[early_stop])`:** 300 yalnızca bir üst sınırdır; erken durdurma genellikle çok daha önce keser. 60 eğitim örneği 16'lık yığınlara bölündüğünde her epoch'ta 4 güncelleme yapılır (16 + 16 + 16 + 12). `validation_data` doğrulama kümesini, `callbacks` ise her epoch sonunda çağrılacak yardımcıları (burada erken durdurma) verir. `fit` eğitim boyunca kaydedilen kayıpları `history` nesnesinde döndürür; dosyadaki öğrenme eğrileri bu kayıtlardan çizilir.
- **Son üç satır** test tahminlerini ve gerçek değerleri `inverse_transform` ile yolcu sayısına çevirir ve test RMSE'sini `rmse_cnn` adıyla saklar.

</details>

> **Uygulama 13.4.2a · Erken durdurmanın kararını elle izleyin** (Python, ~3 dk)
>
> Elinizde 12 epoch'luk doğrulama kayıpları olsun. `EarlyStopping`'in sabır (`patience`) kuralını birkaç satırla uygulayın.
>
> ```python
> val_loss = [0.30, 0.22, 0.18, 0.17, 0.19, 0.16, 0.18, 0.20, 0.21, 0.22, 0.25, 0.24]
> patience = 3                                 # sabır: iyileşmesiz kaç epoch beklenecek
> en_iyi, en_iyi_epoch, bekleme = float("inf"), 0, 0
> for epoch, kayip in enumerate(val_loss, 1):
>     if kayip < en_iyi:                       # yeni rekor: kaydet, sayacı sıfırla
>         en_iyi, en_iyi_epoch, bekleme = kayip, epoch, 0
>     else:                                    # iyileşme yok: sayacı 1 artır
>         bekleme += 1
>     print(f"epoch {epoch:2d}: val_loss {kayip:.2f}  en iyi epoch {en_iyi_epoch}  bekleme {bekleme}")
>     if bekleme == patience:
>         print(f"-> {epoch}. epoch'ta durdu; geri yüklenen ağırlıklar: epoch {en_iyi_epoch}")
>         break
> ```
>
> `float("inf")` sonsuz büyük bir sayıdır; ilk kayıp ne olursa olsun ondan küçük olduğu için ilk epoch rekor sayılır. `break` döngüyü hemen bitirir.
>
> **Ne göreceksiniz:** Son satırlar:
>
> ```text
> epoch  8: val_loss 0.20  en iyi epoch 6  bekleme 2
> epoch  9: val_loss 0.21  en iyi epoch 6  bekleme 3
> -> 9. epoch'ta durdu; geri yüklenen ağırlıklar: epoch 6
> ```
>
> Beşinci epoch'taki küçük kötüleşme (0.19) sayacı yalnızca 1'e çıkarır; 6. epoch'ta yeni rekor (0.16) gelince sayaç sıfırlanır. Ardından üç epoch üst üste iyileşme olmayınca eğitim durur ve en iyi epoch'un (6) ağırlıkları geri yüklenir: tıpkı Şekil 13.5'teki 16 → 36 örneği gibi. (Aynı kayıpları Keras'ın kendi `EarlyStopping` sınıfına verdiğimizde de 9. epoch'ta durup 6. epoch'u seçtiğini kontrol ettik.)
>
> **Şimdi siz:** `patience = 5` ve `patience = 1` için durma epoch'unu ve geri yüklenecek epoch'u önce tahmin edin, sonra çalıştırın.
>
> <details><summary>Cevap</summary>
>
> `patience = 5`: 11. epoch'ta durur, epoch 6 geri yüklenir (7–11 arası beş epoch iyileşmesiz). `patience = 1`: 5. epoch'ta durur, epoch 4 geri yüklenir. Sabır çok küçükse tek bir gürültülü epoch eğitimi erken keser ve 6. epoch'taki daha iyi noktaya hiç ulaşılmaz.
>
> </details>

Dosya bu satırlara ek olarak eğitim, doğrulama ve test için RMSE, MAE ve MAPE değerlerini (Bölüm 8.2), öğrenme eğrilerini, hata analizini ve hiperparametre karşılaştırmasını da içerir; metrikler orijinal ölçekte verilir.

Tam kod: [`Codes/python/ch13_derin_ogrenme.py`](../Codes/python/ch13_derin_ogrenme.py) · [Notebook](../Codes/notebooks/ch13_derin_ogrenme.ipynb)

Eğitim eğrisi ağırlık güncellemelerini, doğrulama eğrisi erken durdurmayı değerlendirmek içindir. 1955'i ölçekleyiciye dahil etmek eğitim girdilerinin ölçeğini önceden değiştirir. Örneğin eğitim dilimindeki maksimum 302 bin yolcudur, 1955 eklenince 364 bine çıkar.

![Erken durdurma: eğitim ve doğrulama kaybı](../images/ch13_erken_durdurma.svg)

*Şekil 13.5 — Bölümdeki 1D-CNN çalıştırmasından erken durdurma örneği. En düşük doğrulama kaybı 16. epoch'ta görüldüğünde, 20 epoch boyunca iyileşme gelmezse eğitim 36. epoch'ta durur ve 16. epoch'un ağırlıkları geri yüklenir.*

İsteğe bağlı yapılandırma döngüsü yalnızca doğrulama hatalarını raporlar. Aşağıdaki test tablosunda önceden belirlenmiş CNN yapılandırması kullanılır. Küçük bir doğrulama diliminde birkaç puanlık fark, mimarinin etkisiyle tohum etkisini ayırmaya yetmez.

> **Uygulama 13.4.2b · 44261 parametreyi saydırın** (Python, ~4 dk)
>
> 13.4.2'deki mimariyi eğitmeden kurun ve her katmanın parametre sayısını yazdırın.
>
> ```python
> from tensorflow.keras.models import Sequential
> from tensorflow.keras.layers import Input, Conv1D, MaxPooling1D, Dropout, Flatten, Dense
>
> def cnn(filters=64, kernel_size=3):          # 13.4.2'deki mimari (derlemeden, eğitmeden)
>     return Sequential([Input(shape=(12, 1)),
>         Conv1D(filters, kernel_size, activation='relu', padding='same'), MaxPooling1D(2), Dropout(0.2),
>         Conv1D(filters * 2, kernel_size, activation='relu', padding='same'), MaxPooling1D(2), Dropout(0.2),
>         Flatten(), Dense(50, activation='relu'), Dropout(0.2), Dense(1)])
>
> model = cnn(filters=64, kernel_size=3)
> for katman in model.layers:
>     if katman.count_params() > 0:            # parametresi olmayan katmanları atla
>         print(f"{katman.name:10s} {katman.count_params():6d}")
> print("Toplam    ", model.count_params())
> ```
>
> **Ne göreceksiniz:**
>
> ```text
> conv1d        256
> conv1d_1    24704
> dense       19250
> dense_1        51
> Toplam     44261
> ```
>
> Metindeki elle hesabın aynısı. Havuzlama, dropout ve `Flatten` katmanları hiç parametre taşımaz; öğrenilen sayıların çoğu ikinci evrişim katmanında ve `Dense(50)`'dedir.
>
> **Şimdi siz:** Çalıştırmadan önce elle hesaplayın: (1) `filters=32` (ikinci katman 64 filtre) olursa toplam kaç olur? (2) `filters=64, kernel_size=5` olursa hangi satırlar değişir?
>
> <details><summary>Cevap</summary>
>
> (1) $32 \cdot (3 + 1) = 128$; $64 \cdot (3 \cdot 32 + 1) = 6208$; `Flatten` $3 \cdot 64 = 192$ → $192 \cdot 50 + 50 = 9650$; $51$. Toplam **16037**. (2) Yalnızca evrişim satırları değişir: $64 \cdot (5 + 1) = 384$ ve $128 \cdot (5 \cdot 64 + 1) = 41\,088$; `Dense` satırları aynı kalır (19250 ve 51), çünkü `'same'` dolgu uzunluğu değiştirmez. Toplam **60773**.
>
> </details>

1D-CNN'in zaman serilerindeki **güçlü yanları:**

- Yerel desenleri (trend değişimleri, ani sıçramalar, kısa mevsimsel şekiller) iyi yakalar.
- Hesaplamalar paralel yapılabildiği için tekrarlayan ağlardan daha hızlı eğitilir.
- Ağırlık paylaşımı sayesinde ilk evrişim katmanı çok az parametre taşır (bizim modelde 256); parametrelerin çoğu 64 kanalı 128 filtreye bağlayan ikinci evrişim katmanında (24704) ve `Dense(50)` katmanındadır (19250).

**Zayıf yanları:**

- Çok uzun vadeli bağımlılıkları yakalamakta zorlanabilir; alıcı alanı sınırlıdır.
- Sıralı yapıyı doğrudan modellemez; iki desenin hangi sırayla geldiği bilgisi havuzlamayla kısmen kaybolur.
- Mevsimsellik için ek özellik mühendisliği gerekebilir.

**İyileştirme önerileri:** Daha fazla Conv1D katmanı kullanmak, alıcı alanı genişletmek için **genişletilmiş evrişim (dilated convolution)**, yani filtrenin aradaki adımları atlayarak daha uzun bir geçmişi görmesini sağlamak, CNN + LSTM hibrit modeller kurmak ve mevsimsel farkı alınmış veriyle çalışmak.

#### 13.4.3. 1D-CNN ile Tekrarlayan Ağların Karşılaştırması

**Karma kullanım:** Modern araştırmalarda **CNN-LSTM hibrit** modelleri sıkça görülür. Önce CNN ile verideki önemli desenler çıkarılır, sonra bu özellikler LSTM'e verilerek zamansal ilişki kurulur.

İki yaklaşımın odak farkı 13.4'ün girişinde, hız farkı yukarıdaki güçlü yanlar listesinde özetlendi; hız farkını aşağıdaki kutuda kendiniz ölçebilirsiniz.

> **Uygulama 13.4.3 · Sıralı hesap ve paralel hesap: süreyi ölçün** (Python, ~4 dk)
>
> Benzer büyüklükte bir LSTM ve bir 1D-CNN'e 2000 rastgele pencere verip tahmin süresini ölçün (eğitim yok).
>
> ```python
> import time
> import numpy as np
> from tensorflow.keras.models import Sequential
> from tensorflow.keras.layers import Input, LSTM, Conv1D, GlobalMaxPooling1D, Dense
>
> adim = 200                                          # pencere uzunluğu (zaman adımı)
> X = np.random.default_rng(0).random((2000, adim, 1)).astype("float32")   # 2000 rastgele pencere
> lstm = Sequential([Input(shape=(adim, 1)), LSTM(32), Dense(1)])
> cnn = Sequential([Input(shape=(adim, 1)), Conv1D(32, 3, activation="relu"),
>                   Conv1D(32, 3, activation="relu"),
>                   GlobalMaxPooling1D(), Dense(1)])  # GlobalMaxPooling1D: her filtrenin en büyük değeri
> for ad, model in [("LSTM", lstm), ("1D-CNN", cnn)]:
>     model.predict(X[:10], verbose=0)                # ısınma turu (ilk çağrı hep yavaştır)
>     t0 = time.perf_counter()
>     model.predict(X, verbose=0)
>     print(f"{ad:6s}: {time.perf_counter() - t0:.2f} sn, {model.count_params()} parametre")
> ```
>
> `np.random.default_rng(0).random(...)` 0–1 arasında rastgele sayılardan istenen şekilde bir dizi üretir. `time.perf_counter()` o anki zamanı saniye olarak verir; iki ölçümün farkı geçen süredir.
>
> **Ne göreceksiniz:** Süreler bilgisayara göre değişir. Bizim bilgisayarımızda (yalnızca işlemci) LSTM yaklaşık 0.8–0.9 sn, 1D-CNN yaklaşık 0.15–0.25 sn sürdü; parametre sayıları her yerde aynıdır: LSTM 4385, 1D-CNN 3265. Daha az değil, benzer sayıda parametreyle CNN birkaç kat hızlıdır, çünkü 200 konumdaki evrişimleri aynı anda hesaplayabilir. LSTM ise $h_t$ için $h_{t-1}$'i beklemek zorundadır. (GPU yok uyarısı çıkarsa görmezden gelin.)
>
> **Şimdi siz:** `adim = 800` yapın. İki modelin süresi ve parametre sayısı nasıl değişir? Tahmin edip çalıştırın.
>
> <details><summary>Cevap</summary>
>
> Parametre sayıları değişmez (4385 ve 3265): pencere uzunluğu ağırlık sayısını etkilemez (Uygulama 13.2'deki sonuçla aynı). Bizde LSTM yaklaşık 2.7–3.3 sn'ye çıktı (adım sayısıyla birlikte yaklaşık 4 kat), 1D-CNN ise yalnızca 0.3–0.45 sn'ye. Pencere uzadıkça sıralı hesabın dezavantajı büyür.
>
> </details>

### 13.5. Model Karşılaştırması

**Tek adımlı deney.** İlk 84 ay geliştirme dönemi, Ocak 1956–Aralık 1960 test dönemidir. Her model bir sonraki ayı tahmin eder ve yeni gerçekleşmeler geldikçe bunları girdi veya filtre güncellemesi olarak kullanır. Kestirim katsayıları ve ağ ağırlıkları testte sabittir. CNN, geliştirme döneminin son 12 ayını erken durdurmaya ayırır. Her satır aynı tarihler ve yolcu birimindeki RMSE ile değerlendirilir (Bölüm 8.5).

```python
from statsmodels.tsa.statespace.sarimax import SARIMAX

series = pd.Series(dataset[:, 0].astype(float), index=dates)
train_data = series.iloc[:-test_horizon]
test_data = series.iloc[-test_horizon:]
sarima = SARIMAX(train_data, order=(1, 0, 0), seasonal_order=(0, 1, 1, 12),
                 trend='c').fit(disp=False)
tek_adim = sarima.extend(test_data).fittedvalues
rmse_arima = mean_squared_error(test_data, tek_adim)**0.5
```

`extend()` yeni gözlemlerle modeli yeniden kestirmeden filtreyi ilerletir. Ocak 1956 tahmini 1955 sonundaki bilgiyle yapılır. Ocak gerçekleşmesi filtreye girdikten sonra Şubat tahmini üretilir. Kod dosyası SARIMA'yı LSTM, GRU, CNN, XGBoost ve iki naive referansla aynı tabloda raporlar. Mevsimsel naive referansı için test ayından 12 ay önceki son erişilebilir gerçekleşme alınır. Birden çok tohumla tekrar ederek sinir ağı satırlarının ne kadar değiştiğini ölçün.

Uygulamanın bir CPU çalıştırması aşağıdaki sonuçları verdi. Sinir ağı sayıları tohuma ve ortama bağlıdır.

| Yöntem | Tek adımlı test RMSE |
| --- | ---: |
| SARIMA | 13.96 |
| 1D-CNN | 31.21 |
| Mevsimsel naive | 42.54 |
| Naive | 45.57 |
| LSTM | 46.19 |
| XGBoost | 86.31 |
| GRU | 183.64 |

**Sabit başlangıçlı deney.** Aralık 1955'te bir kez tahmin üretilir. SARIMA'nın `sarima.forecast(60)` çıktısı RMSE 47.87, 1955'in 12 ayını beş kez tekrarlayan mevsimsel naive ise 126.01 verir. Sinir ağlarını da bu koşulda değerlendirmek için özyinelemeli veya doğrudan çok adımlı tahmin uygulamak gerekir. İki deneyde Aralık 1960 aynı hedef tarihtir, ancak tek adımlı tahmin Kasım 1960'a kadar ulaşan bilgiye, sabit başlangıçlı tahmin Aralık 1955'e kadar ulaşan bilgiye dayanır.

**Alıştırma.** SARIMA katsayılarını bütün 144 ayla yeniden kestirip son 60 ayın tek adımlı uyum değerlerini alın. Mevcut RMSE ile farkı ölçün ve yeni hesabın neden bir test sonucu sayılamayacağını açıklayın.

#### 13.5.1. Hangi Bölüm Hangi Test Dönemini Kullandı?

Notlar boyunca `AirPassengers` farklı test dönemleriyle değerlendirildi. Başlıca uygulamalar:

| Test dönemi | Uzunluk | Kullanan bölümler |
| --- | --- | --- |
| 1960 | 12 ay | 8.3 (R), 9.3 (Prophet), 19 (Gretl), 10.1.5 ve 10.3, 11.4 (XGBoost, Python) |
| 1956–1960 | 60 ay | 7.7 (ARIMA, Python), 8.4.2, 13; 14.4 ve 14.5'te aynı 60 ay beş ayrı 12 aylık fold olarak |
| Ağustos 1958 – Aralık 1960 | 29 ay | 11.5 (Weka Explorer, %80 sıralı ayrım) |
| Kasım 1959 – Aralık 1960 | 14 ay | 12 (Weka Forecast, held out `0.1`) |

Farklı test dönemlerindeki hata değerleri doğrudan karşılaştırılamaz: Her sonuçta başlangıç tarihi, ufuk ve geçmiş gözlemlerin hangi sıklıkta güncellendiği birlikte belirtilmelidir (bkz. 8.5).

---

### 13.6. Laboratuvar: Sinir Ağını Farklar Üzerinden Eğitin

13.1.1'deki not ve 13.3'ün sonu aynı çareyi öneriyordu: Sinir ağını seviye yerine farklar üzerinden eğitmek. Bölüm 11.6'da bunun XGBoost'ta işe yaradığını gördük. Bu laboratuvarda aynı fikri Uygulama 13.3'teki küçük GRU'ya (16 birim, 50 epoch) uyguluyoruz. Model iki hedefle eğitilir: seviye ve mevsimsel fark $d_t = y_t - y_{t-12}$ (Bölüm 2.1). Fark hedefinde model "bu ay, geçen yılın aynı ayından ne kadar farklı olacak?" sorusunu öğrenir. Tahmin, geçen yılın aynı ayına eklenerek yeniden yolcu sayısına çevrilir (11.4.2'deki geri dönüşüm).

> **Uygulama 13.6 · Seviye mi, mevsimsel fark mı?** (Python, ~5 dk; altı model Colab'da yaklaşık bir dakikada eğitilir)
>
> Kod 13.1'e bağlı değildir; boş bir hücrede tek başına çalışır. Colab'da dosya yolu yerine `https://raw.githubusercontent.com/erkanozhan/AI_Based_Time_Series-Data_Analytics/main/data/AirPassengers.csv` yazın.
>
> ```python
> import numpy as np
> import pandas as pd
> import tensorflow as tf
> from tensorflow.keras.models import Sequential
> from tensorflow.keras.layers import Input, GRU, LSTM, Dense
>
> seri = pd.read_csv("data/AirPassengers.csv")["Passengers"].to_numpy(dtype="float32")
> test_n, pencere = 60, 12                         # 1956-1960 test, 12 aylık pencere (13.1)
>
> def pencereler(z):                               # 13.1.2'deki kayan pencerenin kısa yazımı
>     X = np.array([z[i:i + pencere] for i in range(len(z) - pencere)])
>     return X[..., None], z[pencere:]             # X şekli: (örnek, 12, 1)
>
> def dene(hedef, tohum, katman=GRU):
>     z = seri if hedef == "seviye" else seri[12:] - seri[:-12]   # fark: y_t - y_(t-12)
>     egitim_son = len(z) - test_n
>     lo, hi = z[:egitim_son].min(), z[:egitim_son].max()          # ölçek yalnızca eğitimden
>     X, y = pencereler((z - lo) / (hi - lo))
>     tf.keras.utils.set_random_seed(tohum)
>     m = Sequential([Input(shape=(pencere, 1)), katman(16), Dense(1)])
>     m.compile(loss="mse", optimizer="adam")
>     m.fit(X[:egitim_son - pencere], y[:egitim_son - pencere], epochs=50, batch_size=8, verbose=0)
>     p = m.predict(X[egitim_son - pencere:], verbose=0)[:, 0] * (hi - lo) + lo   # orijinal birime dön
>     if hedef == "fark":
>         p = p + seri[-test_n - 12:-12]           # geri dönüş: geçen yılın aynı ayı + tahmin edilen fark
>     return np.sqrt(np.mean((seri[-test_n:] - p) ** 2))
>
> for hedef in ["seviye", "fark"]:
>     r = [dene(hedef, t) for t in [1, 7, 42]]
>     print(f"{hedef:7s} RMSE: {np.round(r, 2)}  ortalama: {np.mean(r):.2f}")
> ```
>
> Kodda yeni olan birkaç parça var:
>
> - `seri[12:] - seri[:-12]` her ayı 12 ay öncesinden çıkarır; sonuç 132 aylık mevsimsel fark serisidir.
> - `X[..., None]` sona bir eksen ekler; 13.1.3'teki `reshape(-1, 12, 1)` ile aynı işi görür.
> - `(z - lo) / (hi - lo)` 10.1.4'teki min-max ölçeklemedir. `lo` ve `hi` yalnızca eğitim döneminden alınır, tahminden sonra `* (hi - lo) + lo` ile ölçek geri çevrilir.
> - Test düzeni 13.5'teki gibi tek adımlıdır: Her pencere, tahmin edilen aydan önceki 12 ayın gerçek değerlerini içerir.
>
> **Ne göreceksiniz** (Colab, TensorFlow 2.21, işlemci):
>
> ```text
> seviye  RMSE: [53.74 54.93 56.03]  ortalama: 54.90
> fark    RMSE: [13.02 13.04 13.16]  ortalama: 13.07
> ```
>
> Sonuçları okuyalım:
>
> 1. **Seviye satırı, Uygulama 13.3'ün sonucudur:** aynı model, aynı tohumlar, aynı sayılar.
> 2. **Fark hedefiyle hata dörtte birin altına iner** (54.90'dan 13.07'ye). Üç tohumun sonuçları da birbirinden en fazla 0.14 birim farklıdır; 13.3'teki tohum duyarlılığı neredeyse kaybolur. Nedeni 13.1.1'deki tavandır. Seviye hedefinde test girdileri ölçekli olarak 1.99'a kadar çıkar, yani model eğitimde hiç görmediği bir bölgede çalışmak zorunda kalır. Fark hedefinde test değerleri 0.11 ile 1.17 arasında kalır, eğitimdeki 0–1 aralığına çok yakındır.
> 3. **Fark modeli, mevsimsel naive'in üzerine öğrenilmiş bir düzeltmedir.** Model bütün farkları 0 tahmin etseydi tahmin "geçen yılın aynı ayı" olurdu ve RMSE mevsimsel naive'in 42.54'ü çıkardı. GRU bu hatanın yaklaşık üçte ikisini düzeltir.
> 4. **13.07, 13.5'teki SARIMA'nın 13.96'sının bile biraz altındadır.** Yine de bu, "GRU SARIMA'dan iyidir" demek için yetmez. Sonuç tek bir 60 aylık dönemden ve üç tohumdan geliyor; böyle bir iddia Bölüm 14'teki gibi birkaç zaman diliminde sınanmalıdır. Bu tablodan çıkarılabilecek sağlam sonuç başkadır: 13.5'teki sinir ağı satırları ile SARIMA arasındaki farkın büyük kısmı mimariden değil, **hedefin seçiminden** geliyordu.
>
> **Şimdi siz:** Aynı deneyi LSTM ile yapın: Döngüdeki satırı `r = [dene(hedef, t, LSTM) for t in [1, 7, 42]]` olarak değiştirin. Fark hedefi LSTM'de de aynı etkiyi gösteriyor mu?
>
> <details><summary>Cevap</summary>
>
> ```text
> seviye  RMSE: [59.48 71.83 73.14]  ortalama: 68.15
> fark    RMSE: [16.83 14.07 16.74]  ortalama: 15.88
> ```
>
> Evet. LSTM'de seviye hedefi daha da kötüdür ve tohumlar arasında 14 birimlik bir fark vardır. Fark hedefiyle ortalama 15.88'e iner ve yayılım yaklaşık 3 birime düşer. Bu küçük düzende GRU biraz daha iyi sonuç verir. Ama iki mimari arasındaki fark (13.07'ye karşı 15.88), hedef seçiminin yarattığı farkın (her iki mimaride 40 birimden fazla) yanında küçüktür.
>
> </details>

---

[İçindekiler](../Course_notes.md) · [← 12. Weka Zaman Serisi Tahmin Modülü (Forecast Sekmesi)](12_weka_zaman_serisi_tahmin_modulu_forecast_sekmesi.md) · [14. TimeSeriesSplit: Zaman Serisinde Çapraz Doğrulama →](14_timeseriessplit_zaman_serisinde_capraz_dogrulama.md)
