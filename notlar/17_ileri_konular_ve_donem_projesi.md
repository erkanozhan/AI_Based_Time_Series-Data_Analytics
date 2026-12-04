[İçindekiler](../Course_notes.md) · [← 16. Zaman Serisi Tahmininde 10 Altın Kural](16_zaman_serisi_tahmininde_10_altin_kural.md) · [18. VAR: Çok Değişkenli Zaman Serisi Modeli →](18_var_cok_degiskenli_zaman_serisi_modeli.md)

## 17. İleri Konular ve Dönem Projesi

Bu bölümde öğrenci eksik ölçümlerle gizli bir durumu günceller, bir periyodu frekans alanında teşhis eder ve dış değişkenlerin erişilebilirliğini dikkate alan bir tahmin deneyi tasarlar. Son laboratuvarda (17.7) hiç eğitilmeden tahmin üreten hazır bir temel modeli dersin referanslarıyla karşılaştırır.

### 17.1. Durum Uzayı ve Kalman Filtresi

Bir sensörün gerçek seviyesi $z_t$ doğrudan görülemesin. **Yerel seviye modeli** (local level model) şu iki denklemden oluşur:

```math
z_t=z_{t-1}+\eta_t,\qquad y_t=z_t+\epsilon_t,\qquad
\eta_t\sim N(0,Q),\quad \epsilon_t\sim N(0,R).
```

Geçiş gürültüsü $Q$ sürecin ne kadar oynadığını, ölçüm gürültüsü $R$ sensöre ne kadar güvenilebildiğini belirler. Gürültüler zaman boyunca ve başlangıç durumundan bağımsızdır. $m$ gizli seviyenin koşullu ortalaması, $P$ koşullu varyansı olsun. Yeni ölçüm öncesi tahmin ve ölçüm sonrası güncelleme şöyledir:

```math
m_t^- = m_{t-1},\quad P_t^- = P_{t-1}+Q,\quad
K_t = \frac{P_t^-}{P_t^-+R},\quad
m_t = m_t^-+K_t(y_t-m_t^-),\quad P_t=(1-K_t)P_t^-.
```

Ölçüm eksikse $m_t=m_t^-$ ve $P_t=P_t^-$ bırakılır. Filtreleme (filtering) $t$ anına kadar gelen veriyi kullanır. Yumuşatma (smoothing) geçmiş bir durum için daha sonra gelen ölçümleri de kullanır. Yumuşatılmış durum gerçek zamanlı test girdisi olarak kullanılırsa ileriye bakma sızıntısı doğabilir.

**Alıştırma.** $m_0=20$, $P_0=1$, $Q=0.25$, $R=1$ ve ölçümler 22, eksik, 23 olsun. Üç adımı elle hesaplayın. İkinci adımda belirsizlik nasıl değişir? $R=4$ olduğunda ilk ölçümün ağırlığına ne olur? [Kalman, 1960](https://cs-www.cs.yale.edu/homes/yry/readings/general/Kalman1960.pdf)

### 17.2. ACF'den Spektruma

Durağan bir seride, otokovaryans mutlak toplamlanabilir olduğunda spektral yoğunluk (spectral density) onun Fourier dönüşümüdür. Frekansın birimi örnek başına çevrimdir:

```math
f(\nu)=\sum_{k=-\infty}^{\infty}\gamma(k)e^{-2\pi i k\nu},
\qquad -\tfrac12 \le \nu \le \tfrac12.
```

ACF tekrarları gecikmeler üzerinden, spektrum frekanslar üzerinden gösterir. Periodogram, sonlu bir serinin Fourier katsayılarının kare büyüklüklerinden hesaplanan spektrum kestirimidir. Sonlu pencere nedeniyle frekans ızgarasına oturmayan bir sinüsün enerjisi komşu frekanslara yayılır. Bu olgu **spektral sızıntıdır** (spectral leakage). Örnekleme frekansı yetersiz olduğunda farklı frekansların aynı örnek dizisini üretmesi ise Bölüm 3.3'teki **örtüşme (aliasing)** olgusudur.

```python
import numpy as np
from scipy.signal import periodogram

t = np.arange(120)
y = np.sin(2 * np.pi * t / 20)
for n in (120, 110):
    for pencere in ("boxcar", "hann"):
        f, guc = periodogram(y[:n], fs=1.0, window=pencere)
        print(n, pencere, f[guc.argmax()])
```

**Alıştırma.** Dört periodogramı aynı frekans aralığında çizin. Hann penceresinin yan lobları ve ana lobu nasıl değiştirdiğini açıklayın. Ardından 10 örnekte bir ölçüm alarak Nyquist frekansına gelindiğinde fazın gözlemlere etkisini inceleyin.

### 17.3. Dinamik Regresyon ve Veri Erişim Zamanı

Dinamik regresyonda (dynamic regression) $y_t=\beta^\top x_t+n_t$ ve $n_t$ bir ARIMA sürecidir. Dış değişkenler koşullu ortalamayı, zamana bağlı hatalar kalan doğrusal bağımlılığı açıklar. Katsayı yorumu regresörlerin dışsallığına ve model belirtimine bağlıdır. Tahmin aralığı verilen regresör senaryosuna koşulludur. Regresör tahminindeki belirsizliği taşımak için birden fazla senaryo veya ortak bir olasılık modeli gerekir.

| Girdi | Tahmin anında nasıl kullanılır? |
| --- | --- |
| Takvim ve planlı tatil | İlgili gelecek tarih için doğrudan hesaplanır |
| Gerçekleşen sıcaklık | Yalnız yayımlanmış ölçüm geçmişi kullanılır |
| Gelecekteki sıcaklık | O tarihte erişilebilir hava tahmini veya belirtilen senaryo kullanılır |
| Revize edilen veya geç yayımlanan seri | Gözlem tarihiyle birlikte yayın tarihi ve sürüm saklanır |

**Alıştırma.** Aylık enerji talebini sıcaklık ve takvimle açıklayan iki denklem kurun. Birinde hatalar beyaz gürültü, diğerinde ARIMA yapısında olsun. Her ikisini gelecekte bilinen takvim ve aynı sıcaklık senaryosuyla değerlendirin. Gerçekleşmiş gelecek sıcaklığıyla hesabı tekrarlayın ve farklılığın üretimde neden elde edilemeyeceğini açıklayın. Merkezli hareketli ortalamayı ve yalnız geçmişi kullanan alternatifini de karşılaştırın.

**Uygulama.** Aşağıdaki örnek, sınırları belli bir sentetik veri setinde aynı regresörleri ve aynı 12 adımlı görevi kullanır. Sıcaklık senaryosu yalnız geçmiş ayların takvim ortalamalarından üretilir. Gerçekleşen sıcaklıkla yapılan koşullu hesap, üretimde erişilebilir bir hava tahmini olsaydı edinilebilecek ek bilginin etkisini gösterir.

```python
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX

rng = np.random.default_rng(42)
t = np.arange(120)
ay = t % 12
sinus = np.sin(2 * np.pi * ay / 12)
sicaklik = 17 + 8 * sinus + rng.normal(0, 2, len(t))
soklar = rng.normal(0, 3, len(t))
hata = soklar.copy()
for i in range(1, len(t)):
    hata[i] += 0.7 * hata[i - 1]
talep = 60 + 2 * (sicaklik - 17) + 7 * sinus + hata

kesim = 108
x = np.column_stack((sicaklik, sinus))
ay_ort = np.array([sicaklik[:kesim][ay[:kesim] == m].mean() for m in range(12)])
senaryo = np.column_stack((ay_ort[ay[kesim:]], sinus[kesim:]))
for derece in ((0, 0, 0), (1, 0, 0)):
    model = SARIMAX(talep[:kesim], exog=x[:kesim], order=derece, trend="c").fit(disp=False)
    for ad, girdi in (("senaryo", senaryo), ("gerçekleşen sıcaklık", x[kesim:])):
        tahmin = model.forecast(len(girdi), exog=girdi)
        print(derece, ad, np.mean(np.abs(talep[kesim:] - tahmin)).round(2))
```

Bu sabit başlangıçta senaryo MAE'si beyaz gürültü modeli için 4.24, AR(1) hatalı model için 5.18 çıktı. Gerçekleşen sıcaklık koşulunda değerler sırasıyla 3.95 ve 4.73. Verinin üretiminde AR(1) kullanıldığı hâlde tek bir test bloğunda basit model daha düşük hata verebilir.

### 17.4. Ortak Tahmin Deneyi

[Python betiği](../Codes/python/ch17_ortak_tahmin_deneyi.py) · [Jupyter notebook](../Codes/notebooks/ch17_ortak_tahmin_deneyi.ipynb)

Depo kökünde `python Codes/python/ch17_ortak_tahmin_deneyi.py` komutuyla yeniden üretilebilir.

Betik yerel AirPassengers verisini ve sabit tohumla üretilen üç sentetik sensör serisini kullanır. Sensörlerde 121. ölçümde düzey değişir. Ridge cezası önceki iki doğrulama başlangıcında seçilir ve test başlamadan sabitlenir. Testte mevsimsel naive, Holt–Winters, gecikmeli Ridge, XGBoost ve küçük bir çok katmanlı algılayıcı aynı üç başlangıçta 1, 3 ve 12 adım ileri tahmin üretir. Modeller her başlangıçta eldeki geçmişle eğitilir. Test bloğu içindeki özyinelemeli tahminler önceki tahminleri girdi olarak kullanır.

Tablo seri ve ufuk başına MAE, MASE ve mevsimsel naive'e göre MAE kazanımı verir. Sinir ağı için üç tohumun sonuçlarını da gösterir. Üç başlangıç bir üstünlük iddiası için sınırlı kanıt sunar. Sensör deneyi düzey değişiminden önce ve sonra davranışı kontrollü biçimde gösterir. Farklı gerçek serilerde genelleme için ikinci bir ampirik veri kaynağı ekleyin. [Monash Time Series Forecasting Archive](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/eddea82ad2755b24c4e168c5fc2ebd40-Paper-round2.pdf)

**Alıştırma.** Ridge'den takvim özelliklerini çıkarın. Önceki doğrulamada aynı ceza seçimi yöntemini uygulayın. Yeni test hatalarını başlangıç ve ufuk bazında özgün modelle eşleştirin. Düzey değişiminden sonraki hataları inceleyin. Ardından sensörlere ayrı modeller uydurmakla ortak bir model eğitmenin farkını karşılaştırın.

### 17.5. Dönem Projesi

Bir gerçek zaman serisi veya ilişkili bir seri koleksiyonu seçin. Problem, tahmin başlangıcı, hedef ufuklar, veri ve yayın tarihleri ile kayıp fonksiyonunu deneyden önce kaydedin. En az bir mevsimsel referans, bir istatistiksel model ve bir öğrenen model kullanın. Ayarları geliştirme döneminde seçin ve son test sonuçlarını aynı hedef ve başlangıçlardan karşılaştırın. Bir bileşen çıkarma (ablation) deneyi ve modelin en zayıf olduğu dönem için hata analizi sunun. Olasılıksal tahminde kapsama ile aralık skorunu birlikte raporlayın. Teslim bir çalıştırılabilir notebook, kısa rapor ve veri sözlüğünden oluşur.

| Ölçüt | Puan |
| --- | ---: |
| Veri kökeni, zaman hizalaması ve yeniden üretilebilirlik | 20 |
| Bilgi erişimi, zamansal doğrulama ve test protokolü | 30 |
| Eşleşmiş referans kıyası, metrikler ve belirsizlik | 25 |
| Bileşen çıkarma, başarısızlık analizi ve sonuçların yorumu | 25 |

### 17.6. İsteğe Bağlı Laboratuvar — Rejim Değişimini Tespit Etmek

Tek bir aykırı ölçüm ile kalıcı seviye değişimi farklı tepkiler gerektirir. Önce mevsimsel naive tahmin artığı $e_t = y_t-y_{t-12}$ hesaplanır. İlk 84 gözlemden artık ortalaması $\mu$ ve standart sapması $s$ öğrenilir. Sonraki her ölçümde, pozitif sapmaları biriktiren birikimli toplam (CUSUM) istatistiği $C_t=\max(0,C_{t-1}+(e_t-\mu)/s-k)$ güncellenir. $k$ küçük sapmaları bastırır. $C_t$ alarm eşiğini aşarsa alarm verilir ve sayaç yeniden başlatılır. Aynı istatistik Bölüm 15.8'de bir pompanın titreşim verisine uygulanmış ve yaklaşan arızayı eşik kuralından 79 saat önce yakalamıştır.

**Alıştırma.** 17.4'ün sensör serilerinde 85–108. ölçümleri eşik seçimine ayırın. Eşiği sabitleyip 109. ölçümden itibaren alarm verin. 121. ölçümde başlayan değişimden önceki yanlış alarmları sayın. Değişimden sonraki ilk alarmın gecikmesini ölçün ve hiç alarm verilmediyse bunu raporlayın. Sonra tek bir ölçüme büyük sapma ekleyerek üç sigma ve birikimli alarm yöntemlerini karşılaştırın. Zaman boyunca tarama yapan bu düzeni tüm seri kapandıktan sonra bölütleme yapan bir yöntemle karşılaştırın. [Killick, Fearnhead ve Eckley, 2012](https://doi.org/10.1080/01621459.2012.737745)

### 17.7. İsteğe Bağlı Laboratuvar — Eğitimsiz Tahmin: Hazır Bir Temel Modelle (Chronos-2)

[Python betiği](../Codes/python/ch17_chronos.py) · [Jupyter notebook](../Codes/notebooks/ch17_chronos.ipynb) · [![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch17_chronos.ipynb)

Şimdiye kadar her modeli kendi serimizle eğittik: SARIMA katsayılarını, XGBoost ağaçlarını, LSTM ağırlıklarını hep `AirPassengers`'tan öğrendik. **Temel modeller** (*foundation models*) başka bir yol izler. Çok sayıda gerçek ve sentetik seriyle önceden bir kez eğitilirler. Yeni bir seride ise hiç eğitilmeden, yalnızca geçmişine bakarak tahmin üretirler. Buna **sıfır-atış** (*zero-shot*) tahmin denir. Büyük dil modellerinin metinde yaptığını bu modeller sayı dizilerinde yapar: Geçmiş değerleri bağlam olarak okur ve devamını tahmin eder.

Bu laboratuvarda Amazon'un açık kaynaklı (Apache-2.0) **Chronos** ailesinden yaklaşık 120 milyon parametreli **Chronos-2** modelini kullanıyoruz. Model `chronos-forecasting` paketiyle gelir; aşağıdaki sonuçlar Colab'da paketin 2.3.2 sürümüyle, yalnızca işlemciyle alınmıştır. Ağırlıklar ilk çalıştırmada Hugging Face'ten indirilir (yaklaşık 480 MB). Erişim anahtarı gerekmez: Colab `HF_TOKEN` için izin isterse reddedebilirsiniz; yalnızca "kimliksiz istek" uyarısı görürsünüz. Chronos'un arayüzü sürümden sürüme değişebildiği için kurduğunuz sürümü `pip show chronos-forecasting` ile kontrol edin.

Deney düzeni Bölüm 8.6'daki beş tahmin başlangıcıdır: Her yıl (1956–1960) için o yıldan önceki bütün aylar modele verilir, sonraki 12 ay tahmin edilir. Modelden üç kantil istenir (Bölüm 14.7): %50 (medyan) nokta tahmini olarak kullanılır, %10 ile %90 arası ise %80'lik bir tahmin bandıdır.

> **Uygulama 17.7 · Chronos-2'yi beş tahmin başlangıcında sınayın** (Python, Colab önerilir; ~5 dk, ilk indirme dahil)
>
> Colab'da önce `%pip install -q chronos-forecasting` hücresini çalıştırın, dosya yolu yerine de `https://raw.githubusercontent.com/erkanozhan/AI_Based_Time_Series-Data_Analytics/main/data/AirPassengers.csv` yazın.
>
> ```python
> import numpy as np
> import pandas as pd
> import torch
> from chronos import BaseChronosPipeline
>
> seri = pd.read_csv("data/AirPassengers.csv")["Passengers"].to_numpy(dtype="float32")
>
> def deney(ad, baglam=None):
>     model = BaseChronosPipeline.from_pretrained(ad, device_map="cpu")   # ilk seferde indirilir
>     satirlar = []
>     for yil in range(1956, 1961):                        # Bölüm 8.6'daki beş tahmin başlangıcı
>         son = (yil - 1949) * 12                          # o yıldan önceki ay sayısı
>         gecmis, gercek = seri[:son], seri[son:son + 12]
>         girdi = gecmis if baglam is None else gecmis[-baglam:]
>         q, _ = model.predict_quantiles([torch.tensor(girdi)], prediction_length=12,
>                                        quantile_levels=[0.1, 0.5, 0.9])
>         alt, medyan, ust = q[0].reshape(-1, 3).numpy().T  # %10, %50 ve %90 kantilleri
>         satirlar.append({"yil": yil,
>                          "Chronos": float(np.abs(gercek - medyan).mean()),
>                          "Snaive": float(np.abs(gercek - gecmis[-12:]).mean()),
>                          "kapsama": float(np.mean((gercek >= alt) & (gercek <= ust)))})
>     tablo = pd.DataFrame(satirlar).set_index("yil")
>     print(tablo.round(2))
>     print(tablo.mean().round(2))
>
> deney("amazon/chronos-2")
> ```
>
> Kodda `fit` satırı yoktur: Model eğitilmez, yalnızca indirilip kullanılır. Kodu satır satır okuyalım:
>
> - `BaseChronosPipeline.from_pretrained(ad, ...)` model adına bakıp doğru sınıfı (Chronos-2, Chronos-Bolt ya da özgün Chronos) kendisi seçer. `device_map="cpu"` modeli işlemcide çalıştırır.
> - `predict_quantiles([...], prediction_length=12, quantile_levels=[...])` bir seri listesi alır ve her seri için istenen kantilleri döndürür. Liste olmasının nedeni, modelin aynı anda birçok seriyi tahmin edebilmesidir.
> - `q[0].reshape(-1, 3)`: İlk serinin sonucunu 12 satır × 3 kantillik bir tabloya çevirir. Model aileleri sonucu farklı biçimde döndürür: Chronos-2'de şekil `(1, 12, 3)`, Chronos-Bolt'ta `(12, 3)`'tür. `reshape` iki durumda da aynı tabloyu verir. `.T` tabloyu çevirir; böylece üç sütun `alt`, `medyan` ve `ust` adlarıyla ayrı ayrı alınır.
> - `kapsama`: 12 ayın kaçının %10–%90 bandının içine düştüğüdür (14.7.1). Hedef yaklaşık 0.80'dir.
>
> **Ne göreceksiniz** (Colab, chronos-forecasting 2.3.2, işlemci; indirme ve uyarı satırları hariç):
>
> ```text
>       Chronos  Snaive  kapsama
> yil
> 1956    10.25   44.25     0.83
> 1957    15.89   40.17     0.75
> 1958    23.45   12.58     0.67
> 1959    30.56   47.33     0.58
> 1960    13.45   47.83     0.92
> Chronos    18.72
> Snaive     38.43
> kapsama     0.75
> dtype: float64
> ```
>
> Sonuçları Bölüm 8.6'daki SARIMA tablosuyla yan yana okuyalım:
>
> | Yıl | Chronos-2 (eğitimsiz) | SARIMA (8.6) | Mevsimsel naive |
> | --- | --- | --- | --- |
> | 1956 | 10.25 | 5.58 | 44.25 |
> | 1957 | 15.89 | 6.97 | 40.17 |
> | 1958 | 23.45 | 36.06 | 12.58 |
> | 1959 | 30.56 | 29.38 | 47.33 |
> | 1960 | 13.45 | 13.26 | 47.83 |
> | **Ortalama** | **18.72** | **18.25** | **38.43** |
>
> 1. **Hiç eğitilmeyen model, her yıl yeniden kurulan SARIMA ile aynı düzeydedir** (18.72'ye karşı 18.25). Seriyi log almadan, fark almadan ve derece seçmeden verdik. 1956–1957'de SARIMA açıkça daha iyidir. 1958'de ise Chronos-2 daha iyidir: Büyümesiz yılda geçen yılların hızlı büyümesini SARIMA kadar ileri taşımaz.
> 2. **Mevsimsel naive'i beş yılın dördünde yener.** 1958'de "geçen yılı kopyala" yine en iyisidir (12.58); 8.6'daki ders burada da geçerlidir.
> 3. **Bant makul ölçüde dürüsttür.** %80'lik bant ayların ortalama %75'ini kapsar. Uygulama 9.3a'da Prophet'ın %80'lik bandı 1960'ın yalnızca 4 ayını kapsıyordu.
> 4. **Bu sonuç iyimser olabilir.** `AirPassengers` dünyanın en çok kullanılan zaman serilerinden biridir. Bir temel modelin eğitim verisinde bu seri ya da kopyaları bulunabilir; o zaman model testi "ezberden" geçiyor olabilir. Bu bir tür sızıntıdır (Bölüm 10.1.5). Model kartı ve makale eğitim verisini listeler; ama adil bir sınama için model yayımlandıktan sonra oluşmuş ya da hiç yayımlanmamış bir veri gerekir. Dönem projesinde (17.5) temel model kullanacaksanız bunu raporunuzda tartışın.
>
> **Şimdi siz:**
>
> 1. Modele yalnızca son iki yılı verin: `deney("amazon/chronos-2", baglam=24)`. Hata ve kapsama nasıl değişir?
> 2. Daha küçük ve hızlı bir modeli deneyin: `deney("amazon/chronos-bolt-small")` (yaklaşık 48 milyon parametre, 190 MB). Chronos-2'ye ne kadar yaklaşır?
>
> <details><summary>Cevap</summary>
>
> | Yıl | Chronos-2, son 24 ay | Kapsama | Chronos-Bolt-small | Kapsama |
> | --- | --- | --- | --- | --- |
> | 1956 | 34.53 | 1.00 | 16.11 | 0.75 |
> | 1957 | 31.10 | 1.00 | 19.36 | 0.75 |
> | 1958 | 13.76 | 1.00 | 27.09 | 0.83 |
> | 1959 | 49.01 | 0.33 | 18.67 | 0.75 |
> | 1960 | 39.35 | 1.00 | 18.88 | 0.83 |
> | **Ortalama** | **33.55** | **0.87** | **20.02** | **0.78** |
>
> 1. Bağlam kısalınca hata neredeyse ikiye katlanır (18.72'den 33.55'e) ve mevsimsel naive'in (38.43) düzeyine yaklaşır. Kapsamanın yükselmesi iyi bir haber değildir: Model az veriyle belirsizliğini bilir ve bandı çok genişletir; dört yılda bütün ayları kapsar, 1959'da ise yine ıskalar. Temel model de kendi sınırları içinde geçmişten öğrenir: Ona ne kadar geçmiş verirseniz trendi ve yıllık deseni o kadar iyi görür.
> 2. Bolt-small ortalamada 20.02 ile Chronos-2'ye çok yakındır ve bandı da benzer ölçüde dürüsttür (0.78). Yıllara göre sıralama değişir: 1959'da Bolt açıkça daha iyidir (18.67'ye karşı 30.56), 1956–1958'de ise daha kötüdür. Beş başlangıçlık bir deney, iki model arasında bir kazanan ilan etmek için yetmez (Bölüm 14.4).
>
> </details>

**Kaynak.** [Ansari ve diğerleri, Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815) · [Ansari ve diğerleri, Chronos-2: From Univariate to Universal Forecasting](https://arxiv.org/abs/2510.15821) · [chronos-forecasting deposu](https://github.com/amazon-science/chronos-forecasting)

---

[İçindekiler](../Course_notes.md) · [← 16. Zaman Serisi Tahmininde 10 Altın Kural](16_zaman_serisi_tahmininde_10_altin_kural.md) · [18. VAR: Çok Değişkenli Zaman Serisi Modeli →](18_var_cok_degiskenli_zaman_serisi_modeli.md)
