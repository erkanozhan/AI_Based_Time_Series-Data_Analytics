[İçindekiler](../Course_notes.md) · [← 16. Zaman Serisi Tahmininde 10 Altın Kural](16_zaman_serisi_tahmininde_10_altin_kural.md) · [18. VAR: Çok Değişkenli Zaman Serisi Modeli →](18_var_cok_degiskenli_zaman_serisi_modeli.md)

## 17. İleri Konular ve Dönem Projesi

Bu bölümde öğrenci eksik ölçümlerle gizli bir durumu günceller, bir periyodu frekans alanında teşhis eder ve dış değişkenlerin erişilebilirliğini dikkate alan bir tahmin deneyi tasarlar.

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

---

[İçindekiler](../Course_notes.md) · [← 16. Zaman Serisi Tahmininde 10 Altın Kural](16_zaman_serisi_tahmininde_10_altin_kural.md) · [18. VAR: Çok Değişkenli Zaman Serisi Modeli →](18_var_cok_degiskenli_zaman_serisi_modeli.md)
