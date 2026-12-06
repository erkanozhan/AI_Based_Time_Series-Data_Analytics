[İçindekiler](../Course_notes.md) · [← 8. Model Değerlendirme: Hata Metrikleri ve Eğitim-Test Ayrımı](08_model_degerlendirme_hata_metrikleri_ve_egitim_test_ayrimi.md) · [10. Yapay Zeka ile Zaman Serisi Analizine Giriş →](10_yapay_zeka_ile_zaman_serisi_analizine_giris.md)

## 9. Facebook Prophet

Bölüm 7'de ARIMA/SARIMA ile seriyi önce durağanlaştırıp sonra kendi geçmişiyle açıkladık; Bölüm 8'de de bir modelin başarısını eğitim-test ayrımı ve hata metrikleriyle ölçmeyi öğrendik. Bu bölümde aynı problemi bambaşka bir açıdan ele alan bir araca bakıyoruz: Facebook (Meta) tarafından geliştirilen **Prophet**.

**Açıklama:** Prophet, bir zaman serisini "zamanın bir fonksiyonu" olarak görür ve bu fonksiyonu anlaşılır parçalara ayırarak kurar: genel gidişat (trend), düzenli tekrarlar (mevsimsellik) ve özel günlerin etkisi (tatiller). ARIMA'daki gibi fark alma, ACF/PACF okuma ya da $(p,d,q)$ derecelerini seçme zorunluluğu yoktur; seri durağan olmasa da doğrudan uygulanabilir. LSTM gibi (Bölüm 13) içyapısı kapalı bir model de değildir: Her bileşeni ayrı ayrı çizip yorumlayabiliriz.

Bu fikir size tanıdık gelmeli. Bölüm 2.2 ve 2.5'te bir seriyi trend, mevsimsellik ve düzensiz bileşene **ayrıştırmıştık**. Prophet, bu ayrıştırma düşüncesini bir **tahmin modeline** dönüştürür: Bileşenleri yalnızca geçmişte ayırmakla kalmaz, her birini matematiksel bir fonksiyonla ifade edip geleceğe uzatır.

**Önce sonucu görelim.** Bölüm 8'deki deneyi Prophet'la tekrarlayalım: Model 1949–1959'u görüyor, 1960'ın 12 ayını tahmin ediyor.

```python
import numpy as np
import pandas as pd
from prophet import Prophet
import logging; logging.getLogger("cmdstanpy").disabled = True   # Stan'in bilgi satırlarını gizler

df = pd.read_csv("data/AirPassengers.csv")
df.columns = ["ds", "y"]                       # Prophet'ın beklediği sütun adları
df["ds"] = pd.to_datetime(df["ds"])
train, test = df.iloc[:-12], df.iloc[-12:]     # 1949-1959 eğitim, 1960 test
m = Prophet(seasonality_mode="multiplicative").fit(train)
fc = m.predict(test[["ds"]])                   # 1960'ın 12 ayı
print("Prophet MAE:", round(np.mean(np.abs(test["y"].values - fc["yhat"].values)), 2))
print(fc[["ds", "trend", "yhat"]].iloc[[6]].round(1))   # Temmuz 1960
```

```text
Prophet MAE: 21.68
          ds  trend   yhat
6 1960-07-01  462.5  569.6
```

Fark alma yok, ACF/PACF yok, derece seçimi yok: Beş satırlık bir modelle 1960'ın her ayı ortalama 22 bin yolcu hatayla tahmin edildi. Bu, Bölüm 8'deki mevsimsel naive'den (47.83) çok iyi, log dönüşümlü SARIMA'dan (13.26) ise kötüdür. Temmuz satırı modelin nasıl düşündüğünü gösterir: Trend 462.5 bin yolcu, yaz etkisi bunu %23 büyütür, tahmin 569.6 olur (gerçek değer 622). Bölüm dört soruyu yanıtlıyor:

1. Prophet'ın içinde hangi parçalar var: trend, mevsimsellik, tatil? (9.1)
2. Model nasıl kurulur, `forecast` tablosu nasıl okunur? (9.2)
3. Ne kadar iyi tahmin eder, bu seride SARIMA'ya neden kaybeder? (9.3)
4. Prophet ne zaman tercih edilmeli? (9.4)

Sondaki laboratuvarda (9.5) Prophet'ı asıl alanında, saatlik bir seride adım adım ayarlayacaksınız.

---

### 9.1. Model Yapısı

Matematikte **fonksiyon**, her girdiye bir çıktı karşılık getiren kuraldır. Örneğin $g(t) = 2t + 100$ kuralı, $t = 5$ girdisine $g(5) = 2 \cdot 5 + 100 = 110$ çıktısını verir. Prophet'ta girdi zamandır: Her bileşen, "zamanı ver, o andaki katkıyı söyleyeyim" diyen bir fonksiyondur.

**Tanım:** Prophet, gözlenen seriyi üç bileşen ile bir hata teriminin toplamı olarak modeller:

```math
\underbrace{y(t)}_{\text{gözlem}} = \underbrace{g(t)}_{\text{trend}} + \underbrace{s(t)}_{\text{mevsimsellik}} + \underbrace{h(t)}_{\text{tatil etkisi}} + \underbrace{\varepsilon_t}_{\text{hata}}
```

**Ne anlatıyor?** Prophet, gözlenen değeri trend, mevsimsellik ve tatil etkisinin o andaki katkıları ile açıklanamayan hatanın toplamı olarak modeller. Her bileşen ayrı bir fonksiyonla ifade edilir, katsayıları birlikte kestirilir ve katkılar toplanır.

Harfler, bileşenlerin İngilizce adlarının baş harfleridir: $g$ büyüme (*growth*), $s$ mevsimsellik (*seasonality*), $h$ tatiller (*holidays*); $\varepsilon_t$ (*epsilon*) modelin açıklayamadığı hatadır. Parantezli $y(t)$ ile alt indisli $y_t$ aynı şeyi, "$`t`$ zamanındaki $y$ değeri"ni anlatır.

Küçük bir örnek: Bir ayda trend 450 bin yolcuyu, mevsim etkisi +60'ı, tatil etkisi 0'ı gösteriyor ve o ay açıklanamayan bir −5'lik sapma olmuşsa gözlem $450 + 60 + 0 - 5 = 505$ olur. Model, gözlenen 505'i bu dört parçaya ayırmaya çalışır; tahmin yaparken de hata hariç ilk üç parçayı toplar.

Her bileşen ayrı bir fonksiyonla ifade edilir; ama katsayılar tek bir uydurma işleminde birlikte kestirilir ve katkılar toplanır. Model teknik olarak bir **eğri uydurma (curve fitting)** ya da regresyon problemidir; yani girdiden (zaman) çıktıyı (gözlem) veren bir denklemin katsayıları veriden bulunur. Zaman, modelin tek girdisidir. Bu yüzden ARIMA'dan farklı olarak gözlemlerin eşit aralıklı olması veya eksiksiz olması gerekmez.

**Not — Prophet bir yapay zekâ algoritması mı?** Prophet sık sık "makine öğrenmesi aracı" diye tanıtılır, ama bu derste istatistiksel modellerle birlikte ele alınır. Belirleyici soru şudur: **Modelin biçimini kim kuruyor?** Prophet'ta formül baştan bellidir (trend + mevsimsellik + tatil); veriden yalnızca bu formülün katsayıları bulunur. ARIMA da böyle çalışır. Bölüm 10'dan itibaren göreceğimiz XGBoost ve LSTM'de ise seriden üretilen özelliklerle (ör. son 12 ayın değerleri) gelecek arasındaki ilişkinin **biçimi de** veriden öğrenilir. İki aile arasındaki sınır kesin değildir; ama "formülü ben mi kuruyorum, model mi öğreniyor?" sorusu onları ayırmanın pratik bir yoludur.

![Prophet bileşen yapısı](../images/ch09_prophet_bilesenleri.svg)

*Şekil 9.1 — Prophet'ın bileşen yapısı: Trend, mevsimsellik ve tatil etkileri ayrı ayrı modellenir, hata terimiyle birlikte toplanarak gözlenen seriyi oluşturur.*

#### 9.1.1. Trend Bileşeni: g(t)

Trend, serinin uzun vadeli yönünü taşır. Prophet'ta iki seçenek vardır.

**Tanım 1 (parçalı doğrusal trend, *piecewise linear trend*):** Varsayılan seçenektir. Trendi bir cetvel gibi düz bir doğru olarak düşünün; ama bu cetvel belirli noktalarda bükülebilir. Doğrunun **eğimi** (her zaman adımında ne kadar arttığı) belirli zaman noktalarında değişebilir. Eğimin değiştiği bu noktalara **değişim noktaları (changepoints)** denir. Her değişim noktası eğime küçük bir ayar ekler: İlk noktadan sonra trend biraz daha dik ya da biraz daha yatık devam eder ve doğru parçaları kopmadan birbirine bağlanır (Şekil 9.2).

<details><summary>Matematiğini merak edenler için: parçalı doğrusal trendin formülü</summary>

$s_1, s_2, \dots, s_S$ değişim noktaları için basitleştirilmiş gösterim şöyledir:

```math
g(t) = \overbrace{\Big(\underbrace{k}_{\substack{\text{başlangıç}\\\text{eğimi}}} + \underbrace{\sum_{j: s_j \le t} \delta_j}_{\substack{\text{geçilen değişim}\\\text{noktalarındaki}\\\text{eğim ayarları}}}\Big)}^{t\text{ anındaki eğim}} t + \overbrace{\Big(\underbrace{m}_{\substack{\text{başlangıç}\\\text{seviyesi}}} + \underbrace{\sum_{j: s_j \le t} \gamma_j}_{\substack{\text{kopmayı önleyen}\\\text{düzeltmeler}}}\Big)}^{t\text{ anındaki kesişim}}
```

**Ne anlatıyor?** Trend, eğimi ve kesişimi zamanla değişebilen bir doğrudur. $t$ anına kadar geçilen her değişim noktası eğime kendi ayarını ekler; kesişime eklenen düzeltmeler ise doğru parçalarının kopmadan birleşmesini sağlar.

Simgeler: $`k`$: başlangıç eğimi (büyüme hızı) · $`m`$: başlangıç seviyesi (doğrunun $`t = 0`$'daki değeri, kesişim) · $`s_j`$: j'inci değişim noktasının zamanı (buradaki $`s`$, mevsim uzunluğu değil; $`S`$ de değişim noktalarının sayısıdır) · $`\delta_j`$ *(delta j)*: j'inci değişim noktasında eğime eklenen miktar · $`\gamma_j`$ *(gama j)*: doğru parçalarının kopmadan birleşmesini sağlayan düzeltme terimi · $`\sum_{j: s_j \le t}`$ *(büyük sigma = toplam)*: "$`s_j \le t`$ olan, yani $`t`$ anına kadar geçilmiş bütün değişim noktaları için topla"; henüz gelinmemiş değişim noktaları toplama girmez

**Yorum:** $t$ anındaki eğim, başlangıç eğimi $k$'ye o ana kadar geçilen tüm değişim noktalarındaki $\delta_j$ ayarlamalarının eklenmesiyle bulunur. İlk değişim noktasından sonra eğim $k + \delta_1$, ikincisinden sonra $k + \delta_1 + \delta_2$ olur (Şekil 9.2). $\gamma_j$ terimleri ise trend çizgisinin değişim noktalarında "kırılıp" kopmamasını, sürekli kalmasını sağlar; veriden ayrıca öğrenilmezler, $\delta_j$'lerden hesaplanırlar.

</details>

![Değişim noktaları ile parçalı doğrusal trend](../images/ch09_degisim_noktalari.svg)

*Şekil 9.2 — Parçalı doğrusal trend: Eğim yalnızca değişim noktalarında ($`s_1, s_2, s_3`$) değişir. Tahmin döneminde trend son eğimle uzatılır ve belirsizlik aralığı (*uncertainty interval*) giderek genişler.*

Değişim noktalarını elle vermemiz gerekmez. Prophet varsayılan olarak verinin **ilk %80'lik** kısmına eşit aralıklı 25 **aday** değişim noktası yerleştirir (`n_changepoints=25`, `changepoint_range=0.8`). Her adaydaki eğim değişimi için bir **ön dağılım** (önsel, *prior*), yani veriye bakmadan önceki varsayımımız kullanılır: "Eğim değişikliklerinin çoğu sıfırdır, arada bir büyük olabilir." Bu varsayım bir ceza gibi çalışır: Model eğimi ancak veri bunu açıkça gerektiriyorsa değiştirir, adayların çoğunda eğim değişimi sıfıra yakın kalır. 9.2'deki `AirPassengers` modelinde 25 adayın yalnızca 5'inde (Ağustos 1953 ile Şubat 1955 arası) eğim belirgin biçimde artmıştır; Şekil 9.5'teki trend panelinde 1954 civarındaki hafif bükülme budur.

<details><summary>Matematiğini merak edenler için: eğim değişimlerinin ön dağılımı</summary>

```math
\underbrace{\delta_j}_{\substack{j\text{'inci noktadaki}\\\text{eğim değişimi}}} \sim \text{Laplace}\big(0,\ \underbrace{\tau}_{\substack{\text{esneklik ayarı}\\\text{(ölçek)}}}\big)
```

**Ne anlatıyor?** Laplace dağılımı sıfırda sivri bir tepe yapar; bu yüzden adayların çoğunda $\delta_j \approx 0$ kalır.

Burada $\sim$ "şu dağılımdan gelir" demektir; $\tau$ (*tau*) dağılımın ölçeğidir, yani `changepoint_prior_scale`.

</details>

Cezanın ne kadar gevşek olduğunu `changepoint_prior_scale` parametresi (varsayılan 0.05) ayarlar:

- **Büyük değer** (ör. 0.5): Ceza hafifler, trend daha esnek olur, her kıvrımı izler. Aşırı öğrenme (overfitting) riski artar.
- **Küçük değer** (ör. 0.01): Ceza ağırlaşır, trend katılaşır, gerçek yön değişimlerini kaçırabilir.

Bu ayarın test hatasına etkisini, Prophet kodunu ve test değerlendirmesini öğrendikten sonra 9.3'ün sonunda (Uygulama 9.3b) deneyeceğiz.

**Tanım 2 (lojistik büyüme trendi, *logistic growth*):** Bazı seriler sonsuza kadar büyüyemez; bir doygunluk seviyesine yaklaşır (ör. bir ülkedeki internet kullanıcı sayısı nüfusu aşamaz). Böyle bir büyüme önce yavaş başlar, sonra hızlanır, üst sınıra yaklaştıkça yeniden yavaşlar ve durur. Grafiği S harfine benzer: Başta neredeyse sıfırdır, orta noktada üst sınırın yarısına ulaşır, sonra sınıra yaklaşır ama onu hiç aşmaz.

<details><summary>Matematiğini merak edenler için: lojistik trendin formülü</summary>

```math
g(t) = \dfrac{\overbrace{C}^{\text{üst sınır}}}{1 + \underbrace{\exp\big(-k (t - m)\big)}_{\substack{t\text{ büyüdükçe}\\\text{sıfıra yaklaşır}}}}
```

**Ne anlatıyor?** Lojistik trend önce yavaş, sonra hızlı yükselir ve üst sınır $C$'ye yaklaştıkça yavaşlar. Payda hiçbir zaman 1'in altına inmediği için trend $C$'yi aşamaz.

Simgeler: $`C`$: taşıma kapasitesi (*carrying capacity*; serinin ulaşabileceği üst sınır) · $`\exp(x)`$ *(üstel fonksiyon)*: $`e^{x}`$, yani $`e \approx 2.718`$ sayısının $`x`$'inci kuvveti; $`\exp(0) = 1`$, $`x`$ büyüdükçe çok hızlı büyür, $`x`$ negatif yönde büyüdükçe (ör. −5, −10) sıfıra yaklaşır · $`k`$: büyüme hızı · $`m`$: burada başlangıç seviyesi **değil**, eğrinin en hızlı yükseldiği orta noktanın zamanıdır (aynı harf iki tanımda farklı anlamda kullanılır)

$C = 100$, $k = 1$, $m = 5$ alıp birkaç noktada hesaplayalım:

| $`t`$ | $`-k(t-m)`$ | $`\exp(\cdot)`$ | $`g(t) = 100 / (1 + \exp(\cdot))`$ |
| --- | --- | --- | --- |
| 0 | 5 | ≈ 148.4 | $`100 / 149.4 \approx 0.7`$ |
| 3 | 2 | ≈ 7.39 | $`100 / 8.39 \approx 11.9`$ |
| 5 | 0 | 1 | $`100 / 2 = 50`$ |
| 7 | −2 | ≈ 0.135 | $`100 / 1.135 \approx 88.1`$ |
| 10 | −5 | ≈ 0.0067 | $`100 / 1.0067 \approx 99.3`$ |

Tablo eğrinin hikâyesini anlatır: Başta neredeyse sıfır, orta noktada ($t = m$) tam olarak üst sınırın yarısı (50), sonra 100'e yaklaşır ama onu hiç aşmaz.

</details>

Prophet'ta bu seçenek `Prophet(growth='logistic')` ile kullanılır; üst sınırı gösteren bir `cap` sütununun hem eğitim veri çerçevesine hem de `make_future_dataframe()` ile üretilen gelecek tablosuna eklenmesi gerekir (ör. `future['cap'] = 100`). Gelecek tablosunda `cap` sütunu yoksa `predict()` hata verir. Lojistik trendde de büyüme hızı $k$ değişim noktalarında ayarlanabilir. İstenirse alt sınır için bir `floor` sütunu da verilebilir.

`AirPassengers` için varsayımsal bir 700 bin yolcu sınırıyla (ör. havalimanı kapasitesi) kısa bir örnek:

```python
import pandas as pd
from prophet import Prophet
import logging; logging.getLogger("cmdstanpy").disabled = True

df = pd.read_csv('data/AirPassengers.csv')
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
```

Çıktı (depo kök dizininden çalıştırıldığında):

```text
ds
1949-01-01    113.9
1960-12-01    481.3
1970-12-01    664.2
1980-12-01    695.6
Name: trend, dtype: float64
en büyük yhat: 879.6
```

Trend 1960'tan sonra yavaşlar ve 700'e yaklaşır ama onu aşmaz. Buna karşılık `yhat` 879.6'ya çıkar: Sınır yalnızca trende uygulanır, çarpımsal mevsim etkisi yaz aylarında tahmini sınırın üstüne taşıyabilir. `cap` sütunu eğitim tablosunda unutulursa `fit()`, gelecek tablosunda unutulursa `predict()` aynı hatayı verir: `ValueError: Capacities must be supplied for logistic growth in column "cap"`.

#### 9.1.2. Mevsimsellik Bileşeni: s(t)

Mevsimsel desen, her yıl aynı biçimde tekrar eden bir dalgadır. Prophet bu dalgayı **Fourier serisi** ile, yani farklı hızlarda salınan basit dalgaların toplamıyla kurar. Fikir, bir müzik akorunun birkaç saf sesin üst üste binmesiyle oluşmasına benzer: Tek bir düzgün dalga kaba bir şekil verir; ona daha hızlı salınan küçük dalgalar eklendikçe karmaşık şekiller de elde edilebilir.

Yapı taşları **kosinüs** (cos) ve **sinüs** (sin) fonksiyonlarıdır. İkisi de −1 ile +1 arasında gidip gelen ve belirli bir aralıkla kendini aynen tekrarlayan dalgalardır. Bir tam tur $2\pi$ ile gösterilir ($\pi$ "pi" ≈ 3.14159 olduğundan $2\pi \approx 6.283$). Formül şudur:

```math
s(t) = \underbrace{\sum_{n=1}^{N}}_{N\text{ dalgayı topla}} \Big[ \overbrace{a_n}^{\text{katsayı}} \cos\Big(\underbrace{\frac{2\pi n t}{P}}_{\substack{\text{açı: bir periyotta}\\ n\text{ tur}}}\Big) + \overbrace{b_n}^{\text{katsayı}} \sin\Big(\frac{2\pi n t}{P}\Big) \Big]
```

**Ne anlatıyor?** Mevsimsel desen, bir periyotta farklı sayıda tur atan $N$ adet kosinüs ve sinüs dalgasının ağırlıklı toplamı olarak kurulur. Katsayılar veriden öğrenilir; dalga sayısı arttıkça daha karmaşık mevsimsel şekiller yakalanabilir.

Burada $P$ periyottur, yani desenin kendini tekrarladığı süre (Prophet zamanı gün olarak ölçer: yıllık mevsimsellik için $P = 365.25$, haftalık için $P = 7$). $N$ kullanılan dalga sayısıdır; $n$'inci dalga bir periyotta $n$ tur atar. $a_n$ ve $b_n$ veriden öğrenilen katsayılardır ve her dalganın boyunu belirler.

`AirPassengers`'ta yılda bir tur atan ilk dalga, Ocak'ta yaklaşık −44, Temmuz'da yaklaşık +44 bin yolcuya karşılık gelir; hesabı aşağıdaki kutuda adım adım yapıyoruz.

<details><summary>Matematiğini merak edenler için: bir Fourier dalgasını elle hesaplayalım</summary>

Parantez içindeki $2\pi n t / P$ ifadesi dalganın "kaçıncı turda" olduğunu söyler: $t$, 0'dan $P$'ye kadar ilerlerken bu açı 0'dan $2\pi n$'ye, yani $n$ tam tura kadar büyür. Bu yüzden $n = 1$ dalgası yılda bir, $n = 2$ dalgası yılda iki, $n = 3$ dalgası yılda üç tur atar. Okumayı kolaylaştırmak için zamanı ay olarak ölçelim ($P = 12$, Ocak $t = 0$) ve $n = 1$ dalgasının değerlerine bakalım:

| Ay | $`t`$ | açı $`2\pi t / 12`$ | $`\cos`$ | $`\sin`$ |
| --- | --- | --- | --- | --- |
| Ocak | 0 | 0 | 1 | 0 |
| Nisan | 3 | çeyrek tur ($`\pi/2`$) | 0 | 1 |
| Temmuz | 6 | yarım tur ($`\pi`$) | −1 | 0 |
| Ekim | 9 | üç çeyrek tur ($`3\pi/2`$) | 0 | −1 |
| (gelecek) Ocak | 12 | tam tur ($`2\pi`$) | 1 | 0 |

`AirPassengers`'ın aylık mevsim etkilerine (Şekil 9.3'teki kırmızı noktalar) uydurulan ilk dalganın katsayıları yaklaşık $a_1 = -44$ ve $b_1 = 3.6$'dır. Tablodaki değerleri yerine koyalım:

- Ocak: $s = -44 \cdot 1 + 3.6 \cdot 0 = -44$ (kışın ortalamanın altında)
- Nisan: $s = -44 \cdot 0 + 3.6 \cdot 1 = 3.6$ (ortalamaya yakın)
- Temmuz: $s = -44 \cdot (-1) + 3.6 \cdot 0 = +44$ (yazın ortalamanın üstünde)
- Ekim: $s = -44 \cdot 0 + 3.6 \cdot (-1) = -3.6$

</details>

Tek bir dalga bile "kış düşük, yaz yüksek" desenini yakalar. Ancak gerçek desen daha keskindir: Temmuz-Ağustos tepesi daha dar ve yüksek, Kasım çukuru daha derindir. Bunu yakalamak için yılda iki ve üç tur atan daha hızlı dalgalar eklenir (Şekil 9.3).

![Fourier terimleri ile mevsimsellik](../images/ch09_fourier_terimleri.svg)

*Şekil 9.3 — Fourier terimleri: (a) Yılda 1, 2 ve 3 tur atan dalgalar, katsayıları `AirPassengers` verisinden bulunmuş hâlleriyle. (b) Bu dalgaların toplamı: Yalnızca ilk dalga ($`N = 1`$) aylık mevsim etkilerinden ortalama 15.6 bin yolcu sapar; üç dalga ($`N = 3`$) bu sapmayı 6.0'a indirir.*

**Yorum:** $n = 1$ terimi periyot başına tek bir tepe ve tek bir çukur üreten en kaba dalgadır. $n$ büyüdükçe daha hızlı salınan dalgalar eklenir; bunların toplamı, yaz tepesi ve kış çukuru gibi düzgün olmayan desenleri de yakalayabilir. $N$ (Prophet'taki adı `fourier_order`) büyüdükçe mevsimsel eğri daha esnek olur; varsayılan değer yıllık mevsimsellik için 10, haftalık için 3'tür. Esneklik bedelsiz değildir: Çok büyük $N$, veriye değil gürültüye uyan, aşırı dalgalı bir eğri üretebilir (9.2.1'deki bileşen grafiğinde bunun bir örneğini göreceğiz). Katsayılar $a_n, b_n$ regresyona benzer biçimde kestirilir: Her $\cos$ ve $\sin$ terimi bir girdi sütunu gibi davranır. Fark şudur: Prophet katsayıların aşırı büyümesini bir ön dağılımla sınırlar (`seasonality_prior_scale`, varsayılan 10) ve onları trendle birlikte kestirir.

Bölüm 2.3'teki ayrımı hatırlayalım: Prophet'ın $s(t)$ bileşeni sabit ve bilinen periyotlu **mevsimselliği** modeller; süresi belirsiz **döngüsel** dalgalanmalar ise çoğunlukla trend bileşenine karışır.

#### 9.1.3. Tatil ve Özel Gün Etkileri: h(t)

Bayramlar, Kara Cuma, okul tatilleri veya kampanya günleri gibi olaylar her yıl aynı takvim gününe denk gelmeyebilir (ör. Ramazan Bayramı her yıl yaklaşık 11 gün öne kayar). Bu yüzden periyodu sabit olan Fourier serisiyle yakalanamazlar. Her yıl aynı güne düşen yılbaşı gibi olaylar bile tek günlük ani bir sıçrama yaratır; yavaş salınan birkaç dalga böyle dar bir sıçramayı temsil edemez. Prophet bu günleri kullanıcıdan bir liste olarak alır ve her olay için ayrı bir etki katsayısı ($\kappa$, *kappa*) öğrenir. O gün bir olaya denk geliyorsa olayın etkisi tahmine eklenir, gelmiyorsa eklenmez.

<details><summary>Matematiğini merak edenler için: tatil bileşeninin formülü</summary>

```math
h(t) = \underbrace{\sum_{i=1}^{L}}_{L\text{ olayı topla}} \underbrace{\kappa_i}_{\substack{i\text{'inci olayın}\\\text{etkisi}}} \cdot \underbrace{\mathbf{1}\big[t \in D_i\big]}_{\substack{t\text{ o olayın gününde mi?}\\\text{evet: 1, hayır: 0}}}
```

**Ne anlatıyor?** Her olayın etkisi yalnızca o olayın gerçekleştiği günlerde devreye girer; gösterge fonksiyonu diğer günlerde 0 vererek etkiyi kapatır. Bir gündeki toplam tatil etkisi, o gün geçerli olan olayların etkilerinin toplamıdır.

Simgeler: $`L`$: tanımlanan tatil/olay sayısı · $`D_i`$: i'inci olayın gerçekleştiği tarihler kümesi (ör. bütün yılların Ramazan Bayramı günleri) · $`\in`$ *(elemanıdır)*: $`t`$ tarihinin bu kümede olduğunu belirtir; epsilon ($`\varepsilon`$) ile karıştırmayın · $`\mathbf{1}[\cdot]`$ *(gösterge fonksiyonu, indicator function)*: köşeli parantezdeki koşul doğruysa 1, değilse 0 veren bir açma-kapama anahtarı · $`\kappa_i`$ *(kappa i, "k"ye benzeyen Yunan harfi)*: i'inci olayın seriye eklediği etki

</details>

Örneğin günlük satış verisinde iki olay tanımlayalım: Ramazan Bayramı ($\kappa_1 = +80$) ve yılbaşı ($\kappa_2 = +120$). Bayram günlerinden birinde $h(t) = 80 \cdot 1 + 120 \cdot 0 = 80$, 1 Ocak'ta $h(t) = 80 \cdot 0 + 120 \cdot 1 = 120$, sıradan bir günde ise $80 \cdot 0 + 120 \cdot 0 = 0$'dır. Tatiller `holidays` parametresiyle bir veri çerçevesi olarak verilir; ülke tatilleri için `m.add_country_holidays(country_name='TR')` kısayolu da vardır. Aylık `AirPassengers` verisinde günlük tatil etkisi anlamlı olmadığından bu bileşeni aşağıdaki uygulamada kullanmıyoruz.

> **Uygulama 9.1.3 · Türkiye tatillerini Prophet'a öğretin** (Python, ~5 dk)
>
> `AirPassengers` aylık olduğu için tatil etkisini yapay bir günlük seriyle görelim: Her gün 200 civarında satış yapan bir dükkân, Ramazan Bayramı günlerinde 80 adet fazla satıyor. Prophet bu +80'i bulabilecek mi?
>
> ```python
> import numpy as np
> import pandas as pd
> from prophet import Prophet
> from prophet.make_holidays import make_holidays_df
> import logging; logging.getLogger("cmdstanpy").disabled = True
>
> # Türkiye tatil tablosu (make_holidays_df: verilen yıllar ve ülke için tatil listesi üretir)
> tatil = make_holidays_df(year_list=[2023, 2024, 2025], country="TR")
> bayram = tatil.loc[tatil["holiday"] == "Eid al-Fitr", "ds"]   # Ramazan Bayramı günleri
> print(sorted(bayram.dt.strftime("%Y-%m-%d")))
>
> # Yapay günlük satış: 200 civarı + gürültü, bayram günlerinde +80
> np.random.seed(0)
> gun = pd.date_range("2023-01-01", "2025-12-31", freq="D")
> y = 200 + np.random.normal(0, 10, len(gun)) + 80 * gun.isin(bayram)
> df = pd.DataFrame({"ds": gun, "y": y})
>
> m = Prophet(yearly_seasonality=False, weekly_seasonality=False)
> m.add_country_holidays(country_name="TR")            # Türkiye tatillerini modele ekle
> m.fit(df)
> fc = m.predict(df)
> print("Bayram etkisi:", fc.loc[gun.isin(bayram), "Eid al-Fitr"].round(1).unique())
> print("Yılbaşı etkisi:", fc.loc[gun == "2024-01-01", "New Year's Day"].round(1).values)
> ```
>
> `np.random.normal(0, 10, n)` ortalaması 0, standart sapması 10 olan n rastgele sayı üretir; `gun.isin(bayram)` her gün için "bayram mı?" sorusuna `True`/`False` (sayı olarak 1/0) cevabı verir, yani 9.1.3'teki $\mathbf{1}[t \in D_i]$ göstergesidir. `.unique()` tekrarlayan değerleri bir kez gösterir.
>
> **Ne göreceksiniz:**
>
> ```text
> ['2023-04-21', '2023-04-22', '2023-04-23', '2024-04-10', '2024-04-11', '2024-04-12', '2025-03-30', '2025-03-31', '2025-04-01']
> Bayram etkisi: [82.5]
> Yılbaşı etkisi: [3.9]
> ```
>
> Ramazan Bayramı her yıl yaklaşık 11 gün öne kayar (ilk günü 21 Nisan 2023 → 10 Nisan 2024 → 30 Mart 2025); sabit periyotlu Fourier terimleri bunu yakalayamaz, tatil listesi yakalar. Model bayram etkisini $\kappa \approx 82.5$ olarak bulur (gerçek değer 80; fark gürültüden gelir). Yılbaşına hiçbir etki koymadık; bulunan 3.9 da gürültü düzeyindedir. Tatil adları `holidays` paketinden İngilizce gelir; sürüme göre değişebilir, `tatil["holiday"].unique()` ile listeye bakabilirsiniz.
>
> **Şimdi siz:** Dükkânın bayramda kapalı olduğunu ve satışın 50 adet **düştüğünü** varsayın: `+ 80 * gun.isin(bayram)` yerine `- 50 * gun.isin(bayram)` yazın. Bayram etkisi kaç çıkar?
>
> <details><summary>Cevap</summary>
>
> `Bayram etkisi: [-47.6]`. Tatil etkisi eksi de olabilir: $\kappa$ yalnızca "o gün seriye ne eklenir" sorusunun cevabıdır. Yılbaşı etkisi yine 3.9'dur, çünkü gürültü aynıdır (aynı `seed`).
>
> </details>

#### 9.1.4. Toplamsal ve Çarpımsal Mevsimsellik

Yukarıdaki model **toplamsaldır**: Mevsimsel etki, trendin seviyesinden bağımsız, sabit bir miktardır. Bölüm 2.4'te gördüğümüz gibi `AirPassengers` serisinde ise mevsimsel dalgaların genliği yolcu sayısıyla birlikte büyür; seri "huni" gibi açılır. Bu yapı **çarpımsaldır**.

Prophet bunu `seasonality_mode='multiplicative'` seçeneğiyle karşılar. Bu durumda model şu biçimi alır:

```math
y(t) = \underbrace{g(t)}_{\text{trend}} \cdot \underbrace{\big(1 + s(t) + h(t)\big)}_{\substack{\text{oransal düzeltme}\\\text{(1 = trend aynen)}}} + \underbrace{\varepsilon_t}_{\text{hata}}
```

**Ne anlatıyor?** Çarpımsal modelde mevsimsellik ve tatil etkileri trende sabit bir miktar olarak değil, trendin belirli bir oranı olarak eklenir. Trend yükseldikçe mevsimsel dalgaların genliği de aynı oranda büyür.

Artık $s(t)$ bir miktar değil, trendin **oransal** bir düzeltmesidir: $s(t) = 0$ "trend aynen", $s(t) = 0.20$ "trendin %20 üzerinde", $s(t) = -0.20$ "trendin %20 altında" demektir. Parantez içindeki 1, trendin kendisini temsil eder: $g(t) \cdot (1 + 0.20) = g(t) + 0.20 \cdot g(t)$, yani trend artı trendin %20'si. Farkı sayılarla görelim:

| Trend $`g(t)`$ | Toplamsal, $`s(t) = +60`$ | Çarpımsal, $`s(t) = 0.20`$ |
| --- | --- | --- |
| 200 | $`200 + 60 = 260`$ | $`200 \cdot 1.20 = 240`$ |
| 450 | $`450 + 60 = 510`$ | $`450 \cdot 1.20 = 540`$ |

Toplamsal modelde yaz artışı seviye ne olursa olsun 60 bin yolcudur. Çarpımsal modelde ise trend 200'deyken 40, 450'deyken 90 bin yolcudur (bkz. Bölüm 2.4'teki çarpımsal model). 9.3'te kuracağımız çarpımsal modelde Temmuz 1960 için trend yaklaşık 462.5, yıllık etki $s(t) \approx 0.2316$'tür ve tahmin $462.5 \cdot 1.2316 \approx 569.6$ bin yolcu olur. Bu %23'lük Temmuz etkisi, Bölüm 2.5'teki çarpımsal ayrıştırmada bulduğumuz Temmuz katsayısıyla (yaklaşık 1.23) neredeyse aynıdır.

**Günlük hayattan bir örnek:** Bu fark iki tür yaz ikramiyesine benzer. Toplamsal modelde herkese, maaşı ne olursa olsun, aynı tutar eklenir (+60 bin yolcu). Çarpımsal modelde ise ikramiye maaşın %20'sidir: Maaş (trend) büyüdükçe aynı oran daha büyük bir tutara karşılık gelir. Benzetmenin sınırı: İkramiye hep eklenir; mevsim etkisi ise yıl içinde artıları ve eksileri birbirini götüren geçici bir sapmadır (kış aylarında trendin altına iner).

**Not —** Bölüm 7'de SARIMA'yı `log(AirPassengers)` üzerine kurarak aynı sorunu log dönüşümüyle çözmüştük. Prophet'ta iki yol da mümkündür: Ya seriyi `np.log()` ile dönüştürüp toplamsal model kurarsınız (tahminleri sonra `np.exp()` ile geri çevirirsiniz), ya da doğrudan `seasonality_mode='multiplicative'` kullanırsınız.

---

### 9.2. Python ile Uygulama

> **Kod dosyası:** [`Codes/python/ch09_prophet.py`](../Codes/python/ch09_prophet.py) · [Notebook](../Codes/notebooks/ch09_prophet.ipynb) · [![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch09_prophet.ipynb)
>
> Bu bölümdeki kodların tamamı bu dosyada. Bilgisayarınızda çalıştırmak için depo kök dizininde `python Codes/python/ch09_prophet.py` komutunu kullanın ya da dosyayı VS Code'da açıp hücre hücre çalıştırın. Kurulum yapmadan denemek için Colab bağlantısını kullanabilirsiniz.

Prophet'ı kullanmanın ilk kuralı, veriyi onun beklediği biçime getirmektir: Tarih sütununun adı `ds` (*datestamp*, tarih damgası), tahmin edilecek değer sütununun adı `y` olmalıdır. Prophet sütunları adlarıyla tanır; başka adlar verirseniz `fit()` hata verir. Kurulum için `pip install prophet` yeterlidir.

İlk olarak varsayılan (toplamsal) modeli tüm veriyle eğitip 12 ay ileriye tahmin yapalım.

```python
import numpy as np
import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

df = pd.read_csv('data/AirPassengers.csv')   # sütunlar: Month, Passengers
df.columns = ['ds', 'y']                     # Prophet'ın beklediği adlar
df['ds'] = pd.to_datetime(df['ds'])          # metin -> tarih nesnesi

m = Prophet(yearly_seasonality=True, daily_seasonality=False)   # yıllık açık, günlük kapalı
m.fit(df)                                    # trendi ve mevsimselliği öğren

future = m.make_future_dataframe(periods=12, freq='MS')   # 144 tarih + 12 yeni ay başı
np.random.seed(42)                           # aynı belirsizlik aralığı için
forecast = m.predict(future)                 # her tarih için yhat, yhat_lower, yhat_upper

print("--- Tahmin Sonuçları (Son 12 Ay) ---")
print(forecast.set_index('ds')[['yhat', 'yhat_lower', 'yhat_upper']].tail(12).round(1))
```

Çıktı (Colab, Prophet 1.5; eğitim sırasında `cmdstanpy`'nin yazdığı "Chain [1] start/done processing" bilgi satırları hariç):

```text
--- Tahmin Sonuçları (Son 12 Ay) ---
             yhat  yhat_lower  yhat_upper
ds
1961-01-01  466.7       437.8       495.8
1961-02-01  461.2       433.3       490.1
1961-03-01  493.5       464.7       521.5
1961-04-01  492.3       463.4       521.2
1961-05-01  496.6       468.1       523.6
1961-06-01  537.7       509.3       567.1
1961-07-01  577.3       548.3       607.1
1961-08-01  577.7       550.4       605.0
1961-09-01  529.2       501.1       556.0
1961-10-01  494.0       466.4       520.9
1961-11-01  460.2       429.9       487.9
1961-12-01  489.5       460.0       519.1
```

Kısaca: Sütunlar `ds` ve `y` olarak adlandırılır, `Prophet(...)` ile boş model kurulur, `fit()` ile eğitilir. `make_future_dataframe()` geçmiş tarihlere 12 yeni ay ekler, `predict()` her tarih için tahmin ve bant üretir.

<details><summary>Kodu satır satır okuyalım</summary>

1. Kütüphane satırları Bölüm 7.7'deki gibidir; `from prophet import Prophet` ise `prophet` paketinden yalnızca `Prophet` sınıfını (model şablonunu) alır.
2. `pd.read_csv()` CSV dosyasını satır ve sütunlardan oluşan bir tabloya (DataFrame) okur. Dosyadaki sütunlar `Month` ve `Passengers`'tır; `df.columns = ['ds', 'y']` bu adları sırasıyla Prophet'ın beklediği adlarla değiştirir. `pd.to_datetime()` ise `"1949-01"` gibi metinleri gerçek tarih nesnesine (1949-01-01) çevirir; Prophet zamanı ancak tarih nesnesinden hesaplayabilir. `df['ds']` köşeli parantezle tablodan adı verilen sütunu seçer.
3. `Prophet(...)` henüz eğitilmemiş, boş bir model nesnesi oluşturur; ayarlar argümanlarla verilir. `yearly_seasonality=True`, 9.1.2'deki yıllık Fourier terimlerini (varsayılan $N = 10$) modele ekler. Varsayılan değer `'auto'` olsaydı da veri iki yıldan uzun olduğu için açılırdı; burada niyetimizi açıkça yazıyoruz. `daily_seasonality=False` gün içi döngüyü kapatır. Haftalık döngü (`weekly_seasonality`) varsayılan `'auto'` ayarında kalır ve Prophet gözlemler arasında bir haftadan kısa aralık olmadığını görünce onu kendiliğinden kapatır.
4. `m.fit(df)` modeli eğitir: Trendin $k$, $m$, $\delta_j$ değerlerini ve mevsimselliğin $a_n$, $b_n$ katsayılarını veriye en iyi uyacak biçimde bulur. Prophet bu hesabı arka planda Stan adlı istatistik yazılımıyla yapar; ekranda görülen "Chain [1] start processing / done processing" satırları bu işlemin bilgi mesajlarıdır, hata değildir.
5. `m.make_future_dataframe(periods=12, freq='MS')` yalnızca bir `ds` sütunu olan yeni bir tablo üretir: Eğitim verisindeki 144 tarihin hepsi ve ardından gelen 12 yeni tarih, toplam 156 satır. `periods=12` kaç yeni dönem ekleneceğini, `freq='MS'` (*Month Start*, ay başı) bu dönemlerin aralığını belirler: 1961-01-01, 1961-02-01, ... Bu argüman unutulursa varsayılan sıklık **günlük** olur ve Prophet 1961'in 12 ayı yerine Aralık 1960'ın 2'sinden 13'üne kadar 12 gün üretir; aylık veride bu hatalı bir tahmin tablosu demektir.
6. `np.random.seed(42)`: Prophet, `yhat_lower` ve `yhat_upper` sınırlarını gelecekteki olası trend değişimlerini ve gürültüyü varsayılan olarak 1000 kez rastgele simüle ederek hesaplar. Rastgele sayı üretecinin başlangıç noktasını (tohum, *seed*) sabitlemek, kodu her çalıştırdığınızda aynı sınırları almanızı sağlar; `yhat` ise simülasyona bağlı değildir.
7. `m.predict(future)` her tarih için tahmini hesaplar ve `trend`, `yearly`, `yhat`, `yhat_lower`, `yhat_upper` gibi çok sayıda sütun içeren bir tablo döndürür. Son satırda `set_index('ds')` tarihleri satır etiketi yapar, `[['yhat', 'yhat_lower', 'yhat_upper']]` (çift köşeli parantez: sütun listesi) yalnızca bu üç sütunu seçer, `tail(12)` son 12 satırı (1961) alır, `round(1)` bir ondalığa yuvarlar.

</details>

Ardından Prophet'ın hazır grafik fonksiyonlarıyla sonuçları çizelim:

```python
fig1 = m.plot(forecast)                # gözlemler, tahmin ve belirsizlik bandı
plt.title('Prophet ile Yolcu Sayısı Tahmini')
plt.xlabel('Tarih')
plt.ylabel('Yolcu Sayısı')
plt.show()

fig2 = m.plot_components(forecast)     # trend ve yıllık mevsimsellik panelleri
plt.show()
```

`m.plot(forecast)` siyah noktalarla gerçek gözlemleri, koyu mavi çizgiyle `yhat`'ı, açık mavi bantla da `yhat_lower` ile `yhat_upper` arasını çizer (Şekil 9.4). Grafik `matplotlib` ile çizildiği için başlık ve eksen adları `plt.title()`, `plt.xlabel()`, `plt.ylabel()` ile değiştirilebilir; `plt.show()` grafiği ekranda gösterir. `m.plot_components(forecast)` ise modeli oluşturan bileşenleri alt alta ayrı paneller hâlinde çizer (Şekil 9.5).

![Prophet tahmin grafiği](../images/ch09_prophet_tahmin_grafigi.png)

*Şekil 9.4 — `m.plot(forecast)` çıktısı: Siyah noktalar gerçek değerler, koyu mavi çizgi modelin tahmini (`yhat`), açık mavi bant %80'lik belirsizlik aralığıdır. 1961 yılı tahmin dönemidir.*

![Prophet bileşen grafiği](../images/ch09_prophet_bilesen_grafigi.png)

*Şekil 9.5 — `m.plot_components(forecast)` çıktısı: Üstte trend, altta yıllık mevsimsellik bileşeni. Aylık veride alt paneldeki eğrinin yalnızca ay başlarındaki değerleri anlamlıdır.*

#### 9.2.1. Çıktının Yorumlanması

`forecast` veri çerçevesi, `future` içindeki **her tarih** için (geçmiş 144 ay + gelecek 12 ay) bir satır içerir. Yani geçmiş dönem için de modelin uydurduğu değerleri verir. `tail(12)` ile yalnızca gelecek 12 ayı (1961) görürüz. Başlıca sütunlar:

| Sütun | Anlamı | Yorumu |
| --- | --- | --- |
| `ds` | Tahmin edilen tarih | 1961-01-01, 1961-02-01, ... |
| `yhat` | Nokta tahmini ($`\hat{y}`$, "y şapka"); toplamsal modelde $`\hat{y}(t) = g(t) + s(t) + h(t)`$ | "Bu ay için en olası yolcu sayısı" |
| `yhat_lower` | Belirsizlik aralığının alt sınırı | Gerçek değerin büyük olasılıkla bu değerin üstünde kalması beklenir |
| `yhat_upper` | Belirsizlik aralığının üst sınırı | Gerçek değerin büyük olasılıkla bu değerin altında kalması beklenir |
| `trend`, `yearly` | Bileşenlerin tek tek katkısı | Toplamsal modelde `yhat` = `trend` + `yearly` (tatil eklenmişse onun da katkısı) |

Örneğin Ocak 1961 satırı şöyle okunur: Model 1961 Ocak'ında yaklaşık 467 bin yolcu bekliyor ve gerçek değerin 438 ile 496 bin arasında kalacağını %80 olasılıkla öngörüyor. Temmuz ve Ağustos (yaklaşık 577) yılın en yüksek, Kasım (yaklaşık 460) ve Şubat (yaklaşık 461) en düşük ayları olarak tahmin edilmiştir.

Yorumlarken şunlara dikkat edin:

- **Aralığın düzeyi:** Prophet'ın belirsizlik aralığı varsayılan olarak **%80**'dir (`interval_width=0.8`), %95 değil. Bu, model doğruysa gerçek değerlerin yaklaşık 10'da 8'inin bandın içine düşmesi gerektiği anlamına gelir. Nitekim geçmiş 144 aydan 27'si (yaklaşık %19) bandın dışında kalır. %95'lik aralık için modeli `Prophet(interval_width=0.95)` ile kurun; bant genişler.
- **Aralığın genişliği:** Bandın iki kaynağı vardır: gözlemlerin modelin çevresindeki olağan dağınıklığı (gürültü) ve trendin gelecekte değişebilme ihtimali. İkincisi ufuk uzadıkça büyür, çünkü Prophet geçmişte gördüğü değişim noktası sıklığına ve büyüklüğüne bakarak gelecekte de benzer eğim değişimleri olabileceğini simüle eder (Şekil 9.2'deki genişleyen bant). Burada ise 12 aylık kısa ufukta gürültü baskındır: `yhat_upper - yhat_lower` farkı Ocak 1961'de yaklaşık 58, Aralık 1961'de yaklaşık 59'dur; genişleme ancak çok yıllık ufuklarda belirginleşir.
- **Toplamsal modelin zayıflığı:** Varsayılan toplamsal modelde mevsimsel genlik sabittir; model bütün yıllara aynı boyda bir dalga uydurur. `AirPassengers`'ta ise dalgalar zamanla büyür. Sonuç Şekil 9.4'te açıkça görülür: İlk yıllarda model dalgayı abartır, son yıllarda ise yetersiz kalır (sayılar 9.3'te). Bandın dışına taşan siyah noktaların ilk ve son yıllarda toplanması bundandır. Bu yüzden model 1961 yazının tepesini olduğundan **düşük**, kış çukurunu olduğundan **yüksek** tahmin etme eğilimindedir.
- **Bileşen grafiği (Şekil 9.5):** *Trend* paneli, yolcu sayısının 1949'da yaklaşık 107 binden 1960 sonunda yaklaşık 484 bine neredeyse doğrusal arttığını gösterir; eğim 1954 civarında, 9.1.1'de sözünü ettiğimiz değişim noktalarında hafifçe dikleşir. *Yearly* paneli yılın günlerine göre mevsimsel etkiyi gösterir. Ay başlarındaki değerlere bakıldığında Temmuz (yaklaşık +71) ve Ağustos (yaklaşık +69) en yüksek, Kasım (yaklaşık −60) en düşük, Şubat, Aralık ve Ocak da (1960 için yaklaşık −35, −33, −25) ortalamanın altındadır. Bu sıralama, Bölüm 2.5'teki ayrıştırmada elde ettiğimiz mevsimsel katsayılarla tutarlıdır.
- **Ay aralarındaki kıvrımlar:** Yearly panelindeki eğri ay başları arasında da inip çıkar (ör. Şubat ortasında +50'nin üstüne çıkan bir tepe, Aralık ortasında −90'a inen bir çukur). Bunlar gerçek değildir: Aylık veride yalnızca her ayın 1'inde gözlem vardır ve 10 Fourier çiftiyle ($N = 10$, yani 20 katsayı) kurulan esnek eğri, gözlem olmayan günlerde serbestçe kıvrılabilir. Aylık veride bu panelin yalnızca ay başı değerlerini okuyun. Daha düzgün bir eğri isterseniz `Prophet(yearly_seasonality=5)` gibi bir tam sayı vererek Fourier terimi sayısını azaltabilirsiniz.

**Günlük hayattan bir örnek:** İlk maddedeki %80'lik bant, "%80 eminim" diyen bir arkadaşa benzer: Böyle konuştuğu durumların yaklaşık 10'da 8'inde haklı çıkıyorsa sözüne güvenebilirsiniz. Uygulama 9.3a'daki çarpımsal model "%80 eminim" deyip 1960'ın 12 ayının yalnızca 4'ünde haklı çıkar; yani gereğinden fazla kendinden emindir. Benzetmenin sınırı: 12 ay küçük bir örneklemdir; tek bir yılın sonucu şanstan da etkilenebilir.

> **Uygulama 9.2.1a · Fourier terimi sayısını azaltınca kıvrımlar kaybolur mu?** (Python, ~4 dk)
>
> Yukarıdaki son maddeyi sayılarla sınayalım. Modeli tüm veriyle iki kez kuruyoruz ($N = 10$ ve $N = 5$) ve yıllık bileşeni 1960'ın **her günü** için hesaplıyoruz.
>
> ```python
> import pandas as pd
> from prophet import Prophet
> import logging; logging.getLogger("cmdstanpy").disabled = True
>
> df = pd.read_csv("data/AirPassengers.csv")
> df.columns = ["ds", "y"]
> df["ds"] = pd.to_datetime(df["ds"])
> gunler = pd.DataFrame({"ds": pd.date_range("1960-01-01", "1960-12-31", freq="D")})  # 1960'ın her günü
>
> for N in [10, 5]:                                    # yıllık Fourier dalga sayısı
>     m = Prophet(yearly_seasonality=N, daily_seasonality=False)
>     m.fit(df)
>     yearly = m.predict(gunler).set_index("ds")["yearly"]
>     ay_basi = yearly[yearly.index.day == 1]          # yalnızca ayların 1'i
>     print("N =", N, " ay başlarında en düşük:", round(ay_basi.min(), 1),
>           "  tüm günlerde en düşük:", round(yearly.min(), 1))
> ```
>
> **Ne göreceksiniz:**
>
> ```text
> N = 10  ay başlarında en düşük: -59.4   tüm günlerde en düşük: -93.1
> N = 5  ay başlarında en düşük: -59.5   tüm günlerde en düşük: -59.9
> ```
>
> Ay başlarındaki en düşük değer (Kasım, −59.4 ve −59.5) iki modelde neredeyse aynıdır; diğer ay başı değerleri de en fazla yaklaşık 3 birim farklıdır. Ama $N = 10$'da eğri ay aralarındaki gözlemsiz günlerde −93.1'e kadar iner (Aralık ortası; maddedeki "−90'a inen çukur"). $N = 5$'te bu sahte çukur kaybolur: Günlük en düşük değer (−59.9) ay başı değerine neredeyse eşittir. Aylık veride 5 dalga, ay başı değerlerini neredeyse bozmadan eğriyi düzgünleştirmeye yetmektedir.
>
> **Şimdi siz:** Listeye `3` ekleyin. Ay başlarındaki en düşük değer ne olur? Daha da azaltmak iyi bir fikir mi?
>
> <details><summary>Cevap</summary>
>
> `N = 3  ay başlarında en düşük: -47.7   tüm günlerde en düşük: -47.9`. Kıvrım yoktur, ama Kasım çukuru artık −59.5 değil −47.7'dir: Üç dalga, Kasım'ın keskin düşüşünü yakalayacak kadar esnek değildir. Çok büyük $N$ gürültüye, çok küçük $N$ ise yetersiz uyuma yol açar; 9.1.2'deki dengedir.
>
> </details>

> **Uygulama 9.2.1b · Prophet'ı başka bir seride deneyin: Mauna Loa CO₂** (Python, ~5 dk)
>
> statsmodels kütüphanesi, Hawaii'deki Mauna Loa gözlemevinin 1958–2001 arası haftalık atmosferik CO₂ ölçümlerini (ppm, milyonda bir) hazır veri olarak içerir; ek dosya gerekmez. Seriyi aylığa çevirip Prophet'la 2 yıl ileriye tahmin edelim.
>
> ```python
> import numpy as np
> import pandas as pd
> import statsmodels.api as sm
> from prophet import Prophet
> import logging; logging.getLogger("cmdstanpy").disabled = True
>
> co2 = sm.datasets.co2.load_pandas().data             # Mauna Loa CO2 (ppm), haftalık, 1958-2001
> df = co2["co2"].resample("MS").mean().reset_index()   # resample("MS").mean(): aylık ortalama
> df.columns = ["ds", "y"]
> print("ay sayısı:", len(df), " eksik ay:", df["y"].isna().sum())
>
> m = Prophet(daily_seasonality=False)
> m.fit(df)                                            # eksik (NaN) aylar kendiliğinden atlanır
> np.random.seed(42)
> fc = m.predict(m.make_future_dataframe(periods=24, freq="MS"))
> print(fc.set_index("ds")[["yhat", "yhat_lower", "yhat_upper"]].tail(3).round(1))
> yil = fc.set_index("ds")["yearly"].iloc[:12]          # ilk 12 ayın mevsim etkisi
> print("en yüksek:", yil.idxmax().month_name(), round(yil.max(), 2),
>       " en düşük:", yil.idxmin().month_name(), round(yil.min(), 2))
> ```
>
> `reset_index()` tarih indeksini sıradan bir sütuna çevirir (Prophet `ds`'yi sütun olarak ister). `idxmax()` / `idxmin()` en büyük / en küçük değerin tarihini, `.month_name()` o tarihin ay adını verir.
>
> **Ne göreceksiniz:**
>
> ```text
> ay sayısı: 526  eksik ay: 5
>              yhat  yhat_lower  yhat_upper
> ds                                       
> 2003-10-01  372.0       371.2       372.8
> 2003-11-01  373.4       372.5       374.2
> 2003-12-01  374.7       373.8       375.6
> en yüksek: May 2.92  en düşük: October -3.23
> ```
>
> 5 eksik aya rağmen model hatasız kurulur (9.1'de söylediğimiz gibi Prophet eşit aralıklı, eksiksiz veri istemez). Yıllık bileşen, CO₂'nin Mayıs'ta mevsim ortalamasının yaklaşık 2.9 ppm üstüne çıktığını, Ekim'de 3.2 ppm altına indiğini söyler: Kuzey yarımkürede bitkiler yazın CO₂ emer. Bant çok dardır (yaklaşık ±0.8), çünkü bu seri çok düzenlidir.
>
> **Şimdi siz:** `periods=24` yerine `periods=120` (10 yıl) yazın. Son satırdaki (Aralık 2011) bant genişliği `yhat_upper - yhat_lower` ne kadar oldu? Aralık 2003'teki genişlikle (375.6 − 373.8 = 1.8) karşılaştırın.
>
> <details><summary>Cevap</summary>
>
> Aralık 2011 satırı: `388.7  376.8  399.6`; genişlik yaklaşık 22.8, yani 2 yıllık ufuktakinin yaklaşık 13 katı. Kısa ufukta bandı gürültü belirler; uzun ufukta ise Prophet'ın gelecekteki olası trend değişimlerini simüle etmesi baskın hâle gelir ve bant hızla açılır (9.2.1'deki "Aralığın genişliği" maddesi, Şekil 9.2).
>
> </details>

---

### 9.3. Test Setiyle Değerlendirme

Yukarıdaki tahminin ne kadar iyi olduğunu bilemeyiz, çünkü 1961 için gerçek değerler elimizde yok. Bölüm 8'deki ilkeyi uygulayalım: Son 12 ayı (1960) **test seti** olarak ayıralım, modeli yalnızca 1949–1959 verisiyle eğitelim ve tahminleri gerçek değerlerle karşılaştıralım. Bölüm 8.3'teki SARIMA uygulamasında da 1960 yılını test seti olarak kullandığımız için sonuçlar doğrudan karşılaştırılabilir.

Aşağıda hem toplamsal hem çarpımsal modeli kuruyor ve Bölüm 8'deki MAE, RMSE ve MAPE metrikleriyle ölçüyoruz.

```python
import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error

df = pd.read_csv('data/AirPassengers.csv')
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
```

Çıktı:

```text
                  MAE   RMSE  MAPE (%)
additive        33.43  43.07      6.61
multiplicative  21.68  25.58      4.40
```

Kodun özü: Son 12 ay sıraya göre ayrılır, döngü aynı modeli iki `seasonality_mode` ile kurar ve her birini Bölüm 8'in metrikleriyle ölçer. Girişteki kod, bu döngünün çarpımsal turudur.

<details><summary>Kodu satır satır okuyalım</summary>

1. `df.iloc[:-12]` ve `df.iloc[-12:]`: `.iloc` satırları **sırasına göre** seçer. `:-12` "baştan son 12 satıra kadar" (1949–1959, 132 ay), `-12:` "son 12 satır" (1960) demektir. Kesim sıraya göre yapıldığı için test seti kesin olarak eğitim setinden sonra gelir.
2. `for mod in ['additive', 'multiplicative']:` döngüsü, girintili bloğu iki kez çalıştırır: önce `mod = 'additive'` (toplamsal), sonra `mod = 'multiplicative'` (çarpımsal). Böylece aynı kodla iki model kurulur ve tek fark `seasonality_mode=mod` argümanıdır (9.1.4).
3. `model.fit(train)` yalnızca eğitim verisini kullanır. `make_future_dataframe(periods=12, freq='MS')` eğitim verisinin son tarihinden (Aralık 1959) sonra 12 ay ekler; bu 12 ay tam olarak test yılı olan 1960'tır.
4. `forecast['yhat'].iloc[-12:].values`: Tahmin tablosu 132 geçmiş + 12 gelecek satır içerir; son 12 satır test dönemidir. `.values` tarih indeksini atıp düz bir NumPy dizisi verir; `test['y'].values` da aynı biçimdedir, böylece iki dizi sıralarına göre karşılaştırılır.
5. Metrik satırları Bölüm 8.4.1'deki `evaluate_model()` fonksiyonunun içindekilerle aynıdır; fonksiyonu tanımladıysanız bu satırların yerine `evaluate_model(test['y'], tahmin, f"Prophet ({mod})")` çağrısını da kullanabilirsiniz. Sonuçlar `sonuclar[mod] = {...}` ile bir sözlükte toplanır; `pd.DataFrame(sonuclar).T` her modeli bir satıra, her metriği bir sütuna yerleştirir.

</details>

**Çıktının yorumu:** Tabloda her satır bir modeli, her sütun bir metriği gösterir; üç metrikte de **küçük değer daha iyidir**. Beklendiği gibi çarpımsal model üç metrikte de belirgin biçimde daha iyidir: MAE 33.43'ten 21.68'e, RMSE 43.07'den 25.58'e iner. Nedeni 1960 yazıdır. Toplamsal model, bütün yılların ortalaması olan sabit boyda bir dalga kullandığı için Temmuz 1960'ı yaklaşık 524 bin olarak tahmin eder; gerçek değer 622'dir (yaklaşık 98 bin eksik). Dalga genliği seviyeyle büyüyen çarpımsal model aynı ay için yaklaşık 569 bin tahmin ederek farkı yarıya indirir (Şekil 9.6). Sonuçları yorumlarken Bölüm 8'deki sorular burada da geçerlidir:

- **RMSE, MAE'den çok büyük mü?** Toplamsal modelde RMSE (43.07), MAE'nin (33.43) belirgin biçimde üstündedir: Hata birkaç ayda, özellikle yaz tepesinde yoğunlaşmıştır. Çarpımsal modelde iki değer birbirine daha yakındır (25.58 ve 21.68); hatalar daha dengeli dağılmıştır.
- **MAPE kaç?** Çarpımsal model 1960'ı ortalama %4.4 hatayla tahmin etmiştir; 8.4.3'teki kaba eşiklere göre "iyi" sayılır.
- **Naive referansı yeniyor mu?** Bölüm 8.3'te aynı test yılı için mevsimsel naive yöntemin MAE'si 47.83, RMSE'si 50.71 idi. İki Prophet modeli de bu referansı yener.
- **SARIMA ile karşılaştırma:** Aynı test yılında log dönüşümlü SARIMA modeli MAE = 13.26, RMSE = 18.59, MAPE = %2.90 vermişti (Bölüm 8.3). Yani bu seride SARIMA, en iyi Prophet modelinden de belirgin biçimde daha iyidir. Bu şaşırtıcı değildir: `AirPassengers` düzenli, tek mevsimli, tatil etkisi olmayan kısa bir aylık seridir; Prophet'ın güçlü olduğu günlük veri, çoklu mevsimsellik ve tatil etkileri burada yoktur (bkz. 9.4). Hangi modelin daha iyi olduğu veriye bağlıdır; Prophet'ın her zaman kazanacağını varsaymayın.

![1960 test yılı karşılaştırması](../images/ch09_test_karsilastirma.svg)

*Şekil 9.6 — 1960 test yılı: Gerçek değerler, Bölüm 8.3'teki log dönüşümlü SARIMA modeli ve iki Prophet modelinin tahminleri. Toplamsal Prophet yaz tepesini en çok kaçıran modeldir; Mart ayında ise modellerin hepsi gerçeğin üstünde kalır.*

**Not —** 9.1.4'teki diğer yolu, yani seriyi `np.log()` ile dönüştürüp toplamsal model kurmayı ve tahminleri `np.exp()` ile geri çevirmeyi de denedik: Aynı test yılında MAE = 23.30, RMSE = 29.21, MAPE = %4.66 elde edildi. Bu, çarpımsal modele çok yakın bir sonuçtur; iki yol da aynı sorunu (seviyeyle büyüyen dalgalar) çözer.

**Not —** Tek bir test yılı, şansa bağlı iyi ya da kötü bir sonuç verebilir. Daha güvenilir bir değerlendirme için test penceresini zaman içinde kaydırarak birden çok kez ölçmek gerekir. Prophet bunun için `prophet.diagnostics` modülünde `cross_validation()` ve `performance_metrics()` fonksiyonlarını sunar. Bu yaklaşımın genel mantığı Bölüm 14'te (TimeSeriesSplit) ele alınmaktadır. Aşağıdaki kısa kod, çarpımsal modeli 1958, 1959 ve 1960 yıllarında ayrı ayrı sınar:

```python
from prophet.diagnostics import cross_validation, performance_metrics

m = Prophet(seasonality_mode='multiplicative', daily_seasonality=False)
m.fit(df)                                    # df: 1949-1960, 144 ay
df_cv = cross_validation(m, initial='2922 days', period='365 days', horizon='365 days')
print(df_cv.groupby('cutoff').size())        # her kesim noktası için 12 test ayı
print(performance_metrics(df_cv, rolling_window=1)[['mae', 'rmse', 'mape']])
mae_yil = (df_cv['y'] - df_cv['yhat']).abs().groupby(df_cv['cutoff']).mean()
print(mae_yil.round(2))                      # her test yılının MAE'si
```

- `horizon='365 days'`: Her turda kesim noktasından (*cutoff*) sonraki bir yıl tahmin edilir. Süreler pandas `Timedelta` biçiminde verilir; "ay" ve "yıl" birimi kabul edilmediği için aylık veride de gün cinsinden yazılır.
- `period='365 days'`: Kesim noktası her turda bir yıl kaydırılır.
- `initial='2922 days'` (8 yıl): İlk turdaki eğitim dönemi en az bu kadar uzun olur.

Prophet kesim noktalarını serinin sonundan geriye doğru yerleştirir. Bu ayarlarla üç tur oluşur: 108 ayla eğitilip 1958'i, 120 ayla eğitilip 1959'u ve 132 ayla eğitilip 1960'ı tahmin eden modeller. Son tur, 9.3'teki değerlendirmenin aynısıdır. Her turda model yalnızca kesim noktasına kadarki veriyle yeniden eğitilir. `performance_metrics(..., rolling_window=1)` üç turun bütün test aylarını tek satırda özetler; `rolling_window` verilmezse metrikler ufkun her uzunluğu için ayrı satırlarda raporlanır. Son satır, `df_cv` tablosundaki gerçek (`y`) ve tahmin (`yhat`) sütunlarından her kesim noktasının MAE'sini ayrı ayrı hesaplar.

Çıktı (Colab, Prophet 1.5; ilerleme çubuğu ve bilgi satırları hariç):

```text
cutoff
1957-12-02    12
1958-12-02    12
1959-12-02    12
dtype: int64
         mae       rmse      mape
0  23.555714  27.595785  0.057292
cutoff
1957-12-02    32.39
1958-12-02    16.60
1959-12-02    21.68
dtype: float64
```

Kesim noktaları ayın 2'sine düşer (serinin son tarihi olan 1960-12-01'den 365 gün geri), ama her turun test dönemi tam bir takvim yılıdır. Son turun MAE'si (21.68), 9.3'teki çarpımsal modelinkiyle aynıdır. Üç yıl birbirinden belirgin biçimde farklıdır: 1958'de 32.58, 1959'da 16.43. Üç yılın ortalaması MAE ≈ 23.6, RMSE ≈ 27.7'dir; yani 1960 sonucu modelin tipik başarısını biraz iyimser gösterir. **Dikkat:** `performance_metrics()` `mape` sütununu yüzde olarak değil **oran** olarak verir: 0.0575, %5.75 demektir (9.3'teki tablo ise yüzdeyle yazılmıştı).

> **Uygulama 9.3a · 1960'ın gerçek değerleri %80'lik bandın içinde mi?** (Python, ~4 dk)
>
> MAE yalnızca nokta tahmini (`yhat`) ölçer. Belirsizlik bandının da dürüst olup olmadığına bakalım: %80'lik bandın 12 test ayının yaklaşık 10'unu içine alması beklenir.
>
> ```python
> import numpy as np
> import pandas as pd
> from prophet import Prophet
> import logging; logging.getLogger("cmdstanpy").disabled = True
>
> df = pd.read_csv("data/AirPassengers.csv")
> df.columns = ["ds", "y"]
> df["ds"] = pd.to_datetime(df["ds"])
> train, test = df.iloc[:-12], df.iloc[-12:]
> gercek = test["y"].values
>
> for mod in ["additive", "multiplicative"]:
>     m = Prophet(seasonality_mode=mod, daily_seasonality=False)
>     m.fit(train)
>     np.random.seed(42)
>     fc = m.predict(m.make_future_dataframe(periods=12, freq="MS")).iloc[-12:]
>     alt, ust = fc["yhat_lower"].values, fc["yhat_upper"].values
>     icinde = (gercek >= alt) & (gercek <= ust)       # gerçek değer bandın içinde mi?
>     print(mod, " bant içindeki ay:", icinde.sum(), "/ 12",
>           " ortalama bant genişliği:", round(np.mean(ust - alt), 1))
> ```
>
> `&` iki `True`/`False` dizisini eleman eleman "ve" ile birleştirir: Bir ay ancak hem alt sınırın üstünde hem üst sınırın altındaysa `True` olur. `.sum()` `True`'ları sayar.
>
> **Ne göreceksiniz:**
>
> ```text
> additive  bant içindeki ay: 6 / 12  ortalama bant genişliği: 51.6
> multiplicative  bant içindeki ay: 4 / 12  ortalama bant genişliği: 25.8
> ```
>
> Beklenen yaklaşık 10 aydır, ikisi de bunun çok altında kalır. İlginç olan, MAE'si daha iyi olan çarpımsal modelin (21.68) bandının **daha az** ayı kapsamasıdır: Eğitim dönemine çok iyi uyduğu için gürültüyü küçük kestirir ve dar (25.8) bir bant çizer; oysa 1960'taki hatası (Mart'ta olduğu gibi) bu bandı aşar. Doğru nokta tahmini, dürüst bir belirsizlik aralığı anlamına gelmez.
>
> **Şimdi siz:** Modeli `Prophet(seasonality_mode=mod, daily_seasonality=False, interval_width=0.95)` ile kurun. Kaç ay bandın içine düşer?
>
> <details><summary>Cevap</summary>
>
> ```text
> additive  bant içindeki ay: 8 / 12  ortalama bant genişliği: 77.2
> multiplicative  bant içindeki ay: 6 / 12  ortalama bant genişliği: 38.6
> ```
>
> Bantlar yaklaşık %50 genişler ve kapsama artar, ama %95'lik bir bandın 12 aydan 11–12'sini kapsaması beklenirdi. Prophet'ın bandı bu seride belirsizliği olduğundan küçük gösterir.
>
> </details>

> **Uygulama 9.3b · `changepoint_prior_scale` ile trendi esnetin** (Python, ~4 dk)
>
> 9.1.1'deki `changepoint_prior_scale` ayarının test hatasına etkisine bakalım. Kod, yukarıdaki değerlendirme kodunun kısaltılmış hâlidir: Modeli 1949–1959 ile eğitip 1960'ı tahmin ediyor, üç farklı esneklik değerini karşılaştırıyoruz. Depo kök dizininden çalıştırın (üç model birkaç saniyede kurulur).
>
> ```python
> import numpy as np
> import pandas as pd
> from prophet import Prophet
> import logging; logging.getLogger("cmdstanpy").disabled = True   # "Chain ..." bilgi satırlarını gizler
>
> df = pd.read_csv("data/AirPassengers.csv")
> df.columns = ["ds", "y"]                             # Prophet'ın beklediği sütun adları
> df["ds"] = pd.to_datetime(df["ds"])
> train, test = df.iloc[:-12], df.iloc[-12:]           # 1949-1959 eğitim, 1960 test
>
> for cps in [0.002, 0.05, 0.5]:                       # trendin esnekliği
>     m = Prophet(changepoint_prior_scale=cps, seasonality_mode="multiplicative")  # çarpımsal: 9.1.4
>     m.fit(train)
>     fc = m.predict(m.make_future_dataframe(periods=12, freq="MS"))
>     tahmin = fc["yhat"].iloc[-12:].values            # son 12 satır = 1960
>     print(cps, " MAE:", round(np.mean(np.abs(test["y"].values - tahmin)), 2),
>           " Aralık 1960 trendi:", round(fc["trend"].iloc[-1], 1))
> ```
>
> **Ne göreceksiniz** (Colab, Prophet 1.5; en üstte "Importing plotly failed" uyarısı çıkabilir, etkisi yoktur):
>
> ```text
> 0.002  MAE: 31.77  Aralık 1960 trendi: 461.8
> 0.05  MAE: 21.68  Aralık 1960 trendi: 476.4
> 0.5  MAE: 20.88  Aralık 1960 trendi: 477.0
> ```
>
> Çok küçük değerde (0.002) ceza o kadar ağırdır ki trend eğimini neredeyse hiç değiştiremez; trend daha yavaş büyür, Aralık 1960'ta 461.8'de kalır ve MAE 31.77'ye çıkar. Varsayılan 0.05 (MAE 21.68, yukarıdaki çarpımsal modelle aynı sayı) ile 0.5 arasında ise fark küçüktür.
>
> **Şimdi siz:** Listeye `0.01` ekleyin. MAE kaç çıkıyor? Bu değeri "en iyi" diye seçmek doğru olur mu?
>
> <details><summary>Cevap</summary>
>
> `0.01  MAE: 19.82  Aralık 1960 trendi: 478.6`. Denenenler arasında en küçük MAE budur. Ama bu değeri 1960'a (test setine) bakarak seçersek 8.1.1'deki "test setine bakarak model seçmek" hatasını yapmış oluruz. Doğrusu, ayarı eğitim setinin sonundan ayrılan bir doğrulama döneminde seçmek, test setini yalnızca en sonda bir kez kullanmaktır.
>
> </details>

---

### 9.4. Güçlü ve Zayıf Yönler

| Güçlü yönler | Zayıf yönler |
| --- | --- |
| Durağanlık varsayımı yok; fark alma ve derece seçimi gerekmez | Serinin kendi geçmiş değerlerini (gecikmeleri) doğrudan kullanmaz; kısa vadeli otokorelasyonu ARIMA kadar iyi yakalayamaz |
| Bileşenler (trend, mevsimsellik, tatil) ayrı ayrı çizilip yorumlanabilir | Trendi son eğimle doğrusal uzattığı için uzun vadeli tahminlerde yanılabilir |
| Birden çok mevsimsellik (yıllık, haftalık, günlük) ve tatil etkileri kolayca eklenir | Kısa serilerde (birkaç yıllık veri) mevsimselliği güvenilir öğrenemez |
| Eksik gözlemlere, düzensiz aralıklara ve aykırı değerlere karşı dayanıklıdır | Varsayılan ayarlar her seri için uygun değildir; `changepoint_prior_scale`, `seasonality_mode` gibi parametreler dikkatle seçilmelidir |
| Belirsizlik aralığını otomatik üretir; alan bilgisi (üst sınır, özel günler) modele kolayca aktarılır | Belirgin mevsimsellik ya da trend içermeyen, gürültülü serilerde basit yöntemlerden daha iyi olmayabilir |

**Ne zaman tercih edilmeli?** Prophet özellikle günlük ya da haftalık iş verilerinde (satış, web trafiği, talep) öne çıkar: Bu serilerde birden çok mevsimsellik, tatil etkileri ve zaman zaman yön değiştiren bir trend bir arada bulunur. Kısa vadeli dinamiklerin baskın olduğu ya da değişkenler arası etkileşimin önemli olduğu durumlarda ARIMA/SARIMA (Bölüm 7), VAR (Bölüm 18) veya makine öğrenmesi yaklaşımları (Bölüm 10–13) daha uygun olabilir. `AirPassengers` örneği bunu somut olarak gösterdi: Bu düzenli aylık seride log dönüşümlü SARIMA, Prophet'tan daha küçük hata verdi. Hangi model seçilirse seçilsin, Bölüm 8'deki gibi basit bir referans modelle (naive) karşılaştırmak unutulmamalıdır.

> **Uygulama 9.4 · Desensiz seride Prophet naive'i yenebilir mi?** (Python, ~4 dk)
>
> Tablodaki son zayıf yönü görelim: Deterministik trendi ve mevsimi olmayan bir **rastgele yürüyüş** (her gün bir öncekine rastgele bir adım eklenen seri) üretip son 30 günü tahmin ediyoruz.
>
> ```python
> import numpy as np
> import pandas as pd
> from prophet import Prophet
> import logging; logging.getLogger("cmdstanpy").disabled = True
>
> np.random.seed(1)
> gun = pd.date_range("2024-01-01", periods=400, freq="D")
> y = 100 + np.cumsum(np.random.normal(0, 1, 400))     # cumsum(): adımların birikimli toplamı
> df = pd.DataFrame({"ds": gun, "y": y})
> train, test = df.iloc[:-30], df.iloc[-30:]           # son 30 gün test
>
> m = Prophet(daily_seasonality=False)
> m.fit(train)
> tahmin = m.predict(test[["ds"]])["yhat"].values
> naive = train["y"].iloc[-1]                          # naive: eğitimin son değeri
> print("Prophet MAE:", round(np.mean(np.abs(test["y"].values - tahmin)), 2))
> print("Naive   MAE:", round(np.mean(np.abs(test["y"].values - naive)), 2))
> ```
>
> **Ne göreceksiniz:**
>
> ```text
> Prophet MAE: 2.23
> Naive   MAE: 1.51
> ```
>
> Prophet, rastgele dalgalanmaları trend ve mevsim sanıp geleceğe taşır; "yarın da bugünkü gibi" diyen naive yöntem daha iyi sonuç verir.
>
> **Şimdi siz:** Bu tek bir seri; şans eseri olabilir mi? `np.random.seed(1)` satırındaki 1'i 2, 3, 4, 5 yaparak tekrar deneyin. Prophet kaç kez kazanıyor?
>
> <details><summary>Cevap</summary>
>
> seed 2: Prophet 8.87 / naive 7.03; seed 3: 2.32 / 4.02; seed 4: 10.17 / 2.80; seed 5: 2.62 / 2.69. Prophet beş seriden yalnızca ikisinde (3 ve 5, sonuncusunda çok az farkla) kazanır. Aynı denemeyi 10 seriyle döngü içinde yaptığımızda Prophet 10 seriden yalnızca 2'sinde naive'i yendi. Desen içermeyen seride karmaşık model avantaj sağlamaz; Bölüm 8'deki "önce naive'i yen" kuralı burada da geçerlidir.
>
> </details>

**Kaynak.** [Taylor ve Letham, Forecasting at Scale](https://doi.org/10.1080/00031305.2017.1380080). Prophet aralıklarının nominal kapsama düzeyi, gelecekteki trend değişimlerine ilişkin varsayıma bağlıdır. [Prophet belgesi](https://github.com/facebook/prophet/blob/main/docs/_docs/uncertainty_intervals.md)

---

### 9.5. Laboratuvar: Prophet'ı Saatlik Veride Ayarlayın

9.4'e göre Prophet'ın asıl alanı, birden çok mevsimselliğin bir arada olduğu sık aralıklı iş verileridir. Bu laboratuvarda böyle bir seriyle çalışacağız. `data/ag_trafigi.csv`, bir web sunucusunun 3–30 Mart 2025 arasındaki **sentetik** istek sayılarıdır (Bölüm 15'te anomali tespiti için de kullanılır). Seride hem günlük (gündüz yüksek, gece düşük) hem haftalık (hafta sonu düşük) desen vardır; ayrıca etiketli birkaç olay (saldırı, kesinti) yerleştirilmiştir. Son haftayı saat saat tahmin edip Prophet'ı üç adımda iyileştireceğiz.

> **Uygulama 9.5 · Üç adımda daha iyi bir Prophet** (Python, ~6 dk; dört model birkaç saniyede kurulur)
>
> ```python
> import numpy as np
> import pandas as pd
> from prophet import Prophet
> import logging; logging.getLogger("cmdstanpy").disabled = True
>
> v = pd.read_csv("data/ag_trafigi.csv", parse_dates=["zaman"])
> saat = v.set_index("zaman").resample("h").agg({"istek": "sum", "etiket": "max"})   # 5 dk -> saatlik
> df = saat.reset_index().rename(columns={"zaman": "ds", "istek": "y"})
> df["hafta_sonu"] = df["ds"].dt.dayofweek >= 5              # Cumartesi ve Pazar
> df["hafta_ici"] = ~df["hafta_sonu"]                        # ~: "değil"
> train, test = df.iloc[:-168], df.iloc[-168:]               # son 7 gün (168 saat) test
>
> def mae(tahmin):
>     return round(np.mean(np.abs(test["y"].values - np.asarray(tahmin))), 1)
>
> def kosullu_model():                                       # hafta içi ve hafta sonu için ayrı günlük desen
>     m = Prophet(daily_seasonality=False)
>     m.add_seasonality(name="gunluk_ici", period=1, fourier_order=10, condition_name="hafta_ici")
>     m.add_seasonality(name="gunluk_sonu", period=1, fourier_order=10, condition_name="hafta_sonu")
>     return m
>
> m1 = Prophet().fit(train[["ds", "y"]])                     # 1) varsayılan: günlük + haftalık
> m2 = kosullu_model().fit(train)                            # 2) koşullu günlük desen
> temiz = train.copy()
> temiz.loc[temiz["etiket"] == 1, "y"] = np.nan              # 3) olay saatlerini eğitimden çıkar
> m3 = kosullu_model().fit(temiz)
>
> tahminler = {"1) Varsayılan Prophet": m1.predict(test[["ds"]])["yhat"],
>              "2) Koşullu günlük desen": m2.predict(test)["yhat"],
>              "3) + olaylar çıkarılmış": m3.predict(test)["yhat"],
>              "Haftalık naive": train["y"].iloc[-168:]}       # her saat = geçen haftanın aynı saati
> for ad, t in tahminler.items():
>     print(f"{ad:25s} MAE: {mae(t)}")
> ```
>
> Üç adımın her biri tek bir Prophet becerisidir:
>
> 1. **Varsayılan model.** Veri saatlik ve üç hafta uzunluğunda olduğu için Prophet günlük ve haftalık mevsimselliği kendiliğinden açar, yıllığı kapatır.
> 2. **Koşullu mevsimsellik.** Varsayılan modelde günlük desen her gün aynıdır; yalnızca haftalık terim günün seviyesini kaydırır. Bu seride ise hafta sonunun gün içi eğrisi farklıdır. `add_seasonality(..., period=1, condition_name=...)` iki ayrı günlük desen ekler: biri yalnızca `hafta_ici` sütunu `True` olan saatlerde, diğeri yalnızca `hafta_sonu` saatlerinde devreye girer. Koşul sütunları hem eğitim hem tahmin tablosunda bulunmalıdır; bu yüzden `predict(test)` tablonun tamamını alır.
> 3. **Olayları eğitimden çıkarmak.** Bir saldırı saatinin binlerce fazla isteği, model tarafından "her hafta bu saatte olur" diye öğrenilebilir. Prophet eksik değerleri atladığı için (9.1) bu saatlerin `y` değerini `NaN` yapmak, modele "bu saati görmezden gel" demenin en kısa yoludur.
>
> **Ne göreceksiniz:**
>
> ```text
> 1) Varsayılan Prophet     MAE: 543.5
> 2) Koşullu günlük desen   MAE: 443.1
> 3) + olaylar çıkarılmış   MAE: 412.1
> Haftalık naive            MAE: 393.5
> ```
>
> Her adım hatayı düşürür: Koşullu desen %18, olayları çıkarmak bir %7 daha kazandırır. Ama "geçen haftanın aynı saatini kopyala" diyen haftalık naive yöntem (Bölüm 8.1.2'deki mevsimsel naive'in saatlik hâli) hâlâ biraz öndedir. Bu sentetik seride her hafta bir öncekinin neredeyse aynısıdır; böyle bir seride geçen hafta zaten çok iyi bir tahmindir. Prophet'ın üç haftalık veriden 168 saatlik bir haftayı Fourier dalgalarıyla yeniden kurması ise kusursuz olamaz. Ders, 9.4'teki ve Bölüm 8'deki kuralın aynısıdır: **Ayar yaptıkça modeli iyileştirdiğinizi görmek yetmez; referansı da aynı tabloya yazın.**
>
> **Şimdi siz:**
>
> 1. Test haftasında 8 saat olay içerir ve hiçbir model bu ani sıçramaları öngöremez. MAE'yi yalnızca olaysız saatlerde hesaplayın: `normal = (test["etiket"] == 0).values` yazın ve döngüde `np.abs(test["y"].values - np.asarray(t))[normal].mean()` hesaplayın. Sıralama değişir mi?
> 2. Prophet bu seride naive'i yenemedi. Hangi koşullarda Prophet'ın öne geçmesini beklersiniz? 9.4'teki tabloya bakarak iki koşul sayın.
>
> <details><summary>Cevap</summary>
>
> 1. Olaysız saatlerde MAE'ler 409.5, 299.6, 273.0 ve 223.7 olur (aynı sırayla). Bütün hatalar küçülür, ama sıralama değişmez: Her Prophet adımı yine bir öncekinden iyidir, haftalık naive yine öndedir. Olay saatleri herkesin hatasını büyütür; karşılaştırmayı bozmaz.
> 2. Örneğin: (a) Tatil ve özel günler. Geçen haftanın kopyası bayramı bilmez, Prophet'ın tatil listesi bilir (Uygulama 9.1.3). (b) Eksik veri ya da düzensiz aralıklar. Geçen haftanın aynı saati eksikse naive tahmin üretemez, Prophet etkilenmez. (c) Uzun ufuk ve yön değiştiren trend. Haftalık naive trendi hiç izlemez, Prophet trendi uzatır. Bu sentetik seride bunların hiçbiri yoktur; bu yüzden en basit yöntem yeterlidir.
>
> </details>

---

[İçindekiler](../Course_notes.md) · [← 8. Model Değerlendirme: Hata Metrikleri ve Eğitim-Test Ayrımı](08_model_degerlendirme_hata_metrikleri_ve_egitim_test_ayrimi.md) · [10. Yapay Zeka ile Zaman Serisi Analizine Giriş →](10_yapay_zeka_ile_zaman_serisi_analizine_giris.md)
