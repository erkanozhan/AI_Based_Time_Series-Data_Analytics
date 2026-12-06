[İçindekiler](../Course_notes.md) · [← 13. Derin Öğrenme ile Tahmin: LSTM, GRU ve 1D-CNN](13_derin_ogrenme_ile_tahmin_lstm_gru_ve_1d_cnn.md) · [15. Anomali Tespiti ve Optuna ile Hiperparametre Optimizasyonu →](15_anomali_tespiti_ve_optuna.md)

## 14. TimeSeriesSplit: Zaman Serisinde Çapraz Doğrulama

Bölüm 8'de modeli eğitim ve test olarak ikiye ayırıp hata metrikleriyle değerlendirdik. Bölüm 13'te modelleri aynı 60 aylık tek adımlı test düzeninde karşılaştırdık. Her iki durumda da sonuç **tek bir** test dönemine dayanıyordu. O dönem bir model için "şanslı", öteki için "şanssız" olabilir: Test dönemine denk gelen bir kriz, bir tatil kayması ya da olağandışı bir yıl sıralamayı tek başına değiştirebilir.

Makine öğrenmesinde bu sorunun standart çözümü **çapraz doğrulamadır (cross-validation)**: Veri birkaç kez farklı biçimlerde bölünür, model her bölmede yeniden eğitilir ve performans bölmelerin ortalaması olarak raporlanır. Ancak alışılmış çapraz doğrulama zaman serisinde doğrudan kullanılamaz. Bu bölümde nedenini ve doğru yöntemi, `TimeSeriesSplit`'i ele alıyoruz. Bölümün sonunda aynı fold'ları iki konu için daha kullanacağız: farklı modellerin tahminlerini birleştirmek (14.6) ve makine öğrenmesi modellerinde tahmin aralığı kurmak (14.7).

**Önce sonucu görelim.** Aynı modeli, aynı veriyi ve aynı metriği kullanıp yalnızca **bölme biçimini** değiştirelim. Depo kök dizininde bir Python oturumu açın (VS Code, Jupyter ya da Colab):

```python
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score

seri = pd.read_csv("data/AirPassengers.csv")["Passengers"]
X = pd.DataFrame({f"lag_{l}": seri.shift(l) for l in range(1, 13)}).dropna()   # 12 gecikme
y = seri.loc[X.index]
model = RandomForestRegressor(random_state=0)
for ad, cv in [("Rastgele KFold ", KFold(n_splits=5, shuffle=True, random_state=0)),
               ("TimeSeriesSplit", TimeSeriesSplit(n_splits=5, test_size=12))]:
    mae = -cross_val_score(model, X, y, cv=cv, scoring="neg_mean_absolute_error")
    print(f"{ad}  fold MAE'leri {mae.round(1)}  ortalama {mae.mean():.2f}")
```

```text
Rastgele KFold   fold MAE'leri [14.4 14.1 15.3 15.3 16. ]  ortalama 15.02
TimeSeriesSplit  fold MAE'leri [21.  29.9 45.4 30.2 26.3]  ortalama 30.57
```

Model aynıdır, ama iki satır iki farklı model anlatıyor gibidir. Rastgele bölme hatayı yarı yarıya küçük gösterir ve beş fold'un hepsinde 14–16 arasında, birbirine çok yakın sonuçlar verir. `TimeSeriesSplit` ise 1956'dan 1960'a her yılı ayrı ayrı test eder: Hata yıldan yıla 21 ile 45 arasında değişir. Bölümün yol haritası:

1. **Rastgele bölme neden iyimserdir?** (14.1)
2. **Eğitim penceresi büyümeli mi, kaymalı mı?** (14.2) ve **`TimeSeriesSplit` nasıl ayarlanır?** (14.3)
3. **Ölçekleme gibi ön işlemler fold'a nasıl sızar?** (14.4)
4. **İki model aynı fold'larda nasıl karşılaştırılır?** (14.5), tahminleri birleştirmek (14.6) ve aralık tahmini (14.7)

Bölüm, bütün bunları tek bir karşılaştırma tablosunda birleştiren bir laboratuvarla (14.8) biter.

### 14.1. Neden Rastgele K-Fold Zaman Serisinde Yanlıştır?

**Tanım (K-fold çapraz doğrulama):** Veri $K$ eşit parçaya (fold) bölünür. Her turda bir parça doğrulama, kalan $K-1$ parça eğitim için kullanılır. $K$ turun hatalarının ortalaması modelin performans kestirimidir. Genellikle bölmeden önce veri **rastgele karıştırılır** (`shuffle=True`). Dikkat: `cross_val_score(..., cv=5)` gibi bir **tamsayı** verildiğinde scikit-learn regresyonda karıştırmasız `KFold` kullanır; bu bölme de zaman serisinde geleceği eğitime sızdırır (Uygulama 14.4b).

Burada $K$ yalnızca parça (fold) sayısını gösteren bir harftir. Örneğin 100 gözlem ve $K = 5$ için her parça 20 gözlemdir. 1. turda 1. parça doğrulamaya ayrılır ve model kalan $5 - 1 = 4$ parçayla (80 gözlem) eğitilir; 2. turda 2. parça doğrulamaya ayrılır ve böyle devam eder. 5 tur sonunda her gözlem tam bir kez doğrulamada yer almış olur. Turların hataları 10, 12, 9, 11 ve 13 çıktıysa performans kestirimi $(10 + 12 + 9 + 11 + 13) / 5 = 55 / 5 = 11$ olur.

Bu yöntem, gözlemlerin birbirinden bağımsız olduğu tablo verilerinde (ör. farklı hastalar, farklı müşteriler) sorunsuz çalışır. Zaman serisinde ise iki temel sorun doğurur:

1. **Gelecekten sızıntı (look-ahead leakage):** Karıştırılmış bir fold'da model, örneğin 1958 ve 1960 verileriyle eğitilip 1955'i "tahmin eder". Bu gerçek hayatta asla mümkün değildir; 2010 verisiyle 2008'i tahmin etmek istemeyiz. Model, geleceğe ait trend düzeyini zaten öğrendiği için doğrulama hatası yapay olarak düşük çıkar.
2. **Otokorelasyon nedeniyle komşu sızıntısı:** Zaman serisinde ardışık gözlemler birbirine çok benzer (Bölüm 6'daki ACF). 8.1.1'deki Mart örneğinde olduğu gibi model, doğrulamadaki bir ayı eğitimdeki komşularından neredeyse "okuyarak" tahmin eder. Gecikmeli özellikler (`lag_1`, `lag_2`, …) kullanıldığında sorun daha da belirginleşir: Bir satırın hedefi, başka bir satırın girdisidir.

**Günlük hayattan bir örnek:** Rastgele K-fold, bir futbol yorumcusunu sezonun ortasındaki maçları tahmin etmeye çağırıp ona sezon sonu puan tablosunu da vermeye benzer. Kim şampiyon oldu, kim küme düştü bildiği için tahminleri harika görünür; ama gerçek bir sezon başında bu tablo elinde olmayacaktır. Benzetmenin sınırı: Puan tablosu yalnızca 1. sorunu (gelecekten sızıntı) anlatır; 2. sorundaki sızıntı, tahmin edilen maçın hemen öncesi ve sonrasındaki komşu maçlardan (otokorelasyon) gelir.

> **Uygulama 14.1a · Rastgele K-fold'da "gelecekten gelen" ayları sayın** (Python, ~3 dk)
>
> 12 aylık bir dizide rastgele K-fold ile `TimeSeriesSplit`'in fold'larını yan yana yazdırın ve her fold'un eğitim kümesinde, doğrulamanın ilk ayından **sonra** gelen kaç ay olduğunu sayın.
>
> ```python
> import numpy as np
> from sklearn.model_selection import KFold, TimeSeriesSplit
>
> X = np.arange(12).reshape(-1, 1)            # 12 ay: 0, 1, ..., 11
> for ad, cv in [("KFold", KFold(n_splits=4, shuffle=True, random_state=0)),
>                ("TSS  ", TimeSeriesSplit(n_splits=4))]:
>     for k, (tr, te) in enumerate(cv.split(X), 1):
>         gelecek = (tr > te.min()).sum()     # doğrulamanın ilk ayından SONRA gelen eğitim ayları
>         print(f"{ad} {k}: doğrulama {te}  eğitimde gelecekten {gelecek} ay")
> ```
>
> `KFold(..., shuffle=True, random_state=0)` veriyi karıştırıp 4 parçaya böler; `random_state` herkesin aynı karışımı görmesini sağlar. `(tr > te.min())` her eğitim ayı için "doğrulamanın ilk ayından sonra mı?" sorusuna `True`/`False` cevabı verir; `.sum()` `True`'ları sayar.
>
> **Ne göreceksiniz:**
>
> ```text
> KFold 1: doğrulama [ 4  6 11]  eğitimde gelecekten 5 ay
> KFold 2: doğrulama [ 2  8 10]  eğitimde gelecekten 7 ay
> KFold 3: doğrulama [1 7 9]  eğitimde gelecekten 8 ay
> KFold 4: doğrulama [0 3 5]  eğitimde gelecekten 9 ay
> TSS   1: doğrulama [4 5]  eğitimde gelecekten 0 ay
> TSS   2: doğrulama [6 7]  eğitimde gelecekten 0 ay
> TSS   3: doğrulama [8 9]  eğitimde gelecekten 0 ay
> TSS   4: doğrulama [10 11]  eğitimde gelecekten 0 ay
> ```
>
> Rastgele K-fold'da doğrulama ayları zamana dağılır ve her fold'un eğitiminde 5–9 "gelecek" ay vardır (örneğin 4. fold'da doğrulamanın ilk ayı olan 0. ay, eğitimdeki 9 gelecek ay, yani 3 ve 5 dışındaki 1–11. aylar görülerek tahmin edilir). `TimeSeriesSplit`'te bu sayı her zaman 0'dır.
>
> **Şimdi siz:** `shuffle=True, random_state=0` kısmını silin (`KFold(n_splits=4)`). Karıştırma olmayınca sorun çözülür mü? Önce tahmin edin.
>
> <details><summary>Cevap</summary>
>
> Çözülmez. Doğrulama blokları artık bitişiktir (`[0 1 2]`, `[3 4 5]`, …), ama eğitimde gelecekten sırasıyla 9, 6, 3 ve 0 ay vardır. Yalnızca son fold zamana saygılıdır; ilk fold'da model 3–11. aylarla eğitilip 0–2. ayları "tahmin eder".
>
> </details>

İleriye dönük kullanımda kronolojik değerlendirme, her başlangıçta eldeki bilgiyle çalışmayı taklit eder. Rastgele K-fold bu örnekte farklı bir görev ölçer ve iyimser sonuç verebilir. Hataları ilişkisiz olan salt otoregresif modeller için K-fold yönteminin geçerli olabildiği özel koşullar vardır. [Bergmeir, Hyndman ve Koo, 2018](https://doi.org/10.1016/j.csda.2017.11.003)

Doğru değerlendirme **gerçek tahmin koşulunu taklit etmelidir**. Tahminin yapıldığı ana $t$ diyelim (ör. Aralık 1955'in sonu). Model, $t$ anına kadar olan veriyle eğitilir ve yalnızca $t$'den **sonraki** gözlemler üzerinde test edilir. Bu işlem farklı $t$ noktaları için tekrarlanır. Literatürde bu yaklaşıma **kayan başlangıç noktası (rolling origin)** ya da **ileriye doğru yürüyen doğrulama (walk-forward validation)** denir. Başlangıç noktası 14.2'deki iki pencere türünde de kayar; "kayan pencere" adı ise yalnızca eğitim uzunluğunun sabit tutulmasını anlatır.

![Rastgele K-Fold ve TimeSeriesSplit fold diyagramı](../images/ch14_tss_foldlar.svg)

*Şekil 14.1 — (a) Rastgele K-fold'da doğrulama gözlemleri (turuncu) zamana dağılır ve her fold'un eğitim kümesinde doğrulamadan sonraki gözlemler bulunur. (b) TimeSeriesSplit'te doğrulama her zaman eğitimden sonra gelir ve eğitim kümesi genişler. (c) Kayan pencere varyantında eğitim uzunluğu sabittir; `gap` eğitim ile doğrulama arasına tampon koyar.*

> **Uygulama 14.1b · İyimserliği sayıyla görün** (Python, ~4 dk)
>
> Aynı model ve aynı özelliklerle (12 gecikme) AirPassengers'ta rastgele K-fold ile `TimeSeriesSplit`'in verdiği hatayı karşılaştırın. Kodu depo kök dizininden çalıştırın (Colab'da dosya yolu yerine depo bağlantısını kullanın: `https://raw.githubusercontent.com/erkanozhan/AI_Based_Time_Series-Data_Analytics/main/data/AirPassengers.csv`).
>
> ```python
> import numpy as np, pandas as pd
> from sklearn.ensemble import RandomForestRegressor
> from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score
>
> s = pd.read_csv("data/AirPassengers.csv")["Passengers"]
> X = pd.DataFrame({f"lag_{l}": s.shift(l) for l in range(1, 13)}).dropna()  # 12 gecikme
> y = s.loc[X.index]                                                          # 132 satır
> model = RandomForestRegressor(n_estimators=200, random_state=0)
> for ad, cv in [("Rastgele KFold ", KFold(n_splits=5, shuffle=True, random_state=0)),
>                ("TimeSeriesSplit", TimeSeriesSplit(n_splits=5))]:
>     rmse = -cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error")
>     print(f"{ad} ortalama RMSE: {rmse.mean():6.2f}   fold'lar: {np.round(rmse, 1)}")
> ```
>
> `RandomForestRegressor` 200 karar ağacının tahminlerinin ortalamasını alan bir ağaç modelidir (Bölüm 11'deki XGBoost'un akrabası). `cross_val_score` her fold'da modeli sıfırdan eğitip doğrulama puanını döndürür. scikit-learn "büyük puan iyidir" kuralıyla çalıştığı için RMSE'yi eksi işaretli verir; baştaki `-` bunu düzeltir. `{... for l in range(1, 13)}` 12 sütunu (`lag_1` … `lag_12`) tek satırda üretir.
>
> **Ne göreceksiniz:**
>
> ```text
> Rastgele KFold  ortalama RMSE:  19.65   fold'lar: [18.4 22.3 18.8 18.6 20.2]
> TimeSeriesSplit ortalama RMSE:  41.15   fold'lar: [33.7 26.  46.2 47.5 52.2]
> ```
>
> Aynı model, rastgele K-fold'a göre yaklaşık iki kat daha iyi görünüyor. Bu "başarı" gerçek değildir: Karıştırılmış fold'larda model, doğrulama yılının hem öncesini hem sonrasını görür ve trendin düzeyini önceden bilir. Gerçek kullanıma çok daha yakın tahmin `TimeSeriesSplit`'in 41 civarındaki değeridir (burada varsayılan doğrulama uzunluğu `132 // 6 = 22` aydır ve ilk fold yalnızca 22 ayla eğitilir; bkz. 14.3).
>
> **Şimdi siz:** Rastgele K-fold'u karıştırmasız hâle getirin (`KFold(n_splits=5)`). Ortalama RMSE iki sonucun arasında mı kalır? Hangi fold'lar kötüleşir?
>
> <details><summary>Cevap</summary>
>
> Ortalama 32.01 çıkar, fold'lar `[40.8 20.6 26.3 24.1 48.2]`. İlk fold (Ocak 1950–Mart 1952, yalnızca sonraki yıllarla eğitilmiş) ve son fold (Kasım 1958–Aralık 1960, ağaçların eğitimde görmediği rekor düzeyler) kötüleşir; aradaki fold'lar ise iki yanındaki komşu yıllardan "okuyarak" iyimser kalır. Karıştırmamak tek başına yetmez; doğrulama her zaman eğitimden sonra gelmelidir.
>
> </details>

### 14.2. Genişleyen Pencere ve Kayan Pencere Doğrulaması

Zamana saygılı çapraz doğrulamanın iki temel biçimi vardır. Günlük hayattan bir benzetmeyle: **Genişleyen pencere**, her yeni tahminde doğduğunuz günden bu yana tuttuğunuz bütün günlükleri yeniden okumaktır; okunacak sayfa sayısı her seferinde artar. **Kayan pencere** ise yalnızca son altı ayın günlüklerini okumaktır; yeni bir ay eklendiğinde en eski ay rafa kaldırılır ve okunan miktar hep aynı kalır. (Bölüm 10.1.1'deki model girdi penceresiyle karıştırmayın: Burada pencere, eğitim verisinin uzunluğudur.)

Bunu kesin olarak yazmak için birkaç harf kullanacağız. $n$ gözlemli bir seride $K$ fold olsun. $k$. fold'da eğitim $t_k$ anında biter (tahmin başlangıç noktası) ve doğrulama kümesi hemen ardından gelen $h$ gözlemden oluşur. Kayan pencerenin sabit eğitim uzunluğunu $m$ ile göstereceğiz.

**Tanım 1 (Genişleyen pencere, expanding window):** $k$. fold'da eğitim kümesi serinin başından $t_k$'ye kadar olan tüm gözlemlerdir. Başlangıç noktaları ileri kaydıkça eğitim her fold'da uzar.

**Tanım 2 (Kayan pencere, sliding / rolling window):** Eğitim kümesi yalnızca $t_k$ anında biten son $m$ gözlemdir. Pencerenin iki ucu da ileri kayar, uzunluğu hep $m$ kalır.

Her iki tanımda doğrulama aynıdır: $t_k$'den sonraki $h$ gözlem.

<details><summary>Matematiğini merak edenler için: iki pencerenin küme gösterimi</summary>

**Tanım 1 (Genişleyen pencere, expanding window):** $k$. fold'da eğitim kümesi serinin başından $t_k$'ye kadar olan tüm gözlemlerdir:

```math
\text{Eğitim}_k = \underbrace{\lbrace 1, \dots, t_k \rbrace}_{\substack{\text{serinin başından}\\t_k\text{ anına kadar}}}, \quad \text{Doğrulama}_k = \underbrace{\lbrace t_k + 1, \dots, t_k + h \rbrace}_{\substack{t_k\text{ anından sonraki}\\h\text{ gözlem}}}, \quad \overbrace{t_1 < t_2 < \dots < t_K}^{\substack{\text{başlangıç noktaları}\\\text{ileri kayar}}}
```

**Ne anlatıyor?** $k$. fold'da eğitim kümesi serinin ilk gözleminden $t_k$ anına kadar uzanır, doğrulama kümesi ise hemen ardından gelen $h$ gözlemdir. Başlangıç noktaları ileri kaydıkça eğitim her fold'da uzar ve doğrulama hep eğitimden sonra gelir.

**Tanım 2 (Kayan pencere, sliding / rolling window):** Eğitim kümesi sabit uzunlukta, $m$ gözlemdir ve fold'lar ilerledikçe pencere ileri kayar:

```math
\text{Eğitim}_k = \underbrace{\lbrace \overbrace{t_k - m + 1}^{\text{pencerenin başı}}, \dots, t_k \rbrace}_{\substack{\text{yalnızca son }m\text{ gözlem}\\\text{(pencere ileri kayar)}}}, \quad \text{Doğrulama}_k = \underbrace{\lbrace t_k + 1, \dots, t_k + h \rbrace}_{\text{Tanım 1 ile aynı}}
```

**Ne anlatıyor?** Eğitim kümesi yalnızca $t_k$ anında biten son $m$ gözlemden oluşur; doğrulama kümesi Tanım 1'deki gibidir. Pencerenin iki ucu da $t_k$ ile birlikte ileri kayar; uzunluğu hep $t_k - (t_k - m + 1) + 1 = m$ gözlemdir.

Küme parantezi $`\lbrace \dots \rbrace`$ içine yazılan gözlem sıra numaralarının kümesidir; $`\lbrace 1, \dots, 12 \rbrace`$ "1'den 12'ye kadar bütün gözlemler" diye okunur. Diğer simgeler:

- $`k`$ *(küçük k)*: fold'un sıra numarası (1., 2., …)
- $`K`$ *(büyük K)*: toplam fold sayısı
- $`t_k`$ *(t k)*: $`k`$. fold'da eğitimin bittiği an (tahmin başlangıç noktası); alt indis $`k`$ bu anın hangi fold'a ait olduğunu söyler
- $`t_1 < t_2 < \dots < t_K`$: her fold'un başlangıç noktası bir öncekinden daha ileridedir
- $`h`$: doğrulama kümesinin uzunluğu (her doğrulama kümesi $`h`$ aylık bir dönemi kapsar; tahminlerin tek adımlı mı özyinelemeli mi yapıldığı ayrıca belirtilmelidir, bkz. Uygulama 14.5b)
- $`m`$: kayan penceredeki sabit eğitim uzunluğu
- "Eğitim" ve "Doğrulama" yanındaki alt indis $`k`$: o kümelerin $`k`$. fold'a ait olduğu

</details>

**Sayısal örnek:** $n = 24$ gözlem, $K = 5$ fold ve $h = 4$ olsun. Fold'ların başlangıç noktaları $t_1 = 4$, $t_2 = 8$, $t_3 = 12$, $t_4 = 16$, $t_5 = 20$ olur. 3. fold'a bakalım ($t_3 = 12$):

- Genişleyen pencere: Eğitim $\lbrace 1, \dots, 12 \rbrace$ (12 gözlem), doğrulama $\lbrace 13, \dots, 16 \rbrace$, çünkü $t_3 + 1 = 13$ ve $t_3 + h = 12 + 4 = 16$.
- Kayan pencere, $m = 4$: Eğitim $\lbrace 12 - 4 + 1, \dots, 12 \rbrace = \lbrace 9, \dots, 12 \rbrace$ (4 gözlem), doğrulama yine $\lbrace 13, \dots, 16 \rbrace$.

Beşinci fold'da ($t_5 = 20$) genişleyen pencerenin eğitimi 20 gözleme çıkar, kayan pencereninki ise $\lbrace 17, \dots, 20 \rbrace$ olur ve yine 4 gözlemdir. Pencere boyu olarak $m = 4$'ün seçilmesi tesadüf değildir: İlk fold'un eğitimi $t_1 = 4$'te bittiği için seride o ana kadar yalnızca 4 gözlem vardır. $m$ bundan büyük seçilseydi (ör. $m = 6$), ilk fold'da $\lbrace 4 - 6 + 1, \dots, 4 \rbrace = \lbrace -1, \dots, 4 \rbrace$ gibi var olmayan gözlemler istenirdi; pencere ilk fold'larda dolmaz ve o fold'lar diğerlerinden daha az veriyle eğitilirdi. Bu yüzden kayan pencerede $m \le t_1$ olmalıdır; ya pencere daraltılır ya da daha uzun bir seri kullanılır. Genişleyen pencerenin bu beş fold'unu 14.3'teki kod çıktısının ilk bölümünde aynen göreceksiniz; tek fark, Python saymaya 0'dan başladığı için orada her sıra numarasının bir eksik yazılmasıdır (1–12 yerine 0–11, 13–16 yerine 12–15).

| Özellik | Genişleyen pencere | Kayan pencere |
| --- | --- | --- |
| Eğitim uzunluğu | Her fold'da büyür | Sabit ($`m`$) |
| Eski veriler | Hep kullanılır | Pencereden çıkınca unutulur |
| Uygun olduğu durum | Serinin yapısı zamanla fazla değişmiyorsa, veri azsa | Yapısal değişim (rejim değişikliği) varsa, eski veri yanıltıcıysa |
| Fold'lar arası karşılaştırma | İlk fold'lar az veriyle eğitildiği için daha kötü görünebilir | Her fold aynı miktarda veri gördüğü için daha dengeli |
| `TimeSeriesSplit` ayarı | Varsayılan | `max_train_size=m` |

> **Uygulama 14.2a · Genişleyen ve kayan pencereyi tanımdan üretin** (Python, ~3 dk)
>
> Tanım 1 ve Tanım 2'yi (1'den sayan numaralarla) birkaç satırla uygulayın: $n = 20$, $K = 4$, $h = 3$, $m = 5$.
>
> ```python
> n, K, h, m = 20, 4, 3, 5          # gözlem, fold, doğrulama uzunluğu, kayan pencere boyu
> for k in range(1, K + 1):
>     t = n - (K - k + 1) * h       # t_k: bu fold'da eğitimin bittiği gözlem (1'den sayarak)
>     print(f"Fold {k}: genişleyen eğitim 1-{t:2d} ({t:2d} gözlem) | "
>           f"kayan eğitim {t - m + 1:2d}-{t:2d} ({m} gözlem) | doğrulama {t + 1:2d}-{t + h:2d}")
> ```
>
> $t_k$ formülü `TimeSeriesSplit`'in yaptığı gibi fold'ları sondan geriye yerleştirir: son doğrulama serinin son gözlemiyle biter.
>
> **Ne göreceksiniz:**
>
> ```text
> Fold 1: genişleyen eğitim 1- 8 ( 8 gözlem) | kayan eğitim  4- 8 (5 gözlem) | doğrulama  9-11
> Fold 2: genişleyen eğitim 1-11 (11 gözlem) | kayan eğitim  7-11 (5 gözlem) | doğrulama 12-14
> Fold 3: genişleyen eğitim 1-14 (14 gözlem) | kayan eğitim 10-14 (5 gözlem) | doğrulama 15-17
> Fold 4: genişleyen eğitim 1-17 (17 gözlem) | kayan eğitim 13-17 (5 gözlem) | doğrulama 18-20
> ```
>
> Genişleyen pencerede eğitim her fold'da $h = 3$ gözlem büyür; kayan pencerede hep 5 gözlemdir ve ileri kayar. Doğrulama her iki yöntemde de aynıdır.
>
> **Şimdi siz:** (1) İlk satırı metindeki örneğe çevirin: `n, K, h, m = 24, 5, 4, 4`. 3. ve 5. fold'u metinle karşılaştırın. (2) Sonra pencereyi büyütün: `m = 6`. 1. fold'da ne olur? Önce tahmin edin.
>
> <details><summary>Cevap</summary>
>
> (1) Üçüncü fold: genişleyen 1–12, kayan 9–12, doğrulama 13–16; beşinci fold: kayan 17–20, doğrulama 21–24. Metinle aynı. 1. fold'da iki pencere çakışır (ikisi de 1–4), çünkü $m = t_1 = 4$'tür. (2) 1. fold `kayan eğitim -1- 4` yazar: $t_1 = 4$ iken 6 gözlemlik pencere için yeterli geçmiş yoktur, formül var olmayan −1. ve 0. gözlemleri ister (metindeki $m \le t_1$ kuralı). Gerçekte kütüphane elde ne varsa onu kullanır: `TimeSeriesSplit(n_splits=5, test_size=4, max_train_size=6)` 1. fold'da yalnızca `[0 1 2 3]` (4 gözlem) verir, sonraki fold'larda 6'ya çıkar. Yani bu fold diğerlerinden daha az veriyle eğitilir ve hatası diğerleriyle tam karşılaştırılamaz.
>
> </details>

**Açıklama:** Her iki yöntemde de doğrulama kümesi **daima** eğitim kümesinden sonra gelir. Aradaki fark, eski bilginin ne kadar süre "hafızada" tutulduğudur. AirPassengers gibi kısa ve düzenli bir seride genişleyen pencere doğal tercihtir. Pazarlama politikası değişmiş bir satış serisinde ya da kriz öncesi ve sonrası davranışı farklı olan finansal bir seride kayan pencere daha gerçekçi olabilir.

> **Uygulama 14.2b · Rejim değişikliğinde kayan pencere: Nil Nehri** (R, ~4 dk)
>
> Nil'in yıllık akışı (1871–1970) 1898 civarında belirgin biçimde düşer (eski Asvan barajının yapımına bu yıl başlanmıştır). "Tahmin = penceredeki değerlerin ortalaması" modelini genişleyen ve kayan pencereyle yürütün. `forecast` paketindeki `tsCV()` bu ileriye doğru yürüyen doğrulamayı tek satırda yapar: her yıl modeli o yıla kadarki veriyle kurar ve bir sonraki yılın hatasını kaydeder; `window` verilirse yalnızca son `window` gözlemi kullanır.
>
> ```r
> library(forecast)
> # meanf: tahmin = eğitim penceresindeki değerlerin ortalaması
> e_gen <- tsCV(Nile, meanf, h = 1)                # genişleyen pencere: tüm geçmiş
> e_kay <- tsCV(Nile, meanf, h = 1, window = 15)   # kayan pencere: yalnızca son 15 yıl
> ortak <- !is.na(e_gen) & !is.na(e_kay)           # ikisinin de hata ürettiği yıllar
> rmse <- function(e) sqrt(mean(e^2))
> round(c(genisleyen = rmse(e_gen[ortak]), kayan = rmse(e_kay[ortak])), 1)
> sum(ortak)
> ```
>
> Kayan pencere ilk yıllarda hata üretemez (`NA`), çünkü elinde henüz 15 yıl yoktur; adil olsun diye iki yöntemi yalnızca ortak yıllarda karşılaştırıyoruz. `!is.na(...)` "boş değil mi?" sorusunun cevabıdır, `&` iki koşulun birlikte sağlanmasını ister.
>
> **Ne göreceksiniz:**
>
> ```text
> genisleyen      kayan 
>      175.8      149.2 
> [1] 85
> ```
>
> 85 ortak yılda kayan pencerenin hatası belirgin biçimde küçüktür. Genişleyen pencerenin ortalaması 1898 öncesinin yüksek akışlarını (ortalama yaklaşık 1098) yıllarca taşır; oysa sonraki dönemin ortalaması yaklaşık 850'dir. Kayan pencere eski rejimi 15 yıl sonra "unutur".
>
> **Şimdi siz:** `window = 5` ve `window = 30` deneyin (her seferinde `e_kay` ve `ortak` satırlarını yeniden çalıştırın). Kayan pencere her iki durumda da kazanır mı? Hangi pencere boyu en iyisi?
>
> <details><summary>Cevap</summary>
>
> `window = 5`: genişleyen 174.5, kayan 153.2 (95 ortak yıl). `window = 30`: genişleyen 178.4, kayan 154.5 (70 ortak yıl). Kayan pencere hepsinde kazanır. Kayan pencerenin kendi hataları (153.2, 149.2, 154.5) birbirine yakındır; 15 yıl en düşüğünü verdi, ama her pencerenin ortak yılları farklı olduğu için bu kesin bir sıralama değildir. Genel kural: çok kısa pencere gürültüye fazla tepki verir, çok uzun pencere eski rejimi daha uzun taşır.
>
> </details>

### 14.3. `TimeSeriesSplit` Parametreleri

> **Kod dosyası:** [`Codes/python/ch14_timeseriessplit.py`](../Codes/python/ch14_timeseriessplit.py) · [Notebook](../Codes/notebooks/ch14_timeseriessplit.ipynb) · [![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch14_timeseriessplit.ipynb)
>
> Bu bölümdeki kodların tamamı bu dosyada. Bilgisayarınızda çalıştırmak için depo kök dizininde `python Codes/python/ch14_timeseriessplit.py` komutunu kullanın ya da dosyayı VS Code'da açıp hücre hücre çalıştırın. Kurulum yapmadan denemek için Colab bağlantısını kullanabilirsiniz.

scikit-learn'deki `TimeSeriesSplit` sınıfı, yukarıdaki iki yöntemi dört parametreyle uygular:

| Parametre | Varsayılan | Anlamı |
| --- | --- | --- |
| `n_splits` | 5 | Fold sayısı $`K`$ |
| `test_size` | `n // (n_splits + 1)` | Her doğrulama kümesinin uzunluğu $`h`$. Aylık veride 12 seçmek, her fold'u tam bir yılla test etmek demektir. |
| `gap` | 0 | Eğitimin sonu ile doğrulamanın başı arasında atlanan gözlem sayısı |
| `max_train_size` | `None` | Verilirse eğitim kümesi en fazla bu kadar son gözlemden oluşur (kayan pencere, $`m`$) |

Tablodaki `//` işareti Python'da **tam sayı bölmesidir**: Bölümün yalnızca tam kısmı alınır, küsurat atılır. 24 gözlem ve 5 fold için varsayılan doğrulama uzunluğu $24 / 6 = 4$; 131 gözlem için (14.5'teki XGBoost özellik tablosu) $131 / 6 = 21.83…$ olduğundan `131 // 6 = 21` olur. `None` "değer verilmedi" anlamına gelir; `max_train_size=None` eğitim uzunluğuna sınır konmadığını, yani genişleyen pencereyi gösterir.

Kısacası seri $K + 1$ eşit parçaya bölünür. İlk parça (bölmeden artan gözlemlerle birlikte) yalnızca eğitimde kalır; kalan $K$ parçanın her biri sırayla bir fold'un doğrulama kümesi olur.

`TimeSeriesSplit` fold'ları serinin **sonundan geriye doğru** yerleştirir. Doğrulama kümelerinin toplamı $K \cdot h$ gözlemdir ve son doğrulama kümesi serinin son gözlemiyle biter. Bu yüzden ilk doğrulama kümesi $n - K \cdot h$ numaralı gözlemden başlar (Python'un 0'dan sayan numaralandırmasıyla). Her fold'da eğitimin son gözlemi ile doğrulamanın ilk gözlemi arasında `gap` kadar gözlem atlanır.

**`gap` nasıl seçilir?** Parametre eğitim ve doğrulama indeksleri arasından satır çıkarır. Bölme birimi satırdır. Aynı `test_size` değerinin her fold'da aynı süreye karşılık gelmesi için düzenli aralıklarla örnekleme gerekir.

| Örnek | Tahmin anı | Son erişilebilir hedef geçmişi | Hedef |
| --- | --- | --- | --- |
| Üç adım ileri, yayın gecikmesi yok | Aralık sonu | Aralık | Mart |
| Üç adım ileri, iki aylık yayın gecikmesi | Aralık sonu | Ekim | Mart |

Satırlar hedef tarihine göre etiketlenmişse ve Aralık tahmin başlangıcına kadar sonuçları bilinen eğitim örnekleri kullanılabiliyorsa, ilk örnekte Ocak ve Şubat hedeflerini dışarıda bırakmak `gap=2` ile ifade edilebilir. İkinci örnekte son erişilebilir eğitim etiketi Ekim'dir. Bir satırın özellikleri ayrıca kendi tahmin anındaki bilgiyle oluşturulmalıdır. Hazır gecikme sütunları, sabit başlangıçlı bir deneyde Ocak ve Şubat gerçekleşmelerini kullanıyorsa bölücünün `gap` ayarı bu girdileri değiştirmez.

Aşağıdaki kısa kod, 24 gözlemlik bir dizide üç farklı ayarın fold'larını yazdırır. Şekil 14.1'deki (b) ve (c) panelleri tam olarak bu çıktılardan çizilmiştir.

```python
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
```

Çıktı:

```text
Genişleyen pencere (varsayılan):
  Fold 1: eğitim  0- 3 ( 4 gözlem)  doğrulama  4- 7
  Fold 2: eğitim  0- 7 ( 8 gözlem)  doğrulama  8-11
  Fold 3: eğitim  0-11 (12 gözlem)  doğrulama 12-15
  Fold 4: eğitim  0-15 (16 gözlem)  doğrulama 16-19
  Fold 5: eğitim  0-19 (20 gözlem)  doğrulama 20-23
Genişleyen pencere + gap=2:
  Fold 1: eğitim  0- 9 (10 gözlem)  doğrulama 12-15
  Fold 2: eğitim  0-13 (14 gözlem)  doğrulama 16-19
  Fold 3: eğitim  0-17 (18 gözlem)  doğrulama 20-23
Kayan pencere (max_train_size=6) + gap=2:
  Fold 1: eğitim  0- 5 ( 6 gözlem)  doğrulama  8-11
  Fold 2: eğitim  4- 9 ( 6 gözlem)  doğrulama 12-15
  Fold 3: eğitim  8-13 ( 6 gözlem)  doğrulama 16-19
  Fold 4: eğitim 12-17 ( 6 gözlem)  doğrulama 20-23
```

Kod üç adımdan oluşur. `np.arange(24)` 0'dan 23'e kadar 24 tam sayı üretir; `reshape(-1, 1)` bunları tek sütunlu bir tabloya çevirir (her satır bir "gözlem", değeri de kendi sıra numarası olduğu için çıktıyı okumak kolaydır). `show_folds` fonksiyonu kendisine verilen ayarlı `TimeSeriesSplit` nesnesinin `split(X)` metodunu çağırır. `split`, her fold için iki dizi verir: eğitim satırlarının sıra numaraları (`tr`) ve doğrulama satırlarının sıra numaraları (`te`). Verinin kendisini değil, yalnızca hangi satırların hangi kümeye gideceğini söyler. `enumerate(..., 1)` fold'ları 1'den başlayarak numaralandırır. `tr.min()` ve `tr.max()` eğitim kümesinin ilk ve son sıra numarasını, `len(tr)` eleman sayısını verir. f-string içindeki `:>2` sayıyı iki karakterlik alana sağa yaslı yazar; tek basamaklı sayıların önüne boşluk gelmesinin nedeni budur.

**Çıktının yorumu:** Varsayılan ayarda `test_size = 24 // 6 = 4` olur ve fold'lar serinin **sonundan geriye doğru** yerleştirilir: son fold daima serinin son gözlemleriyle biter. İkinci ayarda 3 fold × 4 gözlem = 12 gözlem doğrulamaya gider; ilk doğrulama kümesi $24 - 3 \cdot 4 = 12$ numaralı gözlemde başlar. `gap=2` ile eğitimin son iki gözlemi atlanır: 1. fold'da doğrulama 12'de başladığı için 10 ve 11 numaralı gözlemler kullanılmaz ve eğitim 9'da biter. Üçüncü ayarda ilk doğrulama $24 - 4 \cdot 4 = 8$'de başlar; araya yine iki gözlem (6 ve 7) girer ve eğitim 5'te biter. `max_train_size=6` ile eğitim kümesi her fold'da en son 6 gözlemle sınırlanır ve ileri kayar: 2. fold'da eğitim 9'da bittiği için $9 - 6 + 1 = 4$'ten başlar.

> **Not —** `TimeSeriesSplit` veriyi **sıralı** kabul eder; karıştırmaz ve tarihlere bakmaz. Bu yüzden veri çerçevesinin tarihe göre sıralı olduğundan ve (panel verilerde) her satırın tek bir zaman noktasına karşılık geldiğinden emin olun.

> **Uygulama 14.3 · İndeksleri önce tahmin edin, sonra yazdırın** (Python, ~4 dk)
>
> 15 gözlemlik bir dizide `n_splits=3, test_size=3, gap=1` ayarının fold'larını **çalıştırmadan önce** kâğıda yazın (ipucu: ilk doğrulama $15 - 3 \cdot 3 = 6$'da başlar), sonra kontrol edin.
>
> ```python
> import numpy as np
> from sklearn.model_selection import TimeSeriesSplit
>
> X = np.arange(15).reshape(-1, 1)              # 15 gözlem: 0, 1, ..., 14
> tss = TimeSeriesSplit(n_splits=3, test_size=3, gap=1)
> for k, (tr, te) in enumerate(tss.split(X), 1):
>     print(f"Fold {k}: eğitim {tr}  doğrulama {te}")
> ```
>
> **Ne göreceksiniz:**
>
> ```text
> Fold 1: eğitim [0 1 2 3 4]  doğrulama [6 7 8]
> Fold 2: eğitim [0 1 2 3 4 5 6 7]  doğrulama [ 9 10 11]
> Fold 3: eğitim [ 0  1  2  3  4  5  6  7  8  9 10]  doğrulama [12 13 14]
> ```
>
> `gap=1` yüzünden her fold'da doğrulamadan hemen önceki gözlem (5, 8, 11) hiçbir kümeye girmez.
>
> **Şimdi siz:** Her birinin sonucunu önce tahmin edin: (1) aynı ayara `max_train_size=4` ekleyin; (2) yalnızca `TimeSeriesSplit(n_splits=4)` yazın (varsayılan `test_size` kaç olur?); (3) `TimeSeriesSplit(n_splits=5, test_size=3)` yazın.
>
> <details><summary>Cevap</summary>
>
> (1) Eğitim kümeleri son 4 gözlemle sınırlanır: `[1 2 3 4]`, `[4 5 6 7]`, `[7 8 9 10]`; doğrulamalar aynı kalır. (2) `test_size = 15 // 5 = 3`: eğitim `[0 1 2]` → doğrulama `[3 4 5]`, …, son fold eğitim 0–11 → doğrulama `[12 13 14]` (4 fold). (3) Hata: `ValueError: Too many splits=5 for number of samples=15 with test_size=3 and gap=0.` Beş doğrulama kümesi $5 \cdot 3 = 15$ gözlemin tamamını kaplar; eğitime hiçbir şey kalmaz.
>
> </details>

### 14.4. Her Fold'da Ön İşleme Yalnızca Eğitim Verisiyle Fit Edilmeli

Zamana saygılı bölmek tek başına yetmez. Veriyi dönüştüren **her** adım (ölçekleme, eksik değer doldurma, özellik seçimi, PCA gibi boyut indirgeme yöntemleri vb.) yalnızca o fold'un eğitim kümesinden öğrenilmelidir. Aksi hâlde sızıntı bölme yoluyla değil, ön işleme yoluyla gerçekleşir.

**Açıklama:** 10.1.4'te (ve 13.1.1'de) gördüğümüz ölçekleme sızıntısı her fold'da yeniden ortaya çıkabilir. `MinMaxScaler` döngüden önce **tüm seriyle** fit edilirse, aşağıdaki kodun 1. fold'unda (eğitim 1949–1955) eğitimin en büyük değeri olan 364, 1'e değil $(364 - 104) / (622 - 104) = 260 / 518 \approx 0.50$'ye gider ve model "ölçeğin geri kalanı ileride dolacak" bilgisini dolaylı olarak almış olur. Doğru sıra şudur:

1. Fold'u böl: `train_idx`, `val_idx`.
2. Ölçekleyiciyi **yalnızca** `train_idx` ile `fit` et.
3. Aynı ölçekleyiciyle hem eğitim hem doğrulama verisini `transform` et.
4. Modeli eğit, doğrulamada tahmin yap, tahmini `inverse_transform` ile orijinal ölçeğe döndür ve hatayı hesapla.

Aşağıdaki kod bu kalıbı Bölüm 13.3'teki GRU modeliyle uygular. Her fold'da doğrulama kümesi tam bir yıldır (`test_size=12`).

```python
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

df = pd.read_csv('data/AirPassengers.csv', parse_dates=['Month'], index_col='Month')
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
```

Kodun Bölüm 13'teki koddan farklı olan kısımları döngünün içindedir: Her fold'da yeni bir ölçekleyici yalnızca eğitim aylarıyla fit edilir, yeni bir model sıfırdan kurulur ve hata orijinal ölçekte hesaplanır. Ayrıca burada `batch_size=8` kullanılır (13.3'te 1); bu, her fold'daki eğitimi hızlandırır.

<details><summary>Kodu satır satır okuyalım</summary>

1. `read_csv` satırı Uygulama 11.1.1'deki gibidir; `rename`, bazı kopyalardaki `#Passengers` adını `Passengers` yapar.
2. `TimeSeriesSplit(n_splits=5, test_size=12)` 144 aylık seride son $5 \cdot 12 = 60$ ayı beş yıllık doğrulama dilimine ayırır; ilk doğrulama dilimi $144 - 60 = 84$ numaralı gözlemde, yani Ocak 1956'da başlar. `tscv.split(values)` her turda `train_idx` (eğitim aylarının sıra numaraları) ve `val_idx` (doğrulama aylarının sıra numaraları) verir.
3. Her turda **yeni** bir `MinMaxScaler` oluşturulur ve yalnızca `values[train_idx]` ile fit edilir. Dönüşüm tüm seriye uygulanır; bu bir sızıntı değildir, çünkü kullanılan en küçük ve en büyük değerler yalnızca eğitim aylarından öğrenilmiştir.
4. Pencereler bütün seriden bir kez kurulur; sonra her pencerenin hedefinin hangi aya düştüğüne bakılarak ayrılır. `target_idx = np.arange(12, 144)` her pencerenin hedef ayının sıra numarasıdır (1. pencerenin hedefi 12 numaralı ay, yani Ocak 1950, …). `target_idx <= train_idx[-1]` her pencere için "hedefi eğitimin son ayında ya da öncesinde mi?" sorusunu sorar ve `True`/`False` değerlerinden oluşan bir **maske** üretir. `train_idx[-1]` eğitimin son ayının numarasıdır (`[-1]` "sondan birinci eleman"). `np.isin(target_idx, val_idx)` ise "hedefi doğrulama aylarından biri mi?" sorusunun maskesidir. `X_all[tr_mask]` yalnızca maskesi `True` olan satırları seçer.
5. Her fold'da model **sıfırdan** kurulur. Önceki fold'un ağırlıklarıyla devam etmek, o fold'un doğrulama yılını görmüş bir modelle başlamak, yani sızıntı olurdu.
6. Tahminler ve gerçek değerler `inverse_transform` ile yolcu sayısına çevrilir, RMSE hesaplanır ve `fold_rmse` listesine eklenir. `{df.index[train_idx[0]]:%Y-%m}` biçimi bir tarihi "yıl-ay" olarak yazar.
7. Son satır beş RMSE'nin **ortalamasını** (`np.mean`) ve **standart sapmasını** (`np.std`, Bölüm 2.2) yazdırır.

</details>

Bizim çalıştırmamızda çıktı şöyle oldu (GRU'nun rastgele başlangıcı yüzünden sizin sayılarınız birkaç birim farklı olabilir; tarih aralıkları ise hep aynıdır):

```text
Fold 1: eğitim 1949-01 - 1955-12, doğrulama 1956-01 - 1956-12, RMSE = 31.67
Fold 2: eğitim 1949-01 - 1956-12, doğrulama 1957-01 - 1957-12, RMSE = 25.72
Fold 3: eğitim 1949-01 - 1957-12, doğrulama 1958-01 - 1958-12, RMSE = 33.82
Fold 4: eğitim 1949-01 - 1958-12, doğrulama 1959-01 - 1959-12, RMSE = 40.78
Fold 5: eğitim 1949-01 - 1959-12, doğrulama 1960-01 - 1960-12, RMSE = 28.84

GRU çapraz doğrulama RMSE: 32.17 ± 5.09
```

Ortalama $(31.67 + 25.72 + 33.82 + 40.78 + 28.84) / 5 = 160.83 / 5 \approx 32.17$'dir. ± işaretinin ("artı eksi") sağındaki 5.09 standart sapmadır ve fold hatalarının ortalamanın çevresinde tipik olarak 5 birim kadar dağıldığını söyler. Bu bir güven ya da tahmin aralığı değildir; yalnızca fold hatalarının dağılımını özetler.

Rapor kalıbı şudur: **çapraz doğrulama RMSE'si = $K$ fold'un RMSE'lerinin ortalaması ± fold hatalarının standart sapması.** Ortalama tipik performansı, standart sapma ise bu performansın dönemden döneme ne kadar değiştiğini gösterir. `np.std` burada farkların karelerini fold sayısına ($K$'ye) böler ($K - 1$'e değil).

**Çıktının yorumu:** Beş fold, 1956'dan 1960'a kadar her yılı ayrı ayrı test eder ve eğitim kümesi her fold'da bir yıl büyür (genişleyen pencere). Fold'ların RMSE değerleri birbirinden belirgin biçimde farklıdır: En kolay yıl (1957) ile en zor yıl (1959) arasında 15 birimden fazla fark vardır. Yolcu sayısı ve mevsimsel dalgalanmalar yıllar içinde büyüdüğü için son yıllarda hata büyüme eğilimindedir, ama bu artış düzenli değildir; bir yılın kolay ya da zor olması o yılın kendine özgü hareketlerine de bağlıdır. Bu nedenle performansı tek bir sayı olarak değil, **ortalama ± standart sapma** olarak raporlamak gerekir. Standart sapmanın büyük olması, modelin dönemden döneme kararsız olduğunu gösterir. İki modeli karşılaştırırken asıl kontrol, her fold'daki farka (model A − model B) bakmaktır: Farkların hepsi ya da çoğu aynı işaretteyse üstünlük inandırıcıdır, işaretler karışıksa değildir. Ortalamalar arasındaki farkın bu standart sapmadan küçük olması ise yalnızca kaba bir uyarı işaretidir, çünkü standart sapma iki modelin ortak yaşadığı "kolay yıl, zor yıl" farklarını da içerir: Her yıl 5 birim geride kalan bir model, standart sapma 10 olsa bile açıkça daha kötüdür. Yalnızca 1956'yı test etseydik (Fold 1) bu modelin hatasını 31.67 sanacaktık; yalnızca 1959'u test etseydik 40.78. Hangisinin "doğru" olduğunu tek bir dönemle bilemeyiz.

**Günlük hayattan bir örnek:** Bir basketbolcuyu tek maçtaki sayısıyla değil, sezon ortalaması ve skorunun maçtan maça ne kadar dalgalandığıyla değerlendiririz. Ortalama 30 sayı atan oyuncu bir maçta 15, ötekinde 45 atıyorsa tek maça bakarak "en iyisi" demek yanıltır. Fold'ların RMSE'leri de o modelin maç maç skorlarıdır.

> **Not —** Aynı ilke hiperparametre seçimi (Uygulama 14.5c) ve erken durdurma için de geçerlidir. Erken durdurmada izlenen doğrulama kümesi, hatası raporlanan fold'un kendisiyse sonuç yine iyimser olur: Model tam da o dönemde en iyi göründüğü noktada durdurulmuş olur. Doğrusu, erken durdurma için fold'un **eğitim** kısmının sonundan ayrı bir iç doğrulama dilimi ayırmaktır; 14.5'teki GRU bunu uygular. Ağaç tabanlı modellerde ölçekleme gerekmez, ancak gecikme ve hareketli ortalama gibi özelliklerin yalnızca geçmiş değerlerden (`shift(1)` ile) üretildiğinden emin olmak gerekir. scikit-learn'de ön işlemeyi `Pipeline` içine koymak, `fit` işleminin her fold'da otomatik olarak yalnızca eğitim verisiyle yapılmasını garanti eder.

> **Uygulama 14.4 · Ölçekleyici fold içinde mi, dışında mı?** (Python, ~4 dk)
>
> Ölçekleyiciyi bir kez döngüden önce tüm seriyle (yanlış), bir kez de her fold'da yalnızca eğitimle (doğru) fit edin; eğitim ve doğrulama kümelerinin ölçeklenmiş en büyük değerlerine bakın.
>
> ```python
> import pandas as pd
> from sklearn.model_selection import TimeSeriesSplit
> from sklearn.preprocessing import MinMaxScaler
>
> v = pd.read_csv("data/AirPassengers.csv")["Passengers"].values.astype(float).reshape(-1, 1)
> disarida = MinMaxScaler().fit(v)               # YANLIŞ: döngüden önce, tüm seriyle
> for k, (tr, va) in enumerate(TimeSeriesSplit(n_splits=5, test_size=12).split(v), 1):
>     icerde = MinMaxScaler().fit(v[tr])         # DOĞRU: yalnızca bu fold'un eğitimiyle
>     print(f"Fold {k}: eğitim maks  içeride {icerde.transform(v[tr]).max():.2f}  "
>           f"dışarıda {disarida.transform(v[tr]).max():.2f}  |  doğrulama maks  "
>           f"içeride {icerde.transform(v[va]).max():.2f}  dışarıda {disarida.transform(v[va]).max():.2f}")
> ```
>
> **Ne göreceksiniz:**
>
> ```text
> Fold 1: eğitim maks  içeride 1.00  dışarıda 0.50  |  doğrulama maks  içeride 1.19  dışarıda 0.60
> Fold 2: eğitim maks  içeride 1.00  dışarıda 0.60  |  doğrulama maks  içeride 1.17  dışarıda 0.70
> Fold 3: eğitim maks  içeride 1.00  dışarıda 0.70  |  doğrulama maks  içeride 1.10  dışarıda 0.77
> Fold 4: eğitim maks  içeride 1.00  dışarıda 0.77  |  doğrulama maks  içeride 1.13  dışarıda 0.88
> Fold 5: eğitim maks  içeride 1.00  dışarıda 0.88  |  doğrulama maks  içeride 1.14  dışarıda 1.00
> ```
>
> Doğru ölçeklemede eğitim hep 1.00'de biter ve doğrulama yılı 1'in üzerine taşar (1.10–1.19): Model gerçek hayattaki gibi "yeni rekor" görür. Yanlış ölçeklemede 1. fold'un eğitimi 0.50'de kalır; doğrulama bile 0.60'ı geçmez. Model "ölçeğin yarısı boş, seri büyüyecek" bilgisini fold'u görmeden almış olur. Metindeki $260 / 518 \approx 0.50$ hesabının aynısı.
>
> **Şimdi siz:** "Dışarıda" sütununda hiçbir değer 1'i geçmiyor. Neden? Bu, gelecek hakkında modelin bilmemesi gereken hangi bilgiyi verir?
>
> <details><summary>Cevap</summary>
>
> Dışarıdaki ölçekleyici serinin tamamındaki en büyük değeri (Temmuz 1960, 622) 1'e eşitlemiştir; hiçbir gözlem bundan büyük olamaz. Yani her fold, serinin ileride ulaşacağı en yüksek düzeyi önceden "biliyor": 1. fold'da 0.50 ile 1 arasında kalan boş aralık, model 1956'yı tahmin ederken yolcu sayısının 1960'a kadar eğitimdeki rekorun yaklaşık 1.7 katına (364'ten 622'ye) çıkacağının ipucudur. Fold 5'te iki sütunun doğrulama maksimumu farklıdır (1.14 ve 1.00), çünkü içerideki ölçekleyici 1960'ı görmemiştir.
>
> </details>

> **Uygulama 14.4b · Ölçekleyiciyi bir `Pipeline` içinde fold'a bırakın** (Python, ~3 dk)
>
> Ölçekleyici ile modeli `make_pipeline` ile tek bir nesnede birleştirince, `cross_val_score` ölçekleyiciyi her fold'da yalnızca o fold'un eğitim kısmıyla fit eder.
>
> ```python
> import numpy as np, pandas as pd
> from sklearn.pipeline import make_pipeline
> from sklearn.preprocessing import MinMaxScaler
> from sklearn.linear_model import Ridge
> from sklearn.model_selection import TimeSeriesSplit, cross_val_score, cross_validate
> s = pd.read_csv("data/AirPassengers.csv")["Passengers"]
> X = pd.DataFrame({f"lag_{l}": s.shift(l) for l in range(1, 13)}).dropna()   # 12 gecikme
> y = s.loc[X.index]
> model = make_pipeline(MinMaxScaler(), Ridge(alpha=1.0))
> for ad, cv in [("cv=5           ", 5), ("TimeSeriesSplit", TimeSeriesSplit(n_splits=5, test_size=12))]:
>     rmse = -cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error")
>     print(f"{ad} ortalama RMSE: {rmse.mean():6.2f}   fold'lar: {np.round(rmse, 1)}")
> sonuc = cross_validate(model, X, y, cv=TimeSeriesSplit(n_splits=5, test_size=12), return_estimator=True)
> for k, est in enumerate(sonuc["estimator"], 1):
>     print(f"Fold {k}: ölçekleyicinin gördüğü en büyük lag_1 = {est.named_steps['minmaxscaler'].data_max_[0]:.0f}")
> ```
>
> **Ne göreceksiniz:**
>
> ```text
> cv=5            ortalama RMSE:  20.28   fold'lar: [10.6 17.1 19.9 25.4 28.4]
> TimeSeriesSplit ortalama RMSE:  24.98   fold'lar: [18.5 21.2 31.5 26.9 26.8]
> Fold 1: ölçekleyicinin gördüğü en büyük lag_1 = 364
> Fold 2: ölçekleyicinin gördüğü en büyük lag_1 = 413
> Fold 3: ölçekleyicinin gördüğü en büyük lag_1 = 467
> Fold 4: ölçekleyicinin gördüğü en büyük lag_1 = 505
> Fold 5: ölçekleyicinin gördüğü en büyük lag_1 = 559
> ```
>
> Ölçekleyicinin her fold'da gördüğü en büyük değer, yalnızca o fold'un eğitim dönemindeki rekordur; doğrulama yılının değerleri ölçeklemeye karışmaz. İlk satır ayrıca önemli bir tuzağı gösterir: `cv=5` gibi bir **tamsayı** verildiğinde scikit-learn regresyonda karıştırmasız `KFold` kullanır. Bu bölmede de son fold dışında modelin eğitim kümesi doğrulama döneminden sonraki ayları içerir. İki ortalama (20.28 ve 24.98) ise doğrudan karşılaştırılamaz, çünkü farklı dönemleri ölçer: `cv=5` hatanın mutlak olarak küçük olduğu 1950–1955'i de kapsar (ilk fold 15.6), `TimeSeriesSplit` ise yalnızca 1956–1960'ı. Zaman serisinde `cv` parametresine her zaman `TimeSeriesSplit(...)` nesnesi verilmelidir.

### 14.5. Uygulama: GRU ve XGBoost'u Aynı Fold'larda Karşılaştırmak

Bu bölümün mesajı, bir modeli tek bir dönemle değerlendirmenin yanıltabileceğidir. Aynı mesaj iki modeli **karşılaştırırken** de geçerlidir. Bu uygulamada Bölüm 13.3'teki GRU, Bölüm 11'deki XGBoost ve referans olarak mevsimsel naive (Bölüm 8), 14.4'teki beş fold'un **aynısında** değerlendirilir: 1956'dan 1960'a kadar her yıl ayrı bir doğrulama dilimidir. Fold'ların aynı olması şarttır, çünkü farklı yıllarda ölçülen hatalar birbiriyle karşılaştırılamaz (bkz. Bölüm 13'ün sonundaki test dönemleri tablosu).

Programın tamamı (yaklaşık 310 satır) kod dosyasındadır; aşağıda kilit satırlar yer alıyor. Dosya ayrıca her fold'un MAE ve MAPE değerlerini hesaplar, fold başına RMSE'yi ve 1956–1960 tahminlerini çizer.

```python
inner_scaler = MinMaxScaler().fit(values[train_idx[:-inner_val]])
inner_X, inner_y = create_dataset(inner_scaler.transform(values[train_idx]), look_back)
inner_X = inner_X.reshape(-1, look_back, 1)
history = model.fit(inner_X[:-inner_val], inner_y[:-inner_val],
                    validation_data=(inner_X[-inner_val:], inner_y[-inner_val:]),
                    epochs=200, batch_size=8, callbacks=[early_stop], verbose=0)
best_epoch = int(np.argmin(history.history['val_loss'])) + 1
```

Her dış fold'da GRU önce ölçekleyiciyi iç eğitim diliminde uydurur ve son 12 eğitim ayıyla epoch sayısını seçer. Ardından yeni bir ölçekleyici ve yeni bir GRU, dış eğitim diliminin bütünüyle seçilen epoch sayısı kadar eğitilir. Bu GRU, 14.4'teki modele ek olarak `GRU(50)` ile `Dense(1)` arasında bir `Dropout(0.2)` katmanı içerir. XGBoost 21 özellik kullanır: 12 gecikme, 3, 6 ve 12 aylık hareketli ortalamalar, 3 ve 12 aylık hareketli standart sapmalar, yıllık fark, ay, çeyrek ve yıl. Bu özellikler 13 aylık geçmiş gerektirdiği için özellik tablosu Şubat 1950'de başlar ve 131 satırdır. XGBoost'un ayarları 500 ağaç (`n_estimators=500`), `learning_rate=0.05` ve `max_depth=4`'tür. Mevsimsel naive, bir yıl önceki gerçekleşmeyi kopyalar. GRU ve XGBoost dış doğrulamada aynı aylara bir adım ileri tahmin üretir; mevsimsel naive'in tahmini fold başında yapılsa da aynıdır.

[Tam kod](../Codes/python/ch14_timeseriessplit.py) ve [notebook](../Codes/notebooks/ch14_timeseriessplit.ipynb) fold başına epoch sayısını, RMSE'yi, GRU ile XGBoost arasındaki eşleşmiş farkı ve referans hatasını yazdırır. Fold ortalamasının yanında bu farkların işaretini ve büyüklüğünü inceleyin. Genişleyen eğitim dilimleri örtüştüğünden, fold standart sapması tek başına farkın güven aralığı olarak yorumlanamaz. Ayrıca Bölüm 13 bu yılları kullandığı için burada görülen sonuçlar ders içi yöntem karşılaştırmasıdır. Son performans iddiası için model ve ayarlar dondurulduktan sonra ayrı bir test dönemi gerekir.

Notebook Colab'da (TensorFlow 2.21, XGBoost 3.4.1) çalıştırıldığında şu özet tabloları yazdırır. GRU'nun ağırlıkları rastgele başladığı ve eğitim donanıma göre küçük farklar gösterdiği için GRU sütunu başka bir ortamda birkaç birim değişebilir; XGBoost ve mevsimsel naive sütunları değişmez.

```text
FOLD BAŞINA RMSE
model    GRU  XGBoost  Mevsimsel naive  GRU - XGBoost
yıl
1956   34.71    22.06            45.18          12.65
1957   34.20    27.87            41.47           6.34
1958   25.82    28.65            17.01          -2.83
1959   35.73    52.16            49.25         -16.43
1960   37.13    35.62            50.71           1.51

Model                       RMSE             MAE             MAPE
GRU                33.52 ± 3.98    26.92 ± 2.77    6.71% ± 0.65%
XGBoost            33.27 ± 10.38   27.08 ± 11.42   6.50% ± 2.48%
Mevsimsel naive    40.73 ± 12.29   38.43 ± 13.21   9.68% ± 3.48%
GRU, XGBoost'tan 2 fold'da daha iyi, 3 fold'da daha kötü; fark ortalaması 0.25
GRU fold'larındaki en iyi epoch'lar: [59, 71, 193, 195, 99]
```

Ortalamalara bakan biri iki modeli eşit sayar (RMSE 33.52 ve 33.27). Fold fold farklar ise farklı bir hikâye anlatır. Farkın işareti yıldan yıla değişir: GRU 1956'da 12.65 birim kötü, 1959'da 16.43 birim iyidir. Yani bu beş yıla bakarak iki modelden biri ötekinden iyidir denemez. GRU'nun hatası yıldan yıla daha az dalgalanır (standart sapma 3.98'e karşı 10.38). İki model de 1958'de, hiçbir şey öğrenmeyen mevsimsel naive'e yenilir (25.82 ve 28.65'e karşı 17.01). İç doğrulamanın seçtiği epoch sayısı da folddan folda 59 ile 195 arasında değişir. Tek bir sabit epoch sayısı her yıl için doğru olmazdı.

> **Uygulama 14.5 · Fold fold XGBoost'a karşı mevsimsel naive** (Python, ~5 dk)
>
> 14.5'teki 21 özellik yerine yalnızca 12 gecikmeyle kurulan sade bir XGBoost'u her fold'da mevsimsel naive ile ("bu ay = geçen yılın aynı ayı") karşılaştırın. Doğrulama dilimleri tam birer yıldır (`test_size=12`).
>
> ```python
> import numpy as np, pandas as pd, xgboost as xgb
> from sklearn.model_selection import TimeSeriesSplit
>
> s = pd.read_csv("data/AirPassengers.csv")["Passengers"]
> X = pd.DataFrame({f"lag_{l}": s.shift(l) for l in range(1, 13)}).dropna()  # 12 gecikme
> y = s.loc[X.index]                                                          # 132 satır
> r_xgb, r_sn = [], []
> for k, (tr, va) in enumerate(TimeSeriesSplit(n_splits=5, test_size=12).split(X), 1):
>     m = xgb.XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)
>     m.fit(X.iloc[tr], y.iloc[tr])
>     r_xgb.append(np.sqrt(np.mean((y.iloc[va] - m.predict(X.iloc[va])) ** 2)))
>     r_sn.append(np.sqrt(np.mean((y.iloc[va] - X["lag_12"].iloc[va]) ** 2)))  # mevsimsel naive
>     print(f"Fold {k} ({1955 + k}): XGBoost {r_xgb[-1]:6.2f}   mevsimsel naive {r_sn[-1]:6.2f}")
> print(f"Ortalama ± std: XGBoost {np.mean(r_xgb):.2f} ± {np.std(r_xgb):.2f}   "
>       f"mevsimsel naive {np.mean(r_sn):.2f} ± {np.std(r_sn):.2f}")
> ```
>
> Mevsimsel naive için model gerekmez: tahmin zaten `lag_12` sütunudur. `r_xgb[-1]` listeye son eklenen değerdir.
>
> **Ne göreceksiniz:**
>
> ```text
> Fold 1 (1956): XGBoost  21.69   mevsimsel naive  45.18
> Fold 2 (1957): XGBoost  32.35   mevsimsel naive  41.47
> Fold 3 (1958): XGBoost  30.63   mevsimsel naive  17.01
> Fold 4 (1959): XGBoost  55.26   mevsimsel naive  49.25
> Fold 5 (1960): XGBoost  40.28   mevsimsel naive  50.71
> Ortalama ± std: XGBoost 36.04 ± 11.28   mevsimsel naive 40.73 ± 12.29
> ```
>
> XGBoost beş yılın üçünde kazanır, ama 1958 ve 1959'da hiçbir şey öğrenmeyen referansa yenilir. Fold fold farklara bakınca (14.4'teki asıl ölçüt) beş farkın üçü XGBoost lehine, ikisi aleyhinedir; 3'e 2'lik bir bölünme açık bir üstünlük göstermez. Ortalamalar arasındaki fark (yaklaşık 4.7) da fold'ların standart sapmasından (11–12) küçüktür: Bu veriyle "XGBoost referanstan kesin olarak iyidir" demek için yeterli kanıt yoktur.
>
> **Şimdi siz:** `max_depth=3` yerine `max_depth=6` deneyin. Ortalama değişir mi? Naive'i hâlâ hangi yıllarda yenemiyor?
>
> <details><summary>Cevap</summary>
>
> `XGBoost 33.80 ± 9.56` (fold'lar 24.49, 29.58, 28.25, 51.69, 34.99); naive satırları değişmez. Ortalama biraz iyileşti, ama 1958 (28.25'e karşı 17.01) ve 1959 (51.69'a karşı 49.25) yine naive'in yılı. Fark (yaklaşık 6.9) hâlâ standart sapmalar düzeyinde; tek bir ayarı değiştirmek tabloyu kökten değiştirmedi. Dikkat: `max_depth=6`'yı bu beş fold'a bakarak seçersek 33.80 artık dürüst bir hata kestirimi değildir, çünkü ayar raporlanan doğrulama yıllarıyla seçilmiş olur (14.4'teki Not; doğru düzen Uygulama 14.5c'de).
>
> </details>

> **Uygulama 14.5b · Aynı fold'larda tek adımlı ve özyinelemeli tahmin** (Python, ~5 dk)
>
> 14.5'teki GRU ve XGBoost karşılaştırmaları **tek adımlıdır**: Doğrulama yılının her ayı tahmin edilirken gecikme sütunlarında o yılın gerçekleşen değerleri bulunur (10.1.3). Mevsimsel naive ise yalnızca fold başında bilinen geçen yılın değerlerini kullanır, yani gerçek bir 12 aylık tahmindir. Gerçek bir 12 aylık tahminde model kendi tahminlerini girdi olarak kullanmak zorundadır. Uygulama 14.5'teki sade XGBoost ile iki düzeni aynı fold'larda karşılaştıralım:
>
> ```python
> import numpy as np, pandas as pd, xgboost as xgb
> from sklearn.model_selection import TimeSeriesSplit
> s = pd.read_csv("data/AirPassengers.csv")["Passengers"]
> X = pd.DataFrame({f"lag_{l}": s.shift(l) for l in range(1, 13)}).dropna()
> y = s.loc[X.index]
> r_tek, r_oz = [], []
> for k, (tr, va) in enumerate(TimeSeriesSplit(n_splits=5, test_size=12).split(X), 1):
>     m = xgb.XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)
>     m.fit(X.iloc[tr], y.iloc[tr])
>     tek = m.predict(X.iloc[va])                       # tek adımlı: gecikmeler gerçek değerler
>     gecmis = list(y.iloc[tr].values[-12:])            # özyinelemeli: eğitimin son 12 ayı
>     oz = []
>     for _ in range(len(va)):
>         girdi = pd.DataFrame([gecmis[::-1][:12]], columns=X.columns)   # lag_1 = en son değer
>         tahmin = float(m.predict(girdi)[0])
>         oz.append(tahmin)
>         gecmis.append(tahmin)                         # tahmin, sonraki ayın girdisi olur
>     gercek = y.iloc[va].values
>     r_tek.append(np.sqrt(np.mean((gercek - tek) ** 2)))
>     r_oz.append(np.sqrt(np.mean((gercek - np.array(oz)) ** 2)))
>     print(f"Fold {k} ({1955 + k}): tek adımlı {r_tek[-1]:6.2f}   özyinelemeli {r_oz[-1]:6.2f}")
> print(f"Ortalama: tek adımlı {np.mean(r_tek):.2f}   özyinelemeli {np.mean(r_oz):.2f}")
> ```
>
> **Ne göreceksiniz:**
>
> ```text
> Fold 1 (1956): tek adımlı  21.69   özyinelemeli  22.20
> Fold 2 (1957): tek adımlı  32.35   özyinelemeli  33.74
> Fold 3 (1958): tek adımlı  30.63   özyinelemeli  31.07
> Fold 4 (1959): tek adımlı  55.26   özyinelemeli  44.85
> Fold 5 (1960): tek adımlı  40.28   özyinelemeli  39.17
> Ortalama: tek adımlı 36.04   özyinelemeli 34.21
> ```
>
> Dört fold'da iki düzen birbirine yakın sonuç verir. 1959'da ise tek adımlı tahmin belirgin biçimde kötüdür: Model, eğitim aralığının üstündeki gerçek Temmuz değerini (548) girdi olarak alınca Ağustos'u yaklaşık 443 tahmin eder (gerçek değer 559); özyinelemeli tahmin aynı ay için yaklaşık 499 verir. Değerlendirme düzeni sonucu değiştirebilir; özyinelemeli tahmin her zaman daha kötü değildir. Bu yüzden bir karşılaştırmada hangi düzenin kullanıldığı açıkça belirtilmelidir.

> **Uygulama 14.5c · Hiperparametreyi zamana saygılı seçin: `GridSearchCV`** (Python, ~5 dk)
>
> 14.5'teki kutuda `max_depth`'i raporlanan fold'lara bakarak değiştirdik; böyle seçilen bir ayarın hatası iyimserdir. Doğru düzende ayar yalnızca 1950–1959 ile seçilir, 1960 ise seçime hiç karışmayan **dış test** olarak bir kez ölçülür.
>
> ```python
> import numpy as np, pandas as pd, xgboost as xgb
> from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
> s = pd.read_csv("data/AirPassengers.csv")["Passengers"]
> X = pd.DataFrame({f"lag_{l}": s.shift(l) for l in range(1, 13)}).dropna()   # 12 gecikme
> y = s.loc[X.index]
> X_gel, y_gel = X.iloc[:-12], y.iloc[:-12]      # 1950-1959: ayar seçimi
> X_test, y_test = X.iloc[-12:], y.iloc[-12:]    # 1960: hiç dokunulmayan dış test
> arama = GridSearchCV(
>     xgb.XGBRegressor(learning_rate=0.05, random_state=42),
>     param_grid={"max_depth": [2, 3, 4, 6], "n_estimators": [100, 300]},
>     cv=TimeSeriesSplit(n_splits=4, test_size=12),               # iç doğrulama: 1956-1959
>     scoring="neg_root_mean_squared_error")
> arama.fit(X_gel, y_gel)
> print("En iyi ayar:", arama.best_params_)
> print(f"Seçimdeki RMSE (best_score_): {-arama.best_score_:.2f}")
> tahmin = arama.predict(X_test)                    # en iyi ayar, 1950-1959'un tamamıyla yeniden eğitildi
> print(f"1960 dış test RMSE: {np.sqrt(np.mean((y_test - tahmin) ** 2)):.2f}")
> print(f"1960 mevsimsel naive RMSE: {np.sqrt(np.mean((y_test - X_test['lag_12']) ** 2)):.2f}")
> ```
>
> `GridSearchCV` 4 × 2 = 8 ayar bileşiminin her birini dört iç fold'da (1956, 1957, 1958 ve 1959) dener, fold RMSE'lerinin ortalaması en küçük olanı seçer ve bu ayarla modeli 1950–1959'un tamamında yeniden eğitir (`refit=True` varsayılandır). `cv` parametresine tamsayı değil `TimeSeriesSplit` nesnesi verilmesi şarttır (Uygulama 14.4b). Ölçekleme gereken bir modelde ölçekleyici `make_pipeline` ile modele bağlanırsa her iç fold'da yalnızca o fold'un eğitimiyle fit edilir.
>
> **Ne göreceksiniz:**
>
> ```text
> En iyi ayar: {'max_depth': 6, 'n_estimators': 300}
> Seçimdeki RMSE (best_score_): 33.50
> 1960 dış test RMSE: 34.99
> 1960 mevsimsel naive RMSE: 50.71
> ```
>
> `best_score_` raporlanacak hata değildir: Aynı dört yıl hem sekiz adaydan birini seçmek hem de onu puanlamak için kullanıldı ve seçilen, sekiz puanın en küçüğüdür. Bu, sekiz zar atıp en yüksek geleni "zar ortalaması" diye yazmaya benzer. Dürüst sayı, seçime hiç karışmamış 1960'ın 34.99'udur. Tek bir test yılı ise yine tek bir dönemdir (14.1). Hem ayar seçimini hem de birden çok test dönemini isteyen durumda **iç içe çapraz doğrulama (nested cross-validation)** kullanılır: Dış döngü fold'ları hatayı ölçer, her dış fold'un içinde ise yalnızca o fold'un eğitim kısmında ayrı bir `TimeSeriesSplit` ile ayar seçilir. Böylece hiçbir dış doğrulama yılı ayar seçimine girmez.
>
> **Şimdi siz:** Yukarıdaki `arama` nesnesini dış döngüye verin: `cross_val_score(arama, X, y, cv=TimeSeriesSplit(n_splits=5, test_size=12), scoring="neg_root_mean_squared_error")` (`cross_val_score`'u içe aktarmayı ve başına `-` koymayı unutmayın). Her dış fold'da ayar yeniden seçilir. Ortalama, 14.5'teki kutuda `max_depth=6` ile bulduğumuz 33.80'den büyük mü çıkar? Son fold neden 1960 dış testiyle aynıdır?
>
> <details><summary>Cevap</summary>
>
> `33.89 ± 9.71`, fold'lar `[22.9 29.4 30.5 51.7 35. ]`. Bu sayı "ayarı seçme dahil" yöntemin dürüst hatasıdır ve fold'lara bakarak seçilmiş ayarın 33.80'inden biraz büyüktür. Fark küçüktür, çünkü yalnızca sekiz aday denendi ve adayların hataları birbirine yakındır (iç fold ortalamaları 33.50 ile 37.16 arasında). Aday sayısı arttıkça iyimserlik de büyür. Son dış fold 1950–1959 ile ayar seçip 1960'ı ölçer; yukarıdaki işlemin aynısı olduğu için 35.0 (34.99) çıkar.
>
> </details>

### 14.6. Tahminleri Birleştirmek

Aynı başlangıçtaki iki tahminin ortalamasını almak basit ama güçlü bir fikirdir: Birleşimin MAE'si, iki modelin MAE'lerinin ortalamasından **hiçbir zaman büyük olamaz**. Bir model fazla, öteki eksik tahmin ettiğinde hatalar birbirini kısmen götürür ve birleşim ikisinden de iyi olabilir. Her ikisi aynı yönde yanılıyorsa kazanç azdır.

<details><summary>Matematiğini merak edenler için: birleşim neden zarar vermez?</summary>

İki tahminin hataları $e^{(1)}$ ve $e^{(2)}$ ise eşit ağırlıklı birleşimin hatası bu iki hatanın aritmetik ortalamasıdır:

```math
\left|\frac{e^{(1)}+e^{(2)}}{2}\right|\leq\frac{|e^{(1)}|+|e^{(2)}|}{2}.
```

Ters işaretli hatalar birbirini kısmen götürebilir. Eşitsizlik birleşimin MAE'sini bileşen MAE'lerinin ortalamasıyla sınırlar. En iyi tek modelden daha düşük hata elde etmek için bileşenlerin hatalarının birlikte nasıl değiştiğine bakılır.

</details>

**AirPassengers deneyi.** Her fold'un ilk ayından önce 12 aylık tahmin dizisi üretilir. Holt–Winters trend ve mevsim durumunu ileri taşır. XGBoost her yeni ayın gecikme özelliklerini kendi önceki tahminleriyle hesaplar. Mevsimsel naive eğitimdeki son 12 ayı kopyalar. Uygulama aynı bilgi kümesinden üretilen bu tahminlerin basit ortalamasını ve medyanını da raporlar. Ocak tahmininin 14.5'teki tek adımlı tahminle eşleşmesi beklenir. İki düzen Şubat'tan itibaren ayrılır.

| Yıl | XGBoost | Mevsimsel naive | Holt–Winters | XGBoost ve Holt–Winters ortalaması |
| --- | ---: | ---: | ---: | ---: |
| 1956 | 14.38 | 44.25 | 10.00 | 9.97 |
| 1957 | 23.08 | 40.17 | 14.56 | 15.35 |
| 1958 | 28.27 | 12.58 | 15.55 | 21.91 |
| 1959 | 40.80 | 47.33 | 20.22 | 30.19 |
| 1960 | 27.68 | 47.83 | 10.30 | 14.89 |
| Beş yılın ortalaması | 26.84 | 38.43 | 14.13 | 18.46 |

12 adımlı deneyde Holt–Winters ortalamada en düşük MAE'yi elde eder. Birleşim 1956'da çok küçük bir iyileşme sağlar. Her başlangıca ait tüm hataları incelemek bu ortalama farkın hangi aylardan geldiğini gösterir.

**Alıştırma.** Fold başına Holt–Winters, XGBoost ve eşit ağırlıklı birleşimin mutlak hatalarını karşılaştırın. İki hatanın ters işaretli olduğu ayları inceleyin. Ağırlık öğrenilecekse her fold'un ağırlığını önceki fold'ların örneklem dışı tahminlerinden belirleyin ve sonucu sonraki fold'da ölçün.

**Kaynaklar.** [Bates ve Granger, 1969](https://doi.org/10.1057/jors.1969.103) · [M4 yarışması](https://doi.org/10.1016/j.ijforecast.2018.06.001)

### 14.7. Makine Öğrenmesi Modellerinde Tahmin Aralığı

Şimdiye kadarki bütün karşılaştırmalar nokta tahminleri üzerineydi. Oysa karar verici "Bu sayıya ne kadar güvenebilirim?" diye de sorar (Bölüm 16.8). ARIMA (7.6.7), üstel düzeltme (7.8) ve Prophet (Bölüm 9) tahmin aralığını bir istatistiksel modelden türetir: Model hataların dağılımı hakkında bir varsayım yapar (çoğunlukla normal dağılım) ve aralık bu varsayımdan hesaplanır. XGBoost, rastgele orman ya da GRU ise yalnızca tek bir sayı döndürür; 10.3'teki tabloda belirtildiği gibi aralık için ek bir yöntem gerekir. Bu bölümde iki yöntemi, **konformal tahmini** ve **kantil kaybını**, 14.5'teki XGBoost üzerinde uygulayacağız ve sinir ağları için bir seçeneğe kısaca değineceğiz. Kodların tamamı kod dosyasının "14.7" hücrelerindedir.

#### 14.7.1. Bir Aralık Nasıl Değerlendirilir?

**Tanım (ampirik kapsama ve ortalama genişlik):** Test döneminin $N$ ayı için alt sınır $L_t$, üst sınır $U_t$ olsun:

```math
\underbrace{\mathrm{Kapsama}}_{\substack{\text{aralığın içine düşen}\\\text{ayların oranı}}} = \frac{1}{N}\sum_{t=1}^{N} \underbrace{\mathbf{1}\big[L_t \le y_t \le U_t\big]}_{\substack{\text{gerçek değer aralığın}\\\text{içindeyse 1, değilse 0}}}, \qquad \underbrace{\mathrm{Genişlik}}_{\substack{\text{ortalama}\\\text{aralık boyu}}} = \frac{1}{N}\sum_{t=1}^{N} \underbrace{(U_t - L_t)}_{t\text{ ayının aralık boyu}}
```

**Ne anlatıyor?** Kapsama (coverage), gerçek değerin aralığın içine düştüğü ayların oranıdır; genişlik, aralıkların ortalama boyudur. %80'lik bir aralığın kapsaması yaklaşık 0.80, %95'liğinki yaklaşık 0.95 olmalıdır.

Formüldeki $\mathbf{1}[\cdot]$ *(gösterge fonksiyonu, 9.1.3)* köşeli parantezdeki koşul doğruysa 1, değilse 0 verir; yani kapsama, gerçek değerin aralığa düştüğü ayları sayıp $N$'ye böler.

İki ölçüt birlikte okunur. "Yolcu sayısı 0 ile 10 milyon arasında olacak" her zaman doğrudur ama işe yaramaz; çok dar bir aralık ise güven verir ama sık sık yanılır. Uygulama 9.3a'da Prophet'ın %80'lik bandı 1960'ın 12 ayından yalnızca 4'ünü ya da 6'sını kapsamıştı: dar ama gerçeğe uymayan bir aralık. Önce hedef kapsama tutturulur, sonra aynı kapsamayı sağlayanlar arasından daha dar olan seçilir. 12 aylık bir testte kapsama 1/12'lik adımlarla değişir: %80'lik bir aralık için 9 ya da 10 ay (0.75 ya da 0.83) hedefle uyumludur; tek bir yıl kesin bir yargı için azdır.

**Kapsama ve genişliği tek sayıda birleştirmek.** Modelleri karşılaştırırken iki ölçütü tek bir puanda toplamak işe yarar. **Aralık skoru** her aralığa genişliği kadar ceza verir; gerçek değer aralığın dışında kalırsa aşılan mesafe ek ve ağır bir ceza getirir. Küçük skor iyidir. Model bir aralık yerine bütün bir olasılık dağılımı üretiyorsa aynı işi **CRPS** yapar.

<details><summary>Matematiğini merak edenler için: aralık skoru ve CRPS</summary>

**Aralık skoru:** Genişlik her zaman, gözlem dışarıda kalınca da aşılan mesafe cezalandırılır:

```math
\mathrm{IS}_{\alpha}(L,U;y)=U-L+
\frac{2}{\alpha}(L-y)\mathbf{1}[y<L]+
\frac{2}{\alpha}(y-U)\mathbf{1}[y>U].
```

Aynı nominal düzeydeki modellerin aralık skorunu ufuk bazında karşılaştırın. %80'lik bir aralıkta $\alpha = 0.2$ olduğundan dışarıda kalan her birim $2/0.2 = 10$ kat cezalandırılır.

**CRPS:** Tam dağılım $F$ üretildiğinde, tüm eşiklerde tahmin edilen birikimli olasılığı gerçekleşmenin eşik göstergesiyle kıyaslar:

```math
\mathrm{CRPS}(F,y)=\int_{-\infty}^{\infty}(F(z)-\mathbf{1}[y\le z])^2\,dz.
```

</details>

**Alıştırma.** Gerçekleşme 14, nominal düzey %80 ve aralıklar [8, 12] ile [6, 16] olsun. Genişlikleri ve aralık skorlarını hesaplayın. Ardından her model için çok sayıda başlangıçta $h=1$ ve $h=12$ kapsamalarını ve ortalama skorlarını ayrı raporlayın. [Gneiting ve Raftery, 2007](https://doi.org/10.1198/016214506000001437)

#### 14.7.2. Bölünmüş Konformal Tahmin

Fikir basittir: Modelin **görmediği** veride ne kadar yanıldığını ölç ve gelecekte de aşağı yukarı o kadar yanılacağını varsay. **Bölünmüş konformal tahmin (split conformal prediction)** bunu hatalar hakkında hiçbir dağılım varsayımı yapmadan yapar:

1. Veri zamana göre üç parçaya ayrılır: modelin eğitim kısmı, hemen ardından gelen **kalibrasyon** kısmı ve test. Kalibrasyon kümesi eğitim döneminin en yakın geçmişidir; asla rastgele seçilmez.
2. Model eğitim kısmıyla kurulur. Kalibrasyondaki her ay için mutlak hata, yani **uyumsuzluk skoru (nonconformity score)** hesaplanır: $s_i = \lvert y_i - \hat{y}_i \rvert$.
3. Bu skorlardan belirli bir sıradaki değer $q$ seçilir ve her test ayının aralığı $\hat{y}_t \pm q$ olur.

```math
\underbrace{q}_{\substack{\text{aralığın}\\\text{yarı genişliği}}} = \text{sıralı } s_i\text{'lerin } \underbrace{\big\lceil (n_{\text{kal}} + 1)(1 - \alpha) \big\rceil}_{\substack{\text{sıra numarası}\\\text{(yukarı yuvarlanır)}}}\text{'incisi}, \qquad \underbrace{\big[\hat{y}_t - q,\; \hat{y}_t + q\big]}_{\substack{t\text{ ayı için }(1 - \alpha)\\\text{düzeyli aralık}}}
```

**Ne anlatıyor?** $`n_{\text{kal}}`$ kalibrasyon skoru küçükten büyüğe sıralanır ve $`\lceil (n_{\text{kal}} + 1)(1 - \alpha) \rceil`$'inci skor $q$ olarak seçilir; her test tahmininin altına ve üstüne bu kadar eklenir. $`n_{\text{kal}} + 1`$'deki fazladan 1, küçük örneklem için bir düzeltmedir: Yeni test ayının skoru da kalibrasyon skorlarıyla birlikte $`n_{\text{kal}} + 1`$ skorlu bir torbanın üyesi sayılır. Skorlar aşağıda anlatılan "değiştirilebilirlik" koşulunu sağlıyorsa bu kural, kapsamanın ortalamada en az $1 - \alpha$ olmasını garanti eder.

Formülde $\alpha$ *(alfa)* aralığın dışında kalmasına izin verilen orandır ($\alpha = 0.2$, %80'lik aralık demektir). $\lceil \cdot \rceil$ sayıyı bir üstteki tam sayıya yuvarlar ($\lceil 39.2 \rceil = 40$). $`n_{\text{kal}}`$ kalibrasyon skoru sayısıdır; koddaki `n` değişkeni budur, 14.2–14.3'teki seri uzunluğu $n$ ile karıştırılmamalıdır.

**Sayısal örnek:** $`n_{\text{kal}} = 48`$ ve $\alpha = 0.2$ için $(48 + 1) \cdot 0.8 = 39.2$, yukarı yuvarlanınca 40'tır; sıralanmış 48 skorun 40'ıncısı $q$ olur. $\alpha = 0.05$ için $49 \cdot 0.95 = 46.55$, yani 47'nci skor. Kalibrasyon yalnızca 12 aysa $13 \cdot 0.95 = 12.35$ yukarı yuvarlanınca 13 olur ve 12 skorun 13'üncüsü yoktur: Bu kadar az kalibrasyon verisiyle %95'lik aralık kurulamaz (aralık sonsuz genişlikte olur). %95'lik aralık için en az 19 skor gerekir.

**Zaman serisinde değiştirilebilirlik sorunu.** Garantinin tek varsayımı, kalibrasyon skorları ile gelecekteki skorların **değiştirilebilir (exchangeable)** olmasıdır: Hepsi bir torbaya konup karıştırıldığında hangisinin hangi aydan geldiği önemsiz olmalıdır; skorların sırası bir bilgi taşımamalıdır. Zaman serisinde bu varsayım çoğu zaman tam tutmaz. Hatalar otokorelasyonludur (bir ay yüksekse sonraki ay da yüksek olur), seviye büyüdükçe hataların ölçeği büyür ve seri değiştiğinde model yanlı hâle gelebilir. Zamansal bağımlılık altında yaklaşık kapsama iddiası ek varsayımlar veya bu yapıya uygun bir yöntem gerektirir. Ampirik bir yaklaşım olarak kalibrasyon kümesini hep testin **hemen öncesindeki** dönemden seçin, pencere ilerledikçe skorları en son hatalarla yeniden hesaplayın (**kayan kalibrasyon**) ve kapsamayı her yeni dönemde yeniden ölçün.

**Sabit modelle uygulama.** 1949–1955 ile tek bir XGBoost modeli kurulur. Aynı modelin 1956–1959 tek adımlı tahminlerinden 48 kalibrasyon skoru hesaplanır. Model sabit kalır ve 1960 tek adımlı tahminleri aynı skorlarla kalibre edilir. Nominal %80 aralık 1960'ın 12 ayından 5'ini kapsar. Zamansal bağımlılık ve büyüyen seri düzeyi, değiştirilebilirlik varsayımını burada şüpheli kılar.

**Kayan ampirik kalibrasyon.** Aşağıda 1956–1959'un fold dışı hataları birleştirilir, 1960 ise yeni modelle tahmin edilir. Skorlar farklı modellerden geldiği için bu uygulamanın kapsaması ampirik olarak değerlendirilir. Standart bölünmüş konformal garantisi bu protokole aktarılmaz.

```python
def konformal_q(skor, alpha):
    """Skorların ceil((n+1)(1-alpha)). en küçüğü; n yetmezse sonsuz."""
    n = len(skor)
    r = int(np.ceil((n + 1) * (1 - alpha)))
    return np.sort(skor)[r - 1] if r <= n else np.inf

y_val = {k: values[val_idx].ravel() for k, (_, val_idx) in enumerate(folds, 1)}
kal = np.concatenate([y_val[k] - xgb_pred[k] for k in range(1, 5)])   # 48 fold dışı hata (1956-1959)
for alpha in [0.2, 0.1, 0.05]:
    q = konformal_q(np.abs(kal), alpha)
    alt, ust = xgb_pred[5] - q, xgb_pred[5] + q                       # 1960 aralığı
    icinde = (y_val[5] >= alt) & (y_val[5] <= ust)
    print(f"%{100 * (1 - alpha):.0f} aralık: q = {q:6.2f}  1960 kapsama {icinde.sum()}/12  genişlik {2 * q:6.2f}")
```

`np.ceil` yukarı yuvarlar. Python 0'dan saydığı için sıralanmış dizinin 40'ıncı elemanı `[39]` konumundadır; `r - 1` bunu sağlar.

```text
%80 aralık: q =  49.50  1960 kapsama 9/12  genişlik  99.00
%90 aralık: q =  58.43  1960 kapsama 10/12  genişlik 116.87
%95 aralık: q =  69.69  1960 kapsama 11/12  genişlik 139.39
```

**Çıktının yorumu:**

- **Kapsamalar hedeflere yakındır:** %80'lik aralık 12 ayın 9'unu (0.75), %90'lık 10'unu (0.83), %95'lik 11'ini (0.92) kapsar; üçü de hedefin yalnızca bir ay kadar altındadır. %80'lik aralığın dışında kalan aylar Temmuz, Ağustos ve Kasım'dır. Yaz zirvesini model yine eksik tahmin eder (11.3'teki tavan sorunu).
- **Güvenin bedeli genişliktir:** %80'den %95'e çıkmak aralığı yaklaşık %40 genişletir (99.00'dan 139.39'a).
- **Aralık her ay aynı boydadır:** ±49.50, tahmini 410–465 arasında olan kış ve bahar ayları için görece geniş, 550 civarındaki yaz zirvesi için görece dar kalır.

**Kayan kalibrasyonda hata dağılımı değişince.** Aynı yöntemi bir yıl önce uygulasaydık 1959'u 1956–1958'in 36 hatasıyla kalibre ederdik (kayan kalibrasyonun bir önceki adımı). %80'lik aralık için $q = 33.76$ çıkar ve aralık 1959'un 12 ayından yalnızca **3'ünü** kapsar. Nedeni 1959'un hatalarındadır: 12 hatanın hepsi pozitiftir (6.5 ile 93.0 arasında), yani model yıl boyunca eksik tahmin etmiştir (11.3'teki tavan sorunu). Önceki yıllarda hatalar iki yönlüydü; 1959'da hata dağılımı kaydı ve kalibrasyon yılları testi artık temsil etmedi. Konformal aralık modelin hatasını ölçer ama düzeltmez: Yanlı bir modelin aralığı da yanlı kalır.

**Ölçek büyüyorsa: göreli skor.** AirPassengers'ta hataların büyüklüğü seviyeyle birlikte büyür (çarpımsal yapı, Bölüm 2.4). Sabit $\pm q$ bu durumda yüksek aylarda dar, düşük aylarda geniş kalır; seri büyüdükçe eski yılların küçük hataları $q$'yu da olduğundan küçük gösterebilir. Çare skoru ölçeksiz yapmaktır: $s_i = \lvert y_i - \hat{y}_i \rvert / \hat{y}_i$ (göreli hata) ve aralık $\hat{y}_t (1 \pm q)$. Logaritmik ölçekte çalışmak da benzer bir etki verir. Bu veride göreli skorla %80'lik aralık 1960'ın 12 ayının **12'sini** kapsar ($q = 0.1382$, yani ±%13.8; ortalama genişlik 129.65): Temmuz–Ağustos zirvesi artık içeridedir, ama aralık hedeften fazla kapsar ve daha geniştir. 1959'da ise kapsama yine 3/12'dir. Ölçek düzeltmesi büyüyen saçılmaya yardım eder, yanlılığa etmez.

**Hangi hatalarla kalibre edilmez?** Skorlar mutlaka modelin görmediği aylardan gelmelidir. Fold 5 modelinin eğitim dönemi artıkları (örneklem içi hatalar) kullanılırsa, XGBoost eğitim verisine neredeyse kusursuz uyduğu için %80'lik $q$ yalnızca 0.10 çıkar ve aralık 1960'ın hiçbir ayını kapsamaz (0/12). Kalibrasyon aylarını rastgele seçmek de aynı nedenle yanlıştır: Eğitim aylarının arasına serpiştirilen kalibrasyon ayları komşularından "okunarak" tahmin edilir (14.1), hataları küçük çıkar ve aralık iyimser olur.

#### 14.7.3. Kantil (Pinball) Kaybı

İkinci yol, aralığın sınırlarını doğrudan tahmin eden modeller eğitmektir. Kare hatayı küçülten regresyon koşullu ortalamayı, mutlak hatayı küçülten regresyon medyanı öğrenir. **Kantil kaybı (quantile loss, pinball loss)** ise istenen bir $\tau$ kantilini öğretir.

**Tanım:**

```math
L_{\tau}(y_t, \hat{q}_t) = \begin{cases} \underbrace{\tau}_{\substack{\text{eksik tahminin}\\\text{birim cezası}}} \cdot \, (y_t - \hat{q}_t), & y_t \ge \hat{q}_t \;\; \text{(gerçek değer tahminin üstünde)} \\[6pt] \underbrace{(1 - \tau)}_{\substack{\text{fazla tahminin}\\\text{birim cezası}}} \cdot \, (\hat{q}_t - y_t), & y_t < \hat{q}_t \;\; \text{(gerçek değer tahminin altında)} \end{cases}
```

**Ne anlatıyor?** Ceza asimetriktir. $\tau = 0.9$ için gerçek değerin tahminin üstünde kaldığı her birim 0.9, altında kaldığı her birim 0.1 ceza getirir. Model bu yüzden tahminini yukarı iter; denge, gözlemlerin yaklaşık %90'ının tahminin altında, %10'unun üstünde kaldığı noktada, yani %90 kantilinde kurulur. $\tau = 0.5$ iki yönü eşit cezalandırır; kayıp mutlak hatanın yarısıdır ve model medyanı öğrenir.

Burada $\tau$ *(tau)* hedeflenen kantil (ör. 0.1 ya da 0.9), $\hat{q}_ t$ modelin $t$ ayı için bu kantil tahminidir. Eğitimde bütün ayların kayıpları toplanıp küçültülür.

**Sayısal örnek:** $y = 100$ ve $\tau = 0.9$ olsun. Tahmin 90 ise (10 eksik) ceza $0.9 \cdot 10 = 9$; tahmin 110 ise (10 fazla) ceza $0.1 \cdot 10 = 1$'dir. Aynı 10 birimlik yanılgı eksik tarafta 9 kat pahalıdır.

%80'lik aralık için iki model eğitilir: $\tau = 0.1$ (alt sınır) ve $\tau = 0.9$ (üst sınır). scikit-learn'deki `GradientBoostingRegressor` (XGBoost'un dayandığı gradient boosting'in scikit-learn sürümü, 11.1.2) `loss="quantile"` ile bunu yapar. Ayarlar 14.5'teki XGBoost ile aynıdır; eğitim 1950-02 – 1959-12, test 1960:

```python
from sklearn.ensemble import GradientBoostingRegressor
X_tr, y_tr = X.loc[:train_end], y.loc[:train_end]           # train_end = 1959-12
X_1960 = X.loc[df.index[folds[-1][1]]]
kantil = {}
for tau in [0.1, 0.9]:                                       # alt ve üst sınır için iki ayrı model
    m = GradientBoostingRegressor(loss='quantile', alpha=tau, n_estimators=500,
                                  learning_rate=0.05, max_depth=4, random_state=SEED)
    m.fit(X_tr, y_tr)
    kantil[tau] = (m.predict(X_tr), m.predict(X_1960))       # (eğitim, 1960)
```

Dikkat: scikit-learn'de kantilin adı `alpha`'dır; konformal tahmindeki $\alpha$ (dışarıda kalma oranı) ile karıştırmayın. XGBoost'ta aynı iş `XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.9)` ile yapılır. Kapsama ve genişliği yazdıran satırlar dosyadadır:

```text
Eğitim döneminde kapsama: %79.0  genişlik 32.14
1960 kapsama: 7/12  ortalama genişlik 118.09  (altında kalan 0, üstüne çıkan 5)
Alt sınır: [345.1 343.1 341.5 347.6 343.9 344.2 345.9 347.  345.5 382.5 386.5 388.2]
Üst sınır: [387.8 422.4 458.8 482.6 480.6 507.9 540.6 543.3 494.1 467.3 446.5 446. ]
Gerçek   : [417. 391. 419. 461. 472. 535. 622. 606. 508. 461. 390. 432.]
```

**Çıktının yorumu:**

- **Eğitimde kusursuz, testte değil:** Eğitim döneminde aralık tam istendiği gibidir (%79.0). Ama bu, modelin kendi eğitim verisi üzerindeki ölçümdür; konformal tahmindeki "eğitim artıklarıyla kalibrasyon" tuzağının aynısıdır.
- **1960'ta aralık yanlış yerde:** 12 ayın yalnızca 7'si içeridedir, oysa aralık konformal aralıktan (99.00) daha geniştir (118.09). Alt sınır yıl boyunca 340–390 arasında neredeyse sabit kalır; üst sınır ise Ocak, Haziran, Temmuz, Ağustos ve Eylül'de gerçek değerin altında kalır (Temmuz: 540.6'ya karşı 622). Ağaçların eğitimdeki rekorun (559) çok üstüne çıkamaması (11.3) üst kantil için de geçerlidir.
- **Kantiller çaprazlanabilir:** Aynı deney XGBoost'un `reg:quantileerror` amacıyla (aynı ayarlarla, iki ayrı model) yapılınca 1960'ta kapsama 3/12'dir ve bir ayda alt sınır üst sınırın üstüne çıkar. Buna **kantil çaprazlaması (quantile crossing)** denir: İki kantil ayrı ayrı öğrenildiği için sıralarının korunacağının garantisi yoktur. Betik çaprazlanan ay sayısını raporlar ve genişliği hesaplamadan önce uçları sıralar. Bu düzeltmeyle ortalama genişlik 102.62, kapsama 3/12 olur. Bu sayılar XGBoost sürümüne bile bağlıdır: XGBoost 3.2 ile yukarıdaki sonuç çıkar; Colab'daki XGBoost 3.4.1 ile aynı kod kapsama 4/12, ortalama genişlik 64.50 verir ve yine bir ay çaprazlanır. Kare hata kullanan XGBoost tahminleri (14.5, Uygulama 14.7) iki sürümde birebir aynıdır; değişen yalnızca kantil amacının hesaplanma biçimidir. İki sürümde de sonuç aynı yöne işaret eder: Aralık 1960'ın çoğunu kaçırır ve uçların sırası garanti değildir.

**Konformal mi, kantil mi?** Kantil regresyonu aralığın genişliğini girdiye göre değiştirebilir (ör. yaz aylarında geniş, kışın dar); konformal aralık bu basit hâliyle her ay aynı genişliktedir. Buna karşılık kantil modeli kapsamayı eğitim verisinde öğrenir ve görmediği dönemde bu kapsamanın tutacağının bir garantisi yoktur; konformal tahmin ise kapsamayı doğrudan görülmemiş veride ayarlar. İkisi birleştirilebilir: **Konformal kantil regresyonu (conformalized quantile regression, CQR)** kantil modelinin sınırlarını kalibrasyon kümesindeki hatalarına göre genişletir ya da daraltır. Bu veride ve bu ayarlarla konformal aralık hem daha dar hem daha iyi kapsadı; ama bu tek bir test yılının sonucudur.

#### 14.7.4. Sinir Ağlarında MC Dropout

14.5'teki GRU'da bir `Dropout(0.2)` katmanı vardı. Dropout normalde yalnızca eğitimde açıktır, tahminde kapatılır. **MC dropout (Monte Carlo dropout)** yönteminde tahmin sırasında da açık bırakılır: Her tahminde nöronların farklı bir rastgele %20'si kapatıldığı için aynı girdinin tahmini her seferinde biraz değişir. Bu tekrarlı tahminlerin yayılımı belirsizliğin bir ölçüsü olarak kullanılır:

```python
# model: 14.5'teki gibi eğitilmiş, Dropout katmanlı GRU; X_va: doğrulama pencereleri
ornekler = np.stack([model(X_va, training=True).numpy().ravel() for _ in range(100)])  # 100 tekrar
alt, ust = np.percentile(ornekler, [10, 90], axis=0)           # %80'lik bant (ölçeklenmiş birimde)
alt, ust = scaler.inverse_transform(alt.reshape(-1, 1)), scaler.inverse_transform(ust.reshape(-1, 1))
```

`training=True` Keras'a katmanları eğitim kipinde çalıştırmasını söyler; dropout açık kalır. `np.percentile` 100 tahminin her ay için %10 ve %90 yüzdeliklerini verir. Dikkat: Bu bant yalnızca modelin ağırlıklarındaki belirsizliği kabaca yansıtır, gözlemlerin kendi gürültüsünü içermez ve **kendiliğinden kalibre değildir**; çoğu zaman olduğundan dar çıkar. Kullanmadan önce kapsaması fold dışı veride ölçülmeli, gerekirse konformal bir adımla düzeltilmelidir.

> **Uygulama 14.7 · Konformal aralığı kendiniz kurun** (Python, ~5 dk)
>
> Uygulama 14.5'teki sade XGBoost'un 1956–1959 fold dışı hatalarıyla kalibre edin ve 1960'ta üç farklı düzeyin kapsamasını ölçün.
>
> ```python
> import numpy as np, pandas as pd, xgboost as xgb
> from sklearn.model_selection import TimeSeriesSplit
>
> s = pd.read_csv("data/AirPassengers.csv")["Passengers"]
> X = pd.DataFrame({f"lag_{l}": s.shift(l) for l in range(1, 13)}).dropna()  # 12 gecikme
> y = s.loc[X.index]
> hata = []                                          # fold dışı hatalar (1956-1960)
> for tr, va in TimeSeriesSplit(n_splits=5, test_size=12).split(X):
>     m = xgb.XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42)
>     tahmin = m.fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[va])
>     hata.append(y.iloc[va].values - tahmin)
> kal, test = np.abs(np.concatenate(hata[:4])), np.abs(hata[4])   # kalibrasyon 1956-1959, test 1960
> for alpha in [0.2, 0.1, 0.05]:
>     r = int(np.ceil((len(kal) + 1) * (1 - alpha)))   # kaçıncı en küçük skor?
>     q = np.sort(kal)[r - 1]
>     print(f"%{100 * (1 - alpha):.0f} aralık: q = {q:5.2f}  genişlik {2 * q:6.2f}  "
>           f"kapsama {np.sum(test <= q)}/12")
> ```
>
> `hata[:4]` ilk dört fold'un (1956–1959) hatalarıdır, `hata[4]` beşincinin (1960). Bir ay aralığın içindeyse mutlak hatası $q$'dan büyük değildir; `np.sum(test <= q)` bu ayları sayar.
>
> **Ne göreceksiniz:**
>
> ```text
> %80 aralık: q = 50.02  genişlik 100.03  kapsama 9/12
> %90 aralık: q = 60.91  genişlik 121.81  kapsama 9/12
> %95 aralık: q = 70.78  genişlik 141.57  kapsama 10/12
> ```
>
> Düzey yükseldikçe $q$ ve genişlik büyür. Kapsama ise 12 ayda adım adım değişir: %80'lik ve %90'lık aralıklar aynı 9 ayı kapsar. Sonuçlar 14.7.2'deki 21 özellikli modelinkine yakındır.
>
> **Şimdi siz:** `kal, test = ...` satırının hemen altına sırayla şu iki satırdan birini ekleyin ve her seferinde sonucu önce tahmin edin. (1) Kalibrasyon için son modelin eğitim artıkları: `kal = np.abs(y.iloc[tr].values - m.predict(X.iloc[tr]))` (döngüden çıkınca `m` ve `tr` son fold'a aittir). (2) Yalnızca 1959'un hataları: `kal = np.abs(hata[3])`.
>
> <details><summary>Cevap</summary>
>
> (1) $q$ değerleri 3.28, 3.97 ve 4.97'ye düşer; üç aralık da 1960'ın **hiçbir** ayını kapsamaz (0/12). Model eğitim aylarına neredeyse kusursuz uyduğu için örneklem içi artıklar, gelecekteki hataların büyüklüğü hakkında hiçbir şey söylemez. (2) %80: $q = 70.78$, kapsama 10/12, genişlik 141.57; %90: $q = 116.31$, kapsama 12/12, genişlik 232.62; %95 satırında ise `IndexError` alınır. 12 skorla $\lceil 13 \cdot 0.95 \rceil = 13$'üncü skor istenir ve böyle bir skor yoktur (14.7.2'deki sayısal örnek). Aralıklar da çok genişler, çünkü kalibrasyon yalnızca modelin en kötü yılını (11.3'teki tavan sorunu) görür: Kalibrasyon kümesi hem yeterince uzun hem de testi temsil eden bir dönem olmalıdır.
>
> </details>

**Kaynak:** J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani ve L. Wasserman (2018), "Distribution-Free Predictive Inference for Regression", *Journal of the American Statistical Association* 113(523); A. N. Angelopoulos ve S. Bates (2021), "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification", arXiv:2107.07511; Y. Romano, E. Patterson ve E. Candès (2019), "Conformalized Quantile Regression", *NeurIPS*; R. Koenker ve G. Bassett (1978), "Regression Quantiles", *Econometrica* 46(1).

---

### 14.8. Laboratuvar: Bir Karşılaştırma Raporu Hazırlayın

Bu bölümün araçlarını tek bir tabloda birleştirelim. Bir proje raporunda iki modeli karşılaştırırken okuyucunun görmek istediği şey, her doğrulama yılı için her modelin hatası, bir referans ve iki model arasındaki **eşleşmiş farktır** (14.4). Bu laboratuvarda 12 gecikmeli iki modeli, doğrusal bir model (Ridge) ile bir ağaç modelini (rastgele orman), mevsimsel naive ile birlikte aynı beş fold'da karşılaştıracağız.

> **Uygulama 14.8 · Fold fold karşılaştırma tablosu** (Python, ~6 dk)
>
> Ridge, Bölüm 10'daki doğrusal regresyonun katsayıları biraz küçültülmüş hâlidir; 12 gecikme birbirine çok benzediği için katsayıların kararlı kalmasına yardım eder. Ölçekleyiciyle birlikte bir `Pipeline` içinde olduğu için ölçekleme her fold'da yalnızca eğitim verisiyle öğrenilir (Uygulama 14.4b).
>
> ```python
> import pandas as pd
> from sklearn.pipeline import make_pipeline
> from sklearn.preprocessing import StandardScaler
> from sklearn.linear_model import Ridge
> from sklearn.ensemble import RandomForestRegressor
> from sklearn.model_selection import TimeSeriesSplit
>
> seri = pd.read_csv("data/AirPassengers.csv", parse_dates=["Month"], index_col="Month")["Passengers"]
> X = pd.DataFrame({f"lag_{l}": seri.shift(l) for l in range(1, 13)}).dropna()   # 12 gecikme
> y = seri.loc[X.index]
> modeller = {"Ridge": make_pipeline(StandardScaler(), Ridge()),
>             "RF": RandomForestRegressor(random_state=0)}
> satirlar = []
> for tr, va in TimeSeriesSplit(n_splits=5, test_size=12).split(X):
>     satir = {"yil": y.index[va[0]].year,                                     # doğrulama yılı
>              "Snaive": (y.iloc[va] - X["lag_12"].iloc[va]).abs().mean()}     # referans
>     for ad, m in modeller.items():
>         m.fit(X.iloc[tr], y.iloc[tr])                                          # her fold'da sıfırdan
>         satir[ad] = (y.iloc[va] - m.predict(X.iloc[va])).abs().mean()          # MAE
>     satirlar.append(satir)
> rapor = pd.DataFrame(satirlar).set_index("yil")
> rapor["Ridge-RF"] = rapor["Ridge"] - rapor["RF"]          # eşleşmiş fark: eksiyse Ridge kazanır
> print(rapor.round(2))
> print(rapor.mean().round(2))
> print("Ridge'in RF'yi yendiği yıl:", (rapor["Ridge-RF"] < 0).sum(), "/", len(rapor))
> ```
>
> Her fold bir sözlük (`satir`) üretir: anahtarlar sütun adları, değerler o yılın MAE'leridir. `pd.DataFrame(satirlar)` bu sözlükleri satır satır bir tabloya dizer, `set_index("yil")` yılı satır etiketi yapar. `rapor.mean()` her sütunun beş yıllık ortalamasıdır.
>
> **Ne göreceksiniz:**
>
> ```text
>       Snaive  Ridge     RF  Ridge-RF
> yil
> 1956   44.25   9.07  20.97    -11.90
> 1957   40.17   9.51  29.93    -20.43
> 1958   12.58  27.52  45.42    -17.90
> 1959   47.33  15.23  30.23    -15.00
> 1960   47.83  14.32  26.30    -11.99
> Snaive      38.43
> Ridge       15.13
> RF          30.57
> Ridge-RF   -15.44
> dtype: float64
> Ridge'in RF'yi yendiği yıl: 5 / 5
> ```
>
> Raporu okuyalım:
>
> 1. **Ridge, RF'yi beş yılın beşinde yener.** Farkların hepsi aynı işaretli ve 12–20 birim büyüklüktedir; 14.4'teki ölçüte göre bu inandırıcı bir üstünlüktür. Nedeni 11.3'teki tavan sorunudur: Ağaçlar eğitimde gördükleri en yüksek değerin üstünde tahmin üretemez, büyüyen bir seride her yeni yıl biraz "tavana" çarpar. Doğrusal model ise büyümeyi sürdürebilir.
> 2. **İki model de mevsimsel naive'i ortalamada açık farkla yener**, ama 1958'de ikisi de ona kaybeder. Bölüm 8.6'da SARIMA için gördüğümüz büyümesiz yıl budur: "Geçen yılı kopyala" o yıl neredeyse doğru cevaptır. Ortalama tek başına bu yılı gizlerdi.
> 3. **Rapor bir yöntem karşılaştırmasıdır.** Bu beş yıl, bölümdeki başka uygulamalarda da kullanıldı. Son bir performans iddiası için model ve ayarlar donduktan sonra hiç kullanılmamış bir test dönemi gerekir (14.5 ve 8.5).
>
> **Şimdi siz:**
>
> 1. Kayan pencereyi deneyin: `TimeSeriesSplit(...)` içine `max_train_size=24` ekleyin (her fold yalnızca son iki yılla eğitilir). Ridge'in üstünlüğü sürer mi? Nedenini düşünün: Ridge 24 satırla kaç katsayı kestiriyor?
> 2. Fold sayısını artırın: `n_splits=10`. Doğrulama artık 1951'den başlar. Ridge kaç yılda kazanır?
>
> <details><summary>Cevap</summary>
>
> 1. Üstünlük kaybolur:
>
>    ```text
>          Snaive  Ridge     RF  Ridge-RF
>    yil
>    1956   44.25  33.12  20.06     13.06
>    1957   40.17   7.05  28.18    -21.13
>    1958   12.58  21.12  44.11    -22.99
>    1959   47.33  46.52  41.63      4.88
>    1960   47.83  52.57  30.79     21.77
>    ```
>
>    Ortalamalar 32.08 (Ridge) ve 32.95 (RF) olur; Ridge yalnızca 2 yılda kazanır ve 1960'ta mevsimsel naive'den bile kötüdür. Ridge 24 satırla 12 katsayı ve bir sabit kestirmeye çalışır; bu kadar az veriyle katsayılar yıldan yıla savrulur. Kayan pencere rejim değişikliğinde yararlıdır (Uygulama 14.2b), ama pencere modelin ihtiyaç duyduğu veriden kısa olmamalıdır.
> 2. Ridge 10 yılın 9'unda kazanır; yalnızca 1952'de RF daha iyidir (17.75'e karşı 14.85). Ortalamalar 15.30 (Ridge), 26.91 (RF) ve 33.93 (mevsimsel naive) olur. Daha çok fold, üstünlüğün tesadüf olmadığına dair daha güçlü bir kanıttır; ama ilk fold'lar çok az veriyle eğitilir (1951 fold'u yalnızca 1950'nin 12 satırıyla), bu yüzden erken yılların hataları son yıllarınkiyle tam karşılaştırılamaz.
>
> </details>

---

[İçindekiler](../Course_notes.md) · [← 13. Derin Öğrenme ile Tahmin: LSTM, GRU ve 1D-CNN](13_derin_ogrenme_ile_tahmin_lstm_gru_ve_1d_cnn.md) · [15. Anomali Tespiti ve Optuna ile Hiperparametre Optimizasyonu →](15_anomali_tespiti_ve_optuna.md)
