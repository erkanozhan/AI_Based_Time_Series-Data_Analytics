[İçindekiler](../Course_notes.md) · [2. Zaman Serisinin Temel Kavramları ve Bileşenleri →](02_zaman_serisinin_temel_kavramlari_ve_bilesenleri.md)

## 1. Zaman Serisi Analizine Giriş

Bir hastanenin acil servisine her gün kaç hasta geleceğini, bir şehrin yarın akşam saat 19.00'da ne kadar elektrik tüketeceğini ya da bir ürünün gelecek ay kaç adet satılacağını bilmek isteriz. Bu soruların ortak noktası, cevabın **geçmişte aynı büyüklüğün zaman içinde nasıl davrandığına** bakılarak aranmasıdır. İşte zaman serisi analizi, bu tür verileri anlamak ve onlardan geleceğe dair çıkarım yapmak için geliştirilmiş yöntemlerin bütünüdür.

Bu bölümde zaman serisinin ne olduğunu, onu sıradan veri setlerinden ayıran özelliği, analizde hangi amaçları güttüğümüzü ve dersin genel yol haritasını ele alacağız.

**Önce sonucu görelim.** Henüz hiçbir model bilmiyoruz. Yine de 1949–1959 yolcu sayılarına bakarak 1960'ın 12 ayını üç basit kuralla tahmin edebiliriz. RStudio'da **Console** paneline yazın (R'ı ilk kez açıyorsanız önce Uygulama 1.1'deki açıklamayı okuyun):

```r
egitim <- window(AirPassengers, end = c(1959, 12))            # 1949-1959 (132 ay)
test   <- as.numeric(window(AirPassengers, start = 1960))     # 1960'ın 12 ayı
mae    <- function(tahmin) round(mean(abs(test - tahmin)), 1) # ortalama mutlak hata

mae(mean(egitim))                   # kural 1: geçmişin ortalaması
mae(as.numeric(tail(egitim, 1)))    # kural 2: son gözlem (Aralık 1959)
mae(as.numeric(tail(egitim, 12)))   # kural 3: geçen yılın aynı ayı

set.seed(1); karisik <- sample(egitim)   # aynı 132 sayı, sırası bozuk
mae(tail(karisik, 12))                   # kural 3, karışık seride
```

`mae()` her ay için gerçek değer ile tahmin arasındaki farkın mutlak değerini alır ve 12 ayın ortalamasını verir (ortalama mutlak hata, MAE; Bölüm 8). Küçük olması iyidir. Çıktılar (bin yolcu):

| Kural | Ortalama mutlak hata |
| --- | ---: |
| Geçmişin ortalaması | 213.7 |
| Son gözlem | 76.0 |
| Geçen yılın aynı ayı | **47.8** |
| Geçen yılın aynı ayı, sırası karıştırılmış seride | 248.1 |

Bu küçük tablo bölümün ana fikrini gösterir. Sıra bilgisini hiç kullanmayan "ortalama" kötü tahmin eder. Yakın geçmişi kullanan "son gözlem" çok daha iyidir. Hem yakın geçmişi hem de her yıl tekrarlanan deseni kullanan "geçen yılın aynı ayı" en iyisidir. Aynı sayıların sırası bozulunca ise en iyi kural en kötüsüne döner. Zaman serisinde bilgi, sayıların kendisinde olduğu kadar **sırasındadır**.

| Bölüm | Ne öğreneceksiniz? |
| --- | --- |
| 1.1 | Zaman serisi nedir, $x_t$ gösterimi nasıl okunur? |
| 1.2 | Sıra neden önemlidir: bağımlılık ve otokorelasyon |
| 1.3 | Analizin amaçları ve tahminin gösterimi ($\hat{x}_{T+h}$) |
| 1.4–1.5 | Uygulama alanları ve tipik iş akışı |
| 1.6 | Dersin yol haritası |
| 1.7 | Laboratuvar: yeni bir seriyi baştan sona okumak |

---

### 1.1. Zaman Serisi Nedir?

**Açıklama:** Zaman serisi (*time series*), aynı büyüklüğün zaman içinde **ardışık olarak** ve genellikle **eşit aralıklarla** kaydedilmiş ölçümleridir. Her gözlemin bir zaman damgası vardır ve gözlemler bu zamana göre sıralanır. Günlük hayattan birkaç örnek:

- Bir hastanedeki günlük hasta kabul sayısı,
- Bir şirketin aylık satış rakamları,
- Bir meteoroloji istasyonunda kaydedilen saatlik sıcaklık ölçümleri,
- Bir hisse senedinin dakikalık fiyat hareketleri.

**Tanım:** Zaman serisi, bir büyüklüğün zaman dizinine göre sıralanmış gözlemler dizisidir:

```math
\lbrace \underbrace{x_t}_{\substack{t\text{ anındaki}\\\text{gözlem}}} : \overbrace{t \in \mathcal{T}}^{\substack{t\text{, gözlem anları}\\\text{kümesinin elemanı}}} \rbrace
```

**Ne anlatıyor?** Zaman serisi, her gözlem anına bir değer karşılık getiren ve zaman sırasına göre dizilmiş gözlemlerden oluşur. Değerlerin hangi anda gözlendiği, değerlerin kendisi kadar önemlidir.

Burada $\mathcal{T}$, gözlem anlarının kümesidir. Bu derste çoğunlukla $\mathcal{T} = \lbrace 1, 2, \dots, T \rbrace$ biçiminde, eşit aralıklı ve sonlu sayıda gözlem içeren serilerle çalışacağız. Büyük $T$ toplam gözlem sayısıdır: `AirPassengers` serisinde 12 yıl × 12 ay = 144 gözlem olduğu için $T = 144$'tür. İstatistiksel bakış açısıyla elimizdeki seri, rastgele bir sürecin (stokastik süreç, *stochastic process*) gözlenmiş **tek bir gerçekleşmesi** olarak düşünülür. Bu fikre Bölüm 3.4'te yeniden döneceğiz.

Bu gösterimi bir kez okumayı öğrenmek dersin geri kalanını çok kolaylaştırır. $x$, ölçtüğümüz büyüklüğün adıdır (örneğin yolcu sayısı). Harfin sağ altına küçük yazılan $t$ ise **alt indis**tir ve "kaçıncı zaman noktası?" sorusunun cevabını taşır; harf, İngilizce *time* (zaman) kelimesinden gelir. `AirPassengers` serisinde $x_1 = 112$ (Ocak 1949), $x_2 = 118$ (Şubat 1949) ve $x_7 = 148$'dir (Temmuz 1949). Alt indiste işlem de yapılabilir: $t$ "bugün" ise $x_{t-1}$ "dün", yani bir önceki dönemin değeri, $x_{t+1}$ ise "yarın" demektir. Örneğin $t = 7$ için $x_{t-1} = x_6 = 135$, yani Haziran 1949 değeridir.

Formüldeki diğer işaretler şöyle okunur: Küme parantezi $\lbrace \dots \rbrace$ bir küme ya da dizi, kaligrafik (süslü) $\mathcal{T}$ gözlem anlarının kümesi, $\in$ ise "elemanıdır" demektir. Yani $t \in \mathcal{T}$, "$t$ gözlem anlarından biridir" diye okunur. $\in$ işaretini, ileride göreceğimiz Yunan harfi $\varepsilon$ (epsilon) ile karıştırmayın; şekilleri benzer ama anlamları farklıdır.

![Gerçek hayattan iki zaman serisi](../images/ch01_ornek_seriler.svg)

*Şekil 1.1 — (a) Derste sık kullanacağımız `AirPassengers` serisi: 1949–1960 arası aylık uluslararası havayolu yolcu sayısı (bin kişi). (b) Saatlik elektrik yükü (benzetim verisi): gündüz ve akşam tepeleri her gün, düşük hafta sonu tüketimi her hafta tekrar eder.*

Şekil 1.1'deki iki seri, ileride ayrıntılı inceleyeceğimiz kavramların neredeyse hepsini şimdiden gösterir. `AirPassengers` serisinde yolcu sayısı yıllar içinde **artar** (trend), her yaz **zirve** yapar (mevsimsellik, *seasonality*) ve bu yaz tepeleri seviye yükseldikçe **büyür**. Elektrik yükünde ise iki ayrı tekrar eden desen vardır: 24 saatlik günlük döngü ve 7 günlük haftalık döngü. Bu bileşenler Bölüm 2'de sistematik olarak ele alınacaktır.

> **Uygulama 1.1 · İlk zaman serinizi R'da görün** (R, ~3 dk)
>
> R'ı ilk kez açıyorsanız: RStudio'yu açın, sol alttaki **Console** (konsol) paneline satırları tek tek yazın ve her satırdan sonra `Enter`'a basın. `#` işaretinden sonrasını yazmanız gerekmez; o kısım açıklamadır, R onu okumaz. `AirPassengers` R ile birlikte gelir, hiçbir şey indirmeniz gerekmez. R'ın temel yapıları (atama, vektör, veri çerçevesi, paket) için bkz. [Ek A: R'a Giriş](../R_Giris.md).
>
> ```r
> AirPassengers           # serinin tamamını ekrana yazar (12 yıl x 12 ay)
> AirPassengers[7]        # köşeli parantez: 7. gözlemi, yani x_7'yi getirir
> length(AirPassengers)   # gözlem sayısı, yani T
> plot(AirPassengers)     # serinin çizgi grafiği
> ```
>
> **Ne göreceksiniz:** İlk satır 12 satırlık (1949–1960) ve 12 sütunluk (`Jan` … `Dec`) bir tablo yazar; ilk satırı `1949 112 118 132 129 121 135 148 148 136 119 104 118`'dir. İkinci satır `[1] 148` (Temmuz 1949, yani $`x_7`$), üçüncüsü `[1] 144` (yani $`T = 144`$) verir. Baştaki `[1]` yalnızca bir sıra numarasıdır. Son satır sağ alttaki **Plots** panelinde Şekil 1.1a'daki grafiği çizer: yıllar içinde yükselen ve her yaz tepe yapan bir çizgi.
>
> **Şimdi siz:** (1) $`x_{12}`$ ve $`x_{144}`$ kaçtır? (2) Temmuz 1960 kaçıncı gözlemdir? Önce tahmin edin ($`11 \times 12 + 7`$), sonra köşeli parantezle kontrol edin.
>
> <details><summary>Cevap</summary>
>
> `AirPassengers[12]` → `[1] 118` (Aralık 1949), `AirPassengers[144]` → `[1] 432` (Aralık 1960). Temmuz 1960, $`11 \times 12 + 7 = 139`$. gözlemdir: `AirPassengers[139]` → `[1] 622`. Bu, serinin en büyük değeridir.
>
> </details>

---

### 1.2. Zaman Serisini Sıradan Veriden Farklı Kılan Nedir?

**Açıklama:** Bir sınıftaki öğrencilerin boy ölçümlerini bir tabloya yazdığımızı düşünelim. Satırların sırasını değiştirirsek hiçbir şey kaybetmeyiz: ortalama boy, en uzun öğrenci, dağılım aynı kalır. Çünkü bir öğrencinin boyu, tabloda bir önceki satırdaki öğrencinin boyu hakkında bilgi vermez.

Zaman serisinde durum tamamen farklıdır. Bu ayın yolcu sayısı, geçen ayın yolcu sayısına **çok benzer**. Bu temmuzun değeri, geçen temmuzun değeriyle **yakından ilişkilidir**. Yani gözlemler birbirinden bağımsız değildir; aralarında bir **bağımlılık** (dependence) vardır. Bu yüzden sıra, verinin kendisi kadar önemli bir bilgidir.

![Zaman serisinde sıranın önemi](../images/ch01_sira_onemi.svg)

*Şekil 1.2 — Solda `AirPassengers` serisinin orijinal hâli, sağda aynı 144 değerin rastgele karıştırılmış hâli. İki grafikteki sayılar aynıdır; ortalama ve varyans değişmez. Ancak trend, mevsimsellik ve "komşu aylar birbirine benzer" bilgisi tamamen kaybolur.*

**Tanım:** Klasik istatistik yöntemlerinin çoğu, gözlemlerin **bağımsız ve özdeş dağılımlı** (*independent and identically distributed*, kısaca iid) olduğunu varsayar. Bunu art arda atılan bir zarla düşünebiliriz: Her atış bir öncekinden habersizdir (bağımsız) ve her atışta aynı zar kullanılır, yani hangi sayının hangi olasılıkla geleceği hep aynıdır (özdeş dağılımlı). Zaman serisinde ise yakın zamanlı gözlemler genellikle birbiriyle ilişkilidir:

```math
\underbrace{\mathrm{Cov}(x_t, x_{t-h})}_{\substack{\text{bugün ile }h\text{ adım önceki}\\\text{gözlemin kovaryansı}}} \overbrace{\neq 0}^{\substack{\text{sıfır değil:}\\\text{ilişkili}}} \quad \text{(en azından bazı } h \text{ gecikmeleri için)}
```

**Ne anlatıyor?** Zaman serisinde bir gözlem, kendisinden $h$ adım önceki gözlemle en azından bazı gecikmelerde ilişkilidir. Bu nedenle gözlemlerin bağımsız olduğunu varsayan klasik yöntemler zaman serilerine olduğu gibi uygulanamaz.

Formülde $\mathrm{Cov}$ kovaryansı (*covariance*), $\neq$ "eşit değildir"i, $h$ ise iki gözlem arasındaki zaman mesafesini, yani **gecikmeyi** (*lag*) gösterir. Kovaryans şimdilik şöyle düşünülebilir: İki büyüklük birlikte ortalamanın üstüne çıkıp birlikte altına iniyorsa kovaryans pozitif, biri yükselirken öteki düşüyorsa negatif, aralarında bir düzen yoksa sıfıra yakındır. Buradaki iki büyüklük aynı serinin $h$ adım uzaktaki değerleridir; $h = 1$ için "bu ay" ile "geçen ay". Formül yalnızca şunu söyler: en azından bazı gecikmelerde bu ilişki sıfır değildir. Kovaryansın küçük bir sayısal örnekle nasıl hesaplandığını Bölüm 3.2'de göreceğiz.

**Günlük hayattan bir örnek:** Bir otoyoldaki trafik yoğunluğunu 5 dakikada bir ölçtüğümüzü düşünelim. Şu an yoğunluk ortalamanın üstündeyse 5 dakika sonra da büyük olasılıkla üstündedir: $h = 1$ için kovaryans pozitiftir. 6 saat sonrasıyla ($h = 72$) ilişki zayıftır (sabah zirvesi geçmiştir), ama 24 saat sonrasıyla ($h = 288$) yine güçlüdür. Yani ilişki bazı $h$ değerlerinde güçlü, bazılarında zayıftır.

Bu ilişkiye **otokorelasyon** (*autocorrelation*, kendi geçmişiyle korelasyon) denir ve ölçülmesi Bölüm 6'da ayrıntılı olarak ele alınır. Bu basit gözlemin üç önemli sonucu vardır:

1. **Bağımlılık bir engel değil, bir fırsattır.** Geçmiş gelecek hakkında bilgi taşıdığı için tahmin yapabiliriz. ARIMA'dan LSTM'e kadar dersteki tüm modeller bu bağımlılığı farklı yollarla öğrenir.
2. **Standart yöntemler olduğu gibi kullanılamaz.** Örneğin makine öğrenmesinde alışık olduğumuz *rastgele* eğitim-test ayrımı, gelecekteki bilgiyi modele sızdırır. Zaman serisinde test verisi her zaman eğitim verisinden **sonra** gelmelidir (Bölüm 8 ve Bölüm 14).
3. **Zamanın yönü önemlidir.** Model yalnızca geçmişi kullanarak geleceği tahmin etmelidir; tersini değil.

> **Uygulama 1.2 · Seriyi karıştırınca ne kaybolur?** (R, ~4 dk)
>
> Şekil 1.2'yi kendiniz üretin. RStudio'da **Console** paneline yazın:
>
> ```r
> set.seed(1)                           # "rastgele" karıştırma herkeste aynı olsun
> karisik <- sample(AirPassengers)      # sample(): aynı 144 sayıyı rastgele sıraya dizer
> mean(AirPassengers); mean(karisik)    # ortalamalar
> par(mfrow = c(1, 2))                  # grafik alanını yan yana iki parçaya böl
> plot(AirPassengers)                   # solda orijinal sıra
> plot(karisik, type = "l")             # sağda karışık sıra (type = "l": noktaları çizgiyle birleştir)
> par(mfrow = c(1, 1))                  # grafik alanını eski hâline döndür
> ```
>
> `<-` işareti sağdaki sonucu soldaki isimle saklar (ayrıntısı Bölüm 2.5'te). `;` aynı satıra iki komut yazmayı sağlar. `sample()` sonucu artık bir zaman serisi değil düz bir sayı vektörüdür; bu yüzden sağdaki grafiğin yatay ekseninde yıllar yerine 1–144 sıra numaraları (`Index`) görünür.
>
> **Ne göreceksiniz:** İki ortalama da `[1] 280.2986`'dır. Solda trend ve yaz tepeleri, sağda hiçbir düzeni olmayan, 104 ile 622 arasında rastgele zıplayan bir çizgi vardır. Sayılar aynı, hikâye kaybolmuştur.
>
> **Şimdi siz:** (1) Standart sapmaların da aynı çıkacağını tahmin edin ve `sd(AirPassengers); sd(karisik)` ile kontrol edin. (2) "Komşu aylar birbirine benzer mi?" sorusunu sayıyla ölçün: `cor(AirPassengers[-1], AirPassengers[-144])` ve aynısını `karisik` için yazın. `[-1]` ilk elemanı, `[-144]` son elemanı atar; böylece her ay bir önceki ayla eşleşir. `cor()` iki dizinin birlikte hareketini −1 ile 1 arasında bir sayıyla ölçer (korelasyon, *correlation*; Bölüm 6'da ayrıntılı).
>
> <details><summary>Cevap</summary>
>
> (1) İkisi de `[1] 119.9663`: yayılım sıradan bağımsızdır. (2) Orijinal seride `[1] 0.9601946`, karışık seride `[1] 0.02751641`. Orijinal seride komşu aylar neredeyse birlikte hareket eder (1'e çok yakın); karıştırınca bu bağımlılık sıfıra yakın bir değere düşer. Kaybolan bilgi tam olarak budur.
>
> </details>

---

### 1.3. Zaman Serisi Analizinin Amaçları

Bir zaman serisini analiz ederken genellikle aşağıdaki beş amaçtan bir ya da birkaçını güderiz:

| Amaç | Yanıtlanan soru | Örnek |
| --- | --- | --- |
| **Tanımlama** (description) | Seride hangi desenler var? | Satışlarda yıllık artış ve aralık ayı zirvesi var mı? |
| **Açıklama** (explanation) | Seriyi hangi etkenler ve ilişkiler belirliyor? | Faizdeki artış birkaç ay sonra enflasyonu nasıl etkiliyor? |
| **Tahmin** (forecasting) | Gelecekte hangi değerler bekleniyor? | Önümüzdeki 12 ayda kaç yolcu taşınacak? |
| **Anomali tespiti** (anomaly detection) | Hangi gözlemler olağan dışı? | Bir sunucunun trafiğindeki ani sıçrama saldırı olabilir mi? (Bölüm 15) |
| **Kontrol** (control) | Süreç istenen düzeyde nasıl tutulur? | Bir üretim hattındaki sıcaklık sapmaya başladığında ne zaman müdahale edilmeli? |

Bu amaçlar birbirinden kopuk değildir. İyi bir tahmin için önce seriyi **tanımlamak** gerekir. Bir anomaliyi fark etmek için ise "normalde ne beklendiğini" gösteren bir tahmine ihtiyaç vardır: gözlenen değer tahmin aralığının (aşağıda tanımlanıyor) çok dışına düşüyorsa, o gözlem şüphelidir.

**Tanım (tahmin):** $T$ anına kadar olan gözlemlere dayanarak $h$ adım sonrası için yapılan tahmin şöyle gösterilir:

```math
\underbrace{\hat{x}_{T+h}}_{\substack{h\text{ adım sonrası}\\\text{için tahmin}}} = \overbrace{g}^{\text{model}}\big(\underbrace{x_T, x_{T-1}, \dots, x_1}_{\substack{T\text{ anına kadarki}\\\text{bütün gözlemler}}}\big)
```

**Ne anlatıyor?** $h$ adım sonrası için yapılan tahmin, modelin yalnızca $T$ anına kadar gözlenmiş değerlere uygulanmasıyla üretilir. Tahmin anında geleceğe ait hiçbir gözlem kullanılamaz; formül bu kısıtı açıkça gösterir.

Burada $g$, kullandığımız modeldir (ARIMA, Prophet, XGBoost, LSTM vb.). Matematikte **fonksiyon**, girdiyi alıp bir çıktı üreten kuraldır; burada girdi geçmiş gözlemler, çıktı tahmindir. $x$'in üzerindeki şapka işareti, değerin gözlenmiş değil **tahmin edilmiş** olduğunu belirtir. Örneğin `AirPassengers` serisi Aralık 1960'ta bittiği için $T = 144$'tür. $h = 1$ için $\hat{x}_ {145}$ Ocak 1961'in, $h = 12$ için $\hat{x}_ {156}$ Aralık 1961'in tahminidir.

Tahmin ufku ($h$) büyüdükçe belirsizlik artar. Bu nedenle iyi bir tahmin, tek bir sayıyla birlikte bir **tahmin aralığı** (*prediction interval*) da verir: "Tahmin 450; gerçek değer %95 olasılıkla 420 ile 480 arasında olacak" gibi. Aralık ne kadar genişse, model gelecek hakkında o kadar emin değildir.

**Günlük hayattan bir örnek:** Hava durumu yarın için "22–24 °C" diyebilir, ama 10 gün sonrası için ancak "15–28 °C" gibi geniş bir aralık verebilir. Ne kadar ileriye bakarsak belirsizlik o kadar birikir.

**Dikkat:** Buradaki $h$ **tahmin ufkudur**, yani kaç adım ileriye bakıldığıdır. Aynı harf 1.2'de iki gözlem arasındaki gecikmeyi gösteriyordu. İki kullanım da "kaç adım uzaklık" fikrine dayanır: Gecikmede geçmişe, tahmin ufkunda geleceğe doğru sayılır. Ders boyunca $h$ her iki anlamda da kullanılır; hangisinin kastedildiği bağlamdan anlaşılır (gecikme: Bölüm 2.1, 6 ve 7.4; tahmin ufku: Bölüm 7.6.7 ve 8). Girişteki üç kural da birer $g$ fonksiyonudur: "son gözlem" kuralı $\hat{x}_{T+h} = x_T$, "geçen yılın aynı ayı" kuralı ise $h \le 12$ için $\hat{x}_{T+h} = x_{T+h-12}$ demektir.

> **Uygulama 1.3 · Nil Nehri: tanımlama, anomali ve en basit tahmin** (R, ~4 dk)
>
> R ile gelen `Nile` serisi, Nil Nehri'nin 1871–1970 arasındaki yıllık akış miktarıdır (100 gözlem). RStudio'da **Console** paneline yazın:
>
> ```r
> plot(Nile)               # Nil Nehri'nin yıllık akış miktarı, 1871-1970
> min(Nile)                # en küçük değer
> which.min(Nile)          # en küçük değer kaçıncı gözlemde?
> time(Nile)[43]           # time(): her gözlemin yılı; burada 43. gözleminki
> mean(Nile[1:28])         # 1:28 -> 1'den 28'e: ilk 28 yılın (1871-1898) ortalaması
> mean(Nile[29:100])       # sonraki 72 yılın (1899-1970) ortalaması
> ```
>
> **Ne göreceksiniz:** `[1] 456`, `[1] 43`, `[1] 1913`, `[1] 1097.75` ve `[1] 849.9722`. Grafikte 1900'den hemen önce serinin seviyesi aşağı kayar ve bir daha eski düzeyine çıkmaz. 1913'te ise tek yıllık, çok derin bir düşüş vardır. Bu iki gözlem tablodaki iki amaca karşılık gelir: seviye kayması **tanımlama**, 1913 düşüşü **anomali tespiti** konusudur.
>
> **Şimdi siz:** En basit tahmin modeli "gelecek yıl = bu yıl" kuralıdır: $`\hat{x}_{T+1} = x_T`$, yani $`g`$ fonksiyonu yalnızca son gözlemi döndürür. `Nile[100]` ile 1971 tahminini bulun. Ardından serinin en büyük değerini ve yılını bulun (ipucu: `max()` ve `which.max()`).
>
> <details><summary>Cevap</summary>
>
> `Nile[100]` → `[1] 740`, yani $`\hat{x}_{101} = 740`$. En büyük değer `max(Nile)` → `[1] 1370`; `which.max(Nile)` → `[1] 9`, `time(Nile)[9]` → `[1] 1879`. Bu yüksek değer seviye kaymasından önceki döneme düşer.
>
> </details>

---

### 1.4. Uygulama Alanları

Zaman serisi verisi, ölçümün zaman içinde tekrarlandığı her alanda ortaya çıkar:

| Alan | Örnek seriler | Tipik amaç |
| --- | --- | --- |
| **Finans** | Hisse fiyatları, döviz kurları, işlem hacmi | Risk ölçümü, volatilite tahmini |
| **Ekonomi** | GSYH, enflasyon, işsizlik, faiz | Politika analizi, değişkenler arası ilişkiler |
| **Enerji** | Saatlik elektrik yükü, rüzgâr ve güneş üretimi | Kısa vadeli yük tahmini, şebeke planlaması |
| **Sağlık** | Günlük hasta kabulü, salgın vaka sayıları, EKG sinyalleri | Kapasite planlama, erken uyarı |
| **Perakende ve lojistik** | Günlük satışlar, stok düzeyleri, talep | Talep tahmini, stok optimizasyonu |
| **Çevre ve iklim** | Sıcaklık, yağış, hava kalitesi (PM2.5) | Mevsimsel desenler, uzun vadeli eğilimler |
| **Mühendislik ve IoT** | Sensör ölçümleri, makine titreşimleri | Arıza ve anomali tespiti, kestirimci bakım |
| **Ulaştırma** | Yolcu sayıları, trafik yoğunluğu | Kapasite ve sefer planlama |

> **Uygulama 1.4 · Dört alandan dört seri** (R, ~3 dk)
>
> R ile gelen veri setlerinden tablodaki alanlara birer örnek çizelim. Her satırdan sonra **Plots** panelinde yeni bir grafik açılır; önceki grafiklere panelin üstündeki sol ok ile dönebilirsiniz.
>
> ```r
> plot(ldeaths)          # Sağlık: İngiltere'de aylık akciğer hastalığı ölümleri, 1974-1979
> plot(co2)              # Çevre: Mauna Loa'da aylık atmosferik CO2 (ppm), 1959-1997
> plot(UKgas)            # Enerji: İngiltere'de çeyreklik doğalgaz tüketimi, 1960-1986
> plot(EuStockMarkets)   # Finans: dört Avrupa borsa endeksinin günlük kapanışları, 1991-1998
> ```
>
> **Ne göreceksiniz:** `ldeaths` her kış tepe, her yaz sonunda (Ağustos–Eylül) dip yapar (Ocak ortalaması yaklaşık 2959, Eylül ortalaması yaklaşık 1397). `co2` yaklaşık 315'ten 364'e yükselir (en düşük 313, en yüksek 367) ve üzerinde küçük bir yıllık dalga vardır. `UKgas` hem yükselir hem de dalgaları büyür: 1960'ta en yüksek ve en düşük çeyrek arasındaki fark yaklaşık 75 iken 1986'da yaklaşık 816'dır. `EuStockMarkets` dört paneli alt alta çizer (DAX, SMI, CAC, FTSE).
>
> **Şimdi siz:** Her seri için 1.3'teki tablodan en uygun amacı seçin. Hangi serilerde Şekil 1.1'deki "yaz tepesi büyüyen" yapıya benzer bir **büyüyen dalga** görüyorsunuz?
>
> <details><summary>Cevap</summary>
>
> Örnek bir eşleştirme: `ldeaths` → kapasite planlama için **tahmin** (kış yoğunluğu); `co2` → uzun vadeli eğilimin **tanımlanması**; `UKgas` → talep **tahmini**; `EuStockMarkets` → endeksler arası ilişkilerin **açıklanması** ve risk ölçümü. Büyüyen dalga en belirgin biçimde `UKgas`'ta görülür (neredeyse her yıl 1. çeyrek tepe; 1960'ta 160.1, 1986'da 1163.9). `co2`'deki yıllık dalganın boyu ise yaklaşık sabittir ve tepesi Mayıs'tadır. Bu fark Bölüm 2.4'teki toplamsal/çarpımsal ayrımının konusudur.
>
> </details>

---

### 1.5. Tipik Bir Zaman Serisi Analizinin İş Akışı

Hangi alanda çalışırsak çalışalım, zaman serisi analizi genellikle benzer adımlarla ilerler. Bu adımlar aynı zamanda dersin akışını da belirler.

![Zaman serisi analizinin iş akışı](../images/ch01_is_akisi.svg)

*Şekil 1.3 — Zaman serisi analizinin tipik adımları ve her adımın işlendiği bölümler. Değerlendirme adımında sonuç yetersizse geri dönülür; süreç doğrusal değil, yinelemelidir.*

1. **Veri toplama ve hazırlık:** Tarih-zaman bilgisinin doğru okunması, eksik gözlemlerin ele alınması ve verinin R'da bir zaman serisi nesnesine (`ts`, `xts`) dönüştürülmesi.
2. **Görselleştirme:** Seriyi çizmek her zaman ilk iştir. Trend, mevsimsellik, yapısal kırılmalar ve aykırı değerler çoğu zaman ilk grafikte fark edilir.
3. **Ayrıştırma ve durağanlık analizi:** Seriyi bileşenlerine ayırmak, durağan olup olmadığını testlerle sınamak ve gerekirse dönüşüm (log, fark alma) uygulamak. ACF/PACF grafikleri serinin "hafızasını" gösterir.
4. **Model kurma:** Serinin yapısına uygun bir model seçmek: klasik istatistiksel modeller (ARIMA/SARIMA, VAR), ayrıştırmaya dayalı modeller (Prophet) veya makine öğrenmesi ve derin öğrenme modelleri (XGBoost, LSTM, GRU, 1D-CNN).
5. **Değerlendirme:** Modeli, eğitimde görmediği **son dönem** verisi üzerinde MAE, RMSE, MAPE gibi metriklerle ölçmek. Sonuç yetersizse 3. ya da 4. adıma geri dönülür.
6. **Tahmin ve raporlama:** Seçilen modelle geleceği tahmin etmek, tahmin aralıklarıyla birlikte yorumlamak ve sunmak.

> **Uygulama 1.5 · İş akışının ilk iki adımı Gretl'de** (Gretl menüleri, ~5 dk)
>
> İş akışının "veri" ve "görselleştirme" adımlarını kod yazmadan, Gretl ile deneyelim (Gretl'i Bölüm 19'da ayrıntılı tanıyacağız; menülerle kısa bir giriş [Ek B: Gretl'e Giriş](../Gretl.md)'dedir). Gretl kendi örnek veri dosyalarıyla gelir; aralarında `AirPassengers`'ın aynısı da vardır.
>
> 1. Gretl'i açın. **File → Open data → Sample file…** seçin. Açılan pencerenin **Gretl** sekmesinde `bjg` (*Box and Jenkins Series G (airline passengers)*) satırına çift tıklayın.
> 2. Ana pencerede iki değişken görünür: `g` (yolcu sayısı) ve `lg` (onun doğal logaritması). `g`'ye sağ tıklayıp **Time series plot** seçin (ya da **View → Graph specified vars → Time series plot…**).
> 3. `g` seçiliyken **View → Summary statistics** seçin.
>
> Aynı işin betik karşılığı (**File → Script files → New script → gretl script** penceresine yapıştırıp çalıştırabilirsiniz):
>
> ```gretl
> open bjg.gdt
> summary g --simple
> gnuplot g --time-series --with-lines --output=display
> ```
>
> **Ne göreceksiniz:** Grafik Şekil 1.1a ile aynıdır. Özet istatistiklerde `Mean 280.299`, `Minimum 104.000`, `Maximum 622.000`, `Standard deviation 119.966` yazar. Bu sayılar 1.2'de R'da bulduğunuz ortalama (280.2986) ve standart sapmayla (119.9663) aynıdır: Araç değişse de veri aynıdır.
>
> **Şimdi siz:** Aynı yolla `lg` değişkeninin zaman grafiğini çizin. `g` grafiğine göre mevsimsel dalgaların boyunda ne değişti? Bu gözlem iş akışının hangi adımına (Şekil 1.3) aittir?
>
> <details><summary>Cevap</summary>
>
> `lg` grafiğinde yaz tepeleri yıllar içinde büyümez, yaklaşık aynı boyda kalır; `g`'de ise belirgin biçimde büyür. Log dönüşümü iş akışının 3. adımına (ayrıştırma ve durağanlık analizi, dönüşüm) aittir. Nedeni Bölüm 2.4'te açıklanır.
>
> </details>

---

### 1.6. Dersin Yol Haritası

Ders 17 ana bölüm ve 2 tamamlayıcı okumadan oluşur; ana bölümler beş aşamada ilerler. Her aşama bir öncekinin üzerine kurulur. Bu nedenle bölümlerin sırayla okunması önerilir.

![Dersin yol haritası](../images/ch01_yol_haritasi.svg)

*Şekil 1.4 — Dersin beş aşaması, her aşamadaki bölümler ve tamamlayıcı okumalar.*

**1. Temeller (Bölüm 1–3):** Zaman serisinin ne olduğunu, bileşenlerini (trend, mevsimsellik, döngü, düzensiz bileşen) ve tiplerini öğreniriz. Dersin en kritik kavramı olan **durağanlık** burada tanımlanır; "birim kök" (*unit root*) kavramı ve ADF testinin mantığı adım adım anlatılır (testlerin ayrıntısı Bölüm 7.5'te).

**2. R ile veri hazırlığı (Bölüm 4–6):** R'da tarih ve zaman nesneleriyle (`Date`, `POSIXct`, `lubridate`), zaman serisi nesneleriyle (`ts`, `xts`) çalışmayı öğreniriz. Ardından serileri görselleştirir, ayrıştırır ve ACF/PACF grafikleriyle serinin geçmişine ne kadar "bağlı" olduğunu okuruz.

**3. İstatistiksel modeller ve değerlendirme (Bölüm 7–9):** Box-Jenkins yaklaşımıyla ARIMA ve SARIMA modellerini, ardından üstel düzeltme (ETS) ve Theta yöntemlerini R ve Python'da kurarız. Bölüm 8'de modellerin başarısını ölçmek için hata metriklerini ve eğitim-test ayrımını öğreniriz; bu araçları sonraki tüm bölümlerde kullanacağız. Ardından Facebook Prophet'i inceleriz.

**4. Yapay zeka yöntemleri ve anomali tespiti (Bölüm 10–15):** Bir zaman serisini denetimli öğrenme problemine dönüştürmeyi ve derin öğrenme yaklaşımının temel fikirlerini (LSTM hücresi, Transformer) öğreniriz. Ardından XGBoost'u Python ve Weka ile, Weka'nın zaman serisi tahmin modülünü ve LSTM, GRU, 1D-CNN gibi derin öğrenme modellerini uygularız. Bölüm 14'te zaman sırasını bozmadan çapraz doğrulama yapmayı sağlayan `TimeSeriesSplit` ele alınır. Bölüm 15'te öğrendiklerimizi bir araya getiririz: Tahmin modellerini tersinden kullanarak ağ trafiğinde saldırıları ve bir makinede yaklaşan arızayı tespit eder, modellerin ayarlarını Optuna ile seçeriz.

**5. Kapanış (Bölüm 16–17):** Ders boyunca öğrenilenler, zaman serisi tahmininde dikkat edilmesi gereken on altın kuralda toplanır (Bölüm 16). Bölüm 17 ileri konuları ve dönem projesini içerir.

**Tamamlayıcı okumalar (Bölüm 18–19):** Çok değişkenli VAR modeli (Bölüm 18) ve kod yazmadan ekonometrik analiz yapmayı sağlayan Gretl (Bölüm 19), dersin ana akışının dışında, isteğe bağlı okumalar olarak sona alınmıştır. Birden çok seri arasındaki etkileşimi incelemek isteyenler Bölüm 18'i, menülerle çalışmayı tercih edenler Bölüm 19'u ve Ek B'yi okuyabilir.

**Not —** Ders boyunca aynı veri setlerine (özellikle `AirPassengers`) farklı yöntemlerle tekrar tekrar döneceğiz. Böylece klasik modellerle yapay zeka modellerini aynı problem üzerinde karşılaştırma fırsatı bulacağız.

---

### 1.7. Laboratuvar: Yeni Bir Seriyi Baştan Sona Okumak

Bu bölümde öğrendiklerimizi, daha önce görmediğimiz bir seride tek seferde uygulayalım: seriyi tanı (1.1), bağımlılığını ölç (1.2), en basit tahmin kurallarını sına (1.3). Seri `USAccDeaths`: ABD'de 1973–1978 arasında aylık kaza sonucu ölüm sayıları. R ile birlikte gelir.

> **Uygulama 1.7 · ABD'de kaza sonucu ölümler: hangi basit kural kazanır?** (R, ~8 dk)
>
> Kodun tamamı [`Codes/R/ch01_giris.R`](../Codes/R/ch01_giris.R) dosyasındadır. RStudio'da **Console** paneline yazın (girişteki `mae()` fonksiyonunu tanımlamadıysanız önce onun satırını çalıştırın):
>
> ```r
> x <- USAccDeaths                       # incelenecek seri
> n <- length(x)
>
> # 1) Tanı: kaç gözlem, hangi aralık, en büyük değer nerede?
> n; start(x); end(x); range(x)
> time(x)[which.max(x)]
> plot(x)
>
> # 2) Bağımlılık: gecikme 1 ve gecikme 12, bir de karışık seride gecikme 1
> cor(x[-1], x[-n])
> cor(x[-(1:12)], x[-((n - 11):n)])
> set.seed(1); k <- sample(x); cor(k[-1], k[-n])
>
> # 3) Üç basit kural: 1973-1977 ile 1978'i tahmin et
> egitim <- window(x, end = c(1977, 12))
> test   <- as.numeric(window(x, start = 1978))
> c(ortalama  = mae(mean(egitim)),
>   son_deger = mae(as.numeric(tail(egitim, 1))),
>   gecen_yil = mae(as.numeric(tail(egitim, 12))))
> ```
>
> 2\. adımdaki ikinci satır, her ayı 12 ay önceki ayla eşleştirir: `x[-(1:12)]` ilk 12 gözlemi, `x[-((n - 11):n)]` son 12 gözlemi atar (Uygulama 1.2'deki `[-1]` ve `[-144]` fikrinin 12 aylık hâli). `;` ile ayrılan komutlar aynı satırda art arda çalışır (Uygulama 1.2).
>
> **Ne göreceksiniz:**
>
> - **Tanı:** 72 gözlem (1973:1–1978:12, $`T = 72`$); en küçük değer 6892, en büyük 11317. En büyük değer `1973.5`'tedir; bu, 1973'ün yarısı, yani Temmuz 1973 demektir. Grafikte her yaz tepe, her şubat dip vardır.
> - **Bağımlılık:** Gecikme 1'de korelasyon **0.709**, gecikme 12'de **0.832**. Bu seride "geçen yılın aynı ayı", "geçen ay"dan daha çok bilgi taşır. Karıştırılmış seride gecikme 1 korelasyonu −0.058'e düşer.
> - **Tahmin:** Ortalama mutlak hata ortalama kuralında **780.3**, son gözlem kuralında **778.7**, geçen yılın aynı ayı kuralında **259.5**'tir (ölüm sayısı). Son gözlem kuralı burada ortalamadan neredeyse hiç iyi değildir. Son gözlem Aralık 1977'dir (8796) ve kural bu değeri bütün 1978'e, şubattaki dip ve temmuzdaki tepe dahil, aynen taşır. Gecikme 12 korelasyonunun yüksek olması, hangi kuralın kazanacağını önceden söylüyordu.
>
> **Şimdi siz:** Aynı adımları `nottem` serisiyle (İngiltere'nin Nottingham kentinde aylık ortalama sıcaklık, °F, 1920–1939) tekrarlayın: ilk satırı `x <- nottem` yapın, 3. adımda `1977` yerine `1938`, `1978` yerine `1939` yazın. Gecikme 1 ve gecikme 12 korelasyonlarını ve üç kuralın hatalarını önce tahmin edin. Bu kez son gözlem kuralı ortalamadan iyi mi olur, kötü mü?
>
> <details><summary>Cevap</summary>
>
> 240 gözlem (1920:1–1939:12); en küçük değer 31.3, en büyük 66.5 (`1934.5`, yani Temmuz 1934). Gecikme 1 korelasyonu **0.812**, gecikme 12 korelasyonu **0.921**, karışık seride **0.001**. Hatalar: ortalama **7.3**, son gözlem **10.4**, geçen yılın aynı ayı **1.7** (°F). Bu kez son gözlem kuralı ortalamadan bile **kötüdür**: Son gözlem Aralık 1938'in soğuk değeridir (39.2 °F) ve kural bütün 1939'u, yaz ayları dahil, kış sıcaklığında tahmin eder. Sıcaklıkta trend olmadığı için ortalama (49.0 °F) en azından yılın ortasına düşer. Geçen yılın aynı ayı ise mevsim desenini taşıdığı için açık ara kazanır. Ders: Hangi basit kuralın işe yarayacağı serinin yapısına (trend var mı, mevsimsellik ne kadar güçlü?) bağlıdır. Bu yüzden iş akışı (1.5) her zaman seriyi tanımakla başlar ve her model, bu basit kurallarla karşılaştırılarak değerlendirilir (Bölüm 8 ve 16).
>
> </details>

---

[İçindekiler](../Course_notes.md) · [2. Zaman Serisinin Temel Kavramları ve Bileşenleri →](02_zaman_serisinin_temel_kavramlari_ve_bilesenleri.md)
