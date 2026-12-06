[İçindekiler](../Course_notes.md) · [← 14. TimeSeriesSplit: Zaman Serisinde Çapraz Doğrulama](14_timeseriessplit_zaman_serisinde_capraz_dogrulama.md) · [16. Zaman Serisi Tahmininde 10 Altın Kural →](16_zaman_serisi_tahmininde_10_altin_kural.md)

## 15. Anomali Tespiti ve Optuna ile Hiperparametre Optimizasyonu

Bölüm 7–14'te bir serinin gelecekteki değerlerini istatistik ve yapay zekâ modelleriyle tahmin ettik. Bölüm 9'da Prophet'ın her tahminin çevresine bir **belirsizlik aralığı** çizdiğini, Bölüm 14'te ise modelleri zamanın sırasını bozmadan doğrulamayı gördük. Bu bölümde öğrendiklerimizi bir araya getirip tahmin fikrini tersinden kullanacağız. Model "normalde ne olması gerektiğini" söyler; gözlenen değer bu beklentiden belirgin biçimde saparsa bir **anomali** (*anomaly*) yakalamış oluruz.

Bilgisayar mühendisliğinde anomali tespitinin en sık karşılaşılan iki uygulaması bu bölümün iki örneğini oluşturur:

- **Ağ güvenliği:** Bir web sunucusuna gelen trafikteki ani sıçrama bir DDoS saldırısı, gece yarısı gündüz düzeyinde trafik bir port taraması, olağan dışı miktarda giden veri ise bir veri sızdırma olabilir. Güvenlik operasyon merkezlerinde (SOC, *security operations center*) bu tür alarmları bir analist inceler.
- **Kestirimci bakım** (*predictive maintenance*): Fabrikadaki bir pompanın titreşimi rulman aşındıkça yavaş yavaş artar. Arızadan günler önce verilen bir uyarı, plansız duruşu planlı bir bakıma çevirir.

Bölümün ikinci konusu **Optuna**'dır. Her anomali dedektörünün eşik, pencere uzunluğu gibi ayarları vardır. Bunları elle denemek yerine sistemli biçimde arayan bir kütüphane kullanacağız. Aynı araçla Bölüm 9'daki Prophet modelinin ayarlarını da seçeceğiz.

**Önce sonucu görelim.** İlk akla gelen dedektörü, Ek B.5'teki "üç sigma kuralını", bir web sunucusunun istek sayısına uygulayalım. Eğitim haftalarının ortalamasından 3 standart sapmadan fazla uzaklaşan her 5 dakikalık dilimde alarm verelim. Sonra test haftasındaki beş olayın kaçında alarm çaldığına bakalım:

```python
import pandas as pd

ag = pd.read_csv("data/ag_trafigi.csv", parse_dates=["zaman"])
egitim, test = ag["zaman"] < "2025-03-17", ag["zaman"] >= "2025-03-24"
ort, ss = ag.loc[egitim, "istek"].mean(), ag.loc[egitim, "istek"].std()
ag["alarm"] = ((ag["istek"] - ort) / ss).abs() > 3            # klasik üç sigma kuralı
t = ag[test]
olaylar = t[t["etiket"] == 1]
print(olaylar.groupby([olaylar["zaman"].dt.strftime("%d.%m"), "olay"])["alarm"].any())   # olayda en az bir alarm?
print("yanlış alarm (dilim):", int((t["alarm"] & (t["etiket"] == 0)).sum()))
```

```text
zaman  olay
25.03  ddos         True
26.03  kesinti     False
27.03  tarama      False
28.03  sizdirma    False
29.03  ddos         True
Name: alarm, dtype: bool
yanlış alarm (dilim): 2
```

Üç sigma kuralı yalnızca iki DDoS saldırısını yakalar. Trafiğin sıfıra indiği kesintiyi, gece yarısı yapılan taramayı ve istek sayısını hiç değiştirmeyen veri sızdırmasını kaçırır. Bölümün sonunda (15.7.5) aynı test haftasında beş olayın beşini de ilk dilimlerinde yakalayan ve **hiç yanlış alarm vermeyen** bir dedektöre ulaşacağız. Üstelik bu dedektör de birkaç satırlık, açıklanabilir bir istatistik yöntemidir. Aradaki farkı üç fikir yaratır: "olağan"ı takvimin aynı saatiyle tanımlamak (15.4.3), doğru değişkene bakmak (giden veri) ve eşiği sistemli biçimde seçmek (15.7).

**Bölümün akışı** baştan sona koda dayanır:

1. Veriyi yükleyip çizeceğiz ve olayların nerede olduğuna bakacağız (15.2).
2. Basitten karmaşığa beş dedektör kuracağız ve hepsini aynı ölçülerle karşılaştıracağız (15.3–15.6).
3. Dedektörlerin ayarlarını Optuna ile seçip test haftasında sınayacağız (15.7).
4. Bir pompanın titreşim verisinde arızayı günler önceden haber vermeye çalışacağız (15.8).
5. Test haftasına kendi saldırınızı ekleyip dedektörleri bu saldırıyla sınayacaksınız (15.9).

Her yöntemin matematiği **"Matematiğini merak edenler için"** başlıklı katlanır kutulardadır. Kodu çalıştırıp sonuçları yorumlamak için bu kutuları okumak gerekmez.

**Açıklama:** Bölümde iki **sentetik** (benzetimle üretilmiş) veri seti kullanılır: 5 dakikalık ağ trafiği ve saatlik makine sensörü ölçümleri. Gerçek verilerde hangi anın anomali olduğu çoğu zaman bilinmez; sentetik veride ise her olayın yeri ve türü bilindiği için dedektörlerin başarısı sayıyla ölçülebilir. Gerçek veri setleri 15.10'da listelenmiştir.

> **Kod dosyası:** [`Codes/python/ch15_anomali_tespiti.py`](../Codes/python/ch15_anomali_tespiti.py) · [Notebook](../Codes/notebooks/ch15_anomali_tespiti.ipynb) · [![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch15_anomali_tespiti.ipynb) · Veri üretimi: [`Codes/python/ch15_veri_uretimi.py`](../Codes/python/ch15_veri_uretimi.py)
>
> Kurulum: `pip install prophet optuna`. Bölümdeki çıktılar Prophet 1.5.0, Optuna 5.1.0 ve scikit-learn 1.8.0 ile alınmıştır.

---

### 15.1. Anomali Nedir?

**Anomali** ya da aykırı değer (*outlier*), serinin olağan davranışından belirgin biçimde sapan gözlem ya da gözlem grubudur (Bölüm 1.3). Tanımdaki kilit kelime **olağan**dır: Bir değerin anomali olup olmadığı, ona hangi bağlamda bakıldığına bağlıdır. Saat 14.00'te 800 istek sıradandır; aynı sayı saat 03.00'te dikkat çekicidir.

Zaman serilerinde dört tür anomali ayırt edilir:

| Tür | Tanım | Ağ trafiği örneği | Makine örneği |
| --- | --- | --- | --- |
| **Nokta** (*point*) | Tek bir gözlem (ya da çok kısa bir dilim) tüm seriye göre uç değerdir | DDoS: istek sayısı birkaç dakikada 3–6 katına çıkar | Sensörün tek bir hatalı ölçümü |
| **Bağlamsal** (*contextual*) | Değerin kendisi olağandır, ama o zaman için olağan değildir | Gece 03.00'te gündüz düzeyinde trafik (port taraması) | Makine boştayken yüksek sıcaklık |
| **Toplu** (*collective*) | Tek tek bakıldığında sıradan görünen gözlemler birlikte olağan dışı bir desen oluşturur | Saatlerce süren, olağanın birkaç katı giden veri (veri sızdırma) | Titreşimin günlerce yavaşça artması |
| **Kalıcı değişim** (*change point*) | Serinin düzeyi ya da yapısı bir andan sonra kalıcı olarak değişir | Yeni bir uygulama sürümüyle trafiğin kalıcı artışı | Bakımdan sonra yeni bir çalışma düzeyi |

Kalıcı değişimleri tespit etmek Bölüm 17.6'nın konusudur. Bu bölümde ilk üç türe odaklanıyoruz.

![Ağ trafiğinde dört anomali türü](../images/ch15_anomali_turleri.svg)

*Şekil 15.1 — Test haftasından dört kesit. (a) DDoS istek sayısını birkaç kat artırır. (b) Hizmet kesintisinde trafik sıfıra yaklaşır; anomali yalnızca yukarı yönlü değildir. (c) Gece yarısı taramasındaki 800 istek gündüz için olağandır; olağan dışı olan, saatidir. (d) Veri sızdırmada istek sayısı değişmez, giden veri 3–4 katına çıkar: Anomali başka bir değişkendedir.*

**Günlük hayattan bir örnek:** Banka, kartınızla yapılan 2000 liralık bir alışverişi öğle saatinde ve yaşadığınız şehirde sorunsuz onaylar. Aynı tutar gece saat 03.00'te başka bir ülkeden çekilirse işlem durdurulur ve size mesaj gelir. Tutar aynıdır; banka **bağlama** bakar.

**Anomali her zaman saldırı ya da arıza değildir.** Bir kampanya günündeki trafik artışı da olağan dışıdır ama zararsızdır. Dedektörün görevi olağan dışı olanı bulmaktır; ne olduğuna analist ya da bakım mühendisi karar verir. Bu yüzden iyi bir dedektör az ve anlamlı alarm üretir.

**Bu bölümdeki dedektörlerin hiçbiri eğitimde etiket kullanmaz.** Gerçek hayatta saldırılar nadirdir ve çoğu zaman sonradan fark edilir; elimizde "şu an saldırı vardı" diye işaretlenmiş yeterli örnek bulunmaz. Dedektörler bu yüzden yalnızca **olağan davranışı** öğrenir ve ondan sapmaları arar. Etiketler yalnızca iki yerde kullanılır: Doğrulama haftasında ayar seçerken (15.7) ve test haftasında başarıyı ölçerken.

---

### 15.2. Veri: Ağ Trafiği ve Makine Sensörü

**Ağ trafiği** ([`data/ag_trafigi.csv`](../data/ag_trafigi.csv)), bir web sunucusunun 3–30 Mart 2025 arasındaki 5 dakikalık ölçümleridir (4 hafta, 8064 satır):

| Sütun | Anlamı |
| --- | --- |
| `zaman` | 5 dakikalık dilimin başlangıcı |
| `istek` | Dilim içinde gelen istek sayısı |
| `giden_mb` | Sunucudan çıkan veri (MB) |
| `olay` | Olayın türü: `ddos`, `kesinti`, `tarama`, `sizdirma`; olağan dilimlerde boş |
| `etiket` | 1: olay var, 0: olağan |

Olağan trafiğin iki mevsimselliği vardır: Gün içinde öğle ve akşam saatlerinde iki tepe yapar, hafta sonu hafta içinin yaklaşık %65'idir. Dört hafta boyunca da hafif bir büyüme vardır. 4 hafta zamana göre üç döneme ayrılır (Bölüm 8.1.1):

| Dönem | Tarih | Satır | Olaylar (başlangıç, süre) |
| --- | --- | --- | --- |
| Eğitim | 3–16 Mart | 4032 | DDoS (7 Mart 14.00, 40 dk) · kesinti (12 Mart 10.30, 25 dk) |
| Doğrulama | 17–23 Mart | 2016 | kesinti (18 Mart 15.00, 20 dk) · DDoS (19 Mart 19.30, 30 dk) · tarama (21 Mart 02.30, 45 dk) · sızdırma (22 Mart 01.00, 150 dk) |
| Test | 24–30 Mart | 2016 | DDoS (25 Mart 13.00, 35 dk) · kesinti (26 Mart 11.00, 15 dk) · tarama (27 Mart 03.10, 40 dk) · sızdırma (28 Mart 00.30, 180 dk) · DDoS (29 Mart 21.00, 25 dk) |

- **Eğitim** dönemi olağan davranışı öğrenmek için kullanılır. İçinde iki olay vardır: Gerçek hayatta "tertemiz" bir geçmiş nadiren bulunur ve dedektör buna dayanıklı olmalıdır.
- **Doğrulama** dönemi eşik ve ayar seçimi içindir (15.7).
- **Test** dönemine ayarlar sabitlendikten sonra yalnızca **bir kez** bakılır.

8064 satırın yalnızca 121'i (%1.5) etiketlidir. Anomali tespitinin temel güçlüğü budur: Sınıflar çok dengesizdir.

![Sentetik ağ trafiği ve dönemler](../images/ch15_ag_trafigi.svg)

*Şekil 15.2 — Dört haftalık ağ trafiği. Üstte istek sayısı, altta giden veri. Mavi zemin eğitim, sarı doğrulama, pembe test dönemidir; kırmızı noktalar etiketli olay satırlarıdır. Gece taraması ve sızdırma, üst grafikte gözle neredeyse fark edilmez.*

**Makine sensörü** ([`data/makine_sensor.csv`](../data/makine_sensor.csv)), bir pompanın 6 Ocak – 5 Mart 2025 arasındaki saatlik ölçümleridir (1401 satır): `sicaklik_c` (°C), `titresim_mm_s` (titreşim hızı, mm/s RMS) ve `durum`. Sıcaklık ve titreşim günlük yükle birlikte salınır. 26 Ocak 13.00'te sensör tek bir hatalı ölçüm verir (`sensor_hatasi`); bu bir arıza **değildir**. 22 Şubat'tan itibaren rulman aşınmasıyla titreşim üstel olarak artar (`bozulma`) ve pompa 5 Mart 08.00'de arızalanır (`ariza`). Bozulmanın başlangıcından arızaya 272 saat vardır. Makine verisi 15.8'de kullanılır.

Veri setleri depoda hazırdır. Nasıl üretildikleri [`ch15_veri_uretimi.py`](../Codes/python/ch15_veri_uretimi.py) dosyasında adım adım görülebilir. Dosyadaki `OLAYLAR` listesi değiştirilerek kendi senaryonuzu kurabilirsiniz.

```python
import numpy as np
import pandas as pd

ag = pd.read_csv("data/ag_trafigi.csv", parse_dates=["zaman"])
ag["olay"] = ag["olay"].fillna("")                    # boş hücreler NaN olarak okunur
egitim = ag["zaman"] < "2025-03-17"
dogrulama = (ag["zaman"] >= "2025-03-17") & (ag["zaman"] < "2025-03-24")
test = ag["zaman"] >= "2025-03-24"
print(egitim.sum(), dogrulama.sum(), test.sum())      # 4032 2016 2016
```

---

### 15.3. Değerlendirme: Doğru Alarm ve Yanlış Alarm

Tahmin modellerini MAE, RMSE gibi hata metrikleriyle ölçtük (Bölüm 8). Bir anomali dedektörü ise her zaman dilimi için "alarm" ya da "alarm yok" der. Bu ikili kararlar gerçek etiketle karşılaştırılarak bir **karışıklık matrisi** (*confusion matrix*) kurulur:

| | Alarm **yok** | Alarm **var** |
| --- | --- | --- |
| **Olağan** dilim | Doğru negatif (TN) | **Yanlış alarm** (FP, *false positive*) |
| **Olay** dilimi | **Kaçırılan olay** (FN, *false negative*) | Doğru alarm (TP, *true positive*) |

Bu dört sayıdan, her biri bir soruya cevap veren üç ölçü türetilir:

| Ölçü | Cevapladığı soru | Hesap |
| --- | --- | --- |
| **precision** (kesinlik) | Verdiğim alarmların ne kadarı gerçek? | doğru alarm / verilen tüm alarmlar |
| **recall** (duyarlılık) | Gerçek olay dilimlerinin ne kadarını yakaladım? | doğru alarm / gerçekteki tüm olay dilimleri |
| **F1** | İkisi birlikte ne kadar iyi? | precision ile recall'un harmonik ortalaması |

F1, iki ölçüden biri sıfıra yaklaşırsa kendisi de sıfıra yaklaşır. Bu yüzden "çok alarm verip her şeyi yakalayan" ya da "hiç alarm vermeyen" bir dedektöre yüksek puan vermez. Derste İngilizce adlar kullanılır, çünkü kütüphanelerdeki fonksiyonların adları da bunlardır: `precision_score`, `recall_score`, `f1_score`.

<details><summary>Matematiğini merak edenler için</summary>

```math
\text{precision} = \frac{TP}{TP + FP}, \qquad
\text{recall} = \frac{TP}{TP + FN}, \qquad
F_1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
```

$TP$: doğru alarm, $FP$: yanlış alarm, $FN$: kaçırılan olay dilimi sayısı. Harmonik ortalama küçük olan değere yakın durur: precision 1.0, recall 0.1 ise aritmetik ortalama 0.55, $F_1$ ise 0.18'dir.

</details>

**Doğruluk (accuracy) neden yanıltır?** Doğrulama döneminin 2016 diliminden yalnızca 49'u olaydır. **Hiç alarm vermeyen** bir dedektör 1967 dilimi doğru sınıflar ve %97.6 doğruluk alır, ama tek bir saldırıyı bile yakalamaz. Dengesiz sınıflarda doğruluk yerine precision, recall ve F1 raporlanır.

**Olay bazlı ölçüler.** Bir saldırı 30 dakika (6 dilim) sürüyorsa, analist açısından ilk dilimde alarm almak, 6 dilimin hepsinde almaktan daha önemlidir. Bu yüzden nokta bazlı ölçülerin yanına üç olay bazlı ölçü eklenir:

- **Yakalanan olay:** İçindeki dilimlerden en az birinde alarm verilen olay sayısı (ör. 4/5).
- **Gecikme:** Olayın başlangıcından ilk alarma kadar geçen süre (dakika).
- **Yanlış alarm sayısı:** Hiçbir olaya değmeyen ardışık alarm blokları. Analistin boşuna incelemek zorunda kaldığı vaka sayısı budur. Bu sayı büyüdükçe **alarm yorgunluğu** (*alarm fatigue*) başlar ve gerçek alarmlar da gözden kaçmaya başlar.

İki hata türünün **maliyeti** farklıdır. Bir SOC'de kaçırılan bir veri sızdırması, onlarca yanlış alarmdan pahalıya patlayabilir; bir fabrikada ise her yanlış alarm hattın durması demekse, eşik daha yüksek tutulur. Hangi ölçünün öne çıkacağı bu maliyetlere göre seçilir (Bölüm 16.9).

Bölümün kod dosyasındaki `degerlendir()` fonksiyonu bütün bu ölçüleri birlikte döndürür.

> **Uygulama 15.3 · Karışıklık matrisini ve F1'i elle doğrulayın** (Python, ~3 dk)
>
> On dilimlik küçük bir örnek: Dilim 3–5'te bir saldırı, dilim 9'da kısa bir başka saldırı var. Dedektör 4, 5 ve 7. dilimlerde alarm veriyor.
>
> ```python
> from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score
> etiket = [0, 0, 1, 1, 1, 0, 0, 0, 1, 0]      # 1: gerçekten saldırı var
> alarm  = [0, 0, 0, 1, 1, 0, 1, 0, 0, 0]      # 1: dedektör alarm verdi
> print(confusion_matrix(etiket, alarm))       # satır: gerçek (0, 1) · sütun: alarm (0, 1)
> print("precision:", round(precision_score(etiket, alarm), 3),
>       "recall:", round(recall_score(etiket, alarm), 3),
>       "F1:", round(f1_score(etiket, alarm), 3),
>       "accuracy:", accuracy_score(etiket, alarm))
> ```
>
> **Ne göreceksiniz:**
>
> ```text
> [[5 1]
>  [2 2]]
> precision: 0.667 recall: 0.5 F1: 0.571 accuracy: 0.7
> ```
>
> Matrisin sağ üst köşesi (1) dilim 7'deki yanlış alarm, sol alt köşesi (2) kaçırılan dilim 3 ve 9'dur. Elle: precision $= 2/(2+1) = 0.667$, recall $= 2/(2+2) = 0.5$, $F_1 = 2 \cdot 0.667 \cdot 0.5 / (0.667 + 0.5) = 0.571$. Olay bazında bakılırsa iki olaydan biri (3–5) yakalanmış, gecikme 1 dilimdir (5 dakika).
>
> **Şimdi siz:** İki uç dedektörü deneyin: Her dilimde alarm veren (`[1]*10`) ve hiç alarm vermeyen (`[0]*10`). Hangisinin doğruluğu daha yüksektir? Hangisinin F1'i? (`precision_score` ve `f1_score` içine `zero_division=0` ekleyin.)
>
> <details><summary>Cevap</summary>
>
> ```text
> hep alarm precision: 0.4 recall: 1.0 F1: 0.571 accuracy: 0.4
> hiç alarm precision: 0.0 recall: 0.0 F1: 0.0 accuracy: 0.6
> ```
>
> Hiç alarm vermeyen dedektörün doğruluğu (0.6) daha yüksektir, ama hiçbir saldırıyı yakalamaz ve F1'i 0'dır. Her yerde alarm veren dedektör bütün olayları yakalar (recall 1.0), ama alarmlarının %60'ı boşunadır. İkisi de işe yaramaz; F1 bu durumu, doğruluk ise yalnızca birincisini gösterir.
>
> </details>

---

### 15.4. İstatistiksel Yöntemler: Eşikler ve Profiller

En basit dedektörler, olağan davranışı birkaç istatistikle (ortalama, standart sapma, medyan) özetler ve bu özetten fazla sapan gözlemlerde alarm verir.

#### 15.4.1. Küresel z-Skoru

Ek B.5'teki üç sigma kuralını hatırlayalım: Bir gözlemin ortalamadan kaç standart sapma uzakta olduğu z-skoruyla ölçülür.

```math
z_t = \frac{y_t - \overbrace{\bar{y}}^{\text{eğitim ortalaması}}}{\underbrace{s}_{\text{eğitim standart sapması}}}, \qquad |z_t| > 3 \;\Rightarrow\; \text{alarm}
```

**Ne anlatıyor?** Eğitim döneminin tamamından tek bir ortalama ve tek bir standart sapma hesaplanır; her yeni gözlem bu iki sayıyla karşılaştırılır.

Burada $y_t$, $t$ dilimindeki istek sayısıdır; $\bar{y}$ (*y çizgi*) ve $s$ eğitim döneminin ortalaması ve standart sapmasıdır. Ok işareti "ise" diye okunur: Koşul sağlanırsa alarm verilir.

Formül koda üç satırda çevrilir:

```python
ort, ss = ag.loc[egitim, "istek"].mean(), ag.loc[egitim, "istek"].std()   # 356.8 ve 204.8
z_kuresel = (ag["istek"] - ort) / ss
alarm_kuresel = z_kuresel.abs() > 3                    # True: alarm
print("Küresel z  doğrulama:", degerlendir(ag.loc[dogrulama, "etiket"], alarm_kuresel[dogrulama]))
```

Alarm için istek sayısının $356.8 + 3 \cdot 204.8 \approx 971$'i aşması ya da negatif bir değere inmesi gerekir. Doğrulama döneminde sonuç şudur:

```text
Küresel z  doğrulama: {'precision': 1.0, 'recall': 0.122, 'F1': 0.218, 'olay': '1/4', 'yanlis_alarm': 0, 'gecikme_dk': 0.0}
```

Yalnızca DDoS yakalanır. Kesintide istek sıfıra iner, ama alt sınır negatif olduğu için alarm çıkmaz. Gece taramasındaki 800 istek de eşiğin altındadır. Küresel z-skoru günlük döngüyü bilmez: Gece ile gündüzü aynı ölçüyle değerlendirir.

#### 15.4.2. Kayan z-Skoru

Günlük döngüyü hesaba katmanın ilk yolu, ortalama ve standart sapmayı **yalnızca yakın geçmişten** hesaplamaktır. Formül aynıdır; yalnızca $\bar{y}$ ve $s$, son 12 dilimden (1 saat) bulunur. O anki dilim bu pencereye girmez; yalnızca geçmiş kullanılır (`shift(1)`, Bölüm 10.1.5'teki sızıntı uyarısı).

```python
gecmis = ag["istek"].shift(1).rolling(12)            # son 12 dilim, o anki dilim hariç
z_kayan = (ag["istek"] - gecmis.mean()) / gecmis.std()
alarm_kayan = z_kayan.abs() > 3
```

```text
Kayan z    doğrulama: {'precision': 0.061, 'recall': 0.082, 'F1': 0.07, 'olay': '3/4', 'yanlis_alarm': 59, 'gecikme_dk': 0.0}
```

Dört olaydan üçünün başlangıcı yakalanır, ama bir haftada **59 yanlış alarm** çıkar ve precision 0.061'e düşer. Bunun iki nedeni vardır:

1. **Pencere çok dar ve gürültülü:** 12 dilimin standart sapması bazen çok küçük çıkar ve olağan bir dalgalanma bile 3 standart sapmayı aşar.
2. **Anomali kendi referansını zehirler:** DDoS'un ilk dilimi alarm verir, ama birkaç dilim sonra pencere saldırı değerleriyle dolar. "Olağan" saldırının kendisi olur ve alarm susar. Recall bu yüzden çok düşüktür (0.082).

Kayan pencere hızlı değişimleri yakalar, ama "olağan nedir?" sorusuna güvenilir bir cevap veremez.

#### 15.4.3. Mevsimsel Profil ve Dayanıklı z-Skoru

Daha iyi bir cevap için olağan davranışı **takvimin aynı dilimiyle** karşılaştırırız: Pazartesi 03.00'ü, eğitim dönemindeki bütün hafta içi 03.00–03.30 dilimleriyle; Cumartesi 20.00'yi, eğitim dönemindeki hafta sonu 20.00–20.30 dilimleriyle. Bu, Bölüm 2'deki mevsimsel bileşen fikrinin bir tablo hâlidir. Bu tabloya **mevsimsel profil** denir.

Tarif dört adımdır:

1. Her satıra bir **takvim dilimi** verilir: hafta içi mi hafta sonu mu, günün hangi yarım saati. Toplam 2 × 48 = 96 dilim olur.
2. Eğitim döneminde her dilim için istek sayısının (log ölçekte) **medyanı** ve **MAD**'ı hesaplanır. MAD (*median absolute deviation*), değerlerin medyandan ne kadar saptığının medyanıdır; standart sapmanın dayanıklı karşılığıdır.
3. Her gözlem için dayanıklı z-skoru bulunur: (log değer − dilimin medyanı) / (1.4826 × dilimin MAD'ı).
4. Aynı hesap `giden_mb` için de yapılır. İki z-skorundan biri $k$'yi aşarsa alarm verilir.

```python
def profil_z(veri, sutun, egitim_maskesi, dilim_dk=30):
    anahtar = pd.DataFrame({"hs": veri["zaman"].dt.dayofweek >= 5,          # 1. takvim dilimi
                            "dilim": (veri["zaman"].dt.hour * 60 + veri["zaman"].dt.minute) // dilim_dk})
    x = np.log1p(veri[sutun])                                              # log ölçek
    tablo = pd.DataFrame({"x": x, **anahtar})[egitim_maskesi]
    med = tablo.groupby(["hs", "dilim"])["x"].median().rename("med")      # 2. dilim medyanı
    mad = tablo.groupby(["hs", "dilim"])["x"].apply(lambda v: (v - v.median()).abs().median()).rename("mad")
    birlesik = anahtar.join(med, on=["hs", "dilim"]).join(mad, on=["hs", "dilim"])
    return (x - birlesik["med"]) / (1.4826 * birlesik["mad"])             # 3. dayanıklı z

z_istek = profil_z(ag, "istek", egitim)
z_bayt = profil_z(ag, "giden_mb", egitim)
alarm_profil = (z_istek.abs() > 4) | (z_bayt.abs() > 4)                   # 4. biri aşarsa alarm
```

Tarifin her seçiminin pratik bir gerekçesi vardır:

- **Medyan ve MAD, eğitimdeki saldırılardan etkilenmez.** 7 Mart'taki DDoS ortalamayı ve standart sapmayı yukarı çeker, medyanı ve MAD'ı neredeyse hiç değiştirmez. Bu yüzden "tertemiz" bir eğitim dönemi gerekmez.
- **Log ölçek, gece ile gündüzü aynı eşikle ölçmeyi sağlar.** Gündüz 700 ± 60, gece 150 ± 15 istek vardır; log ölçekte iki dalgalanma yaklaşık aynı büyüklüğe iner (Bölüm 9.1.4). `log1p` sıfır değerinde de tanımlıdır.
- **Yarım saat, dilim başına yeterli gözlem bırakır.** 5 dakikalık dilimlerde her hafta içi slotunda yalnızca 10 gözlem olurdu; yarım saatte hafta içi 60, hafta sonu 24 gözlem kalır.
- **1.4826 katsayısı**, MAD'ı standart sapma ölçeğine çevirir. Böylece "$k = 4$" alışılmış "4 standart sapma" anlamına gelir.

<details><summary>Matematiğini merak edenler için</summary>

```math
z_t = \frac{\log(1 + y_t) - m_{d(t)}}{1.4826 \cdot \text{MAD}_{d(t)}}, \qquad
\text{MAD}_d = \operatorname{medyan}\big(\,|x_i - m_d|\,\big)
```

$d(t)$: $t$ anının takvim dilimi · $m_d$: eğitimde $d$ dilimine düşen log değerlerin ($x_i$) medyanı. Veri normal dağılıyorsa $1.4826 \cdot \text{MAD}$ standart sapmaya eşittir. Medyan, gözlemlerin yarısından azı bozuk olduğu sürece "olağan" değeri göstermeye devam eder; ortalama ise tek bir uç değerle istenen yere çekilebilir.

</details>

![Mevsimsel profil bandı](../images/ch15_profil_bandi.svg)

*Şekil 15.3 — 26–27 Mart. Kesikli çizgi aynı yarım saatin eğitim medyanı, mavi bant $\pm 4$ dayanıklı standart sapmadır. Saat 03.10'daki tarama, gün içinde olağan olan 800 isteğe ulaşır ama gece bandının çok üstündedir.*

$k = 4$ eşiğiyle doğrulama sonucu ve değişkenlerin ayrı ayrı katkısı şöyledir:

```text
Profil z   doğrulama: {'precision': 0.831, 'recall': 1.0, 'F1': 0.907, 'olay': '4/4', 'yanlis_alarm': 10, 'gecikme_dk': 0.0}
  yalnız istek  {'precision': 0.792, 'recall': 0.388, 'F1': 0.521, 'olay': '3/4', 'yanlis_alarm': 5, 'gecikme_dk': 0.0}
  yalnız bayt   {'precision': 0.878, 'recall': 0.878, 'F1': 0.878, 'olay': '3/4', 'yanlis_alarm': 6, 'gecikme_dk': 0.0}
```

Dört olayın hepsi ilk dilimlerinde yakalanır ve F1 0.907'ye çıkar. Yalnızca istek sayısına bakan profil sızdırmayı göremez; yalnızca giden veriye bakan profil ise DDoS'u kaçırır (saldırıda istek başına giden veri küçüldüğü için toplam bayt olağan kalır). **Bir saldırı türü yalnızca bir değişkende iz bırakabilir**; bu yüzden birden çok değişkeni izlemek gerekir.

> **Uygulama 15.4 · Küresel z-skoru ile profil yöntemini olay olay karşılaştırın** (Python, ~5 dk)
>
> İki dedektörü doğrulama dönemindeki her olay türü için ayrı değerlendirelim. Tablodaki sayı, o olayın dilimlerinden ne kadarında alarm verildiğidir (1.0: hepsinde).
>
> ```python
> import numpy as np
> import pandas as pd
> ag = pd.read_csv("data/ag_trafigi.csv", parse_dates=["zaman"]).fillna({"olay": ""})
> egitim = ag["zaman"] < "2025-03-17"
> dogr = (ag["zaman"] >= "2025-03-17") & (ag["zaman"] < "2025-03-24")
> # (1) küresel z: eğitimin ortalaması ve standart sapması
> z = (ag["istek"] - ag.loc[egitim, "istek"].mean()) / ag.loc[egitim, "istek"].std()
> # (2) profil: her (hafta sonu mu, yarım saat) dilimi için eğitimdeki medyan ve MAD (log ölçekte)
> ag["hs"] = ag["zaman"].dt.dayofweek >= 5
> ag["dilim"] = (ag["zaman"].dt.hour * 60 + ag["zaman"].dt.minute) // 30
> ag["x"] = np.log1p(ag["istek"])
> ozet = ag[egitim].groupby(["hs", "dilim"])["x"].agg(
>     med="median", mad=lambda v: (v - v.median()).abs().median())
> ag = ag.join(ozet, on=["hs", "dilim"])
> zp = (ag["x"] - ag["med"]) / (1.4826 * ag["mad"])
> ag["kuresel"], ag["profil"] = z.abs() > 3, zp.abs() > 4
> d = ag[dogr]
> print(d[d["olay"] != ""].groupby("olay")[["kuresel", "profil"]].mean().round(2))
> print("olay dışı alarm:", int(d.loc[d["olay"] == "", "kuresel"].sum()), int(d.loc[d["olay"] == "", "profil"].sum()))
> ```
>
> `groupby(["hs", "dilim"])` 96 takvim dilimi oluşturur; `agg` her dilim için medyanı ve MAD'ı hesaplar. `join` bu iki sütunu her satıra kendi diliminin değeriyle ekler.
>
> **Ne göreceksiniz:**
>
> ```text
>           kuresel  profil
> olay
> ddos          1.0     1.0
> kesinti       0.0     1.0
> sizdirma      0.0     0.0
> tarama        0.0     1.0
> olay dışı alarm: 0 5
> ```
>
> Profil kesinti ve taramayı da yakalar; küresel z yalnızca DDoS'u görür. Sızdırmayı ikisi de göremez, çünkü ikisi de yalnızca `istek` sütununa bakıyor. Profil yöntemi bunun karşılığında 5 olağan dilimde de alarm verir.
>
> **Şimdi siz:** Profil hesabını `giden_mb` için de yapın ve iki sütundan biri eşiği aştığında alarm verin (`|`: "veya"). Önce tahmin edin: Hangi olay yakalanmaya başlar? Yanlış alarm sayısı ne olur?
>
> <details><summary>Cevap</summary>
>
> Profil kodunu bir `for sutun in ["istek", "giden_mb"]:` döngüsüne alıp iki alarmı `|` ile birleştirince:
>
> ```text
>           z_istek  z_giden_mb  ikisi
> olay
> ddos          1.0         0.0    1.0
> kesinti       1.0         1.0    1.0
> sizdirma      0.0         1.0    1.0
> tarama        1.0         1.0    1.0
> olay dışı alarm: {'z_istek': 5, 'z_giden_mb': 6, 'ikisi': 10}
> ```
>
> Sızdırma artık tamamen yakalanır, ama iki dedektörün yanlış alarmları da toplanır (5 + 6 = 10 dilim). DDoS'u yalnızca istek profili, sızdırmayı yalnızca bayt profili görür. Değişken eklemek recall'u artırır, precision'ı biraz düşürür; eşiği yükseltmek bu dengeyi geri kurar (15.7).
>
> </details>

#### 15.4.4. Analistin Ekranı: Alarm Listesi

F1 gibi ölçüler dedektörü karşılaştırmak içindir. Bir SOC analistinin önüne ise bir **alarm listesi** gelir: Her satır, ardışık alarmlardan oluşan bir vakadır. Profil dedektörünün ($k = 4$) doğrulama haftasında ürettiği listeyi çıkaralım:

```python
d = ag[dogrulama].assign(alarm=alarm_profil, z_istek=z_istek, z_bayt=z_bayt)
d["blok"] = (d["alarm"] != d["alarm"].shift()).cumsum()          # ardışık alarmlar aynı blok numarasını alır
en_uc = lambda v: v.iloc[v.abs().argmax()]                        # bloktaki mutlak değerce en büyük z (işaretiyle)
liste = (d[d["alarm"]].groupby("blok")
         .agg(baslangic=("zaman", "min"), dilim=("zaman", "size"),
              z_istek=("z_istek", en_uc), z_bayt=("z_bayt", en_uc), olay=("olay", "max")))
liste["olay"] = liste["olay"].replace("", "— yanlış alarm")
print(liste.round(1).to_string(index=False))
```

```text
          baslangic  dilim  z_istek  z_bayt           olay
2025-03-18 15:00:00      4    -35.9   -17.4        kesinti
2025-03-19 04:00:00      1     -4.8    -3.0 — yanlış alarm
2025-03-19 19:30:00      6     15.8     2.9           ddos
2025-03-21 02:30:00      9     14.8    -9.8         tarama
2025-03-21 16:10:00      1     -1.2    -4.2 — yanlış alarm
2025-03-22 01:00:00     30     -3.1    27.3       sizdirma
2025-03-22 19:55:00      1     -4.8    -0.5 — yanlış alarm
2025-03-22 20:05:00      1      6.0     5.8 — yanlış alarm
2025-03-22 20:30:00      1      3.0     4.0 — yanlış alarm
2025-03-22 20:55:00      1      5.2     3.9 — yanlış alarm
2025-03-22 21:40:00      1      2.8     4.3 — yanlış alarm
2025-03-23 13:30:00      1      1.5     4.5 — yanlış alarm
2025-03-23 20:15:00      1      3.0     4.0 — yanlış alarm
2025-03-23 22:10:00      1     -4.3    -1.0 — yanlış alarm
```

Listeyi bir analist gibi okuyalım:

- **z-skorlarının işareti olayın türünü ele verir.** Kesintide iki değişken de çok negatiftir (trafik çöktü). DDoS'ta yalnızca istek yükselir. Taramada istek yükselir, giden veri düşer: çok istek, az yanıt. Sızdırmada istek olağan, giden veri çok yüksektir. Analist yalnızca bu iki sütuna bakarak neyi incelemesi gerektiğini tahmin edebilir.
- **Gerçek olaylar uzun ve şiddetlidir; yanlış alarmlar kısa ve sınırdadır.** Dört gerçek olayda en büyük $|z|$ 14.8 ile 35.9 arasındadır ve olaylar 4–30 dilim sürer. On yanlış alarmın hepsi tek dilimliktir ve $|z|$ 4 ile 6 arasında kalır.
- **Yanlış alarmların sekizi hafta sonundadır, beşi Cumartesi akşamı.** Hafta sonu dilimlerinde yalnızca 24 eğitim gözlemi vardır; profil hafta sonunu hafta içinden daha az güvenilir öğrenir.

İkinci gözlem pratik bir öneri verir: Eşiği 4'ten biraz yukarı çekmek ya da en az iki ardışık dilim şartı koymak yanlış alarmları eler. Bu ayarı tahminle değil, sistemli bir aramayla seçmek 15.7'nin konusudur.

---

### 15.5. Tahmine Dayalı Tespit: Prophet Aralığı

Profil yöntemi olağan davranışı bir tabloyla özetler. Daha genel bir yol, olağan davranışı bir **tahmin modeliyle** öğrenmektir. Model her dilim için "istek sayısı büyük olasılıkla `yhat_lower` ile `yhat_upper` arasında olur" der. Gözlem bu aralığın dışına düşerse alarm verilir. Kural tek satırdır:

```python
alarm_prophet = (df_p["y"] < tahmin["yhat_lower"]) | (df_p["y"] > tahmin["yhat_upper"])
```

Ek B.5'teki Gretl uygulaması da aynı fikre dayanır: Model olağanı açıklar, açıklayamadığı kısım (artık) büyüdüğünde alarm verilir. Tahmin aralığı yerine Bölüm 14.7'deki konformal aralık da kullanılabilir.

Prophet'ı eğitim dönemiyle kurup doğrulama ve test dönemi için %99'luk aralık üretiyoruz. Varsayılan ayarlardan iki noktada ayrılıyoruz:

```python
import logging
from prophet import Prophet
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

df_p = pd.DataFrame({"ds": ag["zaman"], "y": np.log1p(ag["istek"]),
                     "hafta_sonu": (ag["zaman"].dt.dayofweek >= 5).astype(int)})
m = Prophet(n_changepoints=0, daily_seasonality=15, weekly_seasonality=False,
            yearly_seasonality=False, interval_width=0.99)
m.add_regressor("hafta_sonu")                        # hafta sonu etkisi: 0/1 dışsal değişken
m.fit(df_p[egitim])
np.random.seed(0)                                    # aralık örneklemeyle hesaplanır
tahmin = m.predict(df_p.drop(columns="y"))
alarm_prophet = (df_p["y"] < tahmin["yhat_lower"]) | (df_p["y"] > tahmin["yhat_upper"])
```

1. **`n_changepoints=0`:** Prophet'ın trend belirsizliği, geçmişte gördüğü eğim değişimlerinin gelecekte de olacağını varsayar ve tahmin ufku uzadıkça aralığı genişletir (Şekil 9.2). Bu, aylar sonrasını tahmin ederken doğrudur. 5 dakikalık veride ise binlerce dilim ileriye bakıldığı için aralık birkaç gün içinde her şeyi kapsar ve hiçbir alarm çıkmaz (Uygulama 15.5). Dört haftalık bir dönemde trendin kırılmayacağını varsayıp değişim noktalarını kapatıyoruz.
2. **Hafta sonu dışsal değişkeni:** Haftalık mevsimsellik Fourier terimleriyle (Bölüm 9.1.2) yumuşak bir eğri olarak modellenir ve Cuma gece yarısındaki keskin düşüşü yuvarlar. Bunun yerine `add_regressor()` ile 0/1 değerli bir `hafta_sonu` **dışsal değişkeni** (*regressor*) ekliyoruz. Bu değişken Bölüm 9.1.3'teki tatil etkisi gibi çalışır: Değişkenin 1 olduğu her dilime aynı katkı eklenir. Log ölçekte bu, hafta sonu trafiğini sabit bir oranla küçültmek demektir.

![Prophet tahmin aralığıyla anomali tespiti](../images/ch15_prophet_araligi.svg)

*Şekil 15.4 — 25–26 Mart, log eksen. Yeşil bant, yalnızca eğitim dönemiyle kurulan modelin %99'luk tahmin aralığıdır. 25 Mart 13.00'teki DDoS bandın üstüne, 26 Mart 11.00'deki kesinti bandın altına taşar.*

```text
Prophet    doğrulama: {'precision': 0.952, 'recall': 0.408, 'F1': 0.571, 'olay': '4/4', 'yanlis_alarm': 1, 'gecikme_dk': 8.8}
```

Prophet doğrulamada DDoS, kesinti ve taramanın bütün dilimlerinde alarm verir ve yalnızca bir yanlış alarm üretir. Recall'un düşük olmasının nedeni sızdırmadır: Model yalnızca istek sayısını izlediği için 150 dakikalık sızdırmanın 30 diliminden yalnızca birinde alarm verir. O dilimde de (22 Mart 01.35) istek sayısı tesadüfen 71'e düşmüştür; "4/4 olay" bu rastlantıdan gelir. Prophet de profil yöntemi gibi her değişken için ayrı kurulabilir. Ama değişken sayısı arttıkça bir sonraki bölümdeki çok değişkenli yöntemler daha pratik hâle gelir.

> **Uygulama 15.5 · Varsayılan trendle aralık ne kadar genişler?** (Python, ~4 dk)
>
> `n_changepoints=0` satırının neden gerekli olduğunu görelim. Modeli varsayılan trendle kurup aralığın günden güne genişliğine bakın.
>
> ```python
> import numpy as np, pandas as pd, logging
> from prophet import Prophet
> logging.getLogger("cmdstanpy").disabled = True
> ag = pd.read_csv("data/ag_trafigi.csv", parse_dates=["zaman"]).fillna({"olay": ""})
> df = pd.DataFrame({"ds": ag["zaman"], "y": np.log1p(ag["istek"])})
> egitim = ag["zaman"] < "2025-03-17"
> m = Prophet(daily_seasonality=15, yearly_seasonality=False, interval_width=0.99)   # varsayılan trend
> m.fit(df[egitim])
> np.random.seed(0)
> f = m.predict(df[["ds"]])
> genislik = f["yhat_upper"] - f["yhat_lower"]
> for gun in ["2025-03-16", "2025-03-20", "2025-03-27", "2025-03-30"]:
>     print(gun, "ortalama aralık genişliği (log):", round(genislik[ag["zaman"].dt.date.astype(str) == gun].mean(), 2))
> test = ag["zaman"] >= "2025-03-24"
> alarm = (df["y"] < f["yhat_lower"]) | (df["y"] > f["yhat_upper"])
> print("test dönemindeki alarm sayısı:", int(alarm[test].sum()))
> ```
>
> **Ne göreceksiniz:**
>
> ```text
> 2025-03-16 ortalama aralık genişliği (log): 0.93
> 2025-03-20 ortalama aralık genişliği (log): 5.37
> 2025-03-27 ortalama aralık genişliği (log): 25.44
> 2025-03-30 ortalama aralık genişliği (log): 35.34
> test dönemindeki alarm sayısı: 0
> ```
>
> Eğitimin son gününde aralık log ölçekte 0.93 genişliğindedir (yaklaşık ±%60). Test haftasında genişlik 25–35'e çıkar; bu, $e^{17}$ kat gibi anlamsız bir aralıktır. Test döneminde tek bir alarm verilmez: Dedektör kördür.
>
> **Şimdi siz:** `Prophet(...)` çağrısına `n_changepoints=0` ekleyin. Genişlik nasıl değişir? Test döneminde kaç alarm çıkar ve bunların kaçı gerçek olaydır? (Son satıra `print(int((alarm[test] & (ag.loc[test, "etiket"] == 1)).sum()))` ekleyin.)
>
> <details><summary>Cevap</summary>
>
> Genişlik dört günde de yaklaşık 1.27'de sabit kalır ve test döneminde 81 alarm çıkar. Bunların yalnızca 27'si gerçek olaydır; 54'ü yanlış alarmdır. Yanlış alarmların hepsi üst sınırın üstündedir ve hepsi hafta içindedir; 37'si Perşembe ve Cuma günlerine düşer. Az sayıda Fourier terimiyle kurulan yumuşak haftalık eğri, hafta sonundaki keskin düşüşe birkaç gün önceden inmeye başlar. Model hafta sonuna yakın iş günlerinin trafiğini olduğundan düşük bekler ve bu günlerin olağan trafiği bandın üstüne taşar. 15.5'teki modelde haftalık mevsimsellik kapatılıp yerine `hafta_sonu` değişkeni eklendiğinde test döneminde 23 alarm kalır ve hepsi gerçektir (15.7.5'teki tablo).
>
> </details>

---

### 15.6. Isolation Forest: Çok Değişkenli ve Gözetimsiz Tespit

Şimdiye kadarki yöntemler her değişkeni ayrı izledi. **Isolation Forest** (yalıtım ormanı), bütün değişkenlere birlikte bakar ve etiket kullanmaz. Bölüm 11'deki XGBoost gibi çok sayıda karar ağacından oluşur, ama ağaçlar bir hedef değeri tahmin etmek için değil, noktaları birbirinden ayırmak için kurulur. Fikri basittir: **Olağan dışı bir noktayı diğerlerinden ayırmak kolaydır.**

**Günlük hayattan bir örnek:** "Aklımdan bir sınıf arkadaşımızı tuttum, evet/hayır sorularıyla bul" oyununu düşünün. Sınıfta tek kızıl saçlı öğrenciyi tutarsam "Saçı kızıl mı?" sorusuyla bir adımda bulursunuz. Ortalama görünümlü birini tutarsam çok soru sormanız gerekir.

Isolation Forest bu oyunu rastgele sorularla oynar. Her soru "istek sayısı 412'den büyük mü?" gibi rastgele bir özellik ve rastgele bir eşikten oluşur. Bir dilimi diğerlerinden ayırmak için **kaç soru gerektiği** sayılır ve yüzlerce ağaçta ortalanır. Az soruda yalnız kalan dilim olağan dışıdır.

<details><summary>Matematiğini merak edenler için</summary>

Her soru bir ağaçta bir bölmedir; soru sayısı, noktanın ağaç kökünden yaprağına kadar olan yolun uzunluğudur ($h(\mathbf{x})$). Skor:

```math
s(\mathbf{x}, n) = 2^{-E[h(\mathbf{x})] / c(n)}
```

$E[h(\mathbf{x})]$: bütün ağaçlarda ortalama yol uzunluğu · $c(n)$: $n$ noktalı (`max_samples`) rastgele bir ağaçta beklenen yol uzunluğu. Yol, tipik bir noktanınkinden çok kısaysa skor 1'e yaklaşır; tipik uzunluktaysa 0.5 civarındadır.

</details>

Her 5 dakikalık dilim için altı özellik kullanıyoruz:

| Özellik | Ne yakalar? |
| --- | --- |
| `log_istek`, `log_bayt` | Trafiğin ve giden verinin düzeyi |
| `bayt_istek` | İstek başına giden veri (log). DDoS'ta küçülür, sızdırmada büyür |
| `saat_sin`, `saat_cos` | Günün saati. Sinüs ve kosinüs, 23.55 ile 00.00'ı birbirine yakın tutar (Bölüm 10.1.2'deki takvim özellikleri) |
| `hafta_sonu` | 0/1 |

Saat özellikleri olmasaydı model "gece 800 istek" ile "gündüz 800 istek"i ayırt edemezdi. Bağlam, özellik olarak modele verilir.

```python
from sklearn.ensemble import IsolationForest

dakika = ag["zaman"].dt.hour * 60 + ag["zaman"].dt.minute
X = pd.DataFrame({"log_istek": np.log1p(ag["istek"]),
                  "log_bayt": np.log1p(ag["giden_mb"]),
                  "bayt_istek": np.log1p(ag["giden_mb"] / (ag["istek"] + 1) * 1000),
                  "saat_sin": np.sin(2 * np.pi * dakika / 1440),
                  "saat_cos": np.cos(2 * np.pi * dakika / 1440),
                  "hafta_sonu": (ag["zaman"].dt.dayofweek >= 5).astype(int)})
iforest = IsolationForest(n_estimators=200, contamination="auto", random_state=42).fit(X[egitim])
skor = -iforest.score_samples(X)                     # büyük skor = daha olağan dışı
esik = np.quantile(skor[egitim], 0.99)               # eğitimin en olağan dışı %1'i
alarm_if = skor > esik
```

`score_samples` olağan noktalara büyük, olağan dışı noktalara küçük değer verir; okumayı kolaylaştırmak için işaretini çeviriyoruz. Eşik, eğitim skorlarının %99'luk yüzdeliğidir: "Eğitimde gördüğüm en tuhaf %1 kadar tuhaf olan her şey alarm." Bu yüzdelik de bir hiperparametredir ve 15.7'de Optuna ile seçilecektir.

```text
IForest    doğrulama: {'precision': 0.778, 'recall': 1.0, 'F1': 0.875, 'olay': '4/4', 'yanlis_alarm': 14, 'gecikme_dk': 0.0}
```

Isolation Forest hiçbir takvim tablosu kurmadan dört olayın hepsini yakalar. Sızdırmanın 30 diliminin hepsinde alarm verir, çünkü "gece saati + yüksek bayt + olağan istek" birleşimi eğitimde hiç görülmemiştir. Bunun bedeli 14 yanlış alarmdır.

> **Uygulama 15.6 · Bağlamı modelden çıkarın** (Python, ~4 dk)
>
> Daha sade bir özellik kümesiyle (düzey ve saat) Isolation Forest kuralım ve olay türü başına alarm oranına bakalım.
>
> ```python
> import numpy as np, pandas as pd
> from sklearn.ensemble import IsolationForest
> ag = pd.read_csv("data/ag_trafigi.csv", parse_dates=["zaman"]).fillna({"olay": ""})
> egitim = ag["zaman"] < "2025-03-17"
> dogr = (ag["zaman"] >= "2025-03-17") & (ag["zaman"] < "2025-03-24")
> dakika = ag["zaman"].dt.hour * 60 + ag["zaman"].dt.minute
> X = pd.DataFrame({"log_istek": np.log1p(ag["istek"]), "log_bayt": np.log1p(ag["giden_mb"]),
>                   "saat_sin": np.sin(2 * np.pi * dakika / 1440), "saat_cos": np.cos(2 * np.pi * dakika / 1440)})
> model = IsolationForest(n_estimators=200, random_state=42).fit(X[egitim])
> skor = -model.score_samples(X)                   # büyük skor = olağan dışı
> alarm = skor > np.quantile(skor[egitim], 0.99)   # eşik: eğitimin en uç %1'i
> d = ag[dogr].assign(alarm=alarm[dogr.values])
> print(d[d["olay"] != ""].groupby("olay")["alarm"].mean().round(2))
> print("olay dışı alarm:", int(d.loc[d["olay"] == "", "alarm"].sum()))
> ```
>
> **Ne göreceksiniz:**
>
> ```text
> olay
> ddos        1.0
> kesinti     1.0
> sizdirma    0.8
> tarama      1.0
> Name: alarm, dtype: float64
> olay dışı alarm: 2
> ```
>
> Dört özellikle de bütün olaylar yakalanır; sızdırmanın dilimlerinin %80'inde alarm verilir.
>
> **Şimdi siz:** `saat_sin` ve `saat_cos` sütunlarını `X`'ten çıkarın. Önce tahmin edin: Hangi olay türü en çok etkilenir?
>
> <details><summary>Cevap</summary>
>
> ```text
> ddos        1.00
> kesinti     1.00
> sizdirma    0.03
> tarama      1.00
> olay dışı alarm: 7
> ```
>
> Sızdırma neredeyse hiç yakalanmaz (0.80 → 0.03): Gece 25 MB giden veri, gündüz için sıradan bir değerdir ve saat bilgisi olmadan model ikisini ayıramaz. Tarama ise yakalanmaya devam eder, çünkü 800 istek ile 1.6 MB veri (istek başına çok az bayt) saatten bağımsız olarak olağan dışı bir birleşimdir. Yanlış alarmlar da artar (2 → 7).
>
> </details>

---

### 15.7. Optuna ile Hiperparametre Optimizasyonu

#### 15.7.1. Neden Sistemli Bir Arama?

Şimdiye kadar her dedektörde bazı sayıları kendimiz seçtik: profil eşiği $k = 4$, dilim uzunluğu 30 dakika, Isolation Forest'ta ağaç sayısı 200 ve %99'luk eşik. Bunlar **hiperparametredir** (*hyperparameter*): Model veriden **kestirilmez**, modeli kurmadan önce biz belirleriz. XGBoost'un ağaç derinliği ve öğrenme oranı (Bölüm 11.1.4) ya da LSTM'in birim sayısı (Bölüm 13) da birer hiperparametredir ve bu bölümde göreceğimiz yöntemle aynı şekilde seçilir.

Elle birkaç değer denemek iki soruna yol açar. Birincisi, deneme sayısı hızla patlar: 3 hiperparametrenin her biri için 10 değer, 1000 deneme demektir (ızgara araması, *grid search*). İkincisi, Bölüm 9'daki Uygulama 9.3b'nin sonundaki soru: `changepoint_prior_scale` için en iyi değeri **test yılına bakarak** seçersek, test hatası artık modelin gerçek başarısını göstermez (Bölüm 8.1.1).

**Optuna**, hiperparametre aramasını otomatikleştiren bir Python kütüphanesidir. Arama uzayını ve amacı siz tanımlarsınız; Optuna hangi ayarların deneneceğine, önceki denemelerin sonuçlarına bakarak karar verir.

#### 15.7.2. İlk Adım: Kayan z-Skorunun Ayarları

Optuna'yı en kötü dedektörümüzle tanıyalım. Kayan z-skoru (15.4.2) 12 dilimlik pencere ve 3 eşiğiyle doğrulamada 59 yanlış alarm vermişti. Belki pencere ya da eşik yanlış seçilmişti? İkisini Optuna'ya seçtirelim:

```python
import optuna
from sklearn.metrics import f1_score
optuna.logging.set_verbosity(optuna.logging.WARNING)    # her deneme için satır yazmasın

def amac(trial):                                        # (1) bir ayar kümesi alır, bir skor döndürür
    w = trial.suggest_int("pencere", 6, 288)            # (2) pencere: 30 dk ile 1 gün arası
    k = trial.suggest_float("k", 2.0, 8.0)              #     eşik
    gecmis = ag["istek"].shift(1).rolling(w)
    alarm = ((ag["istek"] - gecmis.mean()) / gecmis.std()).abs() > k
    return f1_score(ag.loc[dogrulama, "etiket"], alarm[dogrulama])   # (3) yalnızca doğrulama haftası

calisma = optuna.create_study(direction="maximize",                  # (4) F1 büyüsün
                              sampler=optuna.samplers.TPESampler(seed=42))
calisma.optimize(amac, n_trials=40)                                  # (5) 40 deneme
print("en iyi:", calisma.best_params, "F1:", round(calisma.best_value, 3))
```

```text
en iyi: {'pencere': 213, 'k': 5.59195090518222} F1: 0.218
```

Optuna'nın bütün kullanımı bu beş adımdır:

1. **Amaç fonksiyonu** (*objective*) bir ayar kümesini alır, dedektörü kurar ve **doğrulama** verisindeki skoru döndürür.
2. Ayarlar `trial.suggest_int()`, `trial.suggest_float()` ve `trial.suggest_categorical()` ile istenir. Bu çağrılar arama uzayını da tanımlar. Amaç fonksiyonunun her çağrısına bir **deneme** (*trial*) denir.
3. Test haftası amaç fonksiyonunun içine hiç girmez.
4. Denemelerin tamamı bir **çalışmadır** (*study*). F1 gibi büyümesi istenen skorlar için `"maximize"`, MAE gibi hatalar için `"minimize"` seçilir.
5. `optimize()` denemeleri çalıştırır; `best_params` ve `best_value` en iyi sonucu verir.

**Sonucu yorumlayalım.** Optuna pencereyi 213 dilime (yaklaşık 18 saate) ve eşiği 5.6'ya çıkarmıştır. 59 yanlış alarmın hepsi kaybolur ve F1 0.07'den 0.218'e çıkar. Ama bu, küresel z-skorunun (15.4.1) skorunun aynısıdır. Bu ayarla da yalnızca DDoS yakalanır. 18 saatlik pencere gece ile gündüzü birlikte içerdiği için kayan z-skoru küresel z-skoruna dönüşmüştür. **Optuna bir yöntemin en iyi ayarını bulur; yöntemin göremediği şeyi gösteremez.** Gece taramasını görmek için profil gibi bağlamı bilen bir yöntem gerekir.

**Optuna bir sonraki ayarı nasıl seçer?** Varsayılan örnekleyici (*sampler*) **TPE**'dir (*Tree-structured Parzen Estimator*). Yeni bir şehirde iyi bir restoran aradığınızı düşünün. İlk birkaç akşam rastgele yerlere gidersiniz. Sonra memnun kaldığınız yerlerin hangi semtte toplandığına bakar, oralarda daha çok denersiniz, ama başka semtleri de tamamen bırakmazsınız. TPE de ilk denemeleri rastgele yapar, sonra iyi sonuç veren ayarların çevresinde yoğunlaşır. Uygulama 15.7'de TPE'yi rastgele aramayla (`RandomSampler`) karşılaştıracaksınız.

<details><summary>Matematiğini merak edenler için</summary>

TPE, denemeleri "iyi" (skoru en yüksek yaklaşık %10) ve "diğerleri" diye ikiye ayırır ve iki grubun ayarlarının olasılık yoğunluklarını ayrı ayrı kestirir: $\ell(x)$ iyi denemelerin, $g(x)$ diğerlerinin yoğunluğudur. Yeni aday, iyi denemelerde sık, diğerlerinde seyrek görülen bölgeden seçilir:

```math
x_{\text{yeni}} = \arg\max_{x}\; \frac{\ell(x)}{g(x)}
```

Optuna'nın diğer örnekleyicileri `RandomSampler`, `GridSampler` (ızgara), `CmaEsSampler` (evrimsel) ve `GPSampler`'dır (Gauss süreci). Ayrıca bir **budayıcı** (*pruner*), ara sonuçları kötü giden bir denemeyi erken durdurabilir (ör. bir sinir ağının ilk epoch'ları kötüyse; Bölüm 13'teki erken durdurmanın denemeler düzeyindeki karşılığı).

</details>

#### 15.7.3. Profil Yönteminin Ayarlarını Seçmek

Arama uzayı üç ayardan oluşur: eşik $k \in [2, 10]$, dilim uzunluğu $\{15, 30, 60\}$ dakika ve en az kaç ardışık dilimde alarm verilmesi gerektiği $\{1, 2, 3\}$. Amaç fonksiyonu, doğrulama dönemindeki F1'i döndürür. Test dönemi amaç fonksiyonunun içine hiç girmez.

```python
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)    # her deneme için satır yazmasın

def amac_profil(trial):
    k = trial.suggest_float("k", 2.0, 10.0)
    dilim = trial.suggest_categorical("dilim_dk", [15, 30, 60])
    en_az = trial.suggest_int("en_az", 1, 3)
    alarm = profil_alarm(k, dilim, en_az)               # 15.4.3'teki profil + ardışıklık filtresi
    return degerlendir(ag.loc[dogrulama, "etiket"], alarm[dogrulama.values])["F1"]

calisma_profil = optuna.create_study(direction="maximize",
                                     sampler=optuna.samplers.TPESampler(seed=42))
calisma_profil.optimize(amac_profil, n_trials=60)
print("En iyi ayar:", calisma_profil.best_params, "doğrulama F1:", round(calisma_profil.best_value, 3))
```

```text
En iyi ayar: {'k': 8.281407691144109, 'dilim_dk': 60, 'en_az': 1} doğrulama F1: 1.0
```

`TPESampler(seed=42)` aramayı tekrarlanabilir kılar. Seçilen eşik ($k \approx 8.3$) elle seçtiğimiz 4'ün iki katıdır. Log ölçekte $8.3$ dayanıklı standart sapma, olağan oynaklığın çok dışında kalan sapmalardır. Bu veri setinde olaylar o kadar belirgindir ki yüksek eşik yanlış alarmları sıfırlar ve hiçbir olayı kaçırmaz.

`calisma_profil.trials_dataframe()` bütün denemeleri tablo olarak verir. İlk sıralara bakınca dikkat çekici bir durum görülür: **Birçok deneme doğrulamada F1 = 1.0 alır** ($k$ = 6.4 ile 9.9 arası, 30 ya da 60 dakikalık dilim). Doğrulama döneminde yalnızca 4 olay olduğu için birbirinden farklı birçok ayar "kusursuz" görünür. Optuna bunlardan ilk bulduğunu raporlar. Bu bir uyarıdır: Az sayıda olayla yapılan seçim, test döneminde bu kadar iyi sonuç vermeyebilir (15.7.4).

![Optuna paralel koordinat grafiği](../images/ch15_optuna_paralel.svg)

*Şekil 15.5 — 60 denemenin paralel koordinat grafiği. Her çizgi bir denemedir: Soldan sağa eşik, dilim uzunluğu ve ardışık alarm sayısını, en sağda doğrulama F1'ini gösterir. Düşük eşikli denemeler (mor ve yeşil çizgiler) F1'i belirgin biçimde düşürür; sarı çizgilerin çoğu $k > 5$ bölgesinden gelir.*

**Paralel koordinat grafiği** (*parallel coordinate plot*), çok boyutlu bir arama uzayını tek bakışta gösterir. Optuna'da `optuna.visualization.matplotlib.plot_parallel_coordinate(calisma_profil)` ile çizilir; `optuna.visualization.plot_param_importances()` ise hangi hiperparametrenin skoru en çok etkilediğini gösterir (etkileşimli sürümler için `plotly` paketi gerekir).

> **Uygulama 15.7 · TPE ile rastgele aramayı karşılaştırın** (Python, ~5 dk)
>
> Profil yöntemini iki ayarla (eşik ve dilim uzunluğu) 30 denemede ayarlayalım. `pip install optuna` gerekir.
>
> ```python
> import numpy as np, pandas as pd, optuna
> from sklearn.metrics import f1_score
> optuna.logging.set_verbosity(optuna.logging.WARNING)
> ag = pd.read_csv("data/ag_trafigi.csv", parse_dates=["zaman"]).fillna({"olay": ""})
> egitim = ag["zaman"] < "2025-03-17"
> dogr = (ag["zaman"] >= "2025-03-17") & (ag["zaman"] < "2025-03-24")
> ag["hs"] = ag["zaman"].dt.dayofweek >= 5
> dakika = ag["zaman"].dt.hour * 60 + ag["zaman"].dt.minute
>
> def profil_z(sutun, dilim_dk):
>     t = pd.DataFrame({"x": np.log1p(ag[sutun]), "hs": ag["hs"], "dilim": dakika // dilim_dk})
>     ozet = t[egitim].groupby(["hs", "dilim"])["x"].agg(med="median", mad=lambda v: (v - v.median()).abs().median())
>     t = t.join(ozet, on=["hs", "dilim"])
>     return ((t["x"] - t["med"]) / (1.4826 * t["mad"])).abs()
>
> def amac(trial):                                   # bir deneme: bir ayar kümesi → bir skor
>     k = trial.suggest_float("k", 2.0, 10.0)
>     dilim = trial.suggest_categorical("dilim_dk", [15, 30, 60])
>     alarm = (profil_z("istek", dilim) > k) | (profil_z("giden_mb", dilim) > k)
>     return f1_score(ag.loc[dogr, "etiket"], alarm[dogr])   # yalnızca doğrulama dönemi
>
> calisma = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=1))
> calisma.optimize(amac, n_trials=30)
> print("en iyi:", {a: round(b, 2) if isinstance(b, float) else b for a, b in calisma.best_params.items()},
>       "F1:", round(calisma.best_value, 3))
> print("F1 = en iyi olan deneme sayısı:", sum(t.value == calisma.best_value for t in calisma.trials))
> ```
>
> **Ne göreceksiniz:**
>
> ```text
> en iyi: {'k': 9.66, 'dilim_dk': 30} F1: 1.0
> F1 = en iyi olan deneme sayısı: 16
> ```
>
> 30 denemenin 16'sı en iyi skora ulaşır: TPE ilk denemelerden sonra yüksek eşik bölgesine yoğunlaşmıştır.
>
> **Şimdi siz:** `TPESampler(seed=1)` yerine `RandomSampler(seed=1)` yazın. En iyi skor değişir mi? Kaç deneme en iyi skora ulaşır?
>
> <details><summary>Cevap</summary>
>
> ```text
> en iyi: {'k': 9.66, 'dilim_dk': 30} F1: 1.0
> F1 = en iyi olan deneme sayısı: 9
> ```
>
> Aynı tohumla ilk denemeler aynıdır, bu yüzden en iyi ayar da aynı çıkar. Ama rastgele arama, denemelerin yalnızca 9'unu iyi bölgeye düşürür; TPE ise 16'sını. Arama uzayı küçükken ikisi de iyi sonucu bulur. Uzay büyüdükçe ve her deneme pahalılaştıkça (ör. her denemede bir LSTM eğitmek) TPE'nin bu verimi önem kazanır.
>
> </details>

#### 15.7.4. Doğrulamaya Aşırı Uyum: Isolation Forest Örneği

Aynı yöntemle Isolation Forest'ın dört ayarını arıyoruz: ağaç sayısı, her ağacın örnek sayısı (`max_samples`), her ağacın kullandığı özellik oranı (`max_features`) ve eşik yüzdeliği.

```python
def amac_if(trial):
    model = IsolationForest(n_estimators=trial.suggest_int("n_estimators", 50, 400, step=50),
                            max_samples=trial.suggest_int("max_samples", 64, 1024, log=True),
                            max_features=trial.suggest_float("max_features", 0.5, 1.0),
                            random_state=42).fit(X[egitim])
    s = -model.score_samples(X)
    esik = np.quantile(s[egitim], trial.suggest_float("yuzdelik", 0.95, 0.999))
    return degerlendir(ag.loc[dogrulama, "etiket"], (s > esik)[dogrulama.values])["F1"]
```

`log=True`, değerlerin logaritmik ölçekte eşit olasılıkla denenmesini sağlar: 64 ile 128 arası, 512 ile 1024 arası kadar sık denenir. Büyüklük mertebesi önemli olan ayarlarda (öğrenme oranı, örnek sayısı, ceza katsayısı) bu seçenek kullanılır.

```text
En iyi ayar: {'n_estimators': 250, 'max_samples': 757, 'max_features': 0.622, 'yuzdelik': 0.996} doğrulama F1: 1.0
```

Doğrulama F1'i 0.875'ten 1.0'a, yani kusursuz bir skora çıkar. Optuna eşiği %99.6'ya yükseltmiştir: Alarm yalnızca eğitimin en uç binde dördü kadar tuhaf dilimlerde verilir. Doğrulama haftasında yalnızca 4 olay vardı; dört ayarla dört olayı kusursuz ayırmak zor değildir. Bu ayarın test dönemindeki sonucuna bir sonraki tabloda bakacağız.

Bu çıktı Colab'a (scikit-learn 1.6, Optuna 5.1) aittir. Optuna'nın bulduğu ayar kütüphane sürümüne göre değişebilir: Her deneme bir öncekinin sonucuna bakarak seçildiği için, Isolation Forest skorlarındaki küçük bir fark bile aramayı başka bir yola sokar. Başka bir ortamda farklı bir "en iyi ayar" görürseniz kod hatalı değildir; aşağıdaki ders yine geçerlidir.

#### 15.7.5. Test Dönemi Sonuçları

Bütün ayarlar sabitlendikten sonra test dönemine **bir kez** bakıyoruz:

| Yöntem | precision | recall | F1 | Yakalanan olay | Yanlış alarm | Ort. gecikme (dk) |
| --- | ---: | ---: | ---: | :---: | ---: | ---: |
| Küresel z ($\lvert z \rvert > 3$) | 0.857 | 0.203 | 0.329 | 2/5 | 2 | 0.0 |
| Kayan z ($\lvert z \rvert > 3$) | 0.125 | 0.153 | 0.137 | 5/5 | 60 | 21.0 |
| Profil z ($k = 4$) | 0.868 | 1.000 | 0.929 | 5/5 | 8 | 0.0 |
| **Profil z (Optuna)** | **1.000** | **0.966** | **0.983** | **5/5** | **0** | **0.0** |
| Prophet aralığı | 1.000 | 0.390 | 0.561 | 4/5 | 0 | 0.0 |
| Isolation Forest (%99) | 0.793 | 0.390 | 0.523 | 4/5 | 6 | 0.0 |
| Isolation Forest (Optuna) | 1.000 | 0.390 | 0.561 | 4/5 | 0 | 0.0 |

Olay bazında hangi yöntemin neyi yakaladığı:

| Olay | Başlangıç | Küresel z | Kayan z | Profil (k=4) | Profil (Optuna) | Prophet | IForest (%99) | IForest (Optuna) |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| DDoS | 25.03 13.00 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Kesinti | 26.03 11.00 | – | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Tarama | 27.03 03.10 | – | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Sızdırma | 28.03 00.30 | – | ✓ | ✓ | ✓ | – | – | – |
| DDoS | 29.03 21.00 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

**Tablonun yorumu:**

- **Profil yöntemi en iyisidir ve Optuna onu daha da iyileştirir.** Yüksek eşik, test döneminde de yanlış alarmları sıfırlar ve beş olayın hepsini ilk dilimlerinde yakalar. Basit, açıklanabilir bir yöntem, bu veride daha karmaşık yöntemleri geride bırakır (Bölüm 16.10, "Karmaşıklık ≠ Doğruluk").
- **Isolation Forest'ta doğrulamadaki kusursuz skor teste taşınmaz:** Doğrulamada F1 1.0, testte 0.561. Sonuç elle seçilen %99'luk eşikten (0.523) biraz iyidir, ama bu fark yalnızca yanlış alarmların sıfırlanmasından gelir (6 yerine 0). Yakalanan olaylar aynıdır (4/5) ve test haftasındaki sızdırmayı ikisi de kaçırır. Doğrulama ile test arasındaki bu büyük açığın adı **doğrulama kümesine aşırı uyumdur** (*overfitting to the validation set*). Doğrulama döneminde yalnızca 4 olay vardı ve Optuna eşiği bu 4 olayı tam yakalayacak şekilde ayarladı. Test haftasındaki sızdırma daha küçüktür (+18 MB'a karşı +25 MB) ve %99.6'lık eşiğin altında kalır. Yapılan deneme sayısı arttıkça, doğrulama skorunun şans eseri yüksek çıkma olasılığı da artar.
- **Kayan z-skorunun 5/5'i yanıltıcıdır:** Sızdırmayı "yakalaması", o gecenin herhangi bir dilimine düşen 60 yanlış alarmdan birinin rastlantısıdır. Olay bazlı ölçüler her zaman yanlış alarm sayısıyla birlikte okunmalıdır.
- **Sızdırmayı yalnızca giden veriyi bağlamıyla izleyen yöntemler görür.** Prophet yalnızca istek sayısını modeller. Isolation Forest test haftasındaki daha küçük sızdırmayı ayıramaz.

**Doğrulamaya aşırı uyuma karşı ne yapılır?** (1) Doğrulama için tek bir hafta yerine birden çok dönem kullanılır; Bölüm 14'teki `TimeSeriesSplit` ile her fold bir doğrulama haftası olur ve amaç fonksiyonu fold'ların ortalamasını döndürür. (2) Arama uzayı küçük tutulur; dört ayar, dört olay için fazladır. (3) Test sonucu ayar seçiminden sonra yalnızca bir kez raporlanır. Testi gördükten sonra ayar değiştirmek, Bölüm 8.1.1'deki sızıntıyı tekrarlamak olur.

#### 15.7.6. Optuna ile Prophet'ın Ayarlarını Seçmek (Bölüm 9'a Dönüş)

Uygulama 9.3b'de `changepoint_prior_scale` için `0.01` değeri 1960 MAE'sini 19.82'ye indirmişti, ama bu değer test yılına bakarak seçilmişti. Şimdi aynı soruyu doğru kurgulayalım. Ayarlar yalnızca 1949–1959 verisiyle seçilecek; 1957, 1958 ve 1959 sırayla doğrulama yılı olacak (genişleyen pencere, Bölüm 14.2). 1960 yalnızca en sonda bir kez kullanılacak.

```python
hava = pd.read_csv("data/AirPassengers.csv")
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
    for yil in [1957, 1958, 1959]:                    # her yıl, kendinden önceki tüm yıllarla tahmin edilir
        egit = gelistirme[gelistirme["ds"] < f"{yil}-01-01"]
        dogr = gelistirme[gelistirme["ds"].dt.year == yil]
        hatalar.append(prophet_mae(egit, dogr, cps, sps, mod))
    return float(np.mean(hatalar))

calisma_prophet = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
calisma_prophet.optimize(amac_prophet, n_trials=30)
```

```text
En iyi ayar: {'changepoint_prior_scale': 0.0099, 'seasonality_prior_scale': 0.1762, 'seasonality_mode': 'multiplicative'} | doğrulama MAE: 16.73
1960 test MAE (Optuna ayarı): 20.01
1960 test MAE (varsayılan, çarpımsal): 21.68
```

- Optuna çarpımsal mevsimselliği seçer (Bölüm 9.1.4'teki beklentiyle uyumlu) ve trendi varsayılandan (0.05) daha katı tutar (0.0099).
- 1960'ın MAE'si 21.68'den 20.01'e iner. Bu iyileşme **dürüsttür**: 1960 seçim sürecinin hiçbir aşamasında kullanılmamıştır. Uygulama 9.3b'deki 19.82 ise test yılına bakarak elde edildiği için iyimser bir sayıydı. Dürüst sayının (20.01) iyimser olandan biraz kötü çıkması da beklenen durumdur.
- Ayarlanmış Prophet bile Bölüm 8.3'teki log-SARIMA'nın (MAE 13.26) gerisinde kalır. Hiperparametre araması bir modeli iyileştirir, ama modelin yapısal sınırlarını ortadan kaldırmaz.

Bu kodu çalıştırırken bazı denemelerde `Optimization terminated abnormally. Falling back to Newton.` uyarısı görülebilir. Prophet'ın varsayılan optimizasyon yöntemi uç ayarlarda yakınsayamaz ve başka bir yönteme geçer; sonuç yine geçerlidir. 90 Prophet modeli (30 deneme × 3 yıl) bir dizüstü bilgisayarda yaklaşık bir dakika sürer.

---

### 15.8. Makine Arızasında Erken Uyarı

Ağ trafiğinde olaylar ani başlıyordu ve amaç onları hemen yakalamaktı. Kestirimci bakımda ise bozulma **yavaş** başlar. Önemli olan, arızadan **ne kadar önce** uyarı verildiğidir. Buna **öncü süre** (*lead time*) denir. Erken uyarı, yedek parçanın sipariş edilmesine ve bakımın planlı bir duruşa denk getirilmesine zaman tanır. Arızaya kalan süreyi doğrudan tahmin etmeye ise **kalan faydalı ömür** (*remaining useful life*, RUL) kestirimi denir; bu, gözetimli bir regresyon problemidir ve geçmişte arızalanmış çok sayıda makinenin verisini gerektirir.

`makine_sensor.csv` için şu adımları uyguluyoruz:

1. **Referans dönem:** İlk 30 gün (720 saat). Bu dönemde 26 Ocak'taki sensör hatası da vardır.
2. **Günlük salınımı çıkarmak:** Titreşim günlük yükle salınır. Her saat dilimi için (00, 01, …, 23) referans dönemin medyanı hesaplanır ve gözlemden çıkarılır (15.4.3'teki profilin saatlik hâli).
3. **Dayanıklı ölçek:** Kalan artığın ölçeği MAD ile hesaplanır. Klasik standart sapma tek bir hatalı ölçüm yüzünden 0.195'e çıkar; MAD ile bulunan ölçek 0.114'tür ve gerçek sensör gürültüsünü (0.12) çok daha iyi yansıtır.
4. **Üç alarm kuralı** karşılaştırılır: tek bir ölçümde $|z| > 4$; üç saat üst üste $z > 4$; ve tek yönlü CUSUM.

**CUSUM** (*cumulative sum*, birikimli toplam) Bölüm 17.6'da düzey değişimi için kullanılmıştı. Burada aynı fikri z-skorlarına uyguluyoruz:

```math
S_t = \max\big(0,\; S_{t-1} + \underbrace{\tilde{z}_t}_{\text{kırpılmış z}} - \underbrace{k}_{\text{tolerans}}\big), \qquad S_t > h \;\Rightarrow\; \text{alarm}
```

**Ne anlatıyor?** Her saat, z-skorunun $k$'yi aşan kısmı biriktirilir; z-skoru $k$'nin altındaysa birikim azalır ama sıfırın altına inmez. Tek başına küçük olan sapmalar, sürekli aynı yönde geldiklerinde birikip eşiği aşar.

Burada $S_t$, $t$ saatindeki birikimli toplamdır ve $S_0 = 0$'dan başlar. $\tilde{z}_t$ (*z tilda*) $[-4, 4]$ aralığına kırpılmış z-skorudur. $k = 0.5$ toleranstır, yani yarım standart sapmaya kadar olan sapmalar olağan sayılır. $h = 10$ alarm eşiğidir. $\max(0, \cdot)$ negatif değerleri sıfırla değiştirir; böylece yalnızca yukarı yönlü sapmalar birikir.

z-skorunun $\pm 4$'te **kırpılması**, sensör hatasına karşı alınan bir önlemdir. 26 Ocak'taki hatalı ölçümün z-skoru 37'dir; kırpılmasaydı tek başına $h = 10$ eşiğini aşardı. Kırpınca tek bir ölçüm en fazla $4 - 0.5 = 3.5$ katkı yapar.

Formül, birkaç satırlık bir döngüdür:

```python
def cusum(z, k=0.5):
    s, c = np.zeros(len(z)), 0.0
    for t, zt in enumerate(np.asarray(z)):
        c = max(0.0, c + zt - k)                                 # yalnızca yukarı yönlü sapmalar birikir
        s[t] = c
    return s

mk = pd.read_csv("data/makine_sensor.csv", parse_dates=["zaman"])
ref = mk.index < 30 * 24                                         # ilk 30 gün: referans dönem
saat_m = mk["zaman"].dt.hour
x = mk["titresim_mm_s"]
artik = x - saat_m.map(x[ref].groupby(saat_m[ref]).median())   # günlük salınım çıkarılır
olcek = 1.4826 * (artik[ref] - artik[ref].median()).abs().median()
z_m = artik / olcek
S = cusum(z_m.clip(-4, 4))                                       # tek bir sıçrama en fazla 3.5 katkı yapar
```

```text
referans ölçeği (MAD): 0.114 | klasik std: 0.195
normal dönemde en büyük CUSUM: 6.75
tek ölçüm |z| > 4      ilk alarm: 26.01 13:00  durum: sensor_hatasi arızaya kalan: 907 saat
3 saat üst üste z > 4  ilk alarm: 27.02 10:00  durum: bozulma       arızaya kalan: 142 saat
CUSUM > 10             ilk alarm: 24.02 03:00  durum: bozulma       arızaya kalan: 221 saat
```

![Makine arızasında erken uyarı](../images/ch15_makine_cusum.svg)

*Şekil 15.6 — Üstte saatlik titreşim, altta CUSUM istatistiği. Pembe bölge bozulma dönemidir (arızadan önceki 272 saat). Sensör hatası CUSUM'u yalnızca birkaç birim yükseltir. Bozulma başladıktan 51 saat sonra CUSUM eşiği aşar; üç saatlik kural ise ancak 79 saat daha sonra alarm verir.*

| Kural | İlk alarm | Durum | Arızaya kalan |
| --- | --- | --- | ---: |
| Tek ölçüm $\lvert z \rvert > 4$ | 26 Ocak 13.00 | Sensör hatası (**yanlış alarm**) | — |
| 3 saat üst üste $z > 4$ | 27 Şubat 10.00 | Bozulma | 142 saat (≈ 6 gün) |
| CUSUM, $h = 10$ | 24 Şubat 03.00 | Bozulma | 221 saat (≈ 9 gün) |

- **Tek ölçüm kuralı** ilk alarmını sensör hatasında verir. Gerçek bakım ekibi bu alarmla makineyi durdurur ve hiçbir sorun bulamaz. Bir sonraki alarm geldiğinde ekip ona daha az güvenir.
- **Üç saat kuralı** tek ölçümlük sıçramaları eler, ama alarm için titreşimin olağanın 4 dayanıklı standart sapma üstüne çıkmasını bekler. Bozulmanın başında artış bu kadar büyük değildir.
- **CUSUM** her biri tek başına önemsiz olan küçük sapmaları biriktirir ve bozulmanın başlamasından 51 saat sonra alarm verir. Normal dönemde birikim en fazla 6.75'e ulaşır; $h = 10$ eşiği bu yüzden 1127 saatlik normal dönemde yanlış alarm üretmez.

CUSUM'un iki ayarı ($k$ ve $h$), hızla yanlış alarm arasındaki dengeyi belirler: Küçük $h$ daha erken ama daha sık alarm demektir. Gerçek bir tesiste bu iki ayar, geçmişteki arızalı ve arızasız dönemler üzerinde Optuna ile seçilebilir. Amaç fonksiyonu burada "ortalama öncü süre", kısıt ise "yılda en fazla $N$ yanlış alarm" olur.

> **Uygulama 15.8 · R ile dayanıklı z-skoru ve öncü süre** (R, ~4 dk)
>
> Aynı analizi R'ın temel fonksiyonlarıyla yapalım. `mad()` fonksiyonu 1.4826 katsayısını kendisi uygular.
>
> ```r
> mk <- read.csv("data/makine_sensor.csv")
> mk$saat <- as.integer(substr(mk$zaman, 12, 13))         # "2025-01-06 13:00:00" -> 13
> ref <- 1:720                                             # ilk 30 gün: referans dönem
> medyan <- tapply(mk$titresim_mm_s[ref], mk$saat[ref], median)   # her saat diliminin medyanı
> artik <- mk$titresim_mm_s - medyan[as.character(mk$saat)]
> olcek <- mad(artik[ref])                                 # mad() 1.4826 katsayısını kendisi uygular
> z <- artik / olcek
> ilk <- function(alarm) which(alarm)[1]
> i1 <- ilk(abs(z) > 4)
> uc <- (z > 4) & c(NA, head(z > 4, -1)) & c(NA, NA, head(z > 4, -2))   # 3 saat üst üste
> i3 <- ilk(uc)
> cat("ölçek:", round(olcek, 3), "\n")
> cat("tek ölçüm:", mk$zaman[i1], mk$durum[i1], "\n")
> cat("3 saat   :", mk$zaman[i3], mk$durum[i3], "arızaya", nrow(mk) - i3, "saat\n")
> ```
>
> `tapply()` 24 saat diliminin her biri için medyan hesaplar; `medyan[as.character(mk$saat)]` her satıra kendi saatinin medyanını getirir. `head(x, -1)` son elemanı atar ve başa `NA` eklenince vektör bir saat kayar: Bu, Python'daki `shift(1)`'in karşılığıdır.
>
> **Ne göreceksiniz:**
>
> ```text
> ölçek: 0.114
> tek ölçüm: 2025-01-26 13:00:00 sensor_hatasi
> 3 saat   : 2025-02-27 10:00:00 bozulma arızaya 142 saat
> ```
>
> Sonuç Python'la aynıdır: Tek ölçüm kuralı sensör hatasına takılır, üç saatlik kural arızadan 142 saat önce uyarır.
>
> **Şimdi siz:** Üç saatlik kuralda eşiği 4'ten 3'e indirin (üç yerde). Öncü süre ne olur? Normal dönemde tek ölçümde $|z| > 3$ olan kaç saat vardır? (`sum(abs(z[mk$durum == "normal"]) > 3)`)
>
> <details><summary>Cevap</summary>
>
> ```text
> 3 saat   : 2025-02-25 14:00:00 bozulma arızaya 186 saat
> ```
>
> Öncü süre 142'den 186 saate çıkar ve üç saatlik kural yine yanlış alarm vermez. Normal dönemde tek ölçümde $|z| > 3$ olan 4 saat vardır (sensör hatası hariç). Bunlar üç saat üst üste gelmediği için alarma dönüşmez. Ardışıklık şartı, eşiği düşürmenin getirdiği yanlış alarm riskini dengeler. CUSUM ise aynı fikri daha sistemli uygular (221 saat).
>
> </details>

---

### 15.9. Laboratuvar: Kendi Saldırınızı Ekleyin

Bu laboratuvarın sorusu şudur: **Test skoru yüksek bir dedektöre güvenebilir miyiz?** Cevabı bulmak için dedektöre, daha önce hiç görmediği türden bir saldırı gösterip ne yaptığına bakacağız.

#### 15.9.1. Optuna Neden Bu Kadar Yüksek Bir Eşik Seçti?

15.7.5'teki tabloda Optuna ile ayarlanan profil dedektörü ($k = 8.3$) test haftasında beş olayın beşini yakaladı ve hiç yanlış alarm vermedi (F1 = 0.983). Elle seçtiğimiz $k = 4$ ise 8 yanlış alarm verdi. Optuna'nın eşiği neden iki katına çıkardığını 15.4.4'teki alarm listesi gösterir:

| Ne? | $\lvert z \rvert$ değerleri |
| --- | --- |
| Doğrulama haftasındaki gerçek saldırılar | 14.8 – 35.9 |
| Yanlış alarmlar | 4 – 6 |

İki grup arasında büyük bir boşluk vardır. Eşik bu boşluğa (6 ile 14.8 arasına) konursa bütün yanlış alarmlar susar ve hiçbir saldırı kaçmaz. Optuna bu boşluğu bulmuş ve eşiği 8.3'e koymuştur. Gördüğü veriye göre bu kusursuz bir karardır.

Ama veri setindeki saldırıların hepsi **gürültülüdür**: Trafik birkaç katına çıkar ya da sıfıra iner. Deneyimli bir saldırgan ise **alçaktan ve yavaş** (*low and slow*) gider: Trafiği yalnızca biraz artırır ama bunu saatlerce sürdürür. Böyle bir saldırının $|z|$ değeri nerede olur?

#### 15.9.2. Deney: Test Haftasına Yavaş Bir Saldırı Eklemek

26 Mart Çarşamba 14.00 ile 17.00 arasındaki 3 saatte (36 tane 5 dakikalık dilim) istek sayısını 1.5 katına çıkaralım ve iki dedektörü çalıştıralım:

![Yavaş saldırı ve iki eşik](../images/ch15_yavas_saldiri.svg)

*Şekil 15.7 — Kesikli kırmızı çizgiler arasındaki 3 saatte trafik 1.5 katına çıkarılmıştır. Gri kesikli çizgi saldırı olmasaydı gözlenecek trafiktir. Mavi bant $k = 4$'ün, turuncu bant Optuna'nın seçtiği $k = 8.3$'ün olağan saydığı aralıktır. Saldırı mavi bandı birçok dilimde aşar (kırmızı noktalar), turuncu bandın ise hep içinde kalır.*

Şekildeki sonuç sayılarla şöyledir:

| Dedektör | Saldırının 36 diliminde alarm | İlk alarm |
| --- | :---: | --- |
| $k = 4$ (elle seçilen) | 21 | 14.00, saldırının ilk 5 dakikası |
| $k = 8.3$ (Optuna, test F1 = 0.983) | **0** | yok |

Yavaş saldırının 36 dilimindeki istek z-skorları 1.9 ile 7.0 arasındadır; ortası 4.2'dir. Bu, **yanlış alarmlarla (4–6) aynı bölgedir.** Optuna'nın 60 dakikalık profilinde en büyük değer 6.8'dir ve 8.3 eşiğine hiç ulaşmaz. Yanlış alarmları susturan eşik, yavaş saldırıyı da susturur. Trafiği iki katına çıkarsanız bile Optuna'nın ayarı 36 dilimden yalnızca birinde alarm verir.

#### 15.9.3. Ders: Dedektör Yalnızca Gösterdiğimiz Saldırılara Göre Ayarlanır

Bunu bir duman dedektörüne benzetebilirsiniz. Ekmek kızardıkça öten bir dedektörün hassasiyetini, ötmesin diye sonuna kadar düşürürsünüz. Büyük yangında yine öter, ama için için yanan bir yangını fark etmez.

Optuna'nın hatası yoktur: **Ona hangi saldırıları gösterdiysek o saldırılar için ayar yaptı.** Test haftasındaki saldırılar da gürültülü olduğu için 0.983 bu zayıflığı göstermedi. Yüksek bir test skoru, yalnızca test verisindeki türden saldırılara karşı başarıyı gösterir.

Pratikte üç önlem alınır:

1. **Doğrulama verisine sentetik saldırılar eklenir.** Laboratuvardaki `saldiri_ekle()` ile doğrulama haftasına farklı şiddette yavaş saldırılar eklenir ve Optuna bunlar üzerinden de ayar arar. Güvenlik ekiplerinin düzenli yaptığı saldırı tatbikatları (*red team*) aynı amaca hizmet eder: Dedektörün görmesi gereken ama geçmişte yaşanmamış olayları üretmek.
2. **Eşit iyi ayarlar arasından en düşük eşik seçilir.** 15.7.3'te birçok ayar doğrulamada F1 = 1.0 almıştı ($k$ = 6.4 ile 9.9 arası). En yüksek eşik yerine en düşüğünü seçmek dedektöre bir güvenlik payı bırakır.
3. **Hangi saldırının görülmesi gerektiği önceden yazılır.** "Trafiği %50 artıran 3 saatlik bir saldırıyı 1 saat içinde fark etmeliyiz" gibi bir gereksinim, F1'in tek başına söylemediği bir şeyi söyler. Ayar, bu gereksinimi sağlayan ayarlar arasından seçilir.

Yanlış alarm ile duyarlılık arasında her zaman bir seçim yapılır. Bu dengenin nerede kurulacağına analistin iş yükü ve kaçırılan bir saldırının maliyeti birlikte karar verir (15.3). Aşağıdaki uygulamada bu dengeyi kendiniz kuracaksınız.

> **Uygulama 15.9 · Kendi saldırınızı ekleyin** (Python, ~5 dk)
>
> Şekil 15.7'deki deneyi kendiniz çalıştıralım. `saldiri_ekle()` verinin bir kopyasını alır ve belirtilen zaman aralığında istekleri bir katsayıyla çarpar, giden veriye ek megabayt ekler. Profil yalnızca eğitim haftalarından öğrenildiği için test haftasına eklenen saldırı onu etkilemez. `dene()` her ayar için saldırının kaç diliminde alarm verildiğini yazar.
>
> ```python
> import numpy as np, pandas as pd
> ag = pd.read_csv("data/ag_trafigi.csv", parse_dates=["zaman"]).fillna({"olay": ""})
> egitim = ag["zaman"] < "2025-03-17"
>
> def profil_z(veri, sutun, dilim_dk):                    # 15.4.3'teki dayanıklı z-skoru
>     t = pd.DataFrame({"x": np.log1p(veri[sutun]), "hs": veri["zaman"].dt.dayofweek >= 5,
>                       "dilim": (veri["zaman"].dt.hour * 60 + veri["zaman"].dt.minute) // dilim_dk})
>     ozet = t[egitim].groupby(["hs", "dilim"])["x"].agg(med="median", mad=lambda v: (v - v.median()).abs().median())
>     t = t.join(ozet, on=["hs", "dilim"])
>     return (t["x"] - t["med"]) / (1.4826 * t["mad"])
>
> def saldiri_ekle(veri, baslangic, saat, istek_kat=1.0, ek_mb=0.0):
>     """İstekleri `istek_kat` ile çarpar ve her 5 dakikalık dilime `ek_mb` MB giden veri ekler."""
>     v = veri.copy()
>     s = (v["zaman"] >= baslangic) & (v["zaman"] < pd.Timestamp(baslangic) + pd.Timedelta(hours=saat))
>     v.loc[s, "istek"] = (v.loc[s, "istek"] * istek_kat).round()
>     v.loc[s, "giden_mb"] = v.loc[s, "giden_mb"] * istek_kat + ek_mb
>     v["yeni"] = s                                       # eklenen saldırının dilimleri
>     return v
>
> AYARLAR = [("Profil k=4, 30 dk", 4, 30), ("Profil Optuna k=8.3, 60 dk", 8.28, 60)]
>
> def dene(v):
>     for ad, k, dilim in AYARLAR:
>         alarm = (profil_z(v, "istek", dilim).abs() > k) | (profil_z(v, "giden_mb", dilim).abs() > k)
>         ilk = v.loc[v["yeni"] & alarm, "zaman"].min()
>         print(f"{ad:27s} alarm: {int(alarm[v['yeni']].sum()):2d}/{int(v['yeni'].sum())} dilim   ilk alarm: {ilk}")
>
> # Yavaş DDoS: 26 Mart Çarşamba 14.00'ten itibaren 3 saat boyunca trafik 1.5 katına çıkar
> dene(saldiri_ekle(ag, "2025-03-26 14:00", saat=3, istek_kat=1.5))
> ```
>
> **Ne göreceksiniz:**
>
> ```text
> Profil k=4, 30 dk           alarm: 21/36 dilim   ilk alarm: 2025-03-26 14:00:00
> Profil Optuna k=8.3, 60 dk  alarm:  0/36 dilim   ilk alarm: NaT
> ```
>
> `NaT` (*not a time*), hiç alarm verilmediği için ilk alarm zamanının boş kaldığını gösterir.
>
> **Şimdi siz:**
>
> 1. Gece yavaş bir sızdırma deneyin: 30 Mart Pazar 01.00'den itibaren 6 saat boyunca her 5 dakikada 3 MB fazladan veri çıksın (`saldiri_ekle(ag, "2025-03-30 01:00", saat=6, ek_mb=3)`). Veri setindeki sızdırmalar her dilime 18–25 MB ekliyordu (15.7.5). Önce tahmin edin: Hangi ayar görür?
> 2. Ara bir eşik deneyin: `AYARLAR` listesine `("Profil k=5, 30 dk", 5, 30)` ekleyip iki saldırıyı yeniden çalıştırın. Bu ayar doğrulama ve test haftalarında kaç yanlış alarm verir? (15.4.4'teki alarm listesini $k = 5$ ile çıkararak bulabilirsiniz.) Siz analist olsaydınız hangi ayarı seçerdiniz?
>
> <details><summary>Cevap</summary>
>
> ```text
> 1. Gece sızdırması
> Profil k=4, 30 dk           alarm: 28/72 dilim   ilk alarm: 2025-03-30 01:25:00
> Profil Optuna k=8.3, 60 dk  alarm:  0/72 dilim   ilk alarm: NaT
> 2. k=5 eklenince
> Profil k=5, 30 dk           alarm:  8/36 dilim   ilk alarm: 2025-03-26 14:35:00   (yavaş DDoS)
> Profil k=5, 30 dk           alarm: 15/72 dilim   ilk alarm: 2025-03-30 02:00:00   (gece sızdırması)
> ```
>
> Optuna ayarı gece sızdırmasını da hiç görmez. $k = 5$ iki saldırıyı da yakalar, ama ikisini de $k = 4$'ten 35 dakika geç fark eder. Üç ayarın karnesi:
>
> | Ayar | Doğrulama F1 | Doğrulamada yanlış alarm | Test F1 | Testte yanlış alarm | Yavaş DDoS | Gece sızdırması |
> | --- | ---: | ---: | ---: | ---: | :---: | :---: |
> | $k = 4$, 30 dk | 0.907 | 10 | 0.929 | 8 | 21/36 | 28/72 |
> | $k = 5$, 30 dk | 0.980 | 2 | 0.975 | 3 | 8/36 | 15/72 |
> | $k = 8.3$, 60 dk (Optuna) | 1.000 | 0 | 0.983 | 0 | 0/36 | 0/72 |
>
> Tek doğru cevap yoktur. $k = 5$, haftada 2–3 yanlış alarm karşılığında iki yavaş saldırıyı da görür ve çoğu güvenlik ekibi için makul bir orta noktadır. Analist sayısı azsa ve yavaş saldırılar başka bir sistemle izleniyorsa yüksek eşik de savunulabilir. Önemli olan, seçimin yalnızca F1'e bakılarak değil, bu tablodaki bedeller tartılarak yapılmasıdır.
>
> </details>

---

### 15.10. Gerçek Hayata Geçerken

**Bu bölümdeki yöntemlerin yeri.** Bu bölümdeki dedektörler etiket kullanmadı. Profil ve Prophet yalnızca olağan davranışı öğrenip ondan sapmayı aradı (*yarı gözetimli*, *semi-supervised*). Isolation Forest ise "olağan" için bir model kurmadan, verinin çoğundan kolayca ayrılan noktaları aradı (*gözetimsiz*, *unsupervised*). Etiketli olay sayısı arttıkça üçüncü bir yol açılır.

**Gözetimli tespit.** Geçmişte etiketlenmiş çok sayıda olay varsa anomali tespiti bir **sınıflandırma** problemine dönüşür. Her zaman penceresi (ör. son 1 saatin özellikleri) "normal" ya da "saldırı" olarak etiketlenir ve XGBoost (Bölüm 11) ya da 1D-CNN (Bölüm 13) gibi bir sınıflandırıcı eğitilir. Bu durumda üç noktaya dikkat edilir:

- **Bölme zamana göre yapılır.** Rastgele bölmede aynı saldırının bitişik pencereleri hem eğitime hem teste düşer ve model saldırıyı "ezberleyerek" yüksek skor alır (Bölüm 14.1).
- **Sınıf dengesizliği** için `class_weight="balanced"` (scikit-learn) ya da `scale_pos_weight` (XGBoost) kullanılır.
- **Raporlama:** Doğruluk yerine F1, precision–recall eğrisi ya da dengeli doğruluk (*balanced accuracy*, iki sınıfın recall'larının ortalaması) raporlanır.

**Derin öğrenme ile tespit.** Bölüm 13'teki LSTM ve 1D-CNN katmanlarıyla bir **otokodlayıcı** (*autoencoder*) kurulabilir. Otokodlayıcı, olağan pencereleri sıkıştırıp yeniden üretmeyi öğrenir. Olağan dışı bir pencereyi iyi yeniden üretemez ve yeniden kurma hatası (*reconstruction error*) büyür. Eşik, Isolation Forest'taki gibi eğitim hatalarının yüksek bir yüzdeliğinden seçilir.

**Üretimde dikkat edilecekler:**

- **Olağan değişir** (*concept drift*). Yeni bir uygulama sürümü trafiği kalıcı olarak artırabilir. Profil ve modeller düzenli aralıklarla, son haftaların verisiyle yeniden kurulur.
- **Alarmlar birleştirilir.** Aynı olayın 30 ardışık alarmı analiste tek bir vaka olarak sunulur; olay bazlı ölçüler de bu yüzden önemlidir.
- **Geri bildirim toplanır.** Analistin "gerçek saldırı / yanlış alarm" kararları birikince elde etiketli veri oluşur ve gözetimli yöntemlere geçilebilir.

**Gerçek veri setleri (dönem projesi için).** Aşağıdaki veri setleri araştırmalarda yaygın kullanılır. Her birinin kullanım koşulları kendi sayfasında yazar; projede kullanmadan önce okunmalıdır.

| Veri seti | İçerik | Bağlantı |
| --- | --- | --- |
| Numenta Anomaly Benchmark (NAB) | 58 etiketli zaman serisi: sunucu CPU kullanımı, ağ trafiği, makine sıcaklığı (arızalı), taksi talebi | [github.com/numenta/NAB](https://github.com/numenta/NAB) |
| CIC-IDS2017 | Bir kurum ağının 5 günlük trafiği; DDoS, port taraması, kaba kuvvet ve sızma saldırıları etiketli. Akış (*flow*) kayıtlarıdır; zaman serisine çevirmek için dakikalık toplamlar alınır | [unb.ca/cic/datasets/ids-2017](https://www.unb.ca/cic/datasets/ids-2017.html) |
| UNSW-NB15 | Etiketli ağ trafiği, dokuz saldırı türü | [research.unsw.edu.au](https://research.unsw.edu.au/projects/unsw-nb15-dataset) |
| NASA PCoE veri deposu | Rulman, turbofan motoru, batarya gibi bileşenlerin arızaya kadar ölçümleri (kestirimci bakım, RUL) | [nasa.gov PCoE](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) |

**Alıştırma.** NAB'daki `realKnownCause/machine_temperature_system_failure.csv` serisini (endüstriyel bir makinenin sıcaklığı, bilinen arızalarla) indirin. İlk %30'unu referans dönem alın ve 15.8'deki üç kuralı uygulayın. Her arıza penceresi için öncü süreyi ve toplam yanlış alarm sayısını raporlayın. Ardından CUSUM'un $k$ ve $h$ ayarlarını Optuna ile seçin; amaç fonksiyonu "yanlış alarm sayısı 2'yi aşmamak koşuluyla ortalama öncü süre" olsun. Seçimi referans dönemden sonraki ilk arızayla yapın, sonuncusunu test olarak saklayın.

**Kaynaklar.** [Chandola, Banerjee ve Kumar, 2009 (anomali tespiti taraması)](https://doi.org/10.1145/1541880.1541882) · [Liu, Ting ve Zhou, 2008 (Isolation Forest)](https://doi.org/10.1109/ICDM.2008.17) · [Page, 1954 (CUSUM)](https://doi.org/10.1093/biomet/41.1-2.100) · [Akiba vd., 2019 (Optuna)](https://doi.org/10.1145/3292500.3330701) · [Optuna belgeleri](https://optuna.org)

---

[İçindekiler](../Course_notes.md) · [← 14. TimeSeriesSplit: Zaman Serisinde Çapraz Doğrulama](14_timeseriessplit_zaman_serisinde_capraz_dogrulama.md) · [16. Zaman Serisi Tahmininde 10 Altın Kural →](16_zaman_serisi_tahmininde_10_altin_kural.md)
