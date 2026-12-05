[İçindekiler](../Course_notes.md) · [← 15. Anomali Tespiti ve Optuna ile Hiperparametre Optimizasyonu](15_anomali_tespiti_ve_optuna.md) · [17. İleri Konular ve Dönem Projesi →](17_ileri_konular_ve_donem_projesi.md)

## 16. Zaman Serisi Tahmininde 10 Altın Kural

Bu kontrol listesini deneyi tasarlarken ve sonuçları raporlamadan önce kullanın. Kuralların hiçbiri yeni değildir; her biri önceki bölümlerde bir kez çiğnendi ve bedeli sayıyla görüldü. Her kuralın altında bu bedeli ("Derste ne oldu?") ve raporunuzu denetlerken soracağınız soruyu ("Kontrol sorusu") bulacaksınız.

**Önce sonucu görelim.** Şöyle bir rapor düşünün: "Rastgele orman modelimiz aylık dolar kurunu ortalama **0.35 TL** hatayla tahmin ediyor." Kod çalışıyor, sayı doğru hesaplanmış. Ama analiz üç kuralı birden çiğniyor. Kurallar sırayla uygulanınca aynı modelin hatası şöyle değişir (16.12'deki laboratuvar):

| Adım | Ortalama MAE (TL) |
| --- | ---: |
| Rapordaki sonuç: rastgele K-fold, sızıntılı bir özellik | 0.354 |
| Sızıntılı özellik çıkarıldı (kural 6) | 0.393 |
| Doğrulama zamana saygılı yapıldı (kural 2) | 3.043 |
| Referans eklendi: "geçen ayın kuru" (kural 3) | 0.507 |

Gerçek hata rapordakinin yaklaşık 9 katıdır. Üstelik model, hiçbir şey öğrenmeyen naive yöntemin altı kat gerisindedir. Kod hatasız çalışıyordu; sorun deneyin tasarımındaydı. Bu bölümdeki kurallar tam olarak bu tür hataları yakalamak içindir.

### 16.1. Görsel İnceleme Vazgeçilmezdir (Visual Inspection is Non-Negotiable)

Önce seriyi çizip düzey, trend, mevsimsellik, kırılma ve eksik dönemleri işaretleyin. Ölçüm tarihinin yanında yayın tarihini ve birimi doğrulayın (Bölüm 2, 4 ve 5; yayın tarihi için 17.3).

- **Derste ne oldu?** `AirPassengers`'ın mevsim dalgası 1949'da 44, 1960'ta 232 bin yolcuydu (Uygulama 2.4). Grafikteki bu "huniyi" görmeden toplamsal bir Prophet kuran, 1960'ta MAE 33.43 alır. Çarpımsal model aynı yılda 21.87 verir (9.3). Trendin yönü de önemlidir: Düşen bir seride ağaç modelleri birinci olabilir, yükselen bir seride sonuncu olur (12.7).
- **Kontrol sorusu:** Seriyi çizdim mi? Dalgalar seviyeyle büyüyor mu, trend hangi yönde, bir kırılma var mı?

### 16.2. Zamansal Ayrımı Koruyun (Respect the Temporal Order)

Modeli, gerçekte tahmin yapacağı koşulda ölçün: Her tahmin, yalnızca o ana kadar erişilebilir olan veriyle yapılmalıdır. Bölüm 14.1 klasik K-fold yönteminin hangi bilgi düzenini ölçtüğünü tartışır.

- **Derste ne oldu?** Aynı rastgele orman, aynı veriyle rastgele K-fold'da MAE 15.02, zamana saygılı `TimeSeriesSplit`'te 30.57 verdi (Bölüm 14, giriş). Rastgele bölme hatayı yarı yarıya küçük gösterdi.
- **Kontrol sorusu:** Test dönemindeki her tahmin, yalnızca o tarihten önceki verilerle mi yapıldı?

### 16.3. Bir Referans Noktası Belirleyin (Establish a Baseline: The Naive Model)

Naive ve mevsimsel naive için adaylarla aynı başlangıç ve ufukları kullanın. Hedef döneminde referans MAE ile modele ait MAE'yi doğrudan kıyaslayın (8.1.2 ve 8.5).

- **Derste ne oldu?** "Geçen yılın aynı ayı + %10" kuralı 1960'ta MAE 14.92 verdi; seviyeyi tahmin eden XGBoost 27.49'da kaldı (10.3). Saatlik ağ trafiğinde adım adım ayarlanan Prophet bile "geçen haftanın aynı saati"ni geçemedi: 410.3'e karşı 393.5 (9.5).
- **Kontrol sorusu:** Raporda en az bir naive satırı var mı ve aynı tarihlerde mi hesaplandı?

### 16.4. Durağanlığa Saygı Gösterin (Respect Stationarity)

ARMA, SARIMA ve VAR belirtimlerinde durağanlık, fark alma ve eşbütünleşme varsayımlarını kontrol edin. ADF/KPSS kararını grafik ve deterministik terim seçimiyle birlikte yorumlayın (Bölüm 3, 7 ve 18).

- **Derste ne oldu?** Birbirinden tamamen bağımsız iki rastgele yürüyüşün düzeyleriyle kurulan regresyon, 1000 denemenin %83'ünde "anlamlı" bir ilişki buldu; farklarla bu oran %4.4'e indi (Uygulama 18.3.3). Düzey serilerle kurulan VAR'ın en büyük öz değeri 0.996 çıktı ve şoklar neredeyse hiç sönmedi (18.9).
- **Kontrol sorusu:** Seriler durağan mı? Değilse fark aldım mı ya da eşbütünleşmeyi sınadım mı?

### 16.5. Alan Bilgisi > Algoritmalar (Domain Knowledge > Algorithms)

Gelecekte kesin bilinen bilgileri (takvim, planlı tatil) ancak tahmin edilebilen dış değişkenlerden (sıcaklık, kur) ayırın. Kullanılan veri sürümünün tahmin anında erişilebilir olduğunu belgeleyin (17.3).

- **Derste ne oldu?** Prophet'a Türkiye tatil takvimini vermek, bayram günlerindeki 80 adetlik ek satışı yakalamasını sağladı (bulunan etki 82.5; Uygulama 9.1.3). Buna karşılık enflasyon modeline aynı ayın kurunu eklemek test hatasını 6.75'ten 16.29'a çıkardı ve gelecek kur bilinmediği için tahmin bile üretilemedi (Uygulama 12.3.4).
- **Kontrol sorusu:** Kullandığım her dış değişkenin gelecekteki değeri, tahmin anında elimde olacak mı?

### 16.6. Veri Sızıntısına Dikkat Edin (Watch Out for Leakage)

Ölçekleyici ve diğer ön işlemleri her ayrımın eğitim diliminde uydurun. Erken durdurmayı ve hiperparametre seçimini iç doğrulamada yapın. Hazır özelliklerin hedef anından sonraki veriyi içermediğini kontrol edin (8.5 ve 14.4).

- **Derste ne oldu?** `y_t − y_{t−12}` biçiminde tanımlanan bir "yıllık değişim" özelliği, tahmin edilmek istenen değeri içinde taşıyordu (11.2). Ayarı test yılına bakarak seçmek Prophet'a 19.83'lük iyimser bir sonuç verdi; ayarı yalnızca geçmiş yıllarda seçen dürüst süreç 17.92 buldu (Uygulama 9.3b ve 15.7.6). 16.12'deki laboratuvarda merkezli bir hareketli ortalama da aynı işi görür.
- **Kontrol sorusu:** Hiçbir özellik, ölçekleyici ya da ayar seçimi, test dönemindeki ya da hedef anından sonraki bir bilgiyi görüyor mu?

### 16.7. Teşhis Önemlidir: Hataları Kontrol Edin (Diagnostics Matter)

Artık ortalamasını, otokorelasyonu ve değişen varyansı inceleyin. Test hatalarında özellikle başarısız dönemleri ve ufukları araştırın (7.6.6 ve 14.5).

- **Derste ne oldu?** VAR'ın artık testi (portmanteau) p < 0.001 verdi: Modelin yakalayamadığı bir yapı kalmıştı (18.9.1). Seriler farklarla modellenince sonuç iyileşti (p = 0.00014), ama hâlâ reddedildi ve rapora sınırlılık olarak yazılması gerekti (18.11). Weka'da 12 adımlık hatanın ani sıçraması ise yalnızca 3 tahmine dayanıyordu (12.6).
- **Kontrol sorusu:** Artıklarda desen kaldı mı? Modelin en kötü olduğu dönemi ve ufku biliyor muyum?

### 16.8. Belirsizliği Kucaklayın (Embrace Uncertainty)

Belirtilen düzey için kapsama ve aralık skorunu birlikte ölçün. Kalibrasyon örneğinin hangi model ve zaman düzeninden geldiğini yazın (14.7).

- **Derste ne oldu?** Prophet'ın %80'lik bandı 1960'ın 12 ayından yalnızca 4'ünü kapsadı; model gereğinden fazla kendinden emindi (Uygulama 9.3a). Chronos-2'nin aynı düzeydeki bandı ise beş yılda ayların ortalama %75'ini kapsadı (17.7).
- **Kontrol sorusu:** Raporda bir aralık var mı ve gerçekten söylediği oranda kapsıyor mu?

### 16.9. Doğru Metriği Seçin (Choose the Right Metric)

Metrik seçimini kararın kaybına bağlayın. Sıfıra yakın hedeflerde yüzde hatalarına, birimler arası karşılaştırmada ise ölçeklemeye dikkat edin (8.2).

- **Derste ne oldu?** Hiç alarm vermeyen bir anomali dedektörü %97.6 doğruluk aldı, ama tek bir saldırıyı bile yakalamadı; F1'i 0'dı (15.3). Dengesiz sınıflarda doğruluk yanıltır.
- **Kontrol sorusu:** Seçtiğim metrik, gerçek hayattaki hatanın maliyetini yansıtıyor mu?

### 16.10. Karmaşıklık ≠ Doğruluk (Complexity ≠ Accuracy)

Daha karmaşık modelin katkısını eşleşmiş test başlangıçlarında, referanslarla ve hesaplama maliyetiyle birlikte gösterin. Sinir ağlarında birden çok eğitim tohumu kullanın (13.5 ve 17.4).

- **Derste ne oldu?** Aynı 60 aylık testte SARIMA'nın RMSE'si 13.96, GRU'nunki 183.64'tü; GRU yalnızca tohum değiştirilince 47.31'e indi (13.3 ve 13.5). Ağ trafiğinde birkaç satırlık mevsimsel profil yöntemi F1 0.983 ile Isolation Forest'ı (0.523; Optuna ayarıyla 0.447) geride bıraktı (15.7.5).
- **Kontrol sorusu:** Karmaşık model, basit bir modeli birden çok başlangıçta ve birden çok tohumda yeniyor mu?

### 16.11. Kapanış

Dönem projesinden önce her madde için deney defterinize kanıt ekleyin. On kontrol sorusunu raporunuzun sonuna bir tablo olarak koymak iyi bir alışkanlıktır: her soru, cevabı ve kanıtın bulunduğu hücre ya da şekil. [Proje ve değerlendirme ölçütleri](17_ileri_konular_ve_donem_projesi.md).

### 16.12. Laboratuvar: Hatalı Bir Raporu Denetleyin

Girişteki raporu kendiniz yeniden üretip adım adım düzeltelim. Veri, Bölüm 18'deki `data/macro.csv` dosyasının aylık dolar kuru (USD/TRY) serisidir. Raporu yazan kişi 12 gecikmeye ek olarak "12 aylık ortalama" diye bir özellik kurmuş, rastgele orman eğitmiş ve sonucu rastgele K-fold çapraz doğrulamayla ölçmüştür.

> **Uygulama 16.12 · Beş satırlık denetim** (Python, ~5 dk)
>
> ```python
> import numpy as np
> import pandas as pd
> from sklearn.ensemble import RandomForestRegressor
> from sklearn.linear_model import Ridge
> from sklearn.pipeline import make_pipeline
> from sklearn.preprocessing import StandardScaler
> from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score
>
> seri = pd.read_csv("data/macro.csv", parse_dates=["date"], index_col="date")["exchange"]   # aylık
> X = pd.DataFrame({f"lag_{l}": seri.shift(l) for l in range(1, 13)})        # 12 gecikme
> X["ort_12"] = seri.rolling(12, center=True).mean()                         # 12 aylık ortalama (merkezli!)
> X = X.dropna()
> y = seri.loc[X.index]
> temiz = X.drop(columns="ort_12")
>
> def mae(model, ozellik, cv):
>     return -cross_val_score(model, ozellik, y, cv=cv, scoring="neg_mean_absolute_error").mean()
>
> rastgele = KFold(n_splits=5, shuffle=True, random_state=0)
> zamansal = TimeSeriesSplit(n_splits=5, test_size=12)                       # Ağu 2019 - Tem 2024, yıl yıl
> orman = RandomForestRegressor(random_state=0)
> ridge = make_pipeline(StandardScaler(), Ridge())
> naive = np.mean([np.abs(y.iloc[va] - temiz["lag_1"].iloc[va]).mean() for _, va in zamansal.split(temiz)])
>
> print("A) Rapordaki sonuç (orman, rastgele KFold, ort_12):", round(mae(orman, X, rastgele), 3))
> print("B) ort_12 çıkarılınca                             :", round(mae(orman, temiz, rastgele), 3))
> print("C) + zamana saygılı doğrulama                     :", round(mae(orman, temiz, zamansal), 3))
> print("D) Ridge, aynı zamansal doğrulama                 :", round(mae(ridge, temiz, zamansal), 3))
> print("E) Naive: geçen ayın değeri                       :", round(naive, 3))
> ```
>
> `rolling(12, center=True)` ortalamayı ayın **iki yanındaki** aylardan alır: Temmuz'un "12 aylık ortalaması" Ocak'tan Aralık'a kadar uzanır, yani gelecekteki altı ayı içerir. `naive` satırı, zamansal doğrulamanın her test yılında "bu ayın kuru = geçen ayın kuru" tahmininin MAE'sini hesaplayıp beş yılın ortalamasını alır. Böylece modellerle aynı aylarda ölçülür (kural 3).
>
> **Ne göreceksiniz** (scikit-learn 1.8):
>
> ```text
> A) Rapordaki sonuç (orman, rastgele KFold, ort_12): 0.354
> B) ort_12 çıkarılınca                             : 0.393
> C) + zamana saygılı doğrulama                     : 3.043
> D) Ridge, aynı zamansal doğrulama                 : 0.82
> E) Naive: geçen ayın değeri                       : 0.507
> ```
>
> Satır satır denetleyelim:
>
> 1. **A → B, kural 6 (sızıntı):** Merkezli ortalama geleceği görür. Onu çıkarmak hatayı biraz artırır (0.354 → 0.393). Rastgele K-fold'da etkisi küçüktür, çünkü bu düzende model zaten komşu ayları görmektedir.
> 2. **B → C, kural 2 (zamansal ayrım):** Asıl büyük fark buradadır. Rastgele K-fold'da test ayının bir önceki ve bir sonraki ayı eğitimdedir; model aradaki boşluğu doldurmaktan başka bir iş yapmaz. Zamana saygılı doğrulamada ise her yıl, yalnızca geçmiş yıllarla tahmin edilir. Kur 2015'te 2.32 TL'den 2024'te 34.85 TL'ye çıktığı için rastgele orman eğitimde görmediği düzeylere ulaşamaz (Bölüm 11.3). Hata 3.043'e, yani yaklaşık 9 katına çıkar.
> 3. **C → D → E, kural 3 ve 10 (referans ve karmaşıklık):** Trendi uzatabilen Ridge çok daha iyidir (0.82). Ama "geçen ayın kuru" diyen naive yöntem ikisini de yener (0.507). Döviz kuru gibi finansal serilerde bu sık görülen bir durumdur: Bir sonraki ayın en iyi tahmini çoğu zaman bugünkü değerdir.
> 4. **Doğru rapor cümlesi** artık şudur: "Bu veride ve bu özelliklerle denediğimiz modellerin hiçbiri, geçen ayın kurunu tekrarlayan naive yöntemi yenemedi." Bu bir başarısızlık değil, dürüst bir sonuçtur. Bir sonraki adım ya daha iyi bir model ya da daha iyi bir soru aramaktır (ör. değişimi tahmin etmek, Bölüm 11.4.2).
>
> **Şimdi siz:** İlk okuma satırındaki `["exchange"]`'i `["inflation"]` yapın ve denetimi enflasyon serisinde tekrarlayın. Aynı hikâye geçerli mi?
>
> <details><summary>Cevap</summary>
>
> ```text
> A) Rapordaki sonuç (orman, rastgele KFold, ort_12): 2.401
> B) ort_12 çıkarılınca                             : 2.841
> C) + zamana saygılı doğrulama                     : 11.276
> D) Ridge, aynı zamansal doğrulama                 : 3.899
> E) Naive: geçen ayın değeri                       : 3.156
> ```
>
> Evet. Rapordaki 2.40 puanlık hata, zamana saygılı doğrulamada 11.28'e çıkar; yaklaşık 4.7 kat. Ridge (3.90) yine ormandan çok iyidir, ama naive yöntemin (3.16) gerisinde kalır. İki seride de kuralların sırası aynı sonucu verir: Önce sızıntıyı kapatın, sonra zamana saygılı ölçün, en sonda her şeyi bir referansla aynı tabloya yazın.
>
> </details>

**Kaynak.** [Ozan Can Özdemir, 10 Rules of Time Series Forecasting](https://ozancanozdemir.github.io/posts/2025/12/10-rules-time-series-forecasting/)

---

[İçindekiler](../Course_notes.md) · [← 15. Anomali Tespiti ve Optuna ile Hiperparametre Optimizasyonu](15_anomali_tespiti_ve_optuna.md) · [17. İleri Konular ve Dönem Projesi →](17_ileri_konular_ve_donem_projesi.md)
