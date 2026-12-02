[İçindekiler](../Course_notes.md) · [← 15. TimeSeriesSplit: Zaman Serisinde Çapraz Doğrulama](15_timeseriessplit_zaman_serisinde_capraz_dogrulama.md) · [17. İleri Konular ve Dönem Projesi →](17_ileri_konular_ve_donem_projesi.md)

## 16. Zaman Serisi Tahmininde 10 Altın Kural

Bu kontrol listesini deneyi tasarlarken ve sonuçları raporlamadan önce kullanın.

### 16.1. Görsel İnceleme Vazgeçilmezdir (Visual Inspection is Non-Negotiable)

Önce seriyi çizip düzey, trend, mevsimsellik, kırılma ve eksik dönemleri işaretleyin. Ölçüm tarihinin yanında yayın tarihini ve birimi doğrulayın (Bölüm 2, 4 ve 5; yayın tarihi için 17.3).

### 16.2. Zamansal Ayrımı Koruyun (Respect the Temporal Order)

İleriye dönük performansı, tahmin başlangıcı ilerledikçe erişilebilir verilerle ölçün. Bölüm 15.1 klasik K-fold yönteminin hangi bilgi düzenini ölçtüğünü tartışır.

### 16.3. Bir Referans Noktası Belirleyin (Establish a Baseline: The Naive Model)

Naive ve mevsimsel naive için adaylarla aynı başlangıç ve ufukları kullanın. Hedef döneminde referans MAE ile modele ait MAE'yi doğrudan kıyaslayın (8.1.2 ve 8.5).

### 16.4. Durağanlığa Saygı Gösterin (Respect Stationarity)

ARMA, SARIMA ve VAR belirtimlerinde durağanlık, fark alma ve eşbütünleşme varsayımlarını kontrol edin. ADF/KPSS kararını grafik ve deterministik terim seçimiyle birlikte yorumlayın (Bölüm 3, 7 ve 18).

### 16.5. Alan Bilgisi > Algoritmalar (Domain Knowledge > Algorithms)

Bilinen takvim ile gelecekte ancak tahmin edilebilen dış değişkenleri ayırın. Kullanılan veri sürümünün tahmin anında erişilebilir olduğunu belgeleyin (17.3).

### 16.6. Veri Sızıntısına Dikkat Edin (Watch Out for Leakage)

Ölçekleyici ve diğer ön işlemleri her ayrımın eğitim diliminde uydurun. Erken durdurmayı ve hiperparametre seçimini iç doğrulamada yapın. Hazır özelliklerin hedef anından sonraki veriyi içermediğini kontrol edin (8.5 ve 15.4).

### 16.7. Teşhis Önemlidir: Hataları Kontrol Edin (Diagnostics Matter)

Artık ortalamasını, otokorelasyonu ve değişen varyansı inceleyin. Test hatalarında özellikle başarısız dönemleri ve ufukları araştırın (7.6.6 ve 15.5).

### 16.8. Belirsizliği Kucaklayın (Embrace Uncertainty)

Belirtilen düzey için kapsama ve aralık skorunu birlikte ölçün. Kalibrasyon örneğinin hangi model ve zaman düzeninden geldiğini yazın (15.7).

### 16.9. Doğru Metriği Seçin (Choose the Right Metric)

Metrik seçimini kararın kaybına bağlayın. Sıfıra yakın hedeflerde yüzde hatalarına, birimler arası karşılaştırmada ise ölçeklemeye dikkat edin (8.2).

### 16.10. Karmaşıklık ≠ Doğruluk (Complexity ≠ Accuracy)

Daha karmaşık modelin katkısını eşleşmiş test başlangıçlarında, referanslarla ve hesaplama maliyetiyle birlikte gösterin. Sinir ağlarında birden çok eğitim tohumu kullanın (14.5 ve 17.4).

### 16.11. Kapanış

Dönem projesinden önce her madde için deney defterinize kanıt ekleyin. [Proje ve değerlendirme ölçütleri](17_ileri_konular_ve_donem_projesi.md).

**Kaynak.** [Ozan Can Özdemir, 10 Rules of Time Series Forecasting](https://ozancanozdemir.github.io/posts/2025/12/10-rules-time-series-forecasting/)

---

[İçindekiler](../Course_notes.md) · [← 15. TimeSeriesSplit: Zaman Serisinde Çapraz Doğrulama](15_timeseriessplit_zaman_serisinde_capraz_dogrulama.md) · [17. İleri Konular ve Dönem Projesi →](17_ileri_konular_ve_donem_projesi.md)
