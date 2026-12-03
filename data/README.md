# Veri sözlüğü

## AirPassengers.csv

Box–Jenkins havayolu serisinin yerel CSV kopyası. Ocak 1949–Aralık 1960 arasında kesintisiz 144 ay içerir. [R datasets belgesi](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html)

| Sütun | Tanım |
| --- | --- |
| Month | Gözlem ayı, YYYY-AA |
| Passengers | Uluslararası havayolu yolcu sayısı, bin yolcu |

## AirPassengers.arff

`AirPassengers.csv` dosyasının Weka için hazır kopyası (Bölüm 12.1). Aynı 144 ayı içerir; tarih sütunu `Tarih` adıyla ve `yyyy-MM` biçimli `date` tipinde tanımlıdır, böylece Weka'da seçenek penceresi gerekmeden açılır.

| Sütun | Tanım |
| --- | --- |
| Tarih | Gözlem ayı, `date yyyy-MM` |
| Passengers | Uluslararası havayolu yolcu sayısı, bin yolcu |

## macro.csv

Bölüm 18 ve 19'da kullanılan Ocak 2015–Aralık 2024 tarihli aylık öğretim verisi. Aşağıdaki tanımlar ders notunda kullanılan anlamlardır. Depoda orijinal seri kimlikleri, veri sağlayıcısı, yayın tarihleri, revizyon durumu ve derleme adımları kayıtlı olmadığı için veri kaynağı bağımsız olarak doğrulanamıyor.

| Sütun | Derste kullanılan tanım |
| --- | --- |
| date | Gözlem ayının ilk günü |
| inflation | Enflasyon, yüzde |
| interest | Politika faizi, yüzde |
| exchange | Döviz kuru, TL |

Dönem projesinde her sütun için kaynak bağlantısı, yayın ve gözlem tarihleri, birim, frekans, dönüşüm ve veri sürümü tutulmalıdır.

## ag_trafigi.csv

Bölüm 15'te kullanılan **sentetik** ağ trafiği: Bir web sunucusunun 3–30 Mart 2025 arasındaki 5 dakikalık ölçümleri (8064 satır). Günlük ve haftalık mevsimsellik içerir; 11 etiketli olay (DDoS, hizmet kesintisi, gece taraması, veri sızdırma) yerleştirilmiştir. Sabit tohumla [`Codes/python/ch15_veri_uretimi.py`](../Codes/python/ch15_veri_uretimi.py) tarafından üretilir.

| Sütun | Tanım |
| --- | --- |
| zaman | 5 dakikalık dilimin başlangıcı, `YYYY-AA-GG SS:DD:ss` |
| istek | Dilimde gelen istek sayısı |
| giden_mb | Sunucudan çıkan veri, MB |
| olay | Olay türü: `ddos`, `kesinti`, `tarama`, `sizdirma`; olağan dilimlerde boş |
| etiket | 1: olay var, 0: olağan |

## makine_sensor.csv

Bölüm 15.8'de kullanılan **sentetik** pompa ölçümleri: 6 Ocak – 5 Mart 2025 arası saatlik 1401 satır. 26 Ocak 13.00'te tek bir sensör hatası, 22 Şubat'tan itibaren rulman aşınmasıyla yavaş bozulma ve 5 Mart 08.00'de arıza içerir. Aynı betikle üretilir.

| Sütun | Tanım |
| --- | --- |
| zaman | Ölçüm saati |
| sicaklik_c | Gövde sıcaklığı, °C |
| titresim_mm_s | Titreşim hızı (RMS), mm/s |
| durum | `normal`, `sensor_hatasi`, `bozulma`, `ariza` |

## gizemli_seriler.csv

Bölüm 6.8'deki laboratuvarda kullanılan **sentetik** üç seri (300'er gözlem). Her biri Bölüm 6.7'deki modellerden biriyle üretilmiştir; hangisinin hangi model olduğu laboratuvarın sorusudur. Üretim kodu (ve dolayısıyla cevap) [`Codes/R/ch06_manipulasyon_acf.R`](../Codes/R/ch06_manipulasyon_acf.R) dosyasının sonundadır.

| Sütun | Tanım |
| --- | --- |
| seri_1, seri_2, seri_3 | Gizemli seriler (üç ondalığa yuvarlanmış) |
