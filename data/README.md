# Veri sözlüğü

## AirPassengers.csv

Box–Jenkins havayolu serisinin yerel CSV kopyası. Ocak 1949–Aralık 1960 arasında kesintisiz 144 ay içerir. [R datasets belgesi](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html)

| Sütun | Tanım |
| --- | --- |
| Month | Gözlem ayı, YYYY-AA |
| Passengers | Uluslararası havayolu yolcu sayısı, bin yolcu |

## AirPassengers.arff

`AirPassengers.csv` dosyasının Weka için hazır kopyası (Bölüm 14.1). Aynı 144 ayı içerir; tarih sütunu `Tarih` adıyla ve `yyyy-MM` biçimli `date` tipinde tanımlıdır, böylece Weka'da seçenek penceresi gerekmeden açılır.

| Sütun | Tanım |
| --- | --- |
| Tarih | Gözlem ayı, `date yyyy-MM` |
| Passengers | Uluslararası havayolu yolcu sayısı, bin yolcu |

## macro.csv

Bölüm 10 ve 11'de kullanılan Ocak 2015–Aralık 2024 tarihli aylık öğretim verisi. Aşağıdaki tanımlar ders notunda kullanılan anlamlardır. Depoda orijinal seri kimlikleri, veri sağlayıcısı, yayın tarihleri, revizyon durumu ve derleme adımları kayıtlı olmadığı için veri kaynağı bağımsız olarak doğrulanamıyor.

| Sütun | Derste kullanılan tanım |
| --- | --- |
| date | Gözlem ayının ilk günü |
| inflation | Enflasyon, yüzde |
| interest | Politika faizi, yüzde |
| exchange | Döviz kuru, TL |

Dönem projesinde her sütun için kaynak bağlantısı, yayın ve gözlem tarihleri, birim, frekans, dönüşüm ve veri sürümü tutulmalıdır.
