# =============================================================================
# Bölüm 5 — R'da Zaman Serisi Nesneleri: ts ve xts
# Ders notu: notlar/05_rda_zaman_serisi_nesneleri_ts_ve_xts.md, Bölüm 5 (ts oluşturma, USgas, AirPassengers,
#            xts ile düzensiz veriler, tarih bazlı filtreleme, dönem dönüştürme,
#            window() ile alt küme; giriş: Önce sonucu görelim; 5.4 Laboratuvar: ag_trafigi.csv)
#
# Çalıştırma: depo kök dizininden  Rscript Codes/R/ch05_ts_xts.R
#             ya da RStudio'da dosyayı açıp satır satır (Ctrl+Enter) çalıştırın.
# Gerekli paketler: TSstudio (USgas verisi ve ts_info()), xts (zoo ile birlikte gelir)
#   (Kurulum için bir kez: source("Codes/install_packages.R"))
#
# Not: "#>" ile başlayan yorumlar, notta verilen beklenen çıktılardır.
# =============================================================================

library(TSstudio)
library(xts)

# ---- Giriş: Önce sonucu görelim (aynı sayılar, farklı zaman bilgisi) ----
x <- as.numeric(AirPassengers)              # yalnızca 144 sayı, zaman bilgisi yok
try(decompose(x))
#> Error in decompose(x) : time series has no or less than 2 periods
ap <- ts(x, start = c(1949, 1), frequency = 12)   # aynı sayılar + zaman bilgisi
round(decompose(ap, type = "multiplicative")$figure, 2)
#>  [1] 0.91 0.88 1.01 0.98 0.98 1.11 1.23 1.22 1.06 0.92 0.80 0.90
window(ap, start = c(1960, 6), end = c(1960, 8))  # tarihle dilim alma
#>      Jun Jul Aug
#> 1960 535 622 606
ap1 <- ts(x, start = 1949, frequency = 1)          # yanlış frekans
end(ap1)
#> [1] 2092    1

# ---- 5.2.1 Elle Veri Girerek ----
# 2024 yılına ait aylık satış verisi
veri <- c(100, 105, 98, 112, 108, 115, 120, 118, 125, 130, 128, 135)

# ts nesnesi: 2024'ün 1. ayından başlıyor, frekansı 12
satis_ts <- ts(data = veri, start = c(2024, 1), frequency = 12)

print(satis_ts)
#>      Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec
#> 2024 100 105  98 112 108 115 120 118 125 130 128 135

# Zaman bilgisine erişim
start(satis_ts)       # Başlangıç
#> [1] 2024    1
end(satis_ts)         # Bitiş (veri uzunluğundan hesaplandı)
#> [1] 2024   12
frequency(satis_ts)   # Frekans
#> [1] 12
tsp(satis_ts)         # İçeride saklanan öznitelik: başlangıç, bitiş, frekans
#> [1] 2024.000 2024.917   12.000
cycle(satis_ts)       # Her gözlemin döngü içindeki sırası (1 = Ocak, ..., 12 = Aralık)
#>      Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec
#> 2024   1   2   3   4   5   6   7   8   9  10  11  12

# Her ayın ortalaması (mevsimsel analizde sık kullanılır)
tapply(satis_ts, cycle(satis_ts), mean)
#>   1   2   3   4   5   6   7   8   9  10  11  12
#> 100 105  98 112 108 115 120 118 125 130 128 135

# Döngünün ortasından başlayan çeyreklik seri: 2023'ün 3. çeyreği
ceyrek_ts <- ts(c(50, 52, 55, 53, 58, 60), start = c(2023, 3), frequency = 4)
print(ceyrek_ts)
#>      Qtr1 Qtr2 Qtr3 Qtr4
#> 2023             50   52
#> 2024   55   53   58   60
end(ceyrek_ts)
#> [1] 2024    4

# ---- 5.2.2 Paketten Gelen Veri Seti: USgas ----
data(USgas)

ts_info(USgas)
#>  The USgas series is a ts object with 1 variable and 238 observations
#>  Frequency: 12
#>  Start time: 2000 1
#>  End time: 2019 10

start(USgas)       # [1] 2000    1
end(USgas)         # [1] 2019   10
frequency(USgas)   # [1] 12

# ---- 5.2.3 R'ın Yerleşik Veri Seti: AirPassengers ----
data(AirPassengers)

class(AirPassengers)       # Zaten 'ts' formatında
#> [1] "ts"
start(AirPassengers)
#> [1] 1949    1
end(AirPassengers)
#> [1] 1960   12
frequency(AirPassengers)   # Aylık veri
#> [1] 12
length(AirPassengers)      # 12 yıl × 12 ay
#> [1] 144

# Görselleştirme
plot(AirPassengers,
     main = "Aylık Uluslararası Havayolu Yolcu Sayıları (1949-1960)",
     ylab = "Yolcu Sayısı (Bin)",
     xlab = "Yıl",
     col  = "darkblue")
grid()

# ---- 5.3 xts ile Gerçek Dünya Verileri ----
# Düzensiz aralıklı bir veri: yalnızca iş günleri (27-28 Ocak hafta sonu atlanmış)
degerler <- c(101, 103, 102, 105, 104, 107, 106)
tarihler <- as.Date(c("2024-01-25", "2024-01-26", "2024-01-29", "2024-01-30",
                      "2024-01-31", "2024-02-01", "2024-02-02"))

# xts nesnesi: veri + zaman indeksi (order.by)
veri_xts <- xts(x = degerler, order.by = tarihler)

print(veri_xts)

diff(index(veri_xts))    # Gözlemler arası süre: hafta sonunda 3 gün
#> Time differences in days
#> [1] 1 3 1 1 1 1

# İndekse ve yalın veri matrisine erişim
index(veri_xts)
coredata(veri_xts)

# ---- 5.3.1 Tarih Bazlı Filtreleme ----
# Belirli bir tarih aralığı (iki uç dahil)
veri_xts["2024-01-26/2024-01-30"]

# Belirli bir ay (ya da yıl: veri_xts["2024"])
veri_xts["2024-02"]

# Açık uçlu aralık: başlangıçtan 26 Ocak'a kadar
veri_xts["/2024-01-26"]

# ---- 5.3.2 Dönem Dönüştürme ----
# Günlük veriden haftalık veriye: to.period() her dönem için
# açılış (Open), en yüksek (High), en düşük (Low) ve kapanış (Close) değerlerini hesaplar
haftalik_veri <- to.period(veri_xts, period = "weeks")
print(haftalik_veri)
#>            veri_xts.Open veri_xts.High veri_xts.Low veri_xts.Close
#> 2024-01-26           101           103          101            103
#> 2024-02-02           102           107          102            106

# Aylık ortalamalar (sütun bazında ortalama için colMeans önerilir)
aylik_ortalama <- apply.monthly(veri_xts, FUN = colMeans)
print(aylik_ortalama)
#>             [,1]
#> 2024-01-31 103.0
#> 2024-02-02 106.5

# ts nesnesini xts'e dönüştürme (aylık seride indeks 'yearmon' sınıfında olur)
head(as.xts(AirPassengers), 3)
#>          [,1]
#> Jan 1949  112
#> Feb 1949  118
#> Mar 1949  132

# ---- 5.2.4 Veri Alt Kümesi Alma: window() ----
# AirPassengers'tan 1955-1957 dönemini seçelim
ap_pencere <- window(AirPassengers, start = c(1955, 1), end = c(1957, 12))
print(ap_pencere)
length(ap_pencere)
#> [1] 36

# USgas'tan 2010-2015 yılları arasındaki veri
subset_gas <- window(USgas, start = c(2010, 1), end = c(2015, 12))
length(subset_gas)   # 6 yıl × 12 ay
#> [1] 72

# Eğitim/test ayrımı: son iki yılı test için ayıralım
egitim <- window(AirPassengers, end = c(1958, 12))     # 1949-1958
test   <- window(AirPassengers, start = c(1959, 1))    # 1959-1960
length(egitim)
#> [1] 120
length(test)
#> [1] 24

# ---- 5.3.2 sonu: xts nesnesini yeniden ts nesnesine çevirmek ----
# xts → ts: değerler coredata() ile alınır, start ve frequency elle verilir
ap_xts <- as.xts(AirPassengers)
ap_ts  <- ts(as.numeric(coredata(ap_xts)), start = c(1949, 1), frequency = 12)
tsp(ap_ts)
#> [1] 1949.000 1960.917   12.000
all.equal(ap_ts, AirPassengers)   # baştaki ts ile aynı mı?
#> [1] TRUE

# ---- 5.4 Laboratuvar: Ham bir CSV'den modele hazır bir ts'ye ----
# Depo kök dizininden çalıştırın (veri: data/ag_trafigi.csv)
ag <- read.csv("data/ag_trafigi.csv")
x  <- xts(ag$istek, order.by = as.POSIXct(ag$zaman, tz = "UTC"))   # 1) xts kur
nrow(x); periodicity(x)
#> [1] 8064
#> 5 minute periodicity from 2025-03-03 to 2025-03-30 23:55:00

gunluk <- apply.daily(x, colSums)                                 # 2) günlük toplamlar
nrow(gunluk); head(gunluk, 3)
#> [1] 28
#>                       [,1]
#> 2025-03-03 23:55:00 111120
#> 2025-03-04 23:55:00 111476
#> 2025-03-05 23:55:00 111286

g <- ts(as.numeric(gunluk), frequency = 7)                        # 3) ts: haftalık döngü (1 = Pzt)
round(tapply(g, cycle(g), mean))                                  # 4) haftanın günlerine göre ortalama
#>      1      2      3      4      5      6      7
#> 115138 117526 116404 117965 120832  77919  75936

egitim <- window(g, end = c(3, 7))                                # 5) ilk 3 hafta eğitim,
test   <- window(g, start = c(4, 1))                              #    son hafta test
length(egitim); length(test)
#> [1] 21
#> [1] 7

# Şimdi siz (1): saatlik toplamlar ve günlük döngü
saatlik <- period.apply(x, endpoints(x, "hours"), colSums)
nrow(saatlik)
#> [1] 672
h <- ts(as.numeric(saatlik), frequency = 24)
p <- tapply(h, cycle(h), mean)
which.max(p); which.min(p)    # cycle 12 = 11:00, cycle 2 = 01:00
#> 12
#> 12
#>  2
#>  2

# Şimdi siz (2): "geçen haftanın aynı günü" tahmini
tahmin <- window(g, start = c(3, 1), end = c(3, 7))
mean(abs(as.numeric(test) - as.numeric(tahmin)))
#> [1] 6748
