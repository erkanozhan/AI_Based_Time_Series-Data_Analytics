# =============================================================================
# Bölüm 4 — R'da Tarih ve Zaman Nesneleri
# Ders notu: notlar/04_rda_tarih_ve_zaman_nesneleri.md, Bölüm 4 (giriş: Önce sonucu görelim, Date, POSIXct,
#            POSIXlt, saat dilimleri, lubridate, tarih aritmetiği, 4.5 Laboratuvar: ag_trafigi.csv)
#
# Çalıştırma: depo kök dizininden  Rscript Codes/R/ch04_tarih_zaman.R
#             ya da RStudio'da dosyayı açıp satır satır (Ctrl+Enter) çalıştırın.
# Gerekli paketler: lubridate
#   (Kurulum için bir kez: source("Codes/install_packages.R"))
#
# Not: "#>" ile başlayan yorumlar, notta verilen beklenen çıktılardır.
#      Sys.Date() ve Sys.time() kullanan satırların çıktısı
#      çalıştırdığınız güne göre değişir. Notta gösterilen çıktılar saat
#      dilimi "Europe/Istanbul" ve tarih dili Türkçe olan bir bilgisayarda
#      üretilmiştir. Ay ve gün adları (%B, %A, wday(label = TRUE))
#      bilgisayarınızın dil ayarına göre Türkçe ya da İngilizce yazılır.
#      Ayarlarınızı görmek için: Sys.timezone(), Sys.getlocale("LC_TIME")
# =============================================================================

library(lubridate)

# Türkçe gün/ay adları için (isteğe bağlı, oturum başına bir kez):
# Sys.setlocale("LC_TIME", "Turkish_Türkiye.utf8")   # Windows ("Turkish_Turkey.utf8" de olabilir)
# Sys.setlocale("LC_TIME", "tr_TR.UTF-8")            # Linux / macOS

# ---- Giriş: Önce sonucu görelim (üç sessiz tuzak) ----
metin <- c("01/02/2024", "15/02/2024", "03/03/2024", "20/03/2024")   # gün/ay/yıl
as.Date(metin)                          # 1) biçim verilmedi
#> [1] "0001-02-20" "0015-02-20" "0003-03-20" "0020-03-20"
dmy(metin)                              #    sıra söylendi: gün-ay-yıl
#> [1] "2024-02-01" "2024-02-15" "2024-03-03" "2024-03-20"
ist <- ymd_hm("2024-02-01 14:30", tz = "Europe/Istanbul")
ny  <- ymd_hm("2024-02-01 14:30", tz = "America/New_York")
ny - ist                                # 2) aynı duvar saati, farklı an
#> Time difference of 8 hours
ymd("2024-01-31") + months(1)           # 3) 31 Şubat yok
#> [1] NA
ymd("2024-01-31") %m+% months(1)        #    ay sonunda dur
#> [1] "2024-02-29"

# ---- 4.2 Date, POSIXct ve POSIXlt sınıfları ----
# Date: içeride gün sayısı
d <- as.Date("2024-02-01")
class(d)
#> [1] "Date"
as.numeric(d)          # 1970-01-01'den bu yana geçen gün
#> [1] 19754
as.Date(19754)         # Ters yön: sayıdan tarihe
#> [1] "2024-02-01"
d + 1                  # Bir gün sonrası: sayıya 1 eklemek yeterli
#> [1] "2024-02-02"

# POSIXct: içeride saniye sayısı (saat UTC'ye göre 14:30)
ct <- as.POSIXct("2024-02-01 14:30:00", tz = "UTC")
class(ct)
#> [1] "POSIXct" "POSIXt"
as.numeric(ct)         # 1970-01-01 00:00:00 UTC'den bu yana geçen saniye
#> [1] 1706797800

# POSIXlt: bileşen listesi
lt <- as.POSIXlt(ct)
lt$hour                # Saat
#> [1] 14
lt$mday                # Ayın günü
#> [1] 1
lt$mon                 # Ay: DİKKAT, 0'dan başlar (0 = Ocak, 1 = Şubat)
#> [1] 1
lt$year                # Yıl: DİKKAT, 1900'den bu yana geçen yıl
#> [1] 124
lt$year + 1900
#> [1] 2024

# Sistem saati (çıktı çalıştırdığınız ana göre değişir)
Sys.Date()     # Bugünün tarihi (Date)
Sys.time()     # Şu anki zaman (POSIXct)

# ---- 4.2.1 Metni Tarihe Çevirmek: as.Date() ve Format Kodları ----
as.Date("2024-02-01")                    # ISO biçimi: sorunsuz
#> [1] "2024-02-01"

as.Date("01/02/2024")                    # Biçim verilmedi: YANLIŞ ama hata yok!
#> [1] "0001-02-20"

as.Date("01/02/2024", format = "%d/%m/%Y")   # Türkiye/Avrupa: gün/ay/yıl
#> [1] "2024-02-01"
as.Date("01/02/2024", format = "%m/%d/%Y")   # ABD: ay/gün/yıl
#> [1] "2024-01-02"
as.Date("01.02.2024", format = "%d.%m.%Y")   # Noktalı Türkçe yazım
#> [1] "2024-02-01"
as.Date("15/03/2024", format = "%m/%d/%Y")   # 15. ay yok: hata değil, sessizce NA
#> [1] NA
as.Date("2024-02-30", format = "%Y-%m-%d")   # Takvimde olmayan gün
#> [1] NA

# Tarih ve saati birlikte okumak: as.POSIXct() + format + tz
as.POSIXct("01.02.2024 14:30", format = "%d.%m.%Y %H:%M", tz = "Europe/Istanbul")
#> [1] "2024-02-01 14:30:00 +03"

# Ters yön: tarihi istenen biçimde metne çevirmek
d <- as.Date("2024-02-01")
format(d, "%d.%m.%Y")        # Türkçe raporlar için
#> [1] "01.02.2024"
format(d, "%j")              # Yılın kaçıncı günü
#> [1] "032"
format(ct, "%Y-%m-%dT%H:%M:%SZ")   # ISO 8601 (UTC)
#> [1] "2024-02-01T14:30:00Z"

# ---- 4.2.2 Saat Dilimleri (tz) ----
ist <- as.POSIXct("2024-02-01 14:30:00", tz = "Europe/Istanbul")
ny  <- as.POSIXct("2024-02-01 14:30:00", tz = "America/New_York")

ist
#> [1] "2024-02-01 14:30:00 +03"
ny
#> [1] "2024-02-01 14:30:00 EST"

ny - ist            # Duvar saatleri aynı ama anlar farklı
#> Time difference of 8 hours

as.numeric(ist)     # İçerideki sayı: UTC saniyesi
#> [1] 1706787000
as.numeric(ny)
#> [1] 1706815800
format(ist, tz = "UTC", usetz = TRUE)   # Aynı anı UTC olarak göster
#> [1] "2024-02-01 11:30:00 UTC"

# lubridate ile saat dilimi dönüşümleri
x <- ymd_hms("2024-02-01 14:30:00", tz = "Europe/Istanbul")

with_tz(x, "UTC")      # Aynı AN, farklı saatle gösterim
#> [1] "2024-02-01 11:30:00 UTC"
force_tz(x, "UTC")     # Aynı DUVAR SAATİ, farklı an (saat dilimi yanlış girilmişse düzeltmek için)
#> [1] "2024-02-01 14:30:00 UTC"

# ---- 4.3 lubridate Paketi: Okuma (ayrıştırma) fonksiyonları ----
ymd("2024-03-15")        # yıl-ay-gün
#> [1] "2024-03-15"
dmy("15.03.2024")        # gün-ay-yıl (Türkçe yazım)
#> [1] "2024-03-15"
mdy("03/15/2024")        # ay-gün-yıl (ABD yazımı)
#> [1] "2024-03-15"
ymd("20240315")          # ayraçsız da çalışır (ISO 8601 temel biçimi)
#> [1] "2024-03-15"
ymd("01/02/2024")        # Sıra uymuyor: tahmin etmez, NA + uyarı verir
#> [1] NA
#> Warning message:
#> All formats failed to parse. No formats found.

# Tarih + saat: ymd_hms(), dmy_hm() vb.
ymd_hms("2024-03-15 14:30:00")            # tz verilmezse UTC varsayılır
#> [1] "2024-03-15 14:30:00 UTC"
ymd_hms("2024-03-15T14:30:00+03:00")      # ISO 8601 ve saat farkı tanınır
#> [1] "2024-03-15 11:30:00 UTC"

# ---- 4.3 lubridate Paketi: Bileşen çekme fonksiyonları ----
t1 <- ymd("2024-03-15")

year(t1)                    # 2024
month(t1)                   # 3
day(t1)                     # 15
yday(t1)                    # 75  (yılın 75. günü)
quarter(t1)                 # 1   (1. çeyrek)
isoweek(t1)                 # 11  (ISO 8601 hafta numarası)
wday(t1)                    # 6   (varsayılan: 1 = Pazar, ..., 7 = Cumartesi)
wday(t1, week_start = 1)    # 5   (1 = Pazartesi olacak şekilde)
wday(t1, label = TRUE)      # Cum (Türkçe sistemde) / Fri (İngilizce sistemde)

# ---- 4.3 lubridate Paketi: Yuvarlama fonksiyonları ----
floor_date(t1, "month")                  # Ayın ilk günü
#> [1] "2024-03-01"
floor_date(t1, "week", week_start = 1)   # Haftanın pazartesisi
#> [1] "2024-03-11"
ceiling_date(t1, "month")                # Sonraki ayın ilk günü
#> [1] "2024-04-01"

# ---- 4.4 Tarih Aritmetiği ve Tarih Dizileri ----
baslangic <- as.Date("2024-01-01")

# Base R: Date nesnesine sayı eklemek = gün eklemek
baslangic + 30
#> [1] "2024-01-31"

# lubridate ile okunur biçimde gün, hafta, ay, yıl ekleme
baslangic + days(30)
#> [1] "2024-01-31"
baslangic + weeks(2)
#> [1] "2024-01-15"
baslangic + months(3)
#> [1] "2024-04-01"
baslangic + years(1)
#> [1] "2025-01-01"

# İki tarih arasındaki fark (difftime nesnesi)
bitis <- as.Date("2024-12-31")
fark <- bitis - baslangic
fark
#> Time difference of 365 days
as.numeric(fark)                                  # Sayıya çevirme
#> [1] 365
difftime(bitis, baslangic, units = "weeks")       # Farklı birimde
#> Time difference of 52.14286 weeks

# Düzenli tarih dizileri: aylık bir tarih dizisi (çok sık kullanılır)
aylik_dizi <- seq(from = as.Date("2024-01-01"),
                  to   = as.Date("2024-12-31"),
                  by   = "month")
aylik_dizi
#>  [1] "2024-01-01" "2024-02-01" "2024-03-01" "2024-04-01" "2024-05-01"
#>  [6] "2024-06-01" "2024-07-01" "2024-08-01" "2024-09-01" "2024-10-01"
#> [11] "2024-11-01" "2024-12-01"

# Başlangıç + adım + uzunluk ile
seq(as.Date("2024-01-01"), by = "week", length.out = 4)
#> [1] "2024-01-01" "2024-01-08" "2024-01-15" "2024-01-22"

# ---- 4.4.1 Ay Sonu Tuzağı ve %m+% ----
ymd("2024-01-31") + months(1)        # 31 Şubat yok -> NA
#> [1] NA
ymd("2024-01-31") %m+% months(1)     # Ayın son gününe yuvarlar
#> [1] "2024-02-29"
ymd("2024-01-31") %m+% months(0:3)   # Ay sonu dizisi
#> [1] "2024-01-31" "2024-02-29" "2024-03-31" "2024-04-30"

# Base R'ın seq() fonksiyonu ise taşan günü sonraki aya kaydırır:
seq(as.Date("2024-01-31"), by = "month", length.out = 4)
#> [1] "2024-01-31" "2024-03-02" "2024-03-31" "2024-05-01"

# ---- 4.4.2 Period ve Duration ----
days(1)       # period
#> [1] "1d 0H 0M 0S"
ddays(1)      # duration
#> [1] "86400s (~1 days)"

# Berlin'de 31 Mart 2024 gecesi saatler 02:00'den 03:00'e alındı
x <- ymd_hms("2024-03-30 12:00:00", tz = "Europe/Berlin")
x + days(1)     # Ertesi gün aynı saat (gerçekte 23 saat geçti)
#> [1] "2024-03-31 12:00:00 CEST"
x + ddays(1)    # Tam 24 saat sonra
#> [1] "2024-03-31 13:00:00 CEST"

# Artık yıl
ymd("2024-02-29") + years(1)     # 29 Şubat 2025 yok
#> [1] NA
ymd("2024-02-29") + dyears(1)    # 365.25 gün sonrası
#> [1] "2025-02-28 06:00:00 UTC"

# Tam yaş: interval() + %/% (tam sayı bölmesi)
dogum <- ymd("2001-10-29")
bitis <- ymd("2026-10-25")
interval(dogum, bitis) %/% years(1)     # kaç tam takvim yılı
#> [1] 24
as.numeric(bitis - dogum) %/% 365       # gün / 365: artık günler yüzünden YANLIŞ
#> [1] 25

# ---- 4.5 Laboratuvar: Gerçek bir zaman damgası sütununu okumak ----
# Depo kök dizininden çalıştırın (veri: data/ag_trafigi.csv)
ag <- read.csv("data/ag_trafigi.csv")
class(ag$zaman)                                  # 1) okunan sütun ne türde?
#> [1] "character"
ag$zaman <- ymd_hms(ag$zaman, tz = "UTC")        #    metni POSIXct'ye çevir
range(ag$zaman); sum(is.na(ag$zaman))            #    iki temel kontrol
#> [1] "2025-03-03 00:00:00 UTC" "2025-03-30 23:55:00 UTC"
#> [1] 0

tam <- seq(min(ag$zaman), max(ag$zaman), by = "5 min")   # 2) olması gereken bütün anlar
length(tam); nrow(ag); length(setdiff(tam, ag$zaman))    #    eksik an var mı?
#> [1] 8064
#> [1] 8064
#> [1] 0

gun  <- wday(ag$zaman, label = TRUE, week_start = 1)     # 3) bileşenler
saat <- hour(ag$zaman)
round(tapply(ag$istek, gun, mean), 1)                    #    güne göre ortalama istek
#>   Pzt   Sal   Çar   Per   Cum   Cmt   Paz
#> 399.8 408.1 404.2 409.6 419.6 270.6 263.7
s <- tapply(ag$istek, saat, mean); names(which.max(s)); names(which.min(s))
#> [1] "11"
#> [1] "1"

# Şimdi siz (1): saatler Berlin yerel saatiyle yazılmış olsaydı
b <- ymd_hms(read.csv("data/ag_trafigi.csv")$zaman, tz = "Europe/Berlin")
sum(is.na(b))     # 30 Mart 2025 02:00-02:55 Berlin'de yaşanmadı (yaz saati)
#> Warning message: 12 failed to parse.
#> [1] 12

# Şimdi siz (2): data/makine_sensor.csv
m <- read.csv("data/makine_sensor.csv")
m$zaman <- ymd_hms(m$zaman, tz = "UTC")
range(m$zaman); nrow(m)
#> [1] "2025-01-06 00:00:00 UTC" "2025-03-05 08:00:00 UTC"
#> [1] 1401
length(setdiff(seq(min(m$zaman), max(m$zaman), by = "hour"), m$zaman))
#> [1] 0
hafta <- floor_date(m$zaman, "week", week_start = 1)
round(tapply(m$sicaklik_c, as.Date(hafta), mean), 2)
#> 2025-01-06 2025-01-13 2025-01-20 2025-01-27 2025-02-03 2025-02-10 2025-02-17
#>      55.02      55.13      55.02      54.97      54.95      54.94      55.02
#> 2025-02-24 2025-03-03
#>      55.88      58.54
