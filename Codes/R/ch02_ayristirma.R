# =============================================================================
# Bölüm 2 — Zaman Serisinin Temel Kavramları ve Bileşenleri
# Ders notu: notlar/02_zaman_serisinin_temel_kavramlari_ve_bilesenleri.md, Bölüm 2 (giriş, 2.5 Mini Uygulama: AirPassengers ayrıştırma,
#            2.7 Laboratuvar: UKgas serisini okuma)
#
# Çalıştırma: depo kök dizininden  Rscript Codes/R/ch02_ayristirma.R
#             ya da RStudio'da dosyayı açıp satır satır (Ctrl+Enter) çalıştırın.
# Gerekli paketler: yok (yalnızca base R ve stats)
# =============================================================================

# ---- Giriş: Önce sonucu görelim ----
ayr0 <- decompose(AirPassengers, type = "multiplicative")   # seriyi bileşenlerine ayır
plot(ayr0)                                                  # dört panel: gözlenen, trend, mevsim, kalan
print(round(ayr0$figure, 2))                                # 12 ayın mevsim katsayısı
#>  [1] 0.91 0.88 1.01 0.98 0.98 1.11 1.23 1.22 1.06 0.92 0.80 0.90
print(round(range(ayr0$trend, na.rm = TRUE)))               # trend nereden nereye çıkıyor?
#> [1] 127 475

# ---- 2.5 Mini Uygulama: AirPassengers Serisini Ayrıştırmak ----
data("AirPassengers")

# 1) Çarpımsal ayrıştırma: xt = Tt x St x It
ayr_carp <- decompose(AirPassengers, type = "multiplicative")
plot(ayr_carp)

# Mevsimsel katsayılar (ortalaması 1): Temmuz ~1.23 -> trend seviyesinden ~%23 fazla
print(round(ayr_carp$figure, 3))
#>  [1] 0.910 0.884 1.007 0.976 0.981 1.113 1.227 1.220 1.060 0.922 0.801 0.899

# 2) Log dönüşümü + toplamsal ayrıştırma: log(xt) = log(Tt) + log(St) + log(It)
ayr_log <- decompose(log(AirPassengers), type = "additive")
plot(ayr_log)

# 3) Daha modern ve sağlam bir yöntem: STL (Seasonal-Trend decomposition using Loess)
ayr_stl <- stl(log(AirPassengers), s.window = "periodic")
plot(ayr_stl)

# Değişen mevsimsellik: s.window sayı verilince mevsimsel desen yıldan yıla değişebilir
esnek  <- stl(log(AirPassengers), s.window = 13)
temmuz <- cycle(AirPassengers) == 7
round(ayr_stl$time.series[temmuz, "seasonal"], 3)   # her yıl 0.216
round(esnek$time.series[temmuz, "seasonal"], 3)     # 0.190 (1949) -> 0.242 (1960)
round(c(sd(ayr_stl$time.series[, "remainder"]), sd(esnek$time.series[, "remainder"])), 4)  # 0.0328 0.0257

# ---- 2.7 Laboratuvar: Yeni Bir Seriyi Dört Adımda Okuyun ----
seri <- UKgas                                       # İngiltere'de çeyreklik gaz tüketimi, 1960-1986
print(frequency(seri))                              # 1) bir yılda kaç gözlem var?
#> [1] 4
m <- matrix(seri, ncol = 4, byrow = TRUE)           # her satır bir yıl (Uygulama 2.3)
boy     <- apply(m, 1, max) - apply(m, 1, min)      # 2) her yılın dalga boyu (Uygulama 2.4)
boy_log <- apply(log(m), 1, max) - apply(log(m), 1, min)
print(round(boy[c(1, 14, 27)]))                     # 1960, 1973, 1986
#> [1]  75 213 817
print(round(boy_log[c(1, 14, 27)], 2))
#> [1] 0.64 0.85 1.21
ayr <- decompose(seri, type = "multiplicative")     # 3) çarpımsal ayrıştırma
print(round(ayr$figure, 2))                         # dört çeyreğin mevsim katsayısı
#> [1] 1.45 0.96 0.56 1.03
esnek <- stl(log(seri), s.window = 13)              # 4) mevsim deseni yıllar içinde değişiyor mu?
k1 <- esnek$time.series[cycle(seri) == 1, "seasonal"]   # her yılın 1. çeyrek etkisi
print(round(exp(k1[c(1, 14, 27)]), 2))              # log ölçeğinden katsayıya geri çevir
#> [1] 1.37 1.48 1.81

# Şimdi siz (cevap): co2 serisi, aylık (ncol = 12), 39 yıl
seri <- co2
m <- matrix(seri, ncol = 12, byrow = TRUE)
boy     <- apply(m, 1, max) - apply(m, 1, min)
boy_log <- apply(log(m), 1, max) - apply(log(m), 1, min)
print(round(boy[c(1, 20, 39)], 1))                  # 4.9 5.5 6.6: huni yok denecek kadar az
print(round(boy_log[c(1, 20, 39)], 3))              # 0.016 0.016 0.018
print(round(decompose(seri)$figure, 2))             # toplamsal: Mayıs +3.00, Ekim -3.25 ppm
