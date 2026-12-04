# =============================================================================
# Bölüm 3 — Zaman Serisi Tipleri
# Ders notu: notlar/03_zaman_serisi_tipleri.md, Bölüm 3
#   (Giriş: önce sonucu görelim, 3.2 Durağan ve Durağan Olmayan, 3.6 Laboratuvar)
#
# Çalıştırma: depo kök dizininden  Rscript Codes/R/ch03_duraganlik.R
#             ya da RStudio'da dosyayı açıp satır satır (Ctrl+Enter) çalıştırın.
# Gerekli paketler: tseries, forecast (yalnızca 3.6)
#   (Kurulum için bir kez: source("Codes/install_packages.R"))
# =============================================================================

library(tseries)

# ---- Giriş: Önce sonucu görelim — aynı borsa, iki farklı seri tipi ----
dax    <- EuStockMarkets[, "DAX"]     # 1991-1998 günlük DAX kapanışları
getiri <- diff(log(dax))              # günlük log getiri
par(mfrow = c(1, 2)); plot(dax); plot(getiri); par(mfrow = c(1, 1))
print(adf.test(dax)$p.value)                          # fiyat: durağan değil
#> [1] 0.9597688
print(suppressWarnings(adf.test(getiri)$p.value))     # getiri: durağan
#> [1] 0.01

# ---- 3.2 Karakteristik denklemin kökleri: polyroot() ----
# Katsayılar sabit terimden başlayarak verilir: c(1, -0.5) -> 1 - 0.5z
# Mod() her kökün sıfıra uzaklığını (mutlak değerini) verir.
print(Mod(polyroot(c(1, -0.5))))        # AR(1), phi = 0.5
#> [1] 2
print(Mod(polyroot(c(1, -1))))          # rastgele yürüyüş, phi = 1 -> birim kök
#> [1] 1
print(Mod(polyroot(c(1, -1.5, 0.5))))   # 1 - 1.5z + 0.5z^2 = 0
#> [1] 1 2

# ---- 3.2 Durağan ve Durağan Olmayan: beyaz gürültü ve rastgele yürüyüş ----
set.seed(42)
beyaz_gurultu <- rnorm(200)             # durağan
rastgele_yuruyus <- cumsum(rnorm(200))  # durağan değil (birim kök)

par(mfrow = c(1, 2))
plot.ts(beyaz_gurultu, main = "Beyaz Gürültü (durağan)")
plot.ts(rastgele_yuruyus, main = "Rastgele Yürüyüş (durağan değil)")
par(mfrow = c(1, 1))

# ---- 3.2 ADF testi ----
# H0: birim kök var (seri durağan değil), H1: seri durağan.
# adf.test() p-değerini bir tablodan okuduğu için 0.01 ile 0.99 arasına
# sıkıştırır; tablonun dışında "p-value smaller/greater than printed p-value"
# uyarısı görebilirsiniz. Bu bir hata değildir.
print(adf.test(beyaz_gurultu))           # küçük p-değeri -> H0 reddedilir -> durağan
#> Dickey-Fuller = -5.6389, Lag order = 5, p-value = 0.01
print(adf.test(rastgele_yuruyus))        # büyük p-değeri -> H0 reddedilemez (birim kök)
#> Dickey-Fuller = -1.9193, Lag order = 5, p-value = 0.6099
print(adf.test(diff(rastgele_yuruyus)))  # farkı alınınca durağanlaşır
#> Dickey-Fuller = -6.09, Lag order = 5, p-value = 0.01

# ---- 3.6 Laboratuvar: Bir seriyi adım adım durağanlaştırmak ----
library(forecast)
# ADF: p < 0.05 -> durağan. KPSS: p < 0.05 -> durağan DEĞİL (hipotezler ters).
teshis <- function(x) suppressWarnings(c(ADF = adf.test(x)$p.value, KPSS = kpss.test(x)$p.value))
ap <- AirPassengers
adimlar <- list(
  ham             = ap,
  log             = log(ap),                         # büyüyen dalgaları bastır
  log_fark        = diff(log(ap)),                   # trendi kaldır
  log_fark_mevsim = diff(diff(log(ap)), lag = 12)    # mevsimselliği kaldır
)
par(mfrow = c(2, 2)); for (a in names(adimlar)) plot(adimlar[[a]], main = a); par(mfrow = c(1, 1))
print(round(t(sapply(adimlar, teshis)), 3))
#>                  ADF KPSS
#> ham             0.01 0.01
#> log             0.01 0.01
#> log_fark        0.01 0.10
#> log_fark_mevsim 0.01 0.10
print(sapply(adimlar[3:4], function(x) round(acf(x, plot = FALSE)$acf[13], 2)))   # 12. gecikme
#>        log_fark log_fark_mevsim
#>            0.84           -0.39
print(c(d = ndiffs(log(ap)), D = nsdiffs(log(ap))))
#> d D
#> 1 1

# Şimdi siz (cevap): UKgas, çeyreklik veri -> mevsimsel fark lag = 4
g <- UKgas
adimlar_g <- list(ham = g, log = log(g), log_fark = diff(log(g)),
                  log_fark_mevsim = diff(diff(log(g)), lag = 4))
print(round(t(sapply(adimlar_g, teshis)), 3))
#>                   ADF KPSS
#> ham             0.739 0.01
#> log             0.570 0.01
#> log_fark        0.010 0.10
#> log_fark_mevsim 0.010 0.10
print(sapply(adimlar_g[3:4], function(x) round(acf(x, plot = FALSE)$acf[5], 2)))  # 4. gecikme
#>        log_fark log_fark_mevsim
#>            0.93           -0.33
print(c(d = ndiffs(log(g)), D = nsdiffs(log(g))))
#> d D
#> 1 1
