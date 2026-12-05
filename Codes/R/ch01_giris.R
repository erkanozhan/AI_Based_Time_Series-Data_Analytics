# =============================================================================
# Bölüm 1 — Zaman Serisi Analizine Giriş
# Ders notu: notlar/01_zaman_serisi_analizine_giris.md, Bölüm 1 (giriş: Önce sonucu görelim,
#            1.7 Laboratuvar: Yeni bir seriyi baştan sona okumak)
#
# Çalıştırma: depo kök dizininden  Rscript Codes/R/ch01_giris.R
#             ya da RStudio'da dosyayı açıp satır satır (Ctrl+Enter) çalıştırın.
# Gerekli paketler: yok (yalnızca base R ve stats)
# =============================================================================

# ---- Giriş: Önce sonucu görelim ----
# 1949-1959 ile 1960'ın 12 ayını, model kurmadan üç basit kuralla tahmin edelim.
egitim <- window(AirPassengers, end = c(1959, 12))            # 1949-1959 (132 ay)
test   <- as.numeric(window(AirPassengers, start = 1960))     # 1960'ın 12 ayı
mae    <- function(tahmin) round(mean(abs(test - tahmin)), 1) # ortalama mutlak hata

print(mae(mean(egitim)))                    # kural 1: geçmişin ortalaması
#> [1] 213.7
print(mae(as.numeric(tail(egitim, 1))))     # kural 2: son gözlem (Aralık 1959)
#> [1] 76
print(mae(as.numeric(tail(egitim, 12))))    # kural 3: geçen yılın aynı ayı
#> [1] 47.8

set.seed(1)
karisik <- sample(egitim)                   # aynı 132 sayı, sırası bozuk
print(mae(tail(karisik, 12)))               # kural 3, karışık seride
#> [1] 248.1

# ---- 1.7 Laboratuvar: Yeni bir seriyi baştan sona okumak ----
x <- USAccDeaths                            # ABD'de aylık kaza sonucu ölümler
n <- length(x)

# 1) Tanı: kaç gözlem, hangi aralık, en büyük değer nerede?
print(n); print(start(x)); print(end(x))
#> [1] 72
#> [1] 1973    1
#> [1] 1978   12
print(range(x)); print(time(x)[which.max(x)])
#> [1]  6892 11317
#> [1] 1973.5          (Temmuz 1973)
plot(x)

# 2) Bağımlılık: komşu aylar ve 12 ay arayla aynı aylar birbirine benziyor mu?
print(round(cor(x[-1], x[-n]), 3))                      # gecikme 1
#> [1] 0.709
print(round(cor(x[-(1:12)], x[-((n - 11):n)]), 3))      # gecikme 12
#> [1] 0.832
set.seed(1); k <- sample(x)
print(round(cor(k[-1], k[-n]), 3))                      # karışık seride gecikme 1
#> [1] -0.058

# 3) En basit üç tahmin kuralı: 1973-1977 ile 1978'i tahmin et
egitim <- window(x, end = c(1977, 12))
test   <- as.numeric(window(x, start = 1978))
print(c(ortalama  = mae(mean(egitim)),
        son_deger = mae(as.numeric(tail(egitim, 1))),
        gecen_yil = mae(as.numeric(tail(egitim, 12)))))
#>  ortalama son_deger gecen_yil
#>     780.3     778.7     259.5

# ---- Şimdi siz: aynı adımlar nottem (Nottingham aylık sıcaklık, °F) ile ----
# Yalnızca ilk satırı  x <- nottem  yapın; 3. adımda 1977 yerine 1938, 1978 yerine 1939 yazın.
#> gecikme 1: 0.812, gecikme 12: 0.921, karışık: 0.001
#> ortalama 7.3, son_deger 10.4, gecen_yil 1.7
