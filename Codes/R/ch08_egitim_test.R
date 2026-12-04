# =============================================================================
# Bölüm 8 — Model Değerlendirme: Hata Metrikleri ve Eğitim-Test Ayrımı
# Ders notu: notlar/08_model_degerlendirme_hata_metrikleri_ve_egitim_test_ayrimi.md, giriş (Önce sonucu görelim), Bölüm 8.3 (R ile Eğitim-Test Uygulaması: AirPassengers)
#             ve Bölüm 8.6 (Laboratuvar: Tek Test Yılına Güvenmeyin)
#
# Çalıştırma: depo kök dizininden  Rscript Codes/R/ch08_egitim_test.R
#             ya da RStudio'da dosyayı açıp satır satır (Ctrl+Enter) çalıştırın.
# Gerekli paketler: forecast, ggplot2
#   (Kurulum için bir kez: source("Codes/install_packages.R"))
#
# Not: "#>" ile başlayan yorumlar, notta verilen beklenen çıktılardır.
#      Son adımdaki ggsave(), grafiği çalışma dizinine
#      ch08_sarima_test_tahmini.png adıyla kaydeder.
# =============================================================================

library(forecast)
library(ggplot2)

data(AirPassengers)

# ---- Giriş: Önce sonucu görelim ----
# Son yılı sakla, modeli öncesiyle kur, saklanan yılı tahmin et, tembel yöntemle kıyasla.
# lambda = 0: model log ölçekte kurulur, tahminler kendiliğinden orijinal ölçeğe döner.
train0 <- window(AirPassengers, end = c(1959, 12))    # 1949-1959: model bunu görür
test0  <- window(AirPassengers, start = c(1960, 1))   # 1960: model bunu hiç görmez
sarima0 <- forecast(auto.arima(train0, lambda = 0), h = 12)
tembel0 <- snaive(train0, h = 12)                     # her ay = 1959'un aynı ayı
olc <- c("MAE", "RMSE", "MAPE", "MASE")
print(round(rbind(SARIMA = accuracy(sarima0, test0)["Test set", olc],
                  `Mevsimsel naive` = accuracy(tembel0, test0)["Test set", olc]), 2))
#>                   MAE  RMSE MAPE MASE
#> SARIMA          13.26 18.59 2.90 0.44
#> Mevsimsel naive 47.83 50.71 9.99 1.57

# ---- 8.3 Eğitim ve test setleri (log ölçekte) ----
train <- window(log(AirPassengers), end = c(1959, 12))   # 1949-01 ... 1959-12 (132 ay)
test  <- window(log(AirPassengers), start = c(1960, 1))  # 1960-01 ... 1960-12 (12 ay)

# ---- 8.3 Modeli yalnızca eğitim setiyle kurma ----
# Model 1960'ı hiç görmüyor.
fit_train <- auto.arima(train, seasonal = TRUE)
print(fit_train)
#> Series: train
#> ARIMA(0,1,1)(0,1,1)[12]
#>
#> Coefficients:
#>           ma1     sma1
#>       -0.3484  -0.5623
#> s.e.   0.0943   0.0774
#>
#> sigma^2 = 0.001338:  log likelihood = 223.63
#> AIC=-441.26   AICc=-441.05   BIC=-432.92

# ---- 8.3 Test dönemi için tahmin ve orijinal ölçeğe dönüş ----
# Test dönemi kadar (12 ay) ileriye tahmin
fc_test <- forecast(fit_train, h = length(test))

# Log ölçekten orijinal ölçeğe dönüş: logaritmanın tersi exp()
actual    <- as.numeric(exp(test))
predicted <- as.numeric(exp(fc_test$mean))

comparison <- data.frame(Ay = month.abb, Gercek = actual,
                         Tahmin = round(predicted, 1),
                         Hata = round(actual - predicted, 1))
print(comparison)

# ---- 8.3 Hata metrikleri (MAE, RMSE, MAPE) ----
# 8.2'deki formüllerin birebir karşılığı
mae  <- mean(abs(actual - predicted))
rmse <- sqrt(mean((actual - predicted)^2))
mape <- mean(abs((actual - predicted) / actual)) * 100
cat(sprintf("MAE = %.2f   RMSE = %.2f   MAPE = %%%.2f\n", mae, rmse, mape))
#> MAE = 13.26   RMSE = 18.59   MAPE = %2.90

# ---- 8.3 Naive referanslarla karşılaştırma ----
# Metrikleri tek satırda hesaplayan küçük bir yardımcı fonksiyon
metrikler <- function(a, p) c(MAE  = mean(abs(a - p)),
                              RMSE = sqrt(mean((a - p)^2)),
                              MAPE = mean(abs((a - p) / a)) * 100)

naive_fc  <- as.numeric(exp(naive(train,  h = 12)$mean))  # her ay = Aralık 1959
snaive_fc <- as.numeric(exp(snaive(train, h = 12)$mean))  # her ay = 1959'un aynı ayı

tablo <- rbind(SARIMA            = metrikler(actual, predicted),
               Naive             = metrikler(actual, naive_fc),
               `Mevsimsel Naive` = metrikler(actual, snaive_fc))
print(round(tablo, 2))
#>                   MAE   RMSE  MAPE
#> SARIMA          13.26  18.59  2.90
#> Naive           76.00 102.98 14.25
#> Mevsimsel Naive 47.83  50.71  9.99

# ---- 8.3 MASE: MAE'yi eğitim setindeki mevsimsel naive hatasına bölmek ----
# Payda: eğitim setinde "bu ay = geçen yılın aynı ayı" tahmininin ortalama mutlak hatası
payda <- mean(abs(diff(exp(train), lag = 12)))
print(round(payda, 2))
#> [1] 30.45
print(round(tablo[, "MAE"] / payda, 2))
#>          SARIMA           Naive Mevsimsel Naive
#>            0.44            2.50            1.57

# forecast paketinin hazır fonksiyonu (DİKKAT: sonuçlar log ölçekte)
print(accuracy(fc_test, test))

# ---- 8.3 Görselleştirme: gerçek değerler ve tahminler (orijinal ölçek) ----
# ggplot2 tarih ekseninde Date nesnesiyle daha iyi çalışır: ay başı tarihleri üretelim
egitim_tarihler <- seq(as.Date("1949-01-01"), by = "month", length.out = length(train))
test_tarihler   <- seq(as.Date("1960-01-01"), by = "month", length.out = length(test))

# Üç parçayı alt alta ekleyip tek bir "uzun" veri çerçevesi yapıyoruz
plot_data <- rbind(
  data.frame(Tarih = egitim_tarihler, Deger = as.numeric(exp(train)), Tur = "Gerçek (eğitim, 1949-1959)"),
  data.frame(Tarih = test_tarihler,   Deger = actual,                 Tur = "Gerçek (test, 1960)"),
  data.frame(Tarih = test_tarihler,   Deger = predicted,              Tur = "SARIMA tahmini")
)

# (Dosya source() ile ya da RStudio'nun Source düğmesiyle çalıştırıldığında
# ggplot nesnesi kendiliğinden çizilmez; bu yüzden print() kullanıyoruz)
p <- ggplot(plot_data, aes(x = Tarih, y = Deger, color = Tur)) +
  geom_line(linewidth = 0.7) +
  labs(title = "AirPassengers: Eğitim, Test ve SARIMA Tahmini (Orijinal Ölçek)",
       y = "Yolcu Sayısı (bin)", x = "Yıl", color = NULL) +
  theme_minimal() +
  theme(legend.position = "bottom") +
  scale_color_manual(values = c("Gerçek (eğitim, 1949-1959)" = "black",
                                "Gerçek (test, 1960)"        = "red",
                                "SARIMA tahmini"             = "blue"))
print(p)

ggsave("ch08_sarima_test_tahmini.png", plot = p, width = 10, height = 6, dpi = 300)

# ---- 8.6 Laboratuvar: Tek Test Yılına Güvenmeyin ----
# Beş tahmin başlangıcı: her turda model yalnızca test yılından önceki veriyle yeniden kurulur.
# (Döngü yaklaşık yarım dakika sürer.)
sonuc <- NULL
for (yil in 1956:1960) {
  egitim <- window(AirPassengers, end = c(yil - 1, 12))
  test_y <- window(AirPassengers, start = c(yil, 1), end = c(yil, 12))
  sarima <- forecast(auto.arima(egitim, lambda = 0), h = 12)$mean
  tembel <- snaive(egitim, h = 12)$mean
  ets_fc <- forecast(ets(egitim), h = 12)$mean          # "Şimdi siz" sorusundaki üçüncü model
  sonuc  <- rbind(sonuc, c(yil = yil, SARIMA = mean(abs(test_y - sarima)),
                                      Snaive = mean(abs(test_y - tembel)),
                                      ETS    = mean(abs(test_y - ets_fc))))
}
sonuc <- as.data.frame(sonuc)
sonuc$kazanim <- 1 - sonuc$SARIMA / sonuc$Snaive      # 8.5'teki MAE kazanımı
print(round(sonuc, 2))
#>    yil SARIMA Snaive   ETS kazanim
#> 1 1956   5.58  44.25 13.81    0.87
#> 2 1957   6.97  40.17 19.67    0.83
#> 3 1958  36.06  12.58 17.35   -1.87
#> 4 1959  29.38  47.33 43.52    0.38
#> 5 1960  13.26  47.83 22.80    0.72
print(round(c(colMeans(sonuc[, 2:4]), kazanim = 1 - mean(sonuc$SARIMA) / mean(sonuc$Snaive)), 2))
#>  SARIMA  Snaive     ETS kazanim
#>   18.25   38.43   23.43    0.53
