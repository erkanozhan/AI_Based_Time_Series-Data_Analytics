# Yapay Zeka Tabanlı Zaman Serisi ve Veri Analizi

<!-- markdownlint-disable-next-line MD001 -->
### Ders Notları

> **Web sürümü ve PDF**
>
> - **Web:** [erkanozhan.github.io/AI_Based_Time_Series-Data_Analytics](https://erkanozhan.github.io/AI_Based_Time_Series-Data_Analytics/). Bölümler soldaki listeden açılır; arama kutusu notun tamamında arar.
> - **PDF:** [Tek sayfalık sürüm](https://erkanozhan.github.io/AI_Based_Time_Series-Data_Analytics/yazdir.html) açılır, Ctrl+P ile "PDF olarak kaydet" seçilir.
> - **Betikle:** Aynı PDF [`araclar/pdf_olustur.py`](https://github.com/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/araclar/pdf_olustur.py) ile de üretilebilir.

## Öğrenme Çıktıları ve Okuma Sırası

Bu dersi tamamlayan öğrenci:

- bir zaman serisinin durağan olup olmadığını ve hangi dönemsel yapıları taşıdığını teşhis eder,
- tahmin yapılırken hangi verinin gerçekten elde olduğunu belirler ve veri sızıntısından kaçınır,
- klasik istatistiksel modelleri ve makine öğrenmesi modellerini ortak bir protokolle karşılaştırır,
- tahminin belirsizliğini tahmin aralıklarıyla raporlar,
- ağ trafiği ve makine sensörü gibi serilerde anomali dedektörü kurar, dedektörü precision, recall ve F1 ile değerlendirir ve ayarlarını test verisine bakmadan Optuna ile seçer.

**Ön koşullar:** doğrusal cebir, temel olasılık ve istatistik, R ya da Python ile temel programlama.

**Önerilen okuma sırası:**

1. Bölüm 1–3 ve 6: temel kavramlar, durağanlık, ACF/PACF.
2. Bölüm 8 ile Bölüm 14'ün 14.1–14.4 kısımları: değerlendirme protokolü. İlk model uygulamasından önce okunur.
3. Bölüm 7 ve 9: istatistiksel modeller.
4. Bölüm 10, 11 ve 13: makine öğrenmesi ve derin öğrenme modelleri.
5. Bölüm 15: anomali tespiti ve Optuna ile hiperparametre optimizasyonu. Prophet'ı (Bölüm 9), ağaç modellerini (Bölüm 11) ve zaman serisinde doğrulamayı (Bölüm 14) bir arada kullanır.
6. Bölüm 16 ve 17: altın kurallar ve dönem projesi.
7. İsteğe bağlı: Bölüm 18 (VAR) ve Bölüm 19 (Gretl), tamamlayıcı okumalar.

Araç bölümleri ilgili laboratuvar oturumlarında kullanılır: R için Ek A ile Bölüm 4–5, Gretl için Ek B ile Bölüm 19, Weka için Bölüm 12.

## İçindekiler

1. [Zaman Serisi Analizine Giriş](notlar/01_zaman_serisi_analizine_giris.md)
2. [Zaman Serisinin Temel Kavramları ve Bileşenleri](notlar/02_zaman_serisinin_temel_kavramlari_ve_bilesenleri.md)
3. [Zaman Serisi Tipleri](notlar/03_zaman_serisi_tipleri.md)
4. [R'da Tarih ve Zaman Nesneleri](notlar/04_rda_tarih_ve_zaman_nesneleri.md)
5. [R'da Zaman Serisi Nesneleri: `ts` ve `xts`](notlar/05_rda_zaman_serisi_nesneleri_ts_ve_xts.md)
6. [Veri Manipülasyonu, Görselleştirme ve ACF/PACF](notlar/06_veri_manipulasyonu_gorsellestirme_ve_acf_pacf.md)
7. [Klasik İstatistiksel Modeller: ARIMA, SARIMA ve Üstel Düzeltme](notlar/07_klasik_istatistiksel_modeller_arima_ve_sarima.md)
8. [Model Değerlendirme: Hata Metrikleri ve Eğitim-Test Ayrımı](notlar/08_model_degerlendirme_hata_metrikleri_ve_egitim_test_ayrimi.md)
9. [Facebook Prophet](notlar/09_facebook_prophet.md)
10. [Yapay Zeka ile Zaman Serisi Analizine Giriş](notlar/10_yapay_zeka_ile_zaman_serisi_analizine_giris.md)
11. [XGBoost ile Zaman Serisi Tahmini](notlar/11_xgboost_ile_zaman_serisi_tahmini.md)
12. [Weka Zaman Serisi Tahmin Modülü (Forecast Sekmesi)](notlar/12_weka_zaman_serisi_tahmin_modulu_forecast_sekmesi.md)
13. [Derin Öğrenme ile Tahmin: LSTM, GRU ve 1D-CNN](notlar/13_derin_ogrenme_ile_tahmin_lstm_gru_ve_1d_cnn.md)
14. [TimeSeriesSplit: Zaman Serisinde Çapraz Doğrulama](notlar/14_timeseriessplit_zaman_serisinde_capraz_dogrulama.md)
15. [Anomali Tespiti ve Optuna ile Hiperparametre Optimizasyonu](notlar/15_anomali_tespiti_ve_optuna.md)
16. [Zaman Serisi Tahmininde 10 Altın Kural](notlar/16_zaman_serisi_tahmininde_10_altin_kural.md)
17. [İleri Konular ve Dönem Projesi](notlar/17_ileri_konular_ve_donem_projesi.md)

### Tamamlayıcı Okumalar

Dersin ana akışının dışında kalan, isteğe bağlı bölümler:

<!-- markdownlint-disable MD029 -->
18. [VAR: Çok Değişkenli Zaman Serisi Modeli](notlar/18_var_cok_degiskenli_zaman_serisi_modeli.md)
19. [Gretl: Ekonometrik Analiz için Görsel Ortam](notlar/19_gretl_ekonometrik_analiz_icin_gorsel_ortam.md)
<!-- markdownlint-enable MD029 -->

### Ekler

- [Ek A. R'a Giriş](R_Giris.md): R'ın temel yapıları, veri okuma ve temel grafikler (Bölüm 4'ten önce okunması önerilir)
- [Ek B. Gretl'e Giriş](Gretl.md): Gretl menüleriyle SARIMA, öngörü ve artıklara dayalı anomali tespiti (Bölüm 19'a hazırlık)

> **Kodlar ve veri:** Kısa kodlar metnin içindedir. Her bölümün kodlarının tamamı, çalıştırılabilir dosyalar olarak [`Codes/`](Codes/README.md) klasöründedir: R betikleri, Python betikleri ve kurulum gerektirmeden Colab'da açılabilen notebook'lar. Nasıl çalıştırılacakları [`Codes/README.md`](Codes/README.md) dosyasında anlatılır. Veri setleri [`data/`](data) klasöründedir.
>
> **Uygulama kutuları:** Konuların içinde, anlatılanın okuyucunun kendi bilgisayarında hemen denenebilmesi için "Uygulama" başlıklı kısa çalışmalar vardır. Her kutu birkaç dakikalık bir iştir ve hangi programla (R, Python, Gretl, Weka) yapılacağı başlığında yazar. Kutudaki kod ya da adımlar uygulanır, sonuç **Ne göreceksiniz** kısmıyla karşılaştırılır, ardından **Şimdi siz** görevi önce tahmin edilip sonra denenir; cevap, kutunun altındaki açılır bölümdedir. Kodlar depo kök dizininden çalıştırılacak şekilde yazılmıştır ve gerekli paketler [`Codes/README.md`](Codes/README.md)'de anlatıldığı gibi kurulur.

<!-- -->
> Her bölüm, GitHub'da formüllerin eksiksiz görünmesi için ayrı bir dosyadadır (`notlar/` klasörü).

<!-- -->
> **Yazım kuralları:** Ondalık ayırıcı olarak nokta kullanılır (R ve Python çıktılarıyla uyum için); Türkçe arayüzlü programların ekran çıktıları anlatılırken ekranda görünen virgüllü yazım korunur. Metinde binlik ayırıcı kullanılmaz (10400); formüllerde binler ince boşlukla ayrılır ($10\,400$). Bir modelin katsayılarının veriden bulunmasına **kestirim** (estimation), serinin gelecekteki değerlerinin hesaplanmasına **tahmin** (forecast) denir. Terimlerin İngilizce karşılıkları ilk geçtikleri yerde parantez içinde verilir. Gözlenen değer Bölüm 1–7'de $x_t$, model değerlendirme bölümlerinde (Bölüm 8 ve sonrası) makine öğrenmesi kaynaklarındaki alışkanlığa uyularak $y_t$ ile gösterilir; iki gösterim aynı anlamdadır.
