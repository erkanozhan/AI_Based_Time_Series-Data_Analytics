# Uygulama Kodları

Bu klasör, [ders notundaki](../Course_notes.md) uygulamaların çalıştırılabilir kodlarını içerir. Ders notunda kısa kodlar metnin içinde yer alır. Her bölümün kodlarının tamamı ise burada, baştan sona çalışan tek bir dosyada toplanmıştır. Ders notunda bir uygulamaya geldiğinizde, ilgili alt başlığın altındaki **Kod dosyası** kutusu sizi buraya yönlendirir.

## Klasör yapısı

```
Codes/
├── R/               Bölüm 2–8: R betikleri (RStudio'da açın)
├── python/          Python betikleri (VS Code'da hücre hücre çalıştırılabilir)
├── notebooks/       Python betiklerinin Jupyter/Colab sürümleri
├── gretl/           Bölüm 19: Gretl betikleri
├── tools/py2nb.py   python/ → notebooks/ dönüştürücüsü
├── requirements.txt Python paketleri
└── install_packages.R  R paketleri
```

Veri dosyaları depo kökündeki [`data/`](../data) klasöründedir. Python kodları veriyi önce yerel `data/` klasöründe arar. Bulamazsa (örneğin Colab'da) GitHub'daki kopyasını otomatik olarak okur.

## Bölüm – dosya eşleşmesi

| Bölüm | Konu | R | Python | Notebook |
| --- | --- | --- | --- | --- |
| 1 | Giriş: basit tahmin kuralları, bağımlılık | [ch01_giris.R](R/ch01_giris.R) | | |
| 2 | Bileşenler ve ayrıştırma | [ch02_ayristirma.R](R/ch02_ayristirma.R) | | |
| 3 | Durağanlık (ADF) | [ch03_duraganlik.R](R/ch03_duraganlik.R) | | |
| 4 | Tarih ve zaman nesneleri | [ch04_tarih_zaman.R](R/ch04_tarih_zaman.R) | | |
| 5 | `ts` ve `xts` | [ch05_ts_xts.R](R/ch05_ts_xts.R) | | |
| 6 | Manipülasyon, ACF/PACF | [ch06_manipulasyon_acf.R](R/ch06_manipulasyon_acf.R) | [ch06_acf_pacf.py](python/ch06_acf_pacf.py) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch06_acf_pacf.ipynb) |
| 7 | ARIMA / SARIMA, üstel düzeltme (ETS), Theta | [ch07_sarima_airpassengers.R](R/ch07_sarima_airpassengers.R) | [ch07_sarima_airpassengers.py](python/ch07_sarima_airpassengers.py) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch07_sarima_airpassengers.ipynb) |
| 8 | Model değerlendirme | [ch08_egitim_test.R](R/ch08_egitim_test.R) | [ch08_model_degerlendirme.py](python/ch08_model_degerlendirme.py) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch08_model_degerlendirme.ipynb) |
| 9 | Prophet | | [ch09_prophet.py](python/ch09_prophet.py) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch09_prophet.ipynb) |
| 10 | Kayan pencere | | [ch10_kayan_pencere.py](python/ch10_kayan_pencere.py) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch10_kayan_pencere.ipynb) |
| 11 | XGBoost | | [ch11_xgboost.py](python/ch11_xgboost.py) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch11_xgboost.ipynb) |
| 13 | LSTM, GRU, 1D-CNN | | [ch13_derin_ogrenme.py](python/ch13_derin_ogrenme.py) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch13_derin_ogrenme.ipynb) |
| 14 | TimeSeriesSplit, tahmin birleştirme, tahmin aralığı | | [ch14_timeseriessplit.py](python/ch14_timeseriessplit.py) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch14_timeseriessplit.ipynb) |
| 15 | Anomali tespiti, Optuna | | [ch15_anomali_tespiti.py](python/ch15_anomali_tespiti.py), [ch15_veri_uretimi.py](python/ch15_veri_uretimi.py) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch15_anomali_tespiti.ipynb) |
| 17 | Ortak tahmin deneyi ve dönem projesi | | [ch17_ortak_tahmin_deneyi.py](python/ch17_ortak_tahmin_deneyi.py) | [Notebook](notebooks/ch17_ortak_tahmin_deneyi.ipynb) |
| 17.7 | Chronos-2 ile eğitimsiz tahmin (isteğe bağlı) | | [ch17_chronos.py](python/ch17_chronos.py) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch17_chronos.ipynb) |
| 18 | VAR | | [ch18_var.py](python/ch18_var.py) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch18_var.ipynb) |
| 19 | Gretl (ARIMA, VAR) | [ch19_arima_airpassengers.inp](gretl/ch19_arima_airpassengers.inp), [ch19_var.inp](gretl/ch19_var.inp), [ch19_lab_swisspharma.inp](gretl/ch19_lab_swisspharma.inp) | | |

Bölüm 1, 12 ve 16 için ayrı kod dosyası yoktur; Bölüm 12'de Weka'nın grafik arayüzü kullanılır. Kısa uygulamalar ilgili bölümlerdeki **Uygulama** kutularındadır; bu kutulardaki kodlar da depo kök dizininden çalıştırılır.

## Nasıl çalıştırılır?

Tüm komutlar **depo kök dizininden** çalıştırılmalıdır, yani `Course_notes.md` dosyasının bulunduğu klasörden.

### 1. Kurulum yapmadan: Google Colab

Tablodaki **Open in Colab** düğmesine tıklayın. Eksik paketler (ör. `pmdarima`) notebook'un ilk hücresinde kurulur. `Çalışma zamanı → Tümünü çalıştır` ile baştan sona çalıştırabilirsiniz.

### 2. Kendi bilgisayarınızda: Python

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r Codes/requirements.txt
python Codes/python/ch07_sarima_airpassengers.py
```

`Codes/python/` altındaki dosyalar **percent formatındadır**: `# %%` satırları dosyayı hücrelere böler. VS Code'da (Python ve Jupyter eklentileriyle) her hücrenin üstünde **Run Cell** bağlantısı görünür. Bu sayede kodu notebook gibi adım adım çalıştırıp ara sonuçları inceleyebilirsiniz.

### 3. R

Ders notundaki R çıktıları **R 4.5** ile üretilmiştir; R 4.5 ya da daha yeni bir sürüm kullanılması önerilir. Daha eski sürümlerde bazı çıktılar biçim olarak farklı görünür: örneğin `head()` bir `ts` nesnesinden ay/çeyrek etiketlerini düşürür ve sonucu düz vektör ya da matris olarak yazar. Hesaplanan değerler aynıdır. Sürüm `R.version.string` ile görülür.

RStudio'da depo klasörünü proje olarak açın (ya da çalışma dizinini depo kök dizini yapın) ve bir kez paketleri kurun:

```r
source("Codes/install_packages.R")
```

Sonra `Codes/R/` altındaki dosyayı açıp satır satır (`Ctrl+Enter`) çalıştırın. `# ---- 7.6.1 ... ----` biçimindeki satırlar RStudio'nun belge anahattında (outline) bölüm olarak görünür ve ders notundaki alt başlıklarla eşleşir. Komut satırından çalıştırmak için:

```bash
Rscript Codes/R/ch07_sarima_airpassengers.R
```

### 4. Gretl

Gretl'de `File → Script files → User file…` ile `Codes/gretl/` altındaki `.inp` dosyasını açın ve betik penceresindeki çalıştır düğmesine basın. Betikler veriyi `data/` klasöründen okur. Gretl'in çalışma dizini farklıysa betiğin başındaki açıklamaya bakın.

## Katkı / güncelleme (ders sorumlusu için)

Notebook'lar elle düzenlenmez; kaynak dosya `Codes/python/` altındaki `.py` dosyasıdır. Bir `.py` dosyasını değiştirdikten sonra notebook'u yeniden üretin:

```bash
python Codes/tools/py2nb.py Codes/python/ch11_xgboost.py
```

`# COLAB: pip install -q paket` satırları `.py` dosyasında yorum satırıdır. Notebook'ta ise `%pip install` hücresine dönüşür.
