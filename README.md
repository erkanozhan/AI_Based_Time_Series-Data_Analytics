# Yapay Zeka Tabanlı Zaman Serisi ve Veri Analizi

Bu depo, zaman serisi analizini klasik istatistiksel yöntemlerden yapay zeka tabanlı modellere kadar adım adım ele alan bir üniversite dersinin ders notlarını, uygulama kodlarını ve veri setlerini içerir. Ders; zaman serisinin temel kavramlarını ve durağanlığı, R'da tarih ve zaman serisi nesnelerini, ACF/PACF ile model belirlemeyi, ARIMA/SARIMA, üstel düzeltme (ETS), Prophet ve VAR modellerini, model değerlendirme yöntemlerini, ağ trafiği ve makine sensörü verileriyle anomali tespitini, Optuna ile hiperparametre optimizasyonunu ve XGBoost, LSTM, GRU, 1D-CNN gibi makine öğrenmesi ve derin öğrenme yaklaşımlarını kapsar. Uygulamalarda R, Python, Gretl ve Weka kullanılır.

## Ders notları

Bölümlerin listesi ve bağlantıları için **[İçindekiler (Course_notes.md)](Course_notes.md)** sayfasına bakılabilir. Her bölüm `notlar/` klasöründe ayrı bir dosyadır. [Bölüm 17](notlar/17_ileri_konular_ve_donem_projesi.md) ortak tahmin deneyini, ileri konuları ve dönem projesini içerir. Ekler:

- [Ek A: R'a Giriş](R_Giris.md)
- [Ek B: Gretl'e Giriş](Gretl.md)

- **Web sürümü:** [erkanozhan.github.io/AI_Based_Time_Series-Data_Analytics](https://erkanozhan.github.io/AI_Based_Time_Series-Data_Analytics/). Aynı not; bölüm listesi, tüm notta arama ve formüllerle birlikte.
- **PDF / yazdırma:** [Notun tamamı tek sayfada](https://erkanozhan.github.io/AI_Based_Time_Series-Data_Analytics/yazdir.html) açılıp Ctrl+P ile "PDF olarak kaydet" seçilebilir. Aynı PDF `python araclar/pdf_olustur.py` komutuyla da üretilir (Chrome veya Edge gerekir).

## Klasör yapısı

| Klasör / dosya | İçerik |
| --- | --- |
| [`Course_notes.md`](Course_notes.md) | Ders notlarının içindekiler sayfası |
| [`notlar/`](notlar) | Bölüm 1–17'nin ders notları ve tamamlayıcı okumalar (Bölüm 18–19) |
| [`Codes/`](Codes/README.md) | Çalıştırılabilir R betikleri, Python betikleri, Jupyter/Colab notebook'ları ve Gretl betikleri |
| [`data/`](data/README.md) | Uygulamalarda kullanılan veri setleri (`AirPassengers.csv`, `macro.csv`, `ag_trafigi.csv`, `makine_sensor.csv`) |
| [`images/`](images) | Ders notlarındaki şekiller |
| `R_Giris.md`, `Gretl.md` | Ek A ve Ek B |
| [`index.html`](index.html), [`_sidebar.md`](_sidebar.md), [`docsify-ayar.js`](docsify-ayar.js), [`docsify-stil.css`](docsify-stil.css) | Web sürümünü oluşturan docsify sayfası, bölüm listesi, ayarları ve stilleri |
| [`yazdir.html`](yazdir.html), [`araclar/pdf_olustur.py`](araclar/pdf_olustur.py) | Notun tamamını tek sayfada gösteren yazdırma sayfası ve PDF üreten betik |

## Kurulum ve çalıştırma

Bütün komutlar depo kök dizininden çalıştırılır. Ayrıntılı açıklama [`Codes/README.md`](Codes/README.md) dosyasındadır.

**R:** R ve RStudio kurulduktan sonra gerekli paketler bir kez kurulur:

```r
source("Codes/install_packages.R")
```

**Python:** Bir sanal ortam oluşturulup paketler kurulur:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r Codes/requirements.txt
```

Kurulum yapmadan çalışmak için `Codes/README.md` tablosundaki Colab bağlantıları kullanılabilir.

**Gretl:** [gretl.sourceforge.net](https://gretl.sourceforge.net) adresinden kurulur. Derste kullanılan örnek veri dosyaları (`bjg`, `djclose`, `nile`, `sunspots`) Gretl ile birlikte gelir; betikler `Codes/gretl/` klasöründedir.

## Yazım kuralları

- Ondalık ayırıcı olarak nokta kullanılır (R ve Python çıktılarıyla uyum için). Türkçe arayüzlü programların ekran çıktıları anlatılırken ekranda görünen virgüllü yazım korunur.
- Terimlerin İngilizce karşılıkları ilk geçtikleri yerde parantez içinde verilir.

## Lisans

Bu depo [MIT Lisansı](LICENSE) ile lisanslanmıştır.
