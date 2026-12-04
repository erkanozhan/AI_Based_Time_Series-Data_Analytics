[İçindekiler](../Course_notes.md) · [← 17. İleri Konular ve Dönem Projesi](17_ileri_konular_ve_donem_projesi.md) · [19. Gretl: Ekonometrik Analiz için Görsel Ortam →](19_gretl_ekonometrik_analiz_icin_gorsel_ortam.md)

## 18. VAR: Çok Değişkenli Zaman Serisi Modeli

Bölüm 7'de gördüğümüz ARIMA gibi tek değişkenli modeller her seriyi **tek başına** ele alır: bir serinin geleceğini yalnızca kendi geçmişinden tahmin ederiz. Oysa Bölüm 3.1'de tanıttığımız **çok değişkenli** serilerde değişkenlerin birbirini etkilemesi çoğu zaman asıl ilgilendiğimiz konudur:

*   Enflasyon ↔ faiz oranı
*   Döviz kuru ↔ faiz ↔ sanayi üretimi
*   Elektrik talebi ↔ sıcaklık ↔ fiyat

Bu durumda ihtiyaç duyduğumuz şey, yalnızca "kendi geçmişine bakarak kendini tahmin eden" bir model değil, **tüm serilerin geçmişine birlikte bakarak** hepsini aynı anda tahmin eden bir yapıdır. **VAR (Vector Autoregression, vektör otoregresyon)** tam olarak bunu yapar. Adından da anlaşılacağı gibi VAR, Bölüm 7.1.1'deki AR modelinin çok değişkenli (vektör) genellemesidir.

Bu bölümde önce modelin tanımını ve varsayımlarını, ardından VAR'a özgü yorum araçlarını (Granger nedenselliği, etki-tepki fonksiyonu, varyans ayrıştırması) ele alacak, son olarak Python ile uçtan uca bir uygulama yapacağız. Aynı modelin Gretl'de menüler ve betik ile nasıl kurulacağı Bölüm 19'da anlatılmaktadır.

Bu bölüm dersin matematik açısından en yoğun bölümüdür. VAR'ı anlatmak için **vektör**, **matris**, **determinant** ve **öz değer** kavramlarına ihtiyaç duyacağız. Bunların hiçbirini bildiğinizi varsaymıyoruz: her birini ilk kullandığımız yerde sıfırdan, iki değişkenli küçük bir örnek üzerinde ve elle yapılan hesaplarla kuracağız. Bu hesapların çoğu "Matematiğini merak edenler için" kutularında; ana metin, kodu çalıştırıp çıktıyı okumak için gerekenleri içerir.

**Önce sonucu görelim.** Bölümün sonunda (18.9) Türkiye'nin 2015–2024 arası aylık enflasyon, faiz ve döviz kuru serileriyle bir VAR kuracağız. Modelin cevaplayabildiği iki soruyu şimdiden soralım: "Faizin geçmişi enflasyonu öngörmeye yardım ediyor mu? Ya kurun geçmişi?"

```python
import pandas as pd
from statsmodels.tsa.api import VAR

df = pd.read_csv("data/macro.csv", parse_dates=["date"], index_col="date")
veri = df[["inflation", "interest", "exchange"]].asfreq("MS")
sonuc = VAR(veri).fit(2)                 # her seri, üç serinin de son 2 ayına bakar
for neden in ["interest", "exchange"]:
    p = sonuc.test_causality(caused="inflation", causing=[neden], kind="f").pvalue
    print(f"{neden:8s} -> inflation   p = {p:.3f}")
print(sonuc.fevd(12).decomp[0, 11].round(2))   # 12 ay sonra enflasyon belirsizliğinin kaynakları
```

```text
interest -> inflation   p = 0.831
exchange -> inflation   p = 0.000
[0.44 0.01 0.55]
```

Faizin geçmişi enflasyonu öngörmeye yardım etmiyor (p = 0.83); kurun geçmişi ise çok güçlü biçimde yardım ediyor (p < 0.001). Son satır, 12 ay sonrası için yapılan bir enflasyon tahminindeki belirsizliğin %44'ünün enflasyonun kendi şoklarından, %55'inin kur şoklarından, %1'inin faiz şoklarından geldiğini söylüyor. Tek değişkenli bir ARIMA bu soruları soramaz bile. Bölüm şu soruları yanıtlıyor:

1. VAR nedir, AR'dan farkı ne? (18.1 ve 18.2)
2. Modeli kurmadan önce veri nasıl hazırlanır ve kaç gecikme seçilir? (18.3 ve 18.4)
3. Model güvenilir mi, yani stabil mi? (18.5)
4. Granger testi, etki-tepki ve varyans ayrıştırması nasıl okunur? (18.6–18.8)
5. Bütün bunlar Python'da nasıl yapılır? (18.9)

Sondaki laboratuvarda (18.11) aynı modeli farkı alınmış serilerle kurup bir rapor hâline getireceksiniz.

---

### 18.1. AR'dan VAR'a: Temel Fikir

**Açıklama:** Bölüm 7.1.1'deki AR(p) modelinde bir serinin bugünkü değeri, kendi $p$ gecikmesinin doğrusal bir fonksiyonudur. Bölüm 3 ve 7'de $x_t$ ile gösterdiğimiz seriyi bu bölümde, VAR yazınındaki yaygın kullanıma uygun olarak $y_t$ ile gösteriyoruz; model aynıdır: $y_t = c + \phi_1 y_{t-1} + \dots + \phi_p y_{t-p} + \varepsilon_t$. Burada $c$ sabit, $\phi_i$ (*fi*) $i$. gecikmenin katsayısı, $\varepsilon_t$ (*epsilon*) o dönemin beklenmedik şokudur.

VAR'da ise her değişken için ayrı bir denklem yazılır ve her denklemde **hem kendi gecikmeleri hem de diğer değişkenlerin gecikmeleri** yer alır. İki değişkenli (enflasyon ve faiz) en basit örnek olan VAR(1) modelini düşünelim:

*   $y_{1,t}$: Enflasyon
*   $y_{2,t}$: Faiz oranı

```math
\begin{aligned}
y_{1,t} &= c_1 + \overbrace{a_{11} y_{1,t-1}}^{\text{kendi gecikmesi}} + \overbrace{a_{12} y_{2,t-1}}^{\substack{\text{faizin gecikmesi}\\\text{(çapraz etki)}}} + \overbrace{u_{1,t}}^{\text{şok}} \\
y_{2,t} &= c_2 + \underbrace{a_{21} y_{1,t-1}}_{\substack{\text{enflasyonun gecikmesi}\\\text{(çapraz etki)}}} + \underbrace{a_{22} y_{2,t-1}}_{\text{kendi gecikmesi}} + u_{2,t}
\end{aligned}
```

**Ne anlatıyor?** Her değişkenin bugünkü değeri, hem kendi bir önceki değerine hem de diğer değişkenin bir önceki değerine bağlıdır. Çapraz katsayılar, bir değişkenin geçmişinin diğer değişkeni ne ölçüde etkilediğini gösterir.

Bu yazımda alt indisler iki bilgi taşır. $y_{2,t-1}$ ifadesinde virgülden önceki sayı **hangi değişken** olduğunu (1 = enflasyon, 2 = faiz), virgülden sonraki kısım **hangi dönem** olduğunu söyler; yani $y_{2,t-1}$ "faizin bir önceki dönemdeki değeri" diye okunur. Katsayılarda da iki sayı vardır: $a_{12}$ ("a bir iki" diye okunur) birinci denklemdeki (enflasyon denklemi) ikinci değişkenin (faiz) katsayısıdır. Akılda tutmak için: **ilk sayı etkilenen, ikinci sayı etkileyen** değişkendir.

Her denklemde:

*   **Kendi gecikmesi** yer alır (ör. $y_{1,t-1}$ → $y_{1,t}$, katsayı $a_{11}$). Yalnız bu terim olsaydı, elimizde sıradan bir AR(1) modeli olurdu.
*   **Diğer değişkenin gecikmesi** yer alır (ör. $y_{2,t-1}$ → $y_{1,t}$, katsayı $a_{12}$). VAR'ı AR'dan ayıran kısım bu **çapraz etkilerdir**: $a_{12} \neq 0$ ise geçmiş faiz bugünkü enflasyonu etkiliyor demektir.

$c_1$ ve $c_2$ iki denklemin sabitleridir; $u_{1,t}$ ve $u_{2,t}$ iki denklemin şoklarıdır ve AR'daki $\varepsilon_t$ ile aynı rolü oynar (VAR'da geleneksel olarak $u$ harfi kullanılır).

**Sayısal örnek:** Katsayılar $c_1 = 1$, $c_2 = 0.5$, $a_{11} = 0.5$, $a_{12} = 0.2$, $a_{21} = 0.1$, $a_{22} = 0.4$ olsun. Geçen ay enflasyon 10, faiz 8 idi. Bu ayın şoklarını önceden bilemeyiz; ortalamaları sıfır olduğu için tahmin yaparken onları 0 alırız. Bu ay için tahminler:

- Enflasyon: $1 + 0.5 \cdot 10 + 0.2 \cdot 8 = 1 + 5 + 1.6 = 7.6$
- Faiz: $0.5 + 0.1 \cdot 10 + 0.4 \cdot 8 = 0.5 + 1 + 3.2 = 4.7$

Enflasyon tahmininin 1.6 puanı faizden gelir ($a_{12} = 0.2$ çarpı geçen ayın faizi 8). Tek değişkenli bir AR(1) modelinde bu parça hiç olmazdı. (Sayılar yalnızca hesabı göstermek için seçildi; ekonomik bir iddia taşımaz. Aynı katsayıları bölüm boyunca kullanacağız.)

#### 18.1.1. Matris Biçimi

Denklemleri tek tek yazmak değişken sayısı arttıkça zahmetli hâle gelir: 5 değişkenli bir VAR(1)'de 5 denklem ve 25 katsayı vardır. Bu yüzden VAR **vektör** ve **matris** ile kısaca yazılır.

**Vektör**, alt alta yazılmış bir sayı listesidir: Bir dönemdeki bütün değişkenleri tek bir "paket" yapar (geçen ay: enflasyon 10, faiz 8). Vektörleri **kalın** harfle yazarız ($\mathbf{y}$); VAR'daki "V" buradan gelir. **Matris** ise bir sayı tablosudur. VAR(1)'in dört katsayısı bir tabloya dizilir: Her **satır** bir denklem (etkilenen değişken), her **sütun** bir açıklayıcı değişkendir (etkileyen değişken). Tabloyu vektörle çarpmak, her satırı vektörle eşleştirip karşılıklı elemanları çarpmak ve toplamaktır. Bu, 18.1'deki iki denklemi tek seferde çözmek demektir. Python'da tek satırdır:

```python
import numpy as np

A1 = np.array([[0.5, 0.2],     # 1. satır: enflasyon denklemi
               [0.1, 0.4]])    # 2. satır: faiz denklemi
c = np.array([1.0, 0.5])       # sabitler
y_onceki = np.array([10, 8])   # geçen ay: [enflasyon, faiz]

print(A1 @ y_onceki)           # matris × vektör
#> [6.6 4.2]
print(c + A1 @ y_onceki)       # sabit + matris × vektör
#> [7.6 4.7]
```

`import numpy as np` satırı sayısal hesap kütüphanesi NumPy'ı `np` kısa adıyla yükler. `np.array([[0.5, 0.2], [0.1, 0.4]])` iç içe bir listeden matris oluşturur: her iç liste bir satırdır, bu yüzden sonuç 2 × 2'lik bir tablodur. Tek katlı liste (`[1.0, 0.5]`) ise bir vektördür. `@` işareti matris çarpımı yapar; "satırla çarp ve topla" işlemini yürütür. (Sıradan `*` işareti elemanları tek tek çarpardı; o başka bir işlemdir.) NumPy vektörleri ekrana yan yana yazar, ama biz onları alt alta (sütun olarak) düşünüyoruz.

<details><summary>Matematiğini merak edenler için: vektör, matris ve matris çarpımı adım adım</summary>

**Vektör:** Alt alta yazılmış bir sayı listesidir. Bir dönemdeki tüm değişkenleri tek bir "paket" hâline getirir. Geçen ayın durumu (üst satır enflasyon, alt satır faiz):

```math
\mathbf{y}_{t-1} = \begin{bmatrix} 10 \\ 8 \end{bmatrix}
```

Vektörleri sıradan sayılardan ayırmak için **kalın** harfle yazarız ($\mathbf{y}$). VAR'daki "V" harfi buradan gelir: model tek bir sayıyı değil, bir sayı listesini (vektörü) tahmin eder.

**Matris:** Satırlar ve sütunlardan oluşan bir sayı tablosudur. VAR(1)'in dört katsayısını şöyle bir tabloya dizeriz: her **satır** bir denklemi (etkilenen değişkeni), her **sütun** bir açıklayıcı değişkeni (etkileyen değişkeni) temsil eder.

```math
A_1 =
\begin{bmatrix}
a_{11} & a_{12} \\
a_{21} & a_{22}
\end{bmatrix}
=
\begin{bmatrix}
0.5 & 0.2 \\
0.1 & 0.4
\end{bmatrix}
```

Bu, 2 satır ve 2 sütunu olduğu için "2 × 2" (iki çarpı iki) boyutlu bir matristir. $a_{ij}$ katsayısı $i$. satır ile $j$. sütunun kesiştiği hücrededir; örneğin $a_{12} = 0.2$, 1. satır 2. sütundadır.

**Matrisi vektörle çarpmak:** Kural şudur: matrisin **her satırını** vektörle eşleştir, karşılıklı elemanları çarp ve topla. Her satır sonuç vektörünün bir elemanını verir:

```math
A_1 \mathbf{y}_{t-1} =
\begin{bmatrix} 0.5 & 0.2 \\ 0.1 & 0.4 \end{bmatrix}
\begin{bmatrix} 10 \\ 8 \end{bmatrix}
=
\begin{bmatrix} 0.5 \cdot 10 + 0.2 \cdot 8 \\ 0.1 \cdot 10 + 0.4 \cdot 8 \end{bmatrix}
=
\begin{bmatrix} 5 + 1.6 \\ 1 + 3.2 \end{bmatrix}
=
\begin{bmatrix} 6.6 \\ 4.2 \end{bmatrix}
```

1. satır (0.5, 0.2) vektörün elemanlarıyla (10, 8) çarpılıp toplanır: $0.5 \cdot 10 + 0.2 \cdot 8 = 6.6$. 2. satır (0.1, 0.4) için: $0.1 \cdot 10 + 0.4 \cdot 8 = 4.2$. Sonuç yine iki elemanlı bir vektördür. Çarpımın yapılabilmesi için matrisin sütun sayısı vektörün eleman sayısına eşit olmalıdır (burada ikisi de 2).

**Günlük hayattan bir örnek:** Matrisi vektörle çarpmak market fişi hesaplamaya benzer. Her satır bir sepettir (her üründen kaç tane alındığı), vektör de ürünlerin birim fiyatlarıdır; karşılıklı çarpıp toplayınca o sepetin tutarı çıkar. İki satır, iki sepet ve iki tutar demektir. Benzetmenin sınırı: VAR katsayıları eksi de olabilir; bir sepette "eksi 2 ürün" olmaz.

**Vektörleri toplamak** daha da kolaydır: aynı sıradaki elemanlar toplanır. Sabitler vektörü $\mathbf{c}$ ile yukarıdaki sonucu toplarsak:

```math
\mathbf{c} + A_1 \mathbf{y}_{t-1} =
\begin{bmatrix} 1 \\ 0.5 \end{bmatrix} + \begin{bmatrix} 6.6 \\ 4.2 \end{bmatrix}
=
\begin{bmatrix} 7.6 \\ 4.7 \end{bmatrix}
```

Bu, 18.1'deki sayısal örnekte iki denklemi ayrı ayrı çözerek bulduğumuz tahminlerin (7.6 ve 4.7) aynısıdır.

Şimdi aynı çarpımı sayılar yerine harflerle yapalım:

```math
A_1 \mathbf{y}_{t-1} =
\begin{bmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{bmatrix}
\begin{bmatrix} y_{1,t-1} \\ y_{2,t-1} \end{bmatrix}
=
\begin{bmatrix} a_{11} y_{1,t-1} + a_{12} y_{2,t-1} \\ a_{21} y_{1,t-1} + a_{22} y_{2,t-1} \end{bmatrix}
```

Sonuç vektörünün iki satırı, 18.1'deki iki denklemin sağ tarafındaki gecikme terimlerinin ta kendisidir. Bugünkü değerleri, sabitleri ve şokları da vektör olarak yazalım:

```math
\mathbf{y}_t =
\begin{bmatrix}
y_{1,t} \\
y_{2,t}
\end{bmatrix},
\quad
\mathbf{c} =
\begin{bmatrix}
c_1 \\
c_2
\end{bmatrix},
\quad
A_1 =
\begin{bmatrix}
a_{11} & a_{12} \\
a_{21} & a_{22}
\end{bmatrix},
\quad
\mathbf{u}_t =
\begin{bmatrix}
u_{1,t} \\
u_{2,t}
\end{bmatrix}
```

Kısa yazımı ($\mathbf{y}_t = \mathbf{c} + A_1 \mathbf{y}_{t-1} + \mathbf{u}_t$) açık hâliyle yazıp satır satır okursak, 18.1'deki iki denklemi aynen geri elde ederiz:

```math
\underbrace{\begin{bmatrix} y_{1,t} \\ y_{2,t} \end{bmatrix}}_{\substack{\mathbf{y}_t\\\text{bugünkü değerler}}}
=
\overbrace{\begin{bmatrix} c_1 \\ c_2 \end{bmatrix}}^{\substack{\mathbf{c}\\\text{sabitler}}}
+
\underbrace{\begin{bmatrix} a_{11} & a_{12} \\ a_{21} & a_{22} \end{bmatrix}}_{\substack{A_1\\\text{katsayı matrisi}}}
\overbrace{\begin{bmatrix} y_{1,t-1} \\ y_{2,t-1} \end{bmatrix}}^{\substack{\mathbf{y}_{t-1}\\\text{geçen dönem}}}
+
\underbrace{\begin{bmatrix} u_{1,t} \\ u_{2,t} \end{bmatrix}}_{\substack{\mathbf{u}_t\\\text{şoklar}}}
```

**Ne anlatıyor?** İki denklem tek bir matris denklemiyle yazılır: Katsayı matrisinin geçen dönemin değer vektörüyle yan yana yazılması, 18.1.1'deki "satırla çarp ve topla" işlemi demektir.

Yani matris biçimi yeni bir model değildir; aynı iki denklemin kısaltılmış yazımıdır. Avantajı, 3, 5 ya da 10 değişkenli modellerde de aynı tek satırın kullanılabilmesidir.

</details>

Vektör ve matris gösterimiyle iki denklem tek satıra iner:

```math
\underbrace{\mathbf{y}_t}_{\substack{\text{bugünkü değerler}\\\text{vektörü}}} = \overbrace{\mathbf{c}}^{\text{sabitler}} + \underbrace{A_1}_{\substack{\text{katsayı}\\\text{matrisi}}} \overbrace{\mathbf{y}_{t-1}}^{\text{geçen dönem}} + \underbrace{\mathbf{u}_t}_{\text{şoklar}}
```

**Ne anlatıyor?** İki değişkenin bugünkü değerleri; sabitler, geçen dönemin değerlerinin katsayı matrisiyle çarpımı ve şokların toplamı olarak tek satırda yazılır. Değişken sayısı artsa da denklemin biçimi değişmez.

Daha uzun hafızalı bir VAR(p) modelinde bu satıra $A_2 \mathbf{y}_{t-2}, \dots, A_p \mathbf{y}_{t-p}$ terimleri eklenir; $A_2$ iki önceki dönemin değerlerini çarpar. Şokların ortalaması sıfırdır ve zaman içinde ilişkisizdir, ama **aynı aydaki** şoklar birbiriyle ilişkili olabilir: Kurda beklenmedik bir sıçrama olduğu ay faizde de beklenmedik bir artış görülebilir. Bu eşanlı ilişkiyi şokların kovaryans matrisi $\Sigma_u$ taşır; 18.7'deki Cholesky şokları bu yüzden gereklidir. Tek değişkenli durumda ($k = 1$) VAR(p), AR(p) modelinin ta kendisidir.

<details><summary>Matematiğini merak edenler için: VAR(p)'nin genel tanımı ve şokların kovaryans matrisi</summary>

**Tanım (VAR(p) modeli):** $k$ değişkenli bir VAR(p) modeli şöyle yazılır:

```math
\underbrace{\begin{bmatrix} y_{1,t} \\ \vdots \\ y_{k,t} \end{bmatrix}}_{\substack{\mathbf{y}_t\\k\text{ değişkenin}\\\text{bugünkü değeri}}}
= \overbrace{\mathbf{c}}^{\text{sabitler}} + \underbrace{A_1 \mathbf{y}_{t-1} + A_2 \mathbf{y}_{t-2} + \dots + A_p \mathbf{y}_{t-p}}_{\substack{\text{tüm değişkenlerin}\\\text{son }p\text{ dönemi}}} + \overbrace{\mathbf{u}_t}^{\text{şok vektörü}},
\qquad
\underbrace{\mathrm{E}[\mathbf{u}_t] = \mathbf{0}}_{\substack{\text{şokların}\\\text{ortalaması sıfır}}},
\quad
\overbrace{\mathrm{Cov}(\mathbf{u}_t) = \Sigma_u}^{\substack{\text{aynı dönemdeki şoklar}\\\text{ilişkili olabilir}}}
```

**Ne anlatıyor?** $k$ değişkenin bugünkü değerleri; bir sabit vektörü, bütün değişkenlerin son $p$ dönemdeki değerlerinin katsayı matrisleriyle çarpımları ve bir şok vektörünün toplamıdır. Şokların ortalaması sıfırdır; aynı dönemdeki şoklar ise kovaryans matrisi aracılığıyla birbiriyle ilişkili olabilir.

Burada:

*   $\mathbf{y}_ t$: Tüm değişkenleri aynı anda içeren $k \times 1$ boyutlu vektör ($k$ satır, 1 sütun; $k$ değişken sayısıdır)
*   $\mathbf{c}$: Sabit terimler vektörü
*   $A_i$: $i$. gecikmeye ait $k \times k$ katsayı matrisi. $A_1$ bir önceki dönemin değerlerini, $A_2$ iki önceki dönemin değerlerini çarpar; VAR(1)'den farkı yalnızca bu ek terimlerdir.
*   $\mathbf{u}_ t$: Hata (şok) vektörü. $\mathrm{E}[\mathbf{u}_ t] = \mathbf{0}$ "şokların ortalaması sıfırdır" demektir: bazen yukarı, bazen aşağı yönlü gelirler ama sistematik bir yönleri yoktur. Şoklar **zaman içinde ilişkisizdir**: bu ayın şoku, gelecek ayın şoku hakkında bilgi vermez. Ama **aynı dönemdeki** şoklar birbiriyle ilişkili olabilir; örneğin döviz kurunda beklenmedik bir sıçrama olduğu ay faizde de beklenmedik bir artış görülebilir. Bu eşanlı ilişkiyi $\Sigma_u$ tablosu taşır.

$\Sigma_u$ bir **varyans-kovaryans matrisidir**. İki değişkenli modelde 2 × 2'lik bir tablodur: sol üstten sağ alta inen köşegende her şokun **varyansı** (şokun tipik olarak ne kadar büyük olduğu; karekökü standart sapmadır) yer alır, köşegen dışındaki hücrelerde ise iki şokun **kovaryansı** (aynı ay birlikte aynı yönde gelme eğilimi) bulunur. Kovaryans 0 ise iki şok birbiriyle **ilişkisizdir**: aralarında doğrusal bir birliktelik yoktur. (İlişkisizlik, bağımsızlıkla aynı şey değildir; şoklar normal dağılıyorsa ikisi örtüşür.)

Simgeler: $`\mathbf{y}_t`$ *(kalın y)*: değişkenler vektörü · $`A_i`$: katsayı matrisi · $`\mathrm{E}[\cdot]`$ *(beklenen değer)*: kuramsal ortalama · $`\mathrm{Cov}(\cdot)`$ *(kovaryans)*: varyans-kovaryans matrisi · $`\Sigma_u`$ *(büyük sigma u)*: hata terimlerinin varyans-kovaryans matrisi. Dikkat: burada $`\Sigma`$ bir tablonun **adıdır**, toplam sembolü değildir (toplam anlamındaki $`\sum`$ Bölüm 18.6'da gelecek) · $`\times`$ *(çarpı)*: matris boyutu (satır × sütun) · $`\vdots`$ *(dikey üç nokta)*: aradaki satırlar · $`\mathbf{0}`$: tüm elemanları sıfır olan vektör

**Not —** $k = 1$ alındığında $\mathbf{y}_ t$ tek bir sayıya, $A_i$ matrisleri de tek birer katsayıya ($\phi_i$) iner ve VAR(p), Bölüm 7.1.1'deki AR(p) modelinin ta kendisi olur.

</details>

**Parametre sayısı:** Her denklemde $1 + kp$ katsayı (sabit + $k$ değişkenin $p$ gecikmesi) vardır; toplamda $k(1 + kp)$ parametre kestirilir. Örneğin 3 değişkenli bir VAR(4) modelinde her denklemde $1 + 3 \cdot 4 = 13$, toplamda $3 \cdot 13 = 39$ parametre vardır. Parametre sayısı $p$ ile hızla büyüdüğü için gecikme seçimi (Bölüm 18.4) VAR'da özellikle önemlidir.

**Kestirim:** Her denklemin sağ tarafında aynı açıklayıcı değişkenler (tüm değişkenlerin aynı gecikmeleri) bulunduğundan, VAR denklem denklem sıradan **en küçük kareler** (OLS, *ordinary least squares*) yöntemiyle kestirilebilir; bu, sistemi birlikte kestirmekle aynı sonucu verir. OLS, katsayıları "modelin hatalarının karelerinin toplamı en küçük olacak" biçimde seçen standart regresyon yöntemidir.

---

### 18.2. VAR'ı Görselleştirmek: Değişkenler Arası Etkileşim

Modelin denklemleri, değişkenler arasındaki bir etkileşim ağını tarif eder. İki değişkenli bir VAR(1) modelinde, bir önceki dönemdeki ($t-1$) her değişken, bugünkü ($t$) her değişkeni etkileyebilir:

![VAR(1) modelinde değişkenler arası etkileşim](../images/ch18_var_etkilesim.svg)

*Şekil 18.1 — İki değişkenli VAR(1): $`t-1`$ dönemindeki enflasyon ve faiz, $`t`$ dönemindeki her iki değişkeni de $`A_1`$ matrisinin katsayıları aracılığıyla etkiler; aynı yapı her dönem tekrarlanır.*

Şekli şöyle okuyabiliriz:

*   `Enflasyon(t-1)` hem `Enflasyon(t)` hem de `Faiz(t)` üzerinde etkili olabilir. Bu etkilerin gücünü $a_{11}$ ve $a_{21}$ katsayıları belirler. Bunlar $A_1$ matrisinin **1. sütunudur**: bir sütun, o değişkenin "gönderdiği" etkileri toplar.
*   Benzer şekilde `Faiz(t-1)`, her iki güncel değişkeni $a_{12}$ ve $a_{22}$ katsayıları (2. sütun) aracılığıyla etkiler.
*   Bu etkileşim her zaman adımında aynı $A_1$ matrisiyle tekrarlanır: bir dönemin çıktıları bir sonraki dönemin girdileri olur. Bir şokun sistemde nasıl yayıldığını (Bölüm 18.7) bu zincir belirler.

Kısacası "geçmiş enflasyon" ve "geçmiş faiz" bilgileri, hem bugünkü enflasyonu hem de bugünkü faizi tahmin etmek için birlikte kullanılır.

---

### 18.3. VAR Kurmadan Önce: Veri Hazırlığı

VAR modelini kestirmeden önce birkaç kritik noktayı gözden geçirmek gerekir. Bu adımları atlamak, sonradan "nerede hata yaptım?" sorusuyla uğraşmak demektir.

#### 18.3.1. Aynı Frekansta Veri

Tüm serilerin aynı zaman aralığında ölçülmüş olması gerekir: bir seri aylık, diğeri üç aylık, bir diğeri yıllık olamaz. Bir değişken her ay değişirken diğeri yılda bir kez güncelleniyorsa, ikisini aynı modele koymak farklı hızlarda koşan iki kişiyi aynı yarışta değerlendirmeye benzer.

Frekans uyumsuzluğu varsa ya yüksek frekanslı veri toplulaştırılır (ör. aylık veri üç aylık ortalamalara dönüştürülür) ya da düşük frekanslı veri interpolasyonla daha sık gözleme çevrilir. İnterpolasyon yapay bilgi eklediği için dikkatli kullanılmalıdır.

#### 18.3.2. Ortak Örnek Aralığı (Sample)

Bir seri 1990'dan, diğeri 1995'ten başlıyor; biri 2020'de, diğeri 2023'te bitiyor olabilir. VAR kestirimi için tüm değişkenlerin aynı dönemde gözlenmiş olması gerekir. Bu nedenle **ortak kesişim aralığı**, yani tüm serilerin birlikte mevcut olduğu en geniş zaman penceresi kullanılır (bu örnekte 1995–2020). Bu pencerenin dışındaki gözlemler analize alınmaz; veri kaybı olsa da tutarlılık sağlanır.

> **Uygulama 18.3.2 · Ortak aralığı ve frekansı pandas'la ayarlayın** (Python, ~4 dk)
>
> `macro.csv`'den iki seriyi bilerek farklı dönemlerle keselim, sonra ortak aralığı bulup aylık veriyi üç aylığa çevirelim (18.3.1). Depo kök dizininden çalıştırın.
>
> ```python
> import pandas as pd
>
> df = pd.read_csv("data/macro.csv", parse_dates=["date"], index_col="date")
> enf = df["inflation"]["2016":"2024"]               # 2016-01 ... 2024-12
> kur = df["exchange"]["2015":"2023"]                # 2015-01 ... 2023-12
> ortak = pd.concat([enf, kur], axis=1, join="inner")   # yalnızca ikisinde de olan aylar
> print(ortak.index.min().date(), ortak.index.max().date(), len(ortak))
>
> ceyrek = ortak.resample("QS").mean()               # aylık -> üç aylık (çeyrek) ortalama
> print(len(ceyrek))
> print(ceyrek.head(2).round(2))
> ```
>
> `pd.concat([...], axis=1)` serileri yan yana sütun olarak koyar; `join="inner"` yalnızca iki seride de bulunan tarihleri tutar. `resample("QS")` veriyi çeyrek başı tarihlere göre gruplar, `.mean()` her grubun ortalamasını alır.
>
> **Ne göreceksiniz:**
>
> ```text
> 2016-01-01 2023-12-01 96
> 32
>             inflation  exchange
> date                           
> 2016-01-01       8.61      2.92
> 2016-04-01       6.93      2.88
> ```
>
> Ortak aralık 2016–2023'tür (96 ay): Enflasyonun 2024'ü ve kurun 2015'i atılmıştır. 96 ay, 32 çeyreğe iner; 2016'nın ilk çeyreğinin enflasyonu Ocak, Şubat ve Mart değerlerinin (9.58, 8.78, 7.46) ortalaması olan 8.61'dir.
>
> **Şimdi siz:** `"QS"` yerine `"YS"` (yıl başı) yazın. Kaç satır kalır ve 2016'nın enflasyon değeri ne olur?
>
> <details><summary>Cevap</summary>
>
> 8 satır (2016–2023) kalır; 2016'nın yıllık ortalama enflasyonu 7.78'dir. Frekansı düşürmek bilgi kaybettirir: 96 gözlemden 8'e indik. Bu kadar az gözlemle bir VAR kurmak (18.1.1'deki parametre sayısını düşünün) güvenilir olmaz; bu yüzden frekans uyumu sağlanırken genellikle en düşük ortak frekansa inmek gerekse de gözlem sayısı göz önünde tutulmalıdır.
>
> </details>

#### 18.3.3. Durağanlık Kontrolü

VAR'ın yakaladığı dinamik ilişkilerin anlamlı olabilmesi için serilerin **durağan** olması beklenir. Bölüm 3.2'den hatırlarsak: ortalaması, varyansı ve otokovaryans yapısı zamanla değişmeyen seri durağandır. Sürekli yükselen bir GSYİH serisi, ortalaması sürekli arttığı için durağan değildir. Durağan olmayan serilerle çalışmak, aslında ilişkisiz iki serinin yalnızca ikisi de yükseldiği için ilişkili görünmesine (**sahte regresyon**, *spurious regression*) yol açabilir. Örneğin bir ülkedeki cep telefonu sayısı ile ortalama ömür yıllar içinde birlikte artar; ama biri diğerini açıklamaz, ikisi de zamanla yükselir.

Durağanlık ADF ve KPSS testleriyle sınanır (ayrıntısı Bölüm 3.2 ve 7.5'te):

*   **ADF:** Sıfır hipotezi $H_0$: "seri durağan değildir (birim kök vardır)". p-değeri 0.05'ten küçükse $H_0$ reddedilir ve seri durağan kabul edilir.
*   **KPSS:** Mantık terstir; $H_0$: "seri durağandır".

(H₀/H₁ simgeleri ve p-değerinin anlamı: bkz. Bölüm 3.2.)

Durağan olmayan serilerde en yaygın çözüm, Bölüm 2.1 ve 7.1.4'teki $\nabla$ operatörüyle **fark almaktır**: $\nabla y_t = y_t - y_{t-1}$, yani bu dönemin değeri eksi bir önceki dönemin değeri. Örneğin faiz üç ay boyunca 40, 45, 45 ise fark serisi 5, 0 olur: artık faizin düzeyini değil, her ay ne kadar değiştiğini modelleriz. Birinci fark alındığında çoğu ekonomik seri durağan hâle gelir; ikinci fark nadiren gerekir. Bir kez fark alınınca durağanlaşan seriye **birinci dereceden bütünleşik** (*integrated of order one*) denir ve **I(1)** diye yazılır; zaten durağan olan seri I(0)'dır.

**Not —** Seriler aynı mertebeden bütünleşikse (ör. hepsi I(1)) ve aralarında uzun dönemli bir denge ilişkisi (**eşbütünleşme**, *cointegration*) varsa, farkları alınmış bir VAR bu uzun dönem bilgisini kaybeder. Bilinen bir benzetme: tasmalı köpeğiyle yürüyen bir kişinin ve köpeğin yolları ayrı ayrı rastgele görünür, ama aralarındaki mesafe tasmanın boyunu aşamaz. Farkları alınmış VAR yalnızca adımları modeller, "tasmayı" görmez. Bu durumda VAR yerine **VECM** (Vector Error Correction Model, hata düzeltme modeli) kullanmak daha uygundur: VECM, farklar için kurulan VAR'a "tasma ne kadar gerildi?" bilgisini taşıyan bir düzeltme terimi ekler. Eşbütünleşmenin olup olmadığı **Johansen testi** ile sınanır (Gretl'deki karşılığı: Bölüm 19.6.2). VECM'in ayrıntısı bu dersin kapsamı dışındadır; bu bölümde VAR çerçevesinde kalıyor, yalnızca 18.9'un sonunda kısa bir VECM uygulaması gösteriyoruz.

> **Uygulama 18.3.3 · Sahte regresyonu kendi gözünüzle görün** (R, ~4 dk)
>
> Birbirinden **tamamen bağımsız** iki rastgele yürüyüş üretip birini diğerine regresyonla açıklamaya çalışalım.
>
> ```r
> set.seed(7)
> x <- cumsum(rnorm(200))   # rastgele yürüyüş 1: cumsum() rastgele adımları biriktirir
> y <- cumsum(rnorm(200))   # rastgele yürüyüş 2 (x ile hiçbir ilgisi yok)
> s1 <- summary(lm(y ~ x))                   # düzeylerle regresyon
> s2 <- summary(lm(diff(y) ~ diff(x)))       # birinci farklarla regresyon
> signif(c(R2_duzey = s1$r.squared, p_duzey = coef(s1)[2, 4],
>          R2_fark  = s2$r.squared, p_fark  = coef(s2)[2, 4]), 3)
> ```
>
> `lm(y ~ x)` "y'yi x ile açıkla" diyen doğrusal regresyondur; `r.squared` **R²** değerini verir ($R^2$: modelin açıkladığı varyans oranı, 0 ile 1 arası; 1'e yakın olması uyumun iyi olduğunu gösterir, ama durağan olmayan serilerde yanıltıcı biçimde yüksek çıkabilir, yani sahte regresyon), `coef(s1)[2, 4]` x katsayısının p-değerini verir. `signif(..., 3)` sayıları 3 anlamlı basamağa yuvarlar.
>
> **Ne göreceksiniz:**
>
> ```text
> R2_duzey  p_duzey  R2_fark   p_fark 
> 4.07e-01 3.24e-24 1.69e-03 5.64e-01 
> ```
>
> `e-24` "10 üzeri −24" demektir: p-değeri 0.000...0324 (ondalık ayırıcıdan sonra 23 sıfır). Düzeylerle kurulan regresyon x'in y'nin **%40.7**'sini açıkladığını ve ilişkinin "son derece anlamlı" olduğunu söyler. Oysa iki seri birbirinden habersizdir; ikisi de rastgele dolaştığı için tesadüfen benzer yönlere kaymıştır. Farkları alınınca gerçek ortaya çıkar: R² = 0.0017, p = 0.56; ilişki yoktur.
>
> **Şimdi siz:** Bu tek bir şanssız deneme mi? Aynı deneyi 1000 kez tekrarlayıp kaç kez "anlamlı" (p < 0.05) sonuç çıktığını sayın:
>
> ```r
> set.seed(1)
> sonuc <- replicate(1000, {      # replicate(): süslü parantezdeki işi 1000 kez yapar
>   x <- cumsum(rnorm(200)); y <- cumsum(rnorm(200))
>   c(duzey = coef(summary(lm(y ~ x)))[2, 4] < 0.05,
>     fark  = coef(summary(lm(diff(y) ~ diff(x))))[2, 4] < 0.05)
> })
> rowMeans(sonuc)                 # "anlamlı" çıkan denemelerin oranı
> ```
>
> <details><summary>Cevap</summary>
>
> ```text
> duzey  fark 
> 0.833 0.044 
> ```
>
> Bağımsız iki rastgele yürüyüşün düzeyleri denemelerin **%83**'ünde "anlamlı" ilişki gösterir. Farklarda oran %4.4'tür; bu, %5'lik anlamlılık düzeyinde tesadüfen beklenen orandır. Durağan olmayan serilerle VAR (ya da regresyon) kurmadan önce durağanlık kontrolünün neden şart olduğu buradan anlaşılır.
>
> </details>

---

### 18.4. Gecikme Uzunluğu Seçimi (AIC, BIC, HQ)

VAR(p) modelinde $p$, kaç dönem geriye bakılacağını, yani modelin "hafızasını" belirler:

- **$`p`$ çok küçükse:** Dinamik yapı yeterince yakalanmaz; değişkenler arasındaki gecikmeli etkileşimler gözden kaçar ve artıklarda otokorelasyon kalır.
- **$`p`$ çok büyükse:** Her ek gecikme $`k^2`$ yeni parametre demektir (her denkleme $`k`$ yeni katsayı, $`k`$ denklem; 4 değişkenli bir VAR'da 16). Aşırı parametreleşme kestirim varyansını yükseltir ve öngörü gücünü zayıflatır.

Bu dengeyi kurmak için **bilgi kriterleri** kullanılır. Hepsi aynı felsefeye, **Occam'ın usturasına** dayanır: benzer uyum sağlayan modeller arasında en basiti tercih edilir. Bir terzi benzetmesiyle: çok az ölçü alınarak dikilen ceket üzerinize oturmaz (yetersiz öğrenme); vücudunuzun o anki her milimetresine göre dikilen ceket ise hareket ettiğiniz anda işe yaramaz (aşırı öğrenme, Bölüm 8.1). Bilgi kriterleri en makul ceketi bulmaya yardım eder.

Üç kriter de aynı biçimdedir: **uyum terimi + karmaşıklık cezası**. Uyum terimi, bütün denklemlerin hatalarının toplam büyüklüğünü tek sayıyla özetler ve hatalar küçüldükçe küçülür. Ceza ise gecikme katsayılarının sayısıyla ($pk^2$, $k$ değişken sayısı) büyür. $p = 1, 2, \dots, p_{max}$ için hesaplanır ve **en küçük değeri veren $`p`$ seçilir** (değerler negatif de olabilir). Kriterler yalnızca ceza katsayısında ayrılır:

*   **AIC (Akaike):** Ceza katsayısı ($2/T$) görece hafiftir. Gerçek dinamiği kaçırmamak için biraz daha büyük modellere izin verir; öngörü odaklı çalışmalarda sık tercih edilir.
*   **BIC (Bayesci, Schwarz):** Ceza katsayısı AIC'ninkinden büyüktür ve gözlem sayısıyla artar. Bu yüzden daha az gecikmeli, **tutumlu** (*parsimonious*) modelleri seçer; temel yapıyı anlamaya çalışırken güvenilir bir rehberdir.
*   **HQ (Hannan-Quinn):** Cezası AIC ile BIC arasındadır; ikisi arasında bir uzlaşma sunar.

Bu veride AIC VAR(7)'yi, BIC VAR(2)'yi seçer. İki kriter aynı veriye bakar; farklı karar vermelerinin tek nedeni ceza katsayısıdır (kutudaki sayısal örnek).

<details><summary>Matematiğini merak edenler için: bilgi kriterlerinin formülleri ve determinant</summary>

**Tanım:** $T$ gözlem sayısı, $\hat{\Sigma}_ u(p)$ VAR(p) modelinin kestirilen hata kovaryans matrisi olmak üzere:

```math
\begin{aligned}
\mathrm{AIC}(p) &= \overbrace{\ln \lvert \hat{\Sigma}_u(p) \rvert}^{\substack{\text{uyum: hatalar}\\\text{küçüldükçe küçülür}}} + \overbrace{\frac{2}{T} \, p k^2}^{\text{karmaşıklık cezası}} \\
\mathrm{BIC}(p) &= \ln \lvert \hat{\Sigma}_u(p) \rvert + \underbrace{\frac{\ln T}{T}}_{\substack{\text{daha ağır}\\\text{ceza katsayısı}}} \, p k^2 \\
\mathrm{HQ}(p)  &= \ln \lvert \hat{\Sigma}_u(p) \rvert + \frac{2 \ln(\ln T)}{T} \, \underbrace{p k^2}_{\substack{\text{parametre}\\\text{sayısı}}}
\end{aligned}
```

**Ne anlatıyor?** Üç kriterde de ilk terim, hata kovaryans matrisinin determinantı üzerinden modelin uyumunu ölçer ve hatalar küçüldükçe küçülür. İkinci terim parametre sayısıyla ($p k^2$) orantılı bir karmaşıklık cezasıdır; kriterler yalnızca bu cezanın katsayısında ayrılır ve BIC'nin katsayısı daha ağırdır.

Simgeler: $`\hat{\Sigma}_u`$ *(sigma u şapka)*: veriden kestirilen hata kovaryans matrisi; şapka (^) "kestirilen" demektir · $`\lvert \cdot \rvert`$: **burada mutlak değer değil, determinant** anlamındadır (aşağıda) · $`\ln`$ *(doğal logaritma, "el en")*: büyüdükçe yavaş artan bir fonksiyon; burada yalnızca "küçük değer, küçük sonuç" sırasını korumak için kullanılır

**Determinant nedir?** Bir kare matristen (satır ve sütun sayısı eşit) hesaplanan tek bir sayıdır. 2 × 2'lik bir matris için kural "çapraz çarpımların farkı"dır:

```math
\det \begin{bmatrix} a & b \\ c & d \end{bmatrix} = \underbrace{a \cdot d}_{\substack{\text{ana köşegenin}\\\text{çarpımı}}} - \underbrace{b \cdot c}_{\substack{\text{öteki köşegenin}\\\text{çarpımı}}}
```

**Ne anlatıyor?** 2 × 2'lik bir matrisin determinantı, sol üstten sağ alta uzanan köşegendeki elemanların çarpımından öteki köşegendeki elemanların çarpımı çıkarılarak bulunur.

Örneğin iki şokun varyansları 4 ve 9, kovaryansları 1 ise $\lvert \Sigma_u \rvert = 4 \cdot 9 - 1 \cdot 1 = 35$ olur. Hata kovaryans matrisinin determinantı, tüm denklemlerin hatalarının **toplam büyüklüğünü** tek sayıyla özetler: hatalar küçüldükçe determinant da küçülür. (Determinantı 18.5'te öz değerleri bulurken yeniden kullanacağız.)

Mantık, Bölüm 7.4'teki AIC ve BIC ile aynıdır: İlk terim **uyumu** ölçer (hatalar küçüldükçe küçülür), ikinci terim parametre sayısı $pk^2$ ile büyüyen **karmaşıklık cezasıdır**. (Bölüm 7.4'te $k$ parametre sayısını gösteriyordu; burada $k$ değişken sayısıdır ve gecikme katsayılarının sayısını $pk^2$ verir.) Kriterler yalnızca ceza katsayısında ayrılır. $p = 1, 2, \dots, p_{max}$ için hesaplanır ve **en küçük değeri veren $`p`$ seçilir** (değerler negatif de olabilir; önemli olan hangisinin en küçük olduğudur).

**Sayısal örnek:** Bölüm 18.9'daki veride $k = 3$ değişken vardır ve gecikme seçimi $T = 112$ ortak gözlemle yapılır. Bir gecikme eklemek $k^2 = 9$ yeni parametre demektir. Gecikme başına ceza:

*   AIC: $9 \cdot 2 / 112 \approx 0.16$
*   BIC: $9 \cdot \ln 112 / 112 = 9 \cdot 4.72 / 112 \approx 0.38$
*   HQ: $9 \cdot 2 \ln(4.72) / 112 \approx 0.25$

VAR(2)'den VAR(7)'ye çıkmak (5 ek gecikme) uyum terimini yaklaşık 1.18 azaltır. AIC buna karşılık $5 \cdot 0.16 = 0.80$ ceza keser; net kazanç kalır ve AIC VAR(7)'yi seçer. BIC'nin cezası $5 \cdot 0.38 = 1.90$'dır; kazanç cezayı karşılamaz ve BIC VAR(2)'de kalır. Aynı veriye bakan iki kriterin farklı karar vermesinin nedeni yalnızca ceza katsayısıdır.

</details>

Pratikte kriterler farklı gecikme önerebilir. Böyle durumlarda BIC'nin önerdiği daha düşük gecikme genellikle güvenli bir başlangıçtır; ancak seçilen modelin artıklarında otokorelasyon kalıp kalmadığı da (Bölüm 18.9'daki artık analizi) mutlaka kontrol edilmelidir. Artıklar otokorelasyonluysa gecikme artırılır. (statsmodels tablosunda bir de **FPE**, *Final Prediction Error*, "nihai tahmin hatası" sütunu görürsünüz; çoğunlukla AIC ile aynı gecikmeyi önerir.)

> **Uygulama 18.4 · `maxlags` değişince seçim değişir mi?** (Python, ~3 dk)
>
> 18.9'daki `macro.csv` verisiyle gecikme seçimini üç farklı üst sınırla tekrarlayalım (depo kök dizininden).
>
> ```python
> import pandas as pd
> from statsmodels.tsa.api import VAR
>
> df = pd.read_csv("data/macro.csv", parse_dates=["date"], index_col="date")
> df_var = df[["inflation", "interest", "exchange"]].asfreq("MS")
> model = VAR(df_var)
> for maxlag in [4, 8, 12]:                           # denenecek en büyük gecikme
>     sec = model.select_order(maxlags=maxlag).selected_orders   # her kriterin seçtiği p
>     print(maxlag, sec)
> ```
>
> **Ne göreceksiniz:**
>
> ```text
> 4 {'aic': np.int64(4), 'bic': np.int64(2), 'hqic': np.int64(3), 'fpe': np.int64(4)}
> 8 {'aic': np.int64(7), 'bic': np.int64(2), 'hqic': np.int64(3), 'fpe': np.int64(7)}
> 12 {'aic': np.int64(12), 'bic': np.int64(2), 'hqic': np.int64(3), 'fpe': np.int64(12)}
> ```
>
> (`np.int64(4)` NumPy'ın 4 tam sayısını yazma biçimidir.) BIC her durumda 2'de kalır. AIC ise neredeyse hep izin verilen en büyük gecikmeyi (4 ve 12) seçer: Hafif cezası, uyumdaki küçük kazançları bile ödüllendirir. Bir kriterin hep üst sınırı seçmesi, o kriterin seçimine güvenmemek için bir uyarıdır. Kriterler bütün gecikmeler için **aynı ortak örnekle** hesaplanır: `maxlags` büyüdükçe serinin başından daha çok gözlem atılır ($T$ küçülür), bu yüzden seçimin `maxlags`'e duyarlı olup olmadığını denemek iyi bir alışkanlıktır.

---

### 18.5. Stabilite Koşulu: Öz Değerler Birim Çemberin İçinde

Model kestirildikten sonra yapılması gereken önemli bir kontrol, **modelin stabil olup olmadığıdır**. Bu bölüm, ADF testindeki "birim kök" kavramının (Bölüm 3.2) çok değişkenli karşılığıdır.

**Açıklama:** Stabil bir VAR'da sisteme verilen bir şokun etkisi zamanla söner; sistem eski dengesine döner. Stabil olmayan bir VAR'da ise küçük bir şok bile büyüyerek patlar. Tek değişkenli AR(1) modeli $y_t = \phi y_{t-1} + \varepsilon_t$ için bunu Bölüm 3.2'de görmüştük (Şekil 3.4): 100 birimlik bir şok $\phi = 0.5$ iken söner (100 → 50 → 25 → ...), $\phi = 1$ iken hiç sönmez (**birim kök**), $\phi = 1.2$ iken büyür ve seri patlar. Koşul $\lvert \phi \rvert < 1$ idi ($\lvert \phi \rvert$: işaretini yok sayarak büyüklük). VAR'da ise şok tek bir sayı değil bir vektördür ve her dönem bir sayıyla değil, $A_1$ matrisiyle çarpılır. "Matris bir şoku her adımda kaç katına çıkarır?" sorusunun cevabı **öz değerlerdir**.

**Öz değer nedir?** Bir matris, çarptığı vektörü genellikle hem büyütür ya da küçültür hem de döndürür. Ama bazı özel yönlerde yalnızca büyüklüğü değiştirir. Bu özel yönlere **öz vektör**, o yöndeki büyütme çarpanına **öz değer** denir. Örnek matrisimizin öz değerleri 0.6 ve 0.3'tür: Bir yöndeki sapma her ay %60'ına, öteki yöndeki her ay %30'una iner. Kısacası öz değer, **sistemin belirli bir yöndeki bir sapmayı her adımda kaç katına çıkardığıdır**; AR(1)'deki $\phi$'nin rolünü VAR'da öz değerler üstlenir. En büyük öz değer, şokun ne kadar yavaş söneceğini belirler.

<details><summary>Matematiğini merak edenler için: öz değer ve öz vektör, elle bir örnek</summary>

**Öz değer nedir?** Bir matris, çarptığı vektörün hem büyüklüğünü hem de yönünü (elemanlar arasındaki oranı) genellikle değiştirir. Ama bazı özel yönlerde yalnızca büyüklüğü değiştirir. Örnek matrisimizle deneyelim:

```math
A_1 \begin{bmatrix} 2 \\ 1 \end{bmatrix}
= \begin{bmatrix} 0.5 \cdot 2 + 0.2 \cdot 1 \\ 0.1 \cdot 2 + 0.4 \cdot 1 \end{bmatrix}
= \begin{bmatrix} 1.2 \\ 0.6 \end{bmatrix}
= 0.6 \begin{bmatrix} 2 \\ 1 \end{bmatrix},
\qquad
A_1 \begin{bmatrix} -1 \\ 1 \end{bmatrix}
= \begin{bmatrix} -0.5 + 0.2 \\ -0.1 + 0.4 \end{bmatrix}
= \begin{bmatrix} -0.3 \\ 0.3 \end{bmatrix}
= 0.3 \begin{bmatrix} -1 \\ 1 \end{bmatrix}
```

"Enflasyon 2 birim, faiz 1 birim yukarı" yönündeki bir sapma, bir dönem sonra **aynı oranda** kalır ama %60'ına iner. "Enflasyon 1 birim aşağı, faiz 1 birim yukarı" yönündeki bir sapma ise her dönem %30'una iner. Bu özel yönlere **öz vektör** (*eigenvector*), her yöndeki küçülme çarpanına (0.6 ve 0.3) **öz değer** (*eigenvalue*) denir. Herhangi bir şok bu iki yönün bir karışımı olarak yazılabildiği için, her parça kendi hızında söner; en yavaş sönen parça en büyük öz değere (0.6) sahip olandır ve sistemin hafızasını o belirler. Kısacası öz değer, **sistemin belirli bir yöndeki bir sapmayı her adımda kaç katına çıkardığıdır**. AR(1)'deki $\phi$'nin rolünü VAR'da öz değerler üstlenir.

</details>

**Günlük hayattan bir örnek:** Mikrofonu hoparlöre yaklaştırdığınızda ses her turda hoparlörden mikrofona geri döner. Her turda sesin %60'ı geri geliyorsa yankı birkaç turda söner (öz değer 0.6). %100'ün üstü geri geliyorsa ses tur tur büyüyüp kulak tırmalayan bir cızırtıya dönüşür (öz değer 1'den büyük). Stabilite koşulu "her turda geri dönen pay 1'den küçük olsun" demektir. Benzetmenin sınırı: VAR'da tek bir döngü değil, her öz vektör yönü için ayrı bir "geri dönme payı" vardır; uzun vadeyi en büyüğü belirler.

<details><summary>Matematiğini merak edenler için: öz değerleri elle bulmak</summary>

**Öz değerler nasıl bulunur?** Aradığımız şey, $A_1 \mathbf{v} = \lambda \mathbf{v}$ eşitliğini sağlayan bir $\lambda$ sayısı ve sıfır olmayan bir $\mathbf{v}$ yönüdür. Her şeyi bir tarafa toplarsak $(A_1 - \lambda I)\mathbf{v} = \mathbf{0}$ olur. Burada $I$ **birim matristir** (*identity matrix*): köşegeninde 1, geri kalanında 0 olan ve matris dünyasında "1 sayısı" gibi davranan tablodur ($I \mathbf{v} = \mathbf{v}$). Sıfır olmayan bir yönü sıfıra götüren matrislerin determinantı sıfırdır (bunu kabul edelim). Öyleyse öz değerler şu denklemin kökleridir:

```math
\underbrace{\det}_{\text{determinant}}\big(\underbrace{A_1}_{\substack{\text{katsayı}\\\text{matrisi}}} - \overbrace{\lambda}^{\text{öz değer}} \underbrace{I}_{\text{birim matris}}\big) = 0
```

**Ne anlatıyor?** Öz değerler, katsayı matrisinden $\lambda$ kez birim matris çıkarıldığında determinantı sıfır yapan $\lambda$ sayılarıdır. Bu sayılar, sistemin belirli yönlerdeki sapmaları her adımda kaç katına çıkardığını gösterir.

Bu denklemi örnek matrisimiz için adım adım çözelim. Bir denklemin **kökü**, denklemi sağlayan sayıdır ($2x - 6 = 0$ denkleminin kökü $x = 3$'tür).

1.  $A_1 - \lambda I$ matrisini yazalım: köşegendeki elemanlardan $\lambda$ çıkarılır, diğerleri aynen kalır:

    $`\displaystyle A_1 - \lambda I = \begin{bmatrix} 0.5 - \lambda & 0.2 \\ 0.1 & 0.4 - \lambda \end{bmatrix}`$

2.  Determinantı "çapraz çarpımların farkı" kuralıyla (Bölüm 18.4) alalım: $(0.5 - \lambda)(0.4 - \lambda) - 0.2 \cdot 0.1$.
3.  Parantezleri açalım: $(0.5 - \lambda)(0.4 - \lambda) = 0.2 - 0.5\lambda - 0.4\lambda + \lambda^2 = \lambda^2 - 0.9\lambda + 0.2$. Bundan $0.2 \cdot 0.1 = 0.02$ çıkarınca **ikinci dereceden bir denklem** elde ederiz:

    $\displaystyle \lambda^2 - 0.9\lambda + 0.18 = 0$

4.  $a\lambda^2 + b\lambda + c = 0$ biçimindeki bir denklemin kökleri $\lambda = \dfrac{-b \pm \sqrt{b^2 - 4ac}}{2a}$ formülüyle bulunur. Burada $a = 1$, $b = -0.9$, $c = 0.18$:

    $\displaystyle \lambda = \frac{0.9 \pm \sqrt{0.81 - 0.72}}{2} = \frac{0.9 \pm \sqrt{0.09}}{2} = \frac{0.9 \pm 0.3}{2} \quad\Rightarrow\quad \lambda_1 = 0.6, \quad \lambda_2 = 0.3$

5.  Sağlama: $(\lambda - 0.6)(\lambda - 0.3) = \lambda^2 - 0.9\lambda + 0.18$. Ayrıca öz değerlerin toplamı köşegen elemanlarının toplamına ($0.5 + 0.4 = 0.9$, buna matrisin **izi**, *trace*, denir), çarpımları da determinanta ($0.5 \cdot 0.4 - 0.2 \cdot 0.1 = 0.18$) eşittir: $0.6 + 0.3 = 0.9$ ve $0.6 \cdot 0.3 = 0.18$.

Bulduğumuz 0.6 ve 0.3, öz vektörlerle deneyerek gördüğümüz çarpanlarla aynıdır.

</details>

Elle hesap yapmamız gerekmez: NumPy öz değerleri tek satırda verir. İkisi de 1'den küçük olduğundan model **stabildir**:

```python
import numpy as np

A1 = np.array([[0.5, 0.2],
               [0.1, 0.4]])
ozdeger = np.linalg.eigvals(A1)   # det(A1 - λI) = 0 denkleminin kökleri
print(ozdeger)
#> [0.6 0.3]
print(1 / ozdeger)                # karakteristik denklemin kökleri z = 1/λ
#> [1.66666667 3.33333333]
```

`np.linalg.eigvals()` fonksiyonu (NumPy'ın doğrusal cebir modülündeki "eigenvalues", öz değerler) yukarıdaki adımların tamamını yapar ve öz değerleri bir dizi olarak döndürür. Bölüm 18.9'daki gibi büyük modellerde elle hesap yapılmaz; ama yazılımın ne hesapladığını bilmek, çıktıyı doğru okumak için gereklidir. `1 / ozdeger` dizinin her elemanının tersini alır; bu değerlerin ne anlama geldiğini hemen aşağıda göreceğiz. Öz değerlerin hepsi gerçel sayı olduğunda NumPy sonucu sıradan sayılar olarak yazar (`[0.6 0.3]`). Daha yeni NumPy sürümlerinde (ör. 2.5) gerçel öz değerler de `[0.6+0.j 0.3+0.j]` biçiminde görünebilir; sanal kısım 0 olduğu için bunlar aynı sayılardır. Öz değerler karmaşık sayı çıkarsa çıktı `0.5+0.6j` biçiminde olur: `j`, sanal kısmı gösterir (örneği Uygulama 18.5'te).

**Tanım 1 (VAR(1) için stabilite):** $\mathbf{y}_ t = \mathbf{c} + A_1 \mathbf{y}_ {t-1} + \mathbf{u}_ t$ modeli, $A_1$ matrisinin tüm öz değerleri birim çemberin içindeyse stabildir:

```math
\underbrace{\lvert \lambda_i \rvert}_{\substack{i\text{. öz değerin}\\\text{büyüklüğü (modülü)}}} < \overbrace{1}^{\substack{\text{birim çemberin}\\\text{yarıçapı}}} \quad (i = 1, \dots, k), \qquad \underbrace{\det(A_1 - \lambda I) = 0}_{\substack{\text{öz değerleri}\\\text{veren denklem}}}
```

**Ne anlatıyor?** VAR(1) modelinin stabil olması için katsayı matrisinin bütün öz değerlerinin büyüklüğü 1'den küçük, yani birim çemberin içinde olmalıdır. Öz değerler, sağdaki determinant denklemini sağlayan sayılardır.

Burada $\lambda_i$ (*lambda*) $i$. öz değerdir. Öz değer karmaşık bir sayı olabilir; o zaman $\lvert \lambda_i \rvert$ onun büyüklüğüdür (modülü). "Birim çemberin içinde" demek "büyüklüğü 1'den küçük" demektir. Karmaşık öz değerler, şokun sönerken bir aşağı bir yukarı salınmasına yol açar (Uygulama 18.5).

Sezgisi şudur: şoksuz bir sistemde $\mathbf{y}_ t$ yaklaşık olarak $A_1^h \mathbf{y}_ {t-h}$ ile belirlenir; $A_1^h$, $A_1$'in kendisiyle $h$ kez çarpılmasıdır ($A_1^2 = A_1 A_1$). $A_1$'in öz değerlerinin hepsi 1'den küçükse $A_1^h$, $h$ büyüdükçe sıfır matrise yaklaşır ve geçmişin etkisi söner; tıpkı $0.5^h$'nin sıfıra gitmesi gibi.

Bazı yazılımlar öz değerler yerine onların terslerini, yani karakteristik denklemin **köklerini** raporlar. Kök, öz değerin tersidir ($z = 1/\lambda$); öz değer çemberin **içindeyse** kök **dışındadır**. Örnek matrisimizde kökler 1/0.6 ≈ 1.67 ve 1/0.3 ≈ 3.33'tür (yukarıdaki NumPy çıktısının ikinci satırı).

<details><summary>Matematiğini merak edenler için: birim çember, karmaşık sayılar ve AR(1) ile bağlantı</summary>

**Birim çember ve karmaşık sayılar:** Dördüncü adımdaki karekökün içi ($b^2 - 4ac$) negatif çıkarsa öz değerler **karmaşık sayı** olur ($a + bi$ biçiminde, $i^2 = -1$). Bölüm 3.2'deki yan notta (Şekil 3.6) gördüğümüz gibi karmaşık sayılar bir düzlemde nokta olarak gösterilir ve **birim çember** bu düzlemde merkezi sıfır, yarıçapı 1 olan çemberdir. Karmaşık bir öz değerin büyüklüğü (**modülü**), noktanın merkeze uzaklığıdır: $\sqrt{a^2 + b^2}$. "Öz değer birim çemberin içinde" demek "modülü 1'den küçük" demektir (gerçel bir öz değer için $-1$ ile $1$ arası). Karmaşık öz değerler, şokun etkisinin sönerken bir aşağı bir yukarı **salınmasına** yol açar.

**AR(1) ile bağlantı: "içeride öz değer" = "dışarıda kök".** Bölüm 3.2'de AR(1)'in karakteristik denklemi $1 - \phi z = 0$'ın kökünün $z = 1/\phi$ olduğunu ve durağanlığın "kök birim çemberin dışında" ($\lvert z \rvert > 1$), yani "katsayı içeride" ($\lvert \phi \rvert < 1$) demek olduğunu görmüştük (Şekil 3.6). AR(1)'i tek değişkenli bir VAR(1) olarak düşünürsek $A_1$ matrisi tek bir sayıya, $\phi$'ye iner. Öz değer denklemi $\det(\phi - \lambda) = \phi - \lambda = 0$ olur ve tek öz değer $\lambda = \phi$'nin kendisidir. Dolayısıyla $z = 1/\phi = 1/\lambda$: **kök, öz değerin tersidir**. Örneğin $\phi = 0.5$ için öz değer 0.5 (çemberin içinde), kök 2'dir (çemberin dışında); $\phi = 1$ için ikisi de tam 1'dir (birim kök).

VAR'da da aynısı geçerlidir: karakteristik denklem $\det(I - A_1 z) = 0$'ın kökleri, öz değerlerin tersleridir. Örnek matrisimizde $z_1 = 1/0.6 \approx 1.67$ ve $z_2 = 1/0.3 \approx 3.33$ bulunur (yukarıdaki NumPy çıktısının ikinci satırı); ikisi de 1'den büyüktür. Şekil 18.2'nin sol paneli bu ilişkiyi gösterir.

</details>

![Birim çember, öz değerler ve kökler](../images/ch18_birim_cember.svg)

*Şekil 18.2 — (a) Örnek matrisin öz değerleri (0.6 ve 0.3, mavi) birim çemberin içinde, kökleri ($`z = 1/\lambda`$: 1.67 ve 3.33, kırmızı) dışındadır; turuncu halka birim kökün (1) yeridir. (b) Bölüm 18.9'daki VAR(2) modelinin altı öz değeri: hepsi içeride; ancak karmaşık eşlenik bir çift oluşturan ikisinin modülü 0.996'dır ve bu iki öz değer çembere neredeyse değer.*

**VAR(2) ve daha uzun modeller:** Tek bir $A_1$ matrisi yoktur. Model, bu ayın ve geçmiş ayların değerlerini alt alta yazan daha uzun bir vektör için tek bir VAR(1)'e çevrilir; bu VAR(1)'in katsayı matrisine **eşlik (companion) matrisi** denir. Stabilite koşulu bu matrisin öz değerlerine uygulanır. 3 değişkenli bir VAR(2)'de 6 öz değer vardır; Bölüm 18.9'da Python'un altı kök yazdırmasının nedeni budur.

<details><summary>Matematiğini merak edenler için: VAR(p) için eşlik matrisi</summary>

**Tanım 2 (VAR(p) için stabilite):** VAR(2) ya da daha fazla gecikmeli bir modelde tek bir $A_1$ matrisi yoktur. Bu durumda şu dönüşüme başvurulur: bu ayın ve geçen ayın değerleri alt alta yazılarak daha uzun bir vektör oluşturulur ve model bu uzun vektör için bir VAR(1)'e dönüştürülür. Bu VAR(1)'in katsayı matrisine **eşlik (companion) matrisi** denir ve $kp \times kp$ boyutludur:

```math
\underbrace{\mathbf{F}}_{\substack{\text{eşlik matrisi}\\kp \times kp}} =
\begin{bmatrix}
A_1 & A_2 & \cdots & A_{p-1} & A_p \\
I   & 0   & \cdots & 0       & 0   \\
0   & I   & \cdots & 0       & 0   \\
\vdots & & \ddots & & \vdots \\
0   & 0   & \cdots & I       & 0
\end{bmatrix}
\begin{matrix}
\leftarrow \text{modelin katsayıları} \\
\leftarrow \text{bir dönem kaydırma} \\
\leftarrow \text{bir dönem kaydırma} \\
\vdots \\
\leftarrow \text{bir dönem kaydırma}
\end{matrix}
```

**Ne anlatıyor?** Eşlik matrisi, VAR(p) modelini daha uzun bir vektör için VAR(1) biçimine getirir: İlk satır bloğu modelin katsayılarını taşır, alttaki birim matrisler ise her dönemin değerini bir dönem geriye kaydırır. Stabilite, bu matrisin öz değerlerine bakılarak sınanır.

İlk satır bloğu modelin kendisidir; alttaki $I$ blokları yalnızca "geçen ayın değeri, bir ay sonra iki ay önceki değer olur" bilgisini taşır. Model, $\mathbf{F}$ matrisinin tüm öz değerlerinin modülü 1'den küçükse (ya da karakteristik polinom $\det(I - A_1 z - \dots - A_p z^p) = 0$ denkleminin kökleri birim çemberin dışındaysa) stabildir. 3 değişkenli bir VAR(2)'de $\mathbf{F}$ 6 × 6 boyutludur ve 6 öz değer vardır; Bölüm 18.9'da Python'un altı kök yazdırmasının nedeni budur.

Simgeler: $`\mathbf{F}`$ *(kalın F)*: eşlik matrisi · $`\cdots`$, $`\ddots`$ *(yatay / çapraz üç nokta)*: tekrarlanan bloklar · $`0`$: tüm elemanları sıfır olan blok · $`z`$: karakteristik polinomun değişkeni · **polinom**: $`x`$'in kuvvetlerinin katsayılarla toplamı, ör. $`\lambda^2 - 0.9\lambda + 0.18`$

**Günlük hayattan bir örnek:** Bu dönüşüm, karneye bir "geçen dönem" sütunu eklemeye benzer. Notu hesaplamak için iki dönem öncesine bakmak gerekiyorsa, her karneye bir önceki dönemin notu da yazılır; böylece yalnızca son karneye bakmak yeter. Her dönem "bu dönem" sütunu bir sonraki karnede "geçen dönem" sütununa kayar; eşlik matrisindeki $I$ blokları tam olarak bu kaydırmayı yapar.

</details>

**Not —** Yazılımlar bu koşulu farklı biçimde raporlayabilir. Gretl ve pek çok ders kitabı öz değerlerin (Gretl'deki adıyla "ters köklerin", *inverse roots*) birim çemberin **içinde** olmasını ister; statsmodels'taki `results.roots` ise karakteristik polinomun köklerini verir ve bunların birim çemberin **dışında** olması gerekir. `results.is_stable()` her iki durumda da doğrudan `True`/`False` döndürür.

Stabil olmayan bir VAR modelinde:

- Etki-tepki fonksiyonları patlayıcı davranış gösterir (Şekil 18.3'ün sağ paneli),
- Varyans ayrıştırması anlamsız sonuçlar verir,
- Öngörüler güvenilir olmaktan çıkar.

Kararsızlığın en yaygın nedenleri durağan olmayan (farkı alınmamış) seriler, gereğinden fazla gecikme ve aykırı gözlemlerdir.

> **Uygulama 18.5 · Patlayan bir VAR'ı izleyin** (Python, ~4 dk)
>
> Önce aşağıdaki "Kendinizi test edin" kutusunun 2. sorusunu kâğıt üzerinde çözmeyi deneyin; sonra aynı matrisi NumPy'a verelim. Her katsayısı 1'den küçük olan bu matriste faize 1 birimlik şok verip etkisini 30 dönem izliyoruz.
>
> ```python
> import numpy as np
>
> A = np.array([[0.8, 0.4],
>               [0.3, 0.6]])
> print(np.round(np.linalg.eigvals(A), 3))     # öz değerler
> sok = np.array([0, 1])                       # faize 1 birimlik şok
> for h in [1, 10, 30]:
>     print(h, np.round(np.linalg.matrix_power(A, h) @ sok, 2))   # A^h @ şok: h dönem sonraki etki
> ```
>
> `np.linalg.matrix_power(A, h)`, $A$'yı kendisiyle $h$ kez çarpar ($A^h$, 18.5'teki sezgi paragrafı).
>
> **Ne göreceksiniz:**
>
> ```text
> [1.061 0.339]
> 1 [0.4 0.6]
> 10 [1.   0.65]
> 30 [3.24 2.11]
> ```
>
> Öz değerler 1.061 ve 0.339'dur ("Kendinizi test edin"deki elle hesap: yaklaşık 1.06 ve 0.34). Şokun etkisi sönmek yerine büyür: 30 dönem sonra enflasyondaki etki, başlangıçtaki şokun 3 katından fazladır. Her dönem kabaca 1.061 katına çıkar.
>
> **Şimdi siz:** Satırları (0.5, −0.6) ve (0.6, 0.5) olan matrisi deneyin (`A = np.array([[0.5, -0.6], [0.6, 0.5]])`), öz değerlerin modülünü de `np.abs(np.linalg.eigvals(A))` ile yazdırın ve `for h in range(1, 7):` ile ilk 6 dönemi izleyin. Öz değerler nasıl? Faizin tepkisi nasıl ilerliyor?
>
> <details><summary>Cevap</summary>
>
> Öz değerler karmaşıktır: `0.5+0.6j` ve `0.5-0.6j`; modülleri $\sqrt{0.5^2 + 0.6^2} \approx 0.781$, yani birim çemberin içinde: Model stabildir. Faizin tepkisi h = 1...6 için 0.5, −0.11, −0.415, −0.348, −0.095, 0.117'dir: İşaret değiştirerek **salınır** ve her turda küçülür. 18.5'teki "karmaşık öz değerler, şokun sönerken bir aşağı bir yukarı salınmasına yol açar" cümlesinin sayısal karşılığı budur.
>
> </details>

<details>
<summary><b>Kendinizi test edin (cevaplar için tıklayın)</b></summary>

1. **$`A_1`$ matrisinin satırları (0.7, 0.2) ve (0.2, 0.7) ise öz değerler nedir? Model stabil midir?**
   → $`\det(A_1 - \lambda I) = (0.7 - \lambda)^2 - 0.04 = 0`$, yani $`0.7 - \lambda = \pm 0.2`$. Öz değerler 0.5 ve 0.9'dur; ikisi de 1'den küçük olduğu için model stabildir. 0.9 bire yakın olduğu için şoklar yavaş söner.

2. **Satırları (0.8, 0.4) ve (0.3, 0.6) olan matris için?**
   → İz $`0.8 + 0.6 = 1.4`$, determinant $`0.8 \cdot 0.6 - 0.4 \cdot 0.3 = 0.36`$; denklem $`\lambda^2 - 1.4\lambda + 0.36 = 0`$. Kökler $`(1.4 \pm \sqrt{1.96 - 1.44})/2 = (1.4 \pm 0.721)/2`$, yani yaklaşık 1.06 ve 0.34. Öz değerlerden biri 1'den büyük olduğu için model **stabil değildir**: her bir katsayı 1'den küçük olsa bile çapraz etkiler birbirini besleyerek sistemi patlatabilir.

3. **Bir AR(1) modelinde karakteristik denklemin kökü $`z = 1.25`$ bulunmuştur. Öz değer ve $`\phi`$ nedir?**
   → $`\lambda = \phi = 1/1.25 = 0.8`$. Kök birim çemberin dışında, öz değer içindedir: seri durağandır.

</details>

---

### 18.6. Granger Nedenselliği

**Açıklama:** VAR'da sık sorulan sorulardan biri şudur: "Faizin geçmiş değerleri, enflasyonun kendi geçmişinin ötesinde ek bir bilgi taşıyor mu?" Taşıyorsa faiz, enflasyonun **Granger nedenidir** denir (bu kavrama **Granger nedenselliği**, *Granger causality*, adı verilir). Buradaki "nedensellik" günlük dildeki neden-sonuç ilişkisi değil, **öngörü üstünlüğüdür**: $x$'in geçmişi $y$'nin tahminini iyileştiriyorsa "$`x`$, $y$'nin Granger nedenidir".

Bilinen bir örnek: Aralık başındaki yılbaşı süsü satışları, birkaç hafta sonra gelecek yılbaşı alışverişi yoğunluğunu iyi öngörür; ama süs satışları alışveriş yoğunluğuna **neden olmaz**: ikisini de yaklaşan yılbaşı tetikler (aşağıdaki "üçüncü değişken" uyarısı). Öngörü gücü ile neden-sonuç ilişkisi farklı şeylerdir.

**Tanım:** VAR(p)'de enflasyon denklemi, enflasyonun kendi $p$ gecikmesini ve faizin $p$ gecikmesini içerir. Faizin $i$. gecikmesinin katsayısını $a_{12}^{(i)}$ ile gösterelim; üstteki $(i)$ üs değil, gecikme numarasıdır. "Faiz, enflasyonun Granger nedeni değildir" hipotezi, faizin bütün gecikme katsayılarının sıfır olmasıdır:

```math
H_0: \underbrace{a_{12}^{(1)} = a_{12}^{(2)} = \dots = a_{12}^{(p)}}_{\substack{\text{faizin enflasyon denklemindeki}\\\text{bütün gecikme katsayıları}}} = \overbrace{0}^{\substack{\text{faizin geçmişi}\\\text{katkı yapmaz}}}
```

**Ne anlatıyor?** Sıfır hipotezi, faizin geçmişinin enflasyonu açıklamaya hiçbir katkı yapmadığını söyler. Bu hipotez doğruysa faizin gecikmeleri denklemden düşer ve geriye **kısıtlı model** (*restricted model*) kalır; tüm terimleri içeren denklem **kısıtsız modeldir** (*unrestricted model*).

<details><summary>Matematiğini merak edenler için: enflasyon denkleminin açık yazımı</summary>

**Tanım:** İki değişkenli VAR(p) modelinde enflasyon ($y_1$) denklemi

```math
\underbrace{y_{1,t}}_{\text{bugünkü enflasyon}} = c_1 + \underbrace{\sum_{i=1}^{p} a_{11}^{(i)} y_{1,t-i}}_{\substack{\text{enflasyonun kendi}\\p\text{ gecikmesi}}} + \overbrace{\sum_{i=1}^{p} a_{12}^{(i)} y_{2,t-i}}^{\substack{\text{faizin }p\text{ gecikmesi}\\\text{(kısıtlı modelde yok)}}} + u_{1,t}
```

olsun. $\sum$ işareti "toplam" demektir: altındaki $i = 1$'den üstündeki $p$'ye kadar her $i$ için terimi yazıp toplarız. Örneğin $p = 2$ için ikinci toplam açık hâliyle $a_{12}^{(1)} y_{2,t-1} + a_{12}^{(2)} y_{2,t-2}$'dir: faizin bir ve iki önceki dönemdeki değerleri, her biri kendi katsayısıyla.

Simgeler: $`\sum`$ *(büyük sigma = toplam)*: altındaki başlangıçtan üstündeki sona kadar terimlerin toplamı; 18.1.1'deki $`\Sigma_u`$ ile aynı harftir ama orada bir matrisin adıdır · $`a_{12}^{(i)}`$: $`A_i`$ matrisinin (1,2) elemanı, yani faizin $`i`$. gecikmesinin enflasyon denklemindeki katsayısı. Üstteki parantezli $`(i)`$ **üs değildir**, yalnızca gecikme numarasıdır ($`a^{(2)}`$ "a kare" değil, "2. gecikmenin a'sı" diye okunur)

</details>

Bu $p$ kısıt birlikte bir **F-testi** (ya da onun büyük örneklem karşılığı olan Wald testi; ayrıntısı kapsam dışı) ile sınanır. Testin mantığı iki modeli karşılaştırmaktır: faizin gecikmelerini **içeren** enflasyon denklemi ile bu gecikmeler **çıkarılmış** denklem. Faizin gecikmeleri çıkarılınca hatalar belirgin biçimde büyüyorsa faiz ek bilgi taşıyordur; F istatistiği büyük, p-değeri küçük çıkar. p-değeri 0.05'ten küçükse $H_0$ reddedilir: faizin geçmişi enflasyonu öngörmeye yardımcıdır.

**Sayısal örnek (Bölüm 18.9'daki veri, VAR(2)):** Enflasyon denkleminin hata kareleri toplamı tüm değişkenlerle 722.2'dir.

*   Faizin iki gecikmesi çıkarılınca bu toplam yalnızca 724.6'ya çıkar (%0.3 artış). Faiz neredeyse hiç ek bilgi taşımaz: F = 0.19, p = 0.83. Faizin hiçbir katkısı olmasa bile bu kadarlık ya da daha büyük bir iyileşmeyi tesadüfen görme olasılığı %83'tür; $H_0$ reddedilemez.
*   Döviz kurunun iki gecikmesi çıkarılınca toplam 1158.3'e çıkar (%60 artış). F = 33.5, p < 0.001: döviz kuru enflasyonun Granger nedenidir.

Yorumlarken dikkat edilecekler:

*   Granger nedenselliği **yönlüdür**; iki yön ayrı ayrı test edilir. Çift yönlü nedensellik (enflasyon faizi, faiz de enflasyonu öngörüyor) mümkündür ve tam da VAR'ın varlık sebebidir.
*   Her iki seri de üçüncü, modelde yer almayan bir değişkenden etkileniyorsa, aralarında gerçek bir neden-sonuç ilişkisi olmadan Granger nedenselliği çıkabilir.
*   Test, durağan seriler ve doğru seçilmiş gecikme sayısı varsayımına dayanır. Bölüm 18.9'da göreceğimiz gibi, düzey serilerle anlamlı çıkan bir sonuç farkı alınmış serilerde kaybolabilir.

> **Uygulama 18.6 · Granger testini ters yönde ve kur için deneyin** (Python, ~4 dk)
>
> Granger nedenselliği yönlüdür. 18.9'daki VAR(2) modelinde dört yönü birlikte sınayalım (depo kök dizininden).
>
> ```python
> import pandas as pd
> from statsmodels.tsa.api import VAR
>
> df = pd.read_csv("data/macro.csv", parse_dates=["date"], index_col="date")
> df_var = df[["inflation", "interest", "exchange"]].asfreq("MS")
> results = VAR(df_var).fit(2)                          # 18.9'daki VAR(2)
>
> ciftler = [("interest", "inflation"), ("inflation", "interest"),   # (etkileyen, etkilenen)
>            ("inflation", "exchange"), ("interest", "exchange")]
> for neden, sonuc in ciftler:
>     gc = results.test_causality(caused=sonuc, causing=[neden], kind="f")
>     print(neden, "->", sonuc, "  p =", round(gc.pvalue, 4))
> ```
>
> `test_causality()` 18.9'da açıklanıyor: `caused` etkilenen, `causing` etkileyen değişkendir; `.pvalue` testin p-değeridir.
>
> **Ne göreceksiniz:**
>
> ```text
> interest -> inflation   p = 0.8311
> inflation -> interest   p = 0.026
> inflation -> exchange   p = 0.4861
> interest -> exchange   p = 0.1276
> ```
>
> Faiz enflasyonu öngörmez (p = 0.83, 18.6'daki örnekle aynı), ama **ters yön** anlamlıdır: Enflasyonun geçmişi faizi öngörmeye yardım eder (p = 0.03). Kurun kendisi ise ne enflasyon ne faiz tarafından öngörülür (p = 0.49 ve 0.13). Yani bu veride bilgi kurdan enflasyon ve faize doğru akar, tersine akmaz.
>
> **Şimdi siz:** Serilerin birinci farkını alıp aynı testleri yapın: `df_var` satırının sonuna `.diff().dropna()` ekleyin ve `fit(2)` yerine `fit(1)` yazın (farkı alınmış seriler için BIC 1 gecikme önerir). Hangi sonuç değişti?
>
> <details><summary>Cevap</summary>
>
> ```text
> interest -> inflation   p = 0.4615
> inflation -> interest   p = 0.346
> inflation -> exchange   p = 0.1777
> interest -> exchange   p = 0.5925
> ```
>
> "Enflasyon → faiz" ilişkisi anlamlılığını yitirir (p = 0.03 → 0.35). 18.6'daki uyarının (ve 18.9'daki alıştırmanın) örneğidir: Düzey serilerde görülen bu sonuç kısmen iki serinin ortak trendinden kaynaklanıyordu.
>
> </details>

---

### 18.7. Etki-Tepki Fonksiyonu (Impulse Response Function, IRF)

**Açıklama:** VAR katsayıları tek tek yorumlanması zor sayılardır: 3 değişkenli bir VAR(2)'de 18 gecikme katsayısı (sabitlerle 21) vardır ve bir değişkenin etkisi birden çok gecikme ve dolaylı kanal üzerinden yayılır. Etki-tepki fonksiyonu bu karmaşayı tek bir soruya indirger:

> "Bugün faiz oranına bir birimlik (ya da bir standart sapmalık) şok gelse, sonraki dönemlerde enflasyon ve diğer değişkenler nasıl tepki verir?"

Bu, durgun suya atılan taşın yarattığı dalgaları izlemeye benzer: şok (taş) sistemdeki diğer değişkenleri (dalgalar) nasıl etkiler ve bu etki zamanla nasıl söner?

![Etki-tepki fonksiyonu kavramsal grafiği](../images/ch18_impulse_response.svg)

*Şekil 18.3 — Faize verilen tek seferlik şoka enflasyonun tepkisi (kavramsal). Solda stabil bir VAR: tepki birkaç dönem sonra en güçlü hâline ulaşır ve sonra sıfıra döner. Sağda stabil olmayan bir VAR: tepki giderek büyür.*

**Elle bir etki-tepki hesabı:** Örnek matrisimizle ($A_1$ satırları (0.5, 0.2) ve (0.1, 0.4)) başlayalım. Sistem dengede dururken $h = 0$ anında faize 1 birimlik bir şok gelsin, sonra başka şok gelmesin. Şok vektörü $[0, 1]$'dir (enflasyon 0, faiz 1; bundan sonra vektörleri kısalık için köşeli parantez içinde [enflasyon, faiz] sırasıyla yan yana yazıyoruz). Her dönem bir önceki dönemin tepkisi $A_1$ ile çarpılır:

*   $h = 1$: $A_1 \cdot [0, 1] = [0.5 \cdot 0 + 0.2 \cdot 1,\thickspace  0.1 \cdot 0 + 0.4 \cdot 1] = [0.2, 0.4]$
*   $h = 2$: $A_1 \cdot [0.2, 0.4] = [0.10 + 0.08,\thickspace  0.02 + 0.16] = [0.18, 0.18]$
*   $h = 3$: $A_1 \cdot [0.18, 0.18] = [0.09 + 0.036,\thickspace  0.018 + 0.072] = [0.126, 0.090]$
*   $h = 4$: $A_1 \cdot [0.126, 0.090] \approx [0.081, 0.049]$
*   $h = 5$: $A_1 \cdot [0.081, 0.049] \approx [0.050, 0.028]$

Faiz kendi şokundan sonra hızla düşer (1 → 0.4 → 0.18 → ...). Enflasyon ise $h = 0$'da hiç etkilenmez, çünkü faiz enflasyonu ancak bir dönem gecikmeyle etkiler. Sonra 0.2'ye çıkar ve yavaşça söner. Bu "önce yüksel, sonra sön" biçimi, çapraz etkilerin tipik izidir. Uzun vadede tepkiler her adımda kabaca %60'ına iner (0.081 / 0.126 ≈ 0.64, 0.050 / 0.081 ≈ 0.62): bu, en büyük öz değer olan 0.6'dır. Stabilite koşulu ile etki-tepki arasındaki bağ budur.

![Elle hesaplanan etki-tepki fonksiyonu](../images/ch18_irf_elle.svg)

*Şekil 18.4 — Örnek $`A_1`$ matrisiyle faize verilen 1 birimlik şokun yayılması. Kırmızı: faizin kendi tepkisi; mavi: enflasyonun tepkisi. Sağdaki kutu ilk dört adımın matris × vektör hesabını gösterir.*

**Genel kural:** VAR(1)'de bir şokun $h$ dönem sonraki etkisi, şok vektörünün $A_1$ ile $h$ kez çarpılmasıdır: Tepki matrisi $\Phi_h = A_1^h$'dir (Uygulama 18.7). Bu matrisin $(j, m)$ elemanı, $m$. değişkene gelen bir birimlik şokun $h$ dönem sonra $j$. değişkende yarattığı değişimdir. Stabilite koşulu (18.5), bu matris kuvvetlerinin sıfıra gitmesini, yani tepkilerin sönmesini garanti eder.

<details><summary>Matematiğini merak edenler için: hareketli ortalama gösterimi ve sürecin ortalaması</summary>

**Tanım:** Elle yaptığımız hesabın genel hâli şudur. VAR(1)'i geriye doğru açalım: $\mathbf{y}_ t = A_1 \mathbf{y}_ {t-1} + \mathbf{u}_ t$ eşitliğinde $\mathbf{y}_ {t-1}$ yerine $A_1 \mathbf{y}_ {t-2} + \mathbf{u}_ {t-1}$ yazarsak $\mathbf{y}_ t = \mathbf{u}_ t + A_1 \mathbf{u}_ {t-1} + A_1^2 \mathbf{y}_ {t-2}$ olur; bunu sürdürdükçe bugünkü değer geçmiş şokların ağırlıklı toplamına dönüşür: bugünkü şok 1 ile, geçen dönemin şoku $A_1$ ile, iki dönem öncekinin şoku $A_1^2$ ile çarpılır ve böyle gider. Stabil bir VAR(p) için genel yazım (hareketli ortalama, MA(∞) gösterimi):

```math
\mathbf{y}_t = \underbrace{\boldsymbol{\mu}}_{\text{ortalama}} + \sum_{i=0}^{\infty} \underbrace{\Phi_i}_{\substack{i\text{ dönem sonraki}\\\text{tepki matrisi}}} \overbrace{\mathbf{u}_{t-i}}^{\substack{i\text{ dönem}\\\text{önceki şok}}}, \qquad \Phi_0 = I, \quad \underbrace{\Phi_i = \sum_{j=1}^{\min(i,p)} \Phi_{i-j} A_j}_{\substack{\text{tepkiler, önceki tepkilerden}\\\text{adım adım hesaplanır}}}
```

**Ne anlatıyor?** Stabil bir VAR modelinde bugünkü değer, ortalama ile bugünkü ve geçmiş bütün şokların tepki matrisleriyle ağırlıklandırılmış toplamıdır. Tepki matrisleri birim matristen başlar ve her biri, önceki tepkilerin katsayı matrisleriyle çarpılmasıyla adım adım hesaplanır.

$\Phi_h$ matrisinin $(j, m)$ elemanı, $m$. değişkene $t$ anında gelen bir birimlik şokun $h$ dönem sonra $j$. değişkende yarattığı değişimdir. Bu değerlerin $h = 0, 1, 2, \dots$ için çizilmesi etki-tepki fonksiyonudur. VAR(1) için formül çok sadedir: $\Phi_h = A_1^h$. Örneğin $A_1^2$'nin satırları (0.27, 0.18) ve (0.09, 0.18)'dir; 2. sütunu [0.18, 0.18], yukarıda $h = 2$ için bulduğumuz tepkinin aynısıdır. Stabilite koşulu (Bölüm 18.5) tam olarak bu matris kuvvetlerinin sıfıra gitmesini, yani tepkilerin sönmesini garanti eder.

Simgeler: $`\boldsymbol{\mu}`$ *(kalın mü)*: sürecin ortalama vektörü · $`\infty`$ *(sonsuz)*: toplamın sonsuza kadar sürdüğü, ama terimlerin giderek küçüldüğü · $`\Phi_i`$ *(büyük fi)*: $`i`$. dönem tepki (MA katsayı) matrisi; küçük $`\phi`$ ile aynı harfin büyük yazılışıdır (Bölüm 7.3'te büyük $`\Phi`$ mevsimsel AR katsayısıydı; burada anlamı farklıdır) · $`\min(i,p)`$: iki değerden küçüğü · $`A_1^h`$: $`A_1`$'in kendisiyle $`h`$ kez çarpımı

**Ortalama vektörü:** Stabil bir VAR(p) sürecinin uzun dönem ortalaması kapalı biçimde hesaplanabilir: $\boldsymbol{\mu} = (I - A_1 - \dots - A_p)^{-1}\mathbf{c}$. 18.1'deki örnekte $\mathbf{c} = (1,\ 0.5)$ ve $I - A_1$ matrisinin satırları $(0.5,\ -0.2)$ ile $(-0.1,\ 0.6)$'dır; determinantı $0.5 \cdot 0.6 - 0.2 \cdot 0.1 = 0.28$'dir. Ters matrisle çarpım $(0.7,\ 0.35) / 0.28 = (2.5,\ 1.25)$ verir. Sağlama: $1 + 0.5 \cdot 2.5 + 0.2 \cdot 1.25 = 2.5$ ve $0.5 + 0.1 \cdot 2.5 + 0.4 \cdot 1.25 = 1.25$; bu iki değer denklemlere konunca kendilerini verir. Tahmini (şokları 0 alarak) ay ay ileri yürütürsek, $A_1^h$ sıfıra gittiği için (Uygulama 18.5'teki matris kuvvetleri) başlangıç noktasının etkisi söner ve tahminler hangi değerden başlarsa başlasın 2.5 ile 1.25'e yerleşir.

</details>

**Ortogonal (Cholesky) şoklar:** Gerçek verilerde şoklar çoğu zaman birlikte gelir: $\Sigma_u$ köşegen değilse, yani aynı dönemdeki şoklar birbiriyle ilişkiliyse, "yalnızca faize şok verip diğerlerini sabit tutmak" gerçekçi değildir. Bu yüzden genellikle **Cholesky ayrıştırması** ile ilişkisiz (ortogonal) şoklar elde edilir. Sade bir dille: değişkenler bir sıraya dizilir ve listede önce gelen değişkenin şokunun, sonrakileri **aynı dönemde** etkilemesine izin verilir, tersine izin verilmez. Bu yöntemde **değişkenlerin sırası sonucu etkiler**. Bölüm 19.6'daki Gretl çıktısında enflasyon listede ilk sırada olduğu için, faiz şokuna enflasyonun ilk dönemdeki tepkisi tam olarak 0'dır. Sıralama ekonomik mantığa göre (ör. yavaş tepki verenler önce) seçilmeli ve raporlanmalıdır. Cholesky şokları genellikle "bir standart sapmalık" büyüklükte verilir: yani o değişkende tipik olarak görülen büyüklükte bir sürpriz.

<details><summary>Matematiğini merak edenler için: Cholesky ayrıştırmasını elle hesaplayalım</summary>

Matris diliyle: Şokların kovaryans matrisi $\Sigma_u = P P^\top$ biçiminde ayrıştırılır ($P$ köşegenin üstü sıfır olan alt üçgen matristir, $P^\top$ onun devriğidir) ve ortogonal şoklara göre tepkiler $\Theta_i = \Phi_i P$ ile hesaplanır.

**Elle bir Cholesky örneği:** 18.4'teki kovaryans matrisini enflasyon ve faiz şokları için kullanalım: enflasyon şokunun varyansı 4, faiz şokunun varyansı 9, kovaryansları 1. Sıra [enflasyon, faiz] ise $P$'nin elemanları adım adım bulunur: $p_{11} = \sqrt{4} = 2$, $p_{21} = 1 / 2 = 0.5$, $p_{22} = \sqrt{9 - 0.5^2} = \sqrt{8.75} \approx 2.958$; $p_{12} = 0$'dır. Sağlama: $P P^\top$'nin elemanları $2^2 = 4$, $2 \cdot 0.5 = 1$ ve $0.5^2 + 8.75 = 9$'dur. $\Theta_0 = \Phi_0 P = P$ olduğundan $P$'nin sütunları şokların **aynı dönemdeki** etkisidir: bir standart sapmalık enflasyon şoku enflasyonu 2, faizi 0.5 artırır; faiz şoku ise enflasyonu aynı dönemde hiç etkilemez (0), faizi 2.958 artırır. Sırayı [faiz, enflasyon] yaparsak hesap $p_{11} = \sqrt{9} = 3$, $p_{21} = 1/3 \approx 0.333$, $p_{22} = \sqrt{4 - 1/9} \approx 1.972$ verir: bu kez faiz şoku enflasyonu aynı dönemde 0.333 artırır, enflasyon şoku ise faizi aynı dönemde etkilemez. Veri aynıdır; değişen yalnızca iki şokun ortak kısmının hangisine yazıldığıdır.

</details>

**Günlük hayattan bir örnek:** Aynı ay hem kur hem faiz beklenmedik biçimde yükseldiyse veri "hangisi diğerini tetikledi?" sorusunu cevaplayamaz. Cholesky bu soruyu "haberi ilk kim duydu?" sorusuna çevirir ve cevabı bize bırakır: Listede önce gelen değişken haberi ilk alan sayılır ve aynı ay sonrakilere iletebilir; sonrakilerin haberi ona ancak bir ay sonra ulaşır. Sırayı değiştirirsek aynı veriden farklı bir hikâye çıkar. Benzetmenin sınırı: sıralama yalnızca aynı dönemdeki etkiler için yapılan bir varsayımdır ve gerçek nedenselliği kanıtlamaz.

**IRF grafiklerinin yorumlanması**

*   Yatay eksen: şoktan sonra geçen dönem sayısı ($h$).
*   Dikey eksen: tepkinin büyüklüğü (değişkenin kendi biriminde).
*   Çizgi sıfırın üstündeyse pozitif, altındaysa negatif tepki vardır.
*   Grafikteki **güven bandı** (genellikle %95), kestirilen tepkinin belirsizliğini gösterir. Bant sıfırı içeriyorsa o dönemdeki tepki istatistiksel olarak sıfırdan ayırt edilemez. Bandı statsmodels'ın `irf.plot()` fonksiyonu varsayılan olarak asimptotik formüllerle, R'daki `irf()` ve Gretl'in menüsü ise bootstrap (veriden yeniden örnekleme) ile hesaplar; Gretl betiğindeki `--impulse-responses` tablosunda bant yoktur.
*   Stabil bir modelde tüm tepkiler zamanla sıfıra yaklaşmalıdır.

**Günlük hayattan bir örnek:** Durgun bir göle atılan taş düşünülsün. Taşın düştüğü yerde dalgalar oluşur, halkalar genişledikçe küçülür ve göl bir süre sonra yeniden durulur. IRF de bir değişkene verilen tek seferlik şokun öteki değişkenlere dönem dönem nasıl yayıldığını ve nasıl söndüğünü gösterir; güven bandı, dalgaların yüksekliğine ilişkin belirsizliği yansıtır. Halkalar sönmek yerine büyüyorsa model stabil değildir (Bölüm 18.5). Benzetmenin sınırı: Göldeki dalga taşın düştüğü anda en yüksektir; IRF'de ise tepki şoktan birkaç dönem sonra en güçlü hâline ulaşabilir (Şekil 18.3).

> **Uygulama 18.7 · Etki-tepkiyi matris kuvvetleriyle hesaplayın** (Python, ~4 dk)
>
> 18.7'de elle bulduğumuz tepkileri (0.2, 0.18, 0.126, 0.081, ...) $\Phi_h = A_1^h$ formülüyle tek satırda üretelim.
>
> ```python
> import numpy as np
>
> A1 = np.array([[0.5, 0.2],
>                [0.1, 0.4]])
> # Φ_h = A1^h; [0, 1] elemanı: faize gelen 1 birimlik şoka enflasyonun h dönem sonraki tepkisi
> enf = np.array([np.linalg.matrix_power(A1, h)[0, 1] for h in range(9)])
> print(np.round(enf, 4))
> print(np.round(enf[2:] / enf[1:-1], 3))      # ardışık iki tepkinin oranı
> print(np.round(np.linalg.eigvals(A1), 3))
> ```
>
> `[... for h in range(9)]` h = 0, 1, ..., 8 için köşeli parantezdeki hesabı yapıp sonuçları bir listede toplar. `[0, 1]` matrisin 1. satır 2. sütun elemanıdır (Python 0'dan sayar). `enf[2:] / enf[1:-1]` her tepkiyi bir öncekine böler.
>
> **Ne göreceksiniz:**
>
> ```text
> [0.     0.2    0.18   0.126  0.081  0.0502 0.0306 0.0185 0.0112]
> [0.9   0.7   0.643 0.62  0.61  0.605 0.602]
> [0.6 0.3]
> ```
>
> İlk satır 18.7'deki elle hesabın devamıdır. Ardışık oranlar 0.9'dan başlayıp **0.6**'ya yaklaşır; bu en büyük öz değerdir. Uzun vadede şokun her dönem kaçta kaçının kaldığını en büyük öz değer belirler.
>
> **Şimdi siz:** Enflasyonun kendi gecikme katsayısını $a_{11} = 0.5$'ten 0.8'e çıkarın (`[0.5, 0.2]` yerine `[0.8, 0.2]`). Tepki ne zaman en yüksek olur ve oranlar hangi sayıya yaklaşır?
>
> <details><summary>Cevap</summary>
>
> Tepkiler `0, 0.2, 0.24, 0.228, 0.2016, 0.1735, ...` olur: En yüksek değer h = 2'de (0.24) gelir ve çok daha yavaş söner. Oranlar 0.846'ya yaklaşır; yeni en büyük öz değer 0.845'tir. Enflasyon kendi geçmişine daha çok bağlı olduğunda (daha "inatçı" olduğunda) faiz şokunun etkisi daha uzun sürer.
>
> </details>

---

### 18.8. Tahmin Hatası Varyans Ayrıştırması (FEVD)

**Açıklama:** IRF "şok gelince ne olur?" sorusunu yanıtlarken, FEVD (*Forecast Error Variance Decomposition*) şu soruyu yanıtlar: "Bir değişkenin $h$ dönem sonrası için yaptığımız tahmindeki belirsizliğin (hata varyansının) ne kadarı **kendi şoklarından**, ne kadarı **diğer değişkenlerin şoklarından** kaynaklanıyor?" Bugün yaptığımız 3 ay sonrasına ait enflasyon tahmini, aradaki aylarda gelecek şoklar yüzünden tutmayacaktır. FEVD bu hatayı bir pasta gibi dilimlere ayırır ve her dilimin hangi değişkenin şoklarından geldiğini söyler.

**Hesabın özü:** Bir şokun payı, o şokun ilk $h$ dönemdeki tepkilerinin **kareleri toplamının**, bütün şokların tepkilerinin kareleri toplamına oranıdır. Kare alınır, çünkü belirsizlik şokun yönüne değil büyüklüğüne bağlıdır.

<details><summary>Matematiğini merak edenler için: FEVD formülü</summary>

**Tanım:** Ortogonal tepki matrislerinin elemanları $\theta_{jm,i}$ olmak üzere, $j$. değişkenin $h$ adımlı tahmin hatası varyansında $m$. değişkenin şokunun payı:

```math
\underbrace{\omega_{jm}(h)}_{\substack{m\text{. şokun }j\text{. değişkenin}\\\text{hata varyansındaki payı}}} = \frac{\overbrace{\sum_{i=0}^{h-1} \theta_{jm,i}^2}^{\substack{\text{yalnızca }m\text{. şokun}\\\text{katkısı}}}}{\underbrace{\sum_{i=0}^{h-1} \sum_{l=1}^{k} \theta_{jl,i}^2}_{\text{tüm şokların katkısı}}}
```

**Ne anlatıyor?** $j$. değişkenin $h$ adımlı tahmin hatası varyansındaki $m$. şokun payı, bu şokun ilk $h$ adımdaki tepkilerinin kareleri toplamının, bütün şokların tepkilerinin kareleri toplamına oranıdır. Böylece her değişkenin tahmin belirsizliği, şokların kaynağına göre dilimlere ayrılır.

Payda tüm şokların katkılarının toplamı, pay ise yalnızca $m$. şokun katkısıdır. Tepkilerin karesi alınır, çünkü varyans (belirsizlik) şokun yönüne değil büyüklüğüne bağlıdır.

Simgeler: $`\theta_{jm,i}`$ *(teta)*: $`\Theta_i`$ matrisinin $`(j,m)`$ elemanı, yani $`m`$. şokun $`i`$ dönem sonra $`j`$. değişkende yarattığı tepki · $`\theta^2`$: tepkinin karesi · $`\omega_{jm}(h)`$ *(omega)*: $`h`$ ufkunda $`m`$. şokun $`j`$. değişkenin hata varyansındaki payı · iç içe iki $`\sum`$: önce tüm şoklar ($`l`$), sonra tüm dönemler ($`i`$) üzerinden toplam

</details>

**Elle bir örnek:** Örnek $A_1$ matrisimizde şokların ilişkisiz ve büyüklüklerinin 1 olduğunu varsayalım (bu durumda $\Theta_i = \Phi_i = A_1^i$). Enflasyonun 2 adımlı tahmin hatası, önümüzdeki iki dönemin şoklarından gelir. Enflasyonun tepkileri $\Phi_0 = I$'nın 1. satırında (1, 0) ve $\Phi_1 = A_1$'in 1. satırında (0.5, 0.2)'dir. Karelerini toplayalım:

*   Enflasyonun kendi şoku: $1^2 + 0.5^2 = 1.25$
*   Faiz şoku: $0^2 + 0.2^2 = 0.04$
*   Toplam: $1.29$ → kendi payı $1.25 / 1.29 \approx 0.969$ (%96.9), faizin payı $0.04 / 1.29 \approx 0.031$ (%3.1)

3 adımda $A_1^2$'nin 1. satırı (0.27, 0.18) da eklenir: kendi $1.25 + 0.0729 = 1.3229$, faiz $0.04 + 0.0324 = 0.0724$; faizin payı %5.2'ye çıkar. Ufuk uzadıkça diğer değişkenin payı artar.

Her değişken ve her ufuk için paylar 0 ile 1 arasındadır ve toplamları 1'dir (%100). Bölüm 18.9'daki gerçek veride enflasyonun 12 ay sonrası tahmin hatasının yaklaşık %44'ü kendi şoklarından, %55'i döviz kuru şoklarından, %1'den azı faiz şoklarından kaynaklanmaktadır. Bu paylar seçilen sıralama ve düzey VAR belirtimi altında elde edilmiştir. Artıklarda otokorelasyon kaldığı için örneği model teşhisi olarak okuyun. Politika yorumu için yeterli dinamik uyum ve yapısal tanımlama gerekir.

Tipik örüntü şudur: kısa ufuklarda değişken ağırlıklı olarak kendi şoklarıyla açıklanır; ufuk uzadıkça diğer değişkenlerin payı artar ve sonunda paylar sabitlenir (uzun dönem etkisi). FEVD Cholesky şoklarını kullandığından, IRF'deki gibi değişken sıralamasına duyarlıdır.

> **Uygulama 18.8 · FEVD paylarını ufuk ufuk hesaplayın** (Python, ~4 dk)
>
> 18.8'deki elle örneği (2 adımda faizin payı %3.1, 3 adımda %5.2) bir döngüyle uzatalım. Şokların ilişkisiz ve büyüklüklerinin 1 olduğunu varsayıyoruz.
>
> ```python
> import numpy as np
>
> A1 = np.array([[0.5, 0.2],
>                [0.1, 0.4]])
> kendi, faiz = 0.0, 0.0
> for h in range(1, 11):                          # h adımlı tahmin hatası
>     satir = np.linalg.matrix_power(A1, h - 1)[0]   # Φ_(h-1)'in 1. satırı (enflasyon)
>     kendi += satir[0] ** 2                      # enflasyon şokunun katkısı (karesi)
>     faiz  += satir[1] ** 2                      # faiz şokunun katkısı (karesi)
>     if h in (1, 2, 3, 10):
>         print(h, "adım: faizin payı = %", round(100 * faiz / (kendi + faiz), 1))
> ```
>
> `kendi += x`, "kendi = kendi + x" demektir: Her turda yeni katkı birikimli toplama eklenir (formüldeki $\sum$).
>
> **Ne göreceksiniz:**
>
> ```text
> 1 adım: faizin payı = % 0.0
> 2 adım: faizin payı = % 3.1
> 3 adım: faizin payı = % 5.2
> 10 adım: faizin payı = % 6.8
> ```
>
> 1 adımda faizin payı 0'dır (faiz enflasyonu ancak bir dönem gecikmeyle etkiler). Pay ufukla birlikte artar ve %6.8 civarında sabitlenir: 18.8'deki "tipik örüntü".
>
> **Şimdi siz:** Faizin enflasyona etkisini güçlendirin: $a_{12} = 0.2$ yerine 0.6 yazın (`[0.5, 0.6]`). 10 adımda faizin payı kaç olur?
>
> <details><summary>Cevap</summary>
>
> 2 adımda %22.4, 3 adımda %32.6, 10 adımda %40.5. Çapraz katsayı büyüdükçe enflasyon belirsizliğinin daha büyük bir dilimi faiz şoklarından gelir. (Bu matrisin öz değerleri 0.7 ve 0.2'dir; model hâlâ stabildir.)
>
> </details>

---

### 18.9. Python ile VAR Uygulaması (statsmodels)

Bu uygulamada şimdiye kadar anlatılan adımların tamamını (veri hazırlığı, durağanlık, gecikme seçimi, stabilite, artık analizi, tahmin, IRF, FEVD, Granger) tek bir programda bir araya getiriyoruz. Örnek veri setinde (`data/macro.csv`, kendi verinizle değiştirebilirsiniz) Ocak 2015 – Aralık 2024 arasına ait 120 aylık gözlemden oluşan üç seri bulunur:

*   `inflation`: Enflasyon oranı (%)
*   `interest`: Faiz oranı (%)
*   `exchange`: Döviz kuru (USD/TRY)

Tam program yaklaşık 450 satır olduğu için ayrı bir dosyaya taşındı. Aşağıda yalnızca modeli kuran ve sonuçları üreten kilit satırlar yer alıyor; kod bölümlerinin numaraları (1–10), Bölüm 18.9.1'deki yorum tablosundaki numaralarla aynıdır.

```python
# VAR uygulamasının kilit satırları (tam kod: Codes/python/ch18_var.py)
import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller

# 1) Veri (dosyada veri_yolu("macro.csv") kullanılır: önce yerel data/ klasörüne, yoksa GitHub'a bakar)
df = pd.read_csv("data/macro.csv", parse_dates=["date"], index_col="date")
vars_selected = ["inflation", "interest", "exchange"]
df_var = df[vars_selected].dropna().asfreq("MS")   # MS: aylık, ay başı
# 2) Grafikler: yalnızca tam dosyada

for col in vars_selected:                          # 3) ADF: p < 0.05 ise durağan
    print(col, round(adfuller(df_var[col], autolag="AIC")[1], 3))

model = VAR(df_var)                                # 4) Gecikme seçimi ve kestirim
lag_order_results = model.select_order(maxlags=8)
print(lag_order_results.summary())
selected_lag = max(1, lag_order_results.selected_orders['bic'])  # bu veride BIC → 2
results = model.fit(selected_lag)
print(results.summary())

print(results.is_stable())                         # 5) Stabilite
print(np.round(np.abs(results.roots), 3))          #    tüm |kök| > 1 olmalı
print(np.round(1 / np.abs(results.roots), 3))      #    |öz değer| = 1/|kök| < 1

print(results.test_whiteness(nlags=12).pvalue)     # 6) Artıklarda otokorelasyon

forecast_values = results.forecast(y=df_var.values[-selected_lag:], steps=4)  # 7) Tahmin

irf = results.irf(12)                              # 8) IRF (12 dönem)
irf.plot(orth=False)
irf.plot(impulse="interest", response="inflation")

fevd = results.fevd(12)                            # 9) FEVD
fevd.summary()

gc = results.test_causality(caused="inflation", causing=["interest"], kind="f")  # 10) Granger
print(gc.summary())
```

Çıktının kilit kısımları (sabit, katsayı ve FEVD tabloları kısaltılmıştır):

```text
#> inflation 0.806
#> interest 0.108
#> exchange 0.999
#>  VAR Order Selection (* highlights the minimums)
#> =================================================
#>       AIC         BIC         FPE         HQIC
#> -------------------------------------------------
#> 0       13.78       13.85   9.615e+05       13.81
#> 1       2.784       3.075       16.18       2.902
#> 2       1.798      2.308*       6.040       2.005
#> 3       1.700       2.429       5.484      1.996*
#> 4       1.637       2.584       5.158       2.022
#> 5       1.586       2.751       4.913       2.059
#> 6       1.669       3.052       5.358       2.230
#> 7      1.427*       3.029      4.233*       2.077
#> 8       1.465       3.286       4.430       2.204
#> -------------------------------------------------
#> Results for equation inflation
#>                   coefficient       std. error           t-stat            prob
#> L1.inflation         1.445053         0.063360           22.807           0.000
#> L1.interest         -0.027366         0.144182           -0.190           0.849
#> L1.exchange          3.669249         0.457678            8.017           0.000
#> L2.inflation        -0.481444         0.066363           -7.255           0.000
#> L2.interest          0.046299         0.141006            0.328           0.743
#> L2.exchange         -3.718163         0.485632           -7.656           0.000
#> ...
#> True
#> [3.918 1.782 1.782 1.196 1.004 1.004]
#> [0.255 0.561 0.561 0.836 0.996 0.996]
#> 3.6168504901663537e-06
#> Granger causality F-test. H_0: interest does not Granger-cause inflation. Conclusion: fail to reject H_0 at 5% significance level.
#> Test statistic Critical value p-value         df
#>         0.1851          3.023   0.831 (2, np.int64(333))
```

Kısaca: Veri okunup aylık frekansa getirilir, her serinin ADF testi yapılır, gecikme BIC ile seçilip model kestirilir, ardından aynı `results` nesnesinin metotlarıyla stabilite, artık testi, tahmin, IRF, FEVD ve Granger testi sırayla üretilir.

<details><summary>Kodu satır satır okuyalım</summary>

Kütüphane satırları Bölüm 7.7'deki gibi okunur (`from statsmodels.tsa.api import VAR` yalnızca `VAR` sınıfını getirir). Ardından kilit satırlar şunları yapar:

*   `pd.read_csv(..., parse_dates=["date"], index_col="date")`: CSV dosyasını okur, `date` sütununu metin olarak değil tarih olarak yorumlar ve satır etiketi (indeks) yapar; böylece her satır bir aya karşılık gelir. `df[vars_selected]` köşeli parantez içine bir sütun adları listesi vererek yalnızca bu üç sütunu seçer, `.dropna()` eksik değer içeren satırları atar, `.asfreq("MS")` ise verinin aylık ve ay başı tarihli olduğunu açıkça belirtir (statsmodels aksi hâlde frekansı tahmin etmeye çalışıp uyarı verir).
*   `adfuller(seri, autolag="AIC")[1]`: ADF testinin p-değerini alır (`[1]`, 7.7.2'deki gibi); `autolag="AIC"` testin kaç gecikme kullanacağını AIC ile seçer.
*   `VAR(df_var)`: Modeli **tanımlar** ama henüz kestirmez; yalnızca hangi verinin kullanılacağını kaydeder.
*   `model.select_order(maxlags=8)`: VAR(0)'dan VAR(8)'e kadar tüm modelleri aynı ortak örnekle ($T = 112$) kurar ve her biri için AIC, BIC, FPE, HQIC değerlerini hesaplar. `.selected_orders` her kriterin önerdiği gecikmeyi tutan bir sözlüktür; `['bic']` BIC'nin önerisini alır. `max(1, ...)` kriterin 0 gecikme önermesi hâlinde en az 1 gecikme kullanmayı garanti eder.
*   `model.fit(selected_lag)`: Seçilen gecikmeyle her denklemi OLS ile kestirir ve sonuç nesnesini (`results`) döndürür; sonraki tüm analizler bu nesnenin metotlarıyla yapılır. `results.summary()` her katsayı için `coefficient` (katsayı), `std. error` (standart hata), `t-stat` (t = katsayı / standart hata, bkz. 7.6.5) ve `prob` (bu t değerinin p-değeri) sütunlarını yazar. Aynı işi tek satırda `model.fit(maxlags=8, ic="bic")` da yapar: `ic` (*information criterion*) argümanı, gecikmeyi verilen kritere göre seçip modeli o gecikmeyle kurar (bu veride yine VAR(2)).
*   `results.is_stable()`: Eşlik matrisinin tüm öz değerlerinin birim çemberin içinde olup olmadığını `True`/`False` olarak döndürür. `results.roots` karakteristik denklemin köklerini verir; `np.abs()` her kökün modülünü (büyüklüğünü) alır, `1 / ...` ise bunları öz değer modüllerine çevirir (Bölüm 18.5'teki $z = 1/\lambda$ ilişkisi). `np.round(..., 3)` yalnızca okunabilirlik için üç basamağa yuvarlar.
*   `results.test_whiteness(nlags=12)`: Artıklarda 12 gecikmeye kadar otokorelasyon olup olmadığını tüm denklemler için birlikte sınar (çok değişkenli *portmanteau* testi; statsmodels varsayılan olarak Box-Pierce tipi, yani küçük örneklem düzeltmesi yapılmamış istatistiği kullanır; $H_0$: otokorelasyon yok). `.pvalue` p-değerini verir.
*   `results.forecast(y=df_var.values[-selected_lag:], steps=4)`: Tahmini başlatmak için modele son $p$ gözlemi vermemiz gerekir; VAR(2) bir sonraki ayı hesaplamak için son iki ayı kullanır. `df_var.values` tabloyu sayı dizisine çevirir, `[-selected_lag:]` dizinin sondan `selected_lag` satırını (burada son 2 ayı) alır. `steps=4` dört ay ileriye tahmin üretir; sonuç 4 satır × 3 sütunluk bir dizidir.
*   `results.irf(12)`: 0'dan 12'ye kadar her ufuk için tepki matrislerini (18.7'deki $\Phi_h$ ve $\Theta_h$) hesaplar. `irf.plot(orth=False)` tüm şok-tepki çiftlerini bir birimlik şoklarla (ortogonal olmayan) çizer; `impulse=` şokun verildiği, `response=` tepkisi izlenen değişkeni seçer.
*   `results.fevd(12)`: 12 ufuklu varyans ayrıştırmasını hesaplar; `.summary()` her değişken için dönem dönem pay tablosunu ekrana yazar.
*   `results.test_causality(caused=..., causing=[...], kind="f")`: Granger testini yapar. `caused` etkilenen, `causing` etkileyen değişken(ler)dir; `kind="f"` F-testi kullanılacağını söyler. `.summary()` test istatistiğini, kritik değeri, p-değerini ve "reject / fail to reject" (reddet / reddedilemedi) kararını yazar. statsmodels bu testi tüm sistem üzerinden kurduğu için serbestlik derecesi (2, 333) çıkar (`np.int64(333)` yazımı yalnızca NumPy'ın sayıyı gösterme biçimidir); Gretl aynı testi tek denklem üzerinden F(2, 111) olarak yapar. p-değerleri neredeyse aynıdır (0.8311 ve 0.8313).

</details>

Çıktıyı okurken: Enflasyon denkleminde döviz kurunun iki katsayısı dikkat çekicidir: $3.67$ ve $-3.72$ neredeyse eşit büyüklükte ve zıt işaretlidir. $3.67 \cdot \text{kur}_ {t-1} - 3.72 \cdot \text{kur}_ {t-2} \approx 3.7 \cdot (\text{kur}_ {t-1} - \text{kur}_ {t-2})$ olduğu için, enflasyonu kurun **düzeyi** değil, geçen ayki **artışı** etkilemektedir. Faizin katsayıları ise küçüktür ve p-değerleri yüksektir (0.849, 0.743). Diğer çıktıların bu verideki sonuçları ve nasıl okunacakları 18.9.1'deki tabloda toplanmıştır.

Dosya bu satırlara ek olarak serilerin grafiklerini, her denklemin Durbin-Watson istatistiğini (artıklarda birinci derece otokorelasyonu ölçer; 2'ye yakınsa otokorelasyon yok, 0'a yakınsa pozitif, 4'e yakınsa negatif otokorelasyon var; VAR'da 2'ye doğru yanlıdır, bkz. 18.9.1), 4 aylık tahmin grafiğini ve dört yönlü Granger testlerini üretir.

**Neden BIC?** AIC'nin önerdiği VAR(7) her denklemde 22 parametre taşır ve stabil değildir (en büyük öz değer modülü ≈ 1.02). HQ'nun önerdiği VAR(3) da stabil değildir (en büyük öz değer modülü ≈ 1.019); bu düzey veride gecikmeyi artırmak artıklardaki otokorelasyonu gidermenin yolu değildir. BIC'nin VAR(2)'si hem sade hem stabildir. Önerilen model stabil değilse IRF, FEVD ve tahminler güvenilmez (kriterlerin neden ayrıştığı için bkz. 18.4).

**Not —** Önceki düzey VAR uygulaması model teşhisini göstermek için kullanılmıştır. Seriler I(1) olduğundan doğru kurulum eşbütünleşmeye bağlıdır: eşbütünleşme yoksa model farkı alınmış serilerle kurulur (aşağıdaki 2. alıştırma ve Uygulama 18.6), varsa VECM gerekir (18.3.3'teki Not; kısa bir uygulaması aşağıda). Bu veride Johansen testi bir eşbütünleşme ilişkisine işaret eder (Bölüm 19.6.2); farklarla kurulan model bu yüzden yalnızca kısa dönem ilişkilerini gösterir. En büyük öz değerin 1'e bu kadar yakın çıkması (0.996) tesadüf değildir: seriler durağan olmadığı için model neredeyse bir birim kök taşır. Bu durumda IRF'ler çok yavaş söner ve uzun ufuklu yorumlar dikkatle yapılmalıdır. Portmanteau testinin reddi (p ≈ 0.000004) de aynı soruna işaret eder. Kod eğitim amaçlı olarak düzey serilerle devam eder. Alıştırma olarak:

1. Kodun 4. adımında `'bic'` yerine `'aic'` yazıp VAR(7)'nin stabil çıkmadığını görün.
2. Serilerin birinci farkını alıp (`df_var = df_var.diff().dropna()`) modeli yeniden kurun. Farkı alınmış serilerde ADF p-değerleri 0.05'in altına iner, BIC 1 gecikme önerir ve en büyük öz değer modülü 0.996'dan yaklaşık 0.55'e düşer; model artık sınırda değil, rahatça stabildir. Granger sonuçlarındaki değişimi Uygulama 18.6'da gördünüz: "enflasyon → faiz" ilişkisi anlamlılığını yitirir; döviz kurunun enflasyona (p < 0.001) ve faize (p ≈ 0.007) etkisi ise sürer.

[Veri sözlüğü](../data/README.md) seri adlarını, birimleri ve veri kökeniyle ilgili açık noktaları listeler.

**Kısa uygulama: VECM ile uzun dönem dengesini modellemek.** Seriler I(1) ve eşbütünleşik olduğunda (18.3.3'teki Not; bu veride Johansen testi bir ilişki bulur, Bölüm 19.6.2) ne düzey VAR'ı ne de farklarla kurulan VAR tam doğrudur: ilkinde testlerin dağılımı standart değildir (18.6'daki uyarı), ikincisi uzun dönem dengesini ("tasmayı") atar. VECM, farklar için kurulan VAR'a geçen dönemin dengeden sapmasını ekler.

Her değişkenin bu ayki değişimi iki kaynaktan gelir: geçen ayki değişimler (farklarla kurulan VAR'ın yakaladığı kısım) ve geçen ay uzun dönem dengesinden ne kadar uzaklaşıldığı. Denge bozuldukça **ayarlanma katsayıları** değişkenleri dengeye geri çeker; köpek tasmayı gerdikçe adımlar sahibe doğru yön değiştirir.

<details><summary>Matematiğini merak edenler için: VECM denklemi</summary>

```math
\underbrace{\nabla \mathbf{y}_t}_{\substack{\text{bu ayki}\\\text{değişimler}}} = \mathbf{c} + \underbrace{\alpha}_{\substack{\text{ayarlanma}\\\text{hızları}}} \, \overbrace{\beta^\top \mathbf{y}_{t-1}}^{\substack{\text{geçen ay dengeden sapma}\\\text{(tasmanın gerginliği)}}} + \underbrace{\Gamma_1 \nabla \mathbf{y}_{t-1}}_{\substack{\text{kısa dönem}\\\text{dinamik}}} + \mathbf{u}_t
```

**Ne anlatıyor?** Her değişkenin bu ayki değişimi iki kaynaktan gelir: geçen ayki değişimlerin etkisi (farklarla kurulan VAR'ın yakaladığı kısım) ve geçen ay uzun dönem dengesinden ne kadar uzaklaşıldığı. Denge ilişkisi $\beta^\top \mathbf{y}_{t-1}$ sıfırdan saptıkça, $\alpha$ katsayıları değişkenleri dengeye geri çeker; köpek tasmayı gerdikçe adımlar sahibe doğru yön değiştirir.

Simgeler: $`\nabla \mathbf{y}_t = \mathbf{y}_t - \mathbf{y}_{t-1}`$: değişkenlerin birinci farkları · $`\beta`$ *(beta)*: eşbütünleşme vektörü, yani uzun dönem denge ilişkisinin katsayıları · $`\alpha`$ *(alfa)*: her değişkenin dengeden sapmaya tepki hızı · $`\Gamma_1`$ *(büyük gama 1)*: kısa dönem katsayı matrisi

</details>

Gretl'de aynı veriyle (**Model → Multivariate time series → VECM** ya da betikte; ilk sayı düzey VAR'ın gecikme sayısı, ikincisi eşbütünleşme ilişkisi sayısıdır):

```gretl
open "data/macro.csv"
setobs 12 2015:01 --time-series
vecm 2 1 inflation interest exchange    # VAR(2) düzeyinde, 1 eşbütünleşme ilişkisi
```

Çıktının kilit kısmı:

```text
beta (cointegrating vectors, standard errors in parentheses)
inflation       1.0000
               (0.0000)
interest       -2.6212
               (1.4928)
exchange        6.4396
               (2.0538)
alpha (adjustment vectors)
inflation    -0.018506
interest     0.0025171
exchange     0.0019403
Equation 1: d_inflation
  EC1             -0.0185058    0.00410353   -4.510    1.60e-05 ***
```

`EC1` (*error correction*, hata düzeltme terimi) $\text{enflasyon}_ {t-1} - 2.62 \cdot \text{faiz}_ {t-1} + 6.44 \cdot \text{kur}_ {t-1}$ ifadesinin (artı bir sabitin) değeridir. Enflasyon denklemindeki kestirimi −0.0185 ve çok anlamlıdır (p < 0.001): geçen ay bu ifade denge değerinin üstündeyse bu ay enflasyon düşer; enflasyondaki düzeltme, sapmanın her ay yaklaşık %1.9'unu kapatır. Faiz denkleminde aynı katsayı anlamsızdır (p = 0.35); dengeyi düzelten yük esas olarak enflasyonun üzerindedir. Model düzey verinin sınırlılıklarını (yapısal kırılmalar, kısa örneklem) taşıdığı için bu sayılar ders amaçlı okunmalıdır.

Python betiği, Johansen iz testiyle rank seçimini ve VECM artıklarına ilişkin Portmanteau testini de çalıştırır. Bu örnekte artık otokorelasyonu VECM'de de kalır. Belirtim seçiminde deterministik terimleri ve gecikme sayısını değiştirip testi tekrarlayın. Düzey VAR'da bir standart sapmalık ortogonal kur şokuna enflasyonun dönem içi tepkisi, kur son sırada olduğunda 0.00, kur ilk sıraya alındığında yaklaşık 0.13 puandır. Bu fark Cholesky tanımlamasından gelir. Betikte iki sıralamanın ilk dört tepkisi yan yana yazdırılır.

> **Kod dosyası:** [`Codes/python/ch18_var.py`](../Codes/python/ch18_var.py) · [Notebook](../Codes/notebooks/ch18_var.ipynb) · [![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/erkanozhan/AI_Based_Time_Series-Data_Analytics/blob/main/Codes/notebooks/ch18_var.ipynb)
>
> Bu bölümdeki kodların tamamı bu dosyada. Bilgisayarınızda çalıştırmak için depo kök dizininde `python Codes/python/ch18_var.py` komutunu kullanın ya da dosyayı VS Code'da açıp hücre hücre çalıştırın. Kurulum yapmadan denemek için Colab bağlantısını kullanabilirsiniz. statsmodels'ın yeni sürümleri ADF satırında bir `FutureWarning` (gelecek sürüm uyarısı) gösterebilir; sonuçları etkilemez.

#### 18.9.1. Çıktıların Yorumlanması

Kodun ürettiği her çıktı bölümünün bu veride (`data/macro.csv`, VAR(2)) verdiği sonuç ve neye bakılacağı şöyle özetlenebilir:

| Çıktı | Bu verideki sonuç | Neye bakılır? |
| --- | --- | --- |
| 3) ADF: test istatistiği, p-değeri | p = 0.81, 0.11, 0.999: bu belirtimde üç seri için de birim kök reddedilemedi. | Düzey ve fark sonuçlarını KPSS, grafik ve deterministik terim seçimiyle birlikte yorumlayın (Bölüm 18.3.3). |
| 4) Gecikme seçimi: AIC, BIC, FPE, HQIC tablosu | AIC ve FPE 7, BIC 2, HQIC 3 gecikme önerir. | Her sütunda en küçük değer yıldızla (`*`) işaretlenir. Kriterler farklı $`p`$ önerebilir (Bölüm 18.4). |
| 4) `results.summary()`: her denklem için katsayılar (`L1.` bir, `L2.` iki gecikme), p-değerleri (`prob`); en altta artıkların korelasyon matrisi | Enflasyon denkleminde kur katsayıları 3.67 ve −3.72, faiz katsayıları anlamsız; artıklar arası en yüksek korelasyon faiz-kur arasında 0.18. | Tek tek katsayılardan çok, çapraz katsayıların anlamlılığına ve artık korelasyonlarına bakılır. Artıklar arası yüksek korelasyon, IRF'de sıralamanın önemli olacağını gösterir. |
| 5) Stabilite: `True`/`False`, kök modülleri | `True`; en küçük kök modülü 1.004, yani en büyük öz değer modülü 0.996 (Şekil 18.2b). Model stabil, ama sınırda: şoklar çok yavaş söner. | `True` ve tüm kök modülleri $`\lvert z \rvert > 1`$ (öz değer modülleri < 1) olmalı. Değilse fark alma, gecikme sayısı ve aykırı değerler gözden geçirilir. 1'e çok yakın değerler yavaş sönen şoklara işaret eder. |
| 6) Durbin-Watson (her denklem için) | 2.05, 2.19, 1.83: ilk bakışta 2'ye yakın. Ancak gecikmeli bağımlı değişken içeren denklemlerde DW 2'ye doğru yanlıdır; aynı modelde çok değişkenli test 1. gecikmede de otokorelasyonu reddeder (Gretl'de Rao F, p = 0.0011; Bölüm 19.6.2). | VAR'da DW tek başına yeterli değildir; karar çok değişkenli otokorelasyon testiyle (portmanteau, Rao F) verilir. |
| 6) Portmanteau (12 gecikme): p-değeri | p < 0.001: artıklarda otokorelasyon kalmış; model eksik. | p > 0.05 istenir. Küçükse artıklarda otokorelasyon vardır: gecikme artırma ya da fark alma denenir. |
| 7) Tahmin (2025 Ocak–Nisan): tahmin tablosu ve grafiği | Enflasyon 42.4, 42.0, 42.6, 43.7; faiz 48.0 → 54.7; kur 35.5 → 37.8. Düzey VAR'ı geçmişteki ilişkileri mekanik olarak sürdürür: faiz tahmini, Aralık 2024'teki indirime (50'den 47.5'e) rağmen yükselir. | Tahminler son gözlemlerden makul biçimde devam etmeli; ufuk uzadıkça belirsizlik artar. Doğruluk ölçümü için Bölüm 8'deki eğitim-test ayrımı ve MAE/RMSE/MAPE kullanılabilir. |
| 8) IRF (bir birimlik şok): şok-tepki grafikleri | Kurda 1 TL'lik artış → enflasyon 1 ay sonra +3.7, 4. ayda +9.1 puan, 12. ayda hâlâ +5.9. (1 TL'lik şok, kur şokunun standart sapmasının (≈ 0.5) yaklaşık iki katıdır; Gretl'in bir standart sapmalık Cholesky şokuyla bulduğu en yüksek tepki (4.41, Bölüm 19.6.2) bu yüzden kabaca yarısıdır.) Faiz şokuna enflasyonun tepkisi negatif ama güven bandı her dönemde sıfırı içeriyor: kur etkisi güçlü ve kalıcı, faiz etkisi istatistiksel olarak belirsiz. | Tepkinin işareti, en güçlü olduğu dönem, güven bandının sıfırı içerip içermediği ve sönümlenme (Bölüm 18.7). |
| 9) FEVD (12. dönem): dönemlere göre pay tablosu | Enflasyonun tahmin hatası varyansının %44'ü kendi şoklarından, %55'i döviz kuru şoklarından, %1'den azı faiz şoklarından geliyor. | Her satırın toplamı 1'dir; ufuk uzadıkça diğer değişkenlerin payının nasıl değiştiğine bakılır (Bölüm 18.8). statsmodels satırları 0'dan numaralar: 11 numaralı satır 12. dönemdir. |
| 10) Granger: F istatistiği, p-değeri, "reject/fail to reject" | Faiz → enflasyon p = 0.83; döviz kuru → enflasyon p < 0.001; enflasyon → faiz p = 0.03; döviz kuru → faiz p < 0.001. Kurun geçmişi hem enflasyonu hem faizi öngörmeye yardım ediyor; faizin enflasyona katkısı anlamlı değil. | p < 0.05 (*reject*) ise "etkileyen" değişkenin geçmişi, "etkilenen" değişkeni öngörmeye yardımcıdır (Bölüm 18.6). |

**Not —** Koddaki IRF grafikleri `orth=False` ile bir birimlik (ortogonal olmayan) şoklara göre çizilir. Cholesky şoklarına göre tepki için `irf.plot(orth=True)` kullanılabilir; bu durumda sonuç `df_var` sütunlarının sırasına bağlıdır (Bölüm 18.7). `fevd()` her zaman Cholesky şoklarını kullanır.

> **Uygulama 18.9 · VAR naive'i yenebiliyor mu? Bölüm 8'i VAR'a uygulayın** (Python, ~5 dk)
>
> 18.9.1'deki tahmin satırında "doğruluk ölçümü için Bölüm 8'deki eğitim-test ayrımı" önerilmişti. 2024'ü test seti olarak ayırıp VAR(2)'yi naive yöntemle karşılaştıralım (depo kök dizininden).
>
> ```python
> import numpy as np
> import pandas as pd
> from statsmodels.tsa.api import VAR
>
> df = pd.read_csv("data/macro.csv", parse_dates=["date"], index_col="date")
> df_var = df[["inflation", "interest", "exchange"]].asfreq("MS")
> egitim, test = df_var[:-12], df_var[-12:]             # 2015-2023 eğitim, 2024 test
>
> results = VAR(egitim).fit(2)
> tahmin = results.forecast(y=egitim.values[-2:], steps=12)   # 2024'ün 12 ayı
> naive = np.tile(egitim.values[-1], (12, 1))                 # naive: Aralık 2023'ü 12 kez tekrarla
>
> mae_var   = np.mean(np.abs(test.values - tahmin), axis=0)   # axis=0: her sütun (değişken) ayrı
> mae_naive = np.mean(np.abs(test.values - naive), axis=0)
> print(pd.DataFrame({"VAR(2)": mae_var, "Naive": mae_naive}, index=df_var.columns).round(2))
> ```
>
> `np.tile(satir, (12, 1))` son satırı alt alta 12 kez koyarak 12 × 3'lük bir tablo yapar.
>
> **Ne göreceksiniz:**
>
> ```text
>            VAR(2)  Naive
> inflation   24.00   9.51
> interest    10.91   6.46
> exchange     2.88   3.50
> ```
>
> VAR yalnızca kurda naive'i yener; enflasyonda hatası naive'in yaklaşık 2.5 katıdır. 2024'te enflasyon Mayıs'taki 75.45'lik tepeden Aralık'ta 44.38'e düşmüştür; VAR ise 2023'e kadarki yükseliş ilişkilerini sürdürür ve Aralık 2024 için yaklaşık 104 tahmin eder. 18.9.1'deki tablonun tahmin satırında söylenen "düzey VAR'ı geçmişteki ilişkileri mekanik olarak sürdürür" uyarısının sayısal karşılığıdır.
>
> **Şimdi siz:** Test yılını 2023 yapın: `egitim, test = df_var[:-24], df_var[-24:-12]`. VAR bu kez hangi değişkenlerde naive'i yeniyor?
>
> <details><summary>Cevap</summary>
>
> ```text
>            VAR(2)  Naive
> inflation   11.30  10.91
> interest    17.96  12.00
> exchange     1.95   5.27
> ```
>
> VAR yine yalnızca kurda açıkça kazanır (1.95'e karşı 5.27); enflasyonda başa baş, faizde ise kötüdür. Tek bir test yılına bakarak karar vermemek, birkaç farklı kesim noktası denemek gerekir (8.1.1'deki Not).
>
> </details>

---

### 18.10. VAR'ın Kullanım Alanları ve Sınırlılıkları

VAR özellikle şu tip sorular için kullanışlıdır:

*   Para politikası şoklarının (faiz değişimleri) enflasyon, çıktı ve döviz kuru üzerindeki etkisi
*   Enerji fiyatı şoklarının üretim, tüketim ve fiyatlar üzerindeki etkisi
*   Finansal piyasalarda endeksler arası etkileşimler
*   Birbiriyle ilişkili çok sayıda göstergenin birlikte öngörülmesi

Sınırlılıkları da akılda tutulmalıdır:

*   **Parametre sayısı hızla artar** ($k + k^2 p$, kabaca $k^2 p$); değişken sayısı arttıkça kısa veriyle güvenilir kestirim zorlaşır. Bu yüzden VAR genellikle 2–6 değişkenle kurulur.
*   **Doğrusaldır;** doğrusal olmayan ilişkileri yakalamak için Bölüm 10'dan itibaren ele alınacak makine öğrenmesi ve derin öğrenme yöntemleri daha uygundur.
*   **Durağanlık ve stabilite varsayımlarına** dayanır; yapısal kırılmalar (kriz dönemleri) sonuçları bozabilir.
*   **Sonuçlar öngörü ilişkileridir;** Granger nedenselliği ve Cholesky sıralamasına dayalı IRF, gerçek nedensellik için ek teorik varsayımlar gerektirir.

Önemli olan, tek bir denklemle sınırlı kalmak yerine değişkenlerin birbirini nasıl **gecikmeli olarak** etkilediğini birlikte görebilmektir. VAR bu etkileşimi hem tahmin hem de yorum açısından anlaşılır bir iskelet üzerinde sunar. Aynı analizi kod yazmadan, menülerle yapmak isteyenler için Gretl'de VAR kurulumu Bölüm 19'da anlatılmaktadır.

---

### 18.11. Laboratuvar: Farkı Alınmış Serilerle Baştan Sona Bir VAR

18.9'daki düzey VAR'ı model teşhisini göstermek için kurduk. Ama 18.9'un sonundaki Not, serilerin I(1) olduğunu ve modelin bu yüzden sınırda kaldığını söylüyordu: En büyük öz değer modülü 0.996'ydı. Bu laboratuvarda aynı üç seriyi **aylık değişimler** üzerinden modelliyor ve bölümün kontrol listesini tek programda baştan sona yürütüyoruz. Her satır bölümün bir alt başlığına karşılık gelir.

> **Uygulama 18.11 · Yedi adımlık VAR raporu** (Python, ~6 dk)
>
> ```python
> import numpy as np
> import pandas as pd
> from statsmodels.tsa.api import VAR
> from statsmodels.tsa.stattools import adfuller
>
> df = pd.read_csv("data/macro.csv", parse_dates=["date"], index_col="date")
> veri = df[["inflation", "interest", "exchange"]].asfreq("MS")
> fark = veri.diff().dropna()                                   # aylık değişimler
>
> print("1) ADF p:", [round(adfuller(fark[c], autolag="AIC")[1], 3) for c in fark])
> p = VAR(fark).select_order(maxlags=8).selected_orders["bic"]
> r = VAR(fark).fit(p)
> print("2) BIC gecikmesi:", p)
> print("3) Stabil mi:", r.is_stable(), "  en büyük |öz değer|:", round(max(1 / np.abs(r.roots)), 3))
> print("4) Portmanteau p:", round(r.test_whiteness(nlags=12).pvalue, 5))
> for neden, sonuc in [("interest", "inflation"), ("exchange", "inflation"), ("exchange", "interest")]:
>     gc = r.test_causality(caused=sonuc, causing=[neden], kind="f")
>     print(f"5) {neden} -> {sonuc}  p = {gc.pvalue:.4f}")
> print("6) Kur şokuna enflasyonun tepkisi:", r.irf(6).irfs[:, 0, 2].round(2))
> print("7) Enflasyon belirsizliğinin payları (12 ay):", r.fevd(12).decomp[0, 11].round(2))
> ```
>
> İki yeni parça var:
>
> - `r.irf(6).irfs[:, 0, 2]`: `irfs` üç boyutlu bir tablodur ve sırasıyla dönem, etkilenen değişken, şok verilen değişken boyutlarından oluşur. `[:, 0, 2]` "bütün dönemlerde, 3. değişkene (kur) gelen 1 birimlik şokun 1. değişkende (enflasyon) yarattığı tepki" demektir. Bu, 18.7'deki $\Phi_h$ matrislerinin (1, 3) elemanlarıdır.
> - `r.fevd(12).decomp[0, 11]`: Enflasyonun 12. dönemdeki FEVD satırıdır (0'dan sayıldığı için 11). Paylar [enflasyon, faiz, kur] sırasıyladır.
>
> **Ne göreceksiniz** (statsmodels'ın yeni sürümleri ADF satırında bir `FutureWarning` gösterebilir):
>
> ```text
> 1) ADF p: [0.015, 0.015, 0.0]
> 2) BIC gecikmesi: 1
> 3) Stabil mi: True   en büyük |öz değer|: 0.554
> 4) Portmanteau p: 0.00014
> 5) interest -> inflation  p = 0.4615
> 5) exchange -> inflation  p = 0.0000
> 5) exchange -> interest  p = 0.0072
> 6) Kur şokuna enflasyonun tepkisi: [0.   3.05 3.01 2.03 1.08 0.44 0.11]
> 7) Enflasyon belirsizliğinin payları (12 ay): [0.61 0.   0.39]
> ```
>
> Raporu 18.9.1'deki düzey VAR tablosuyla karşılaştıralım:
>
> | Adım | Düzey VAR(2) (18.9) | Fark VAR(1) (bu laboratuvar) |
> | --- | --- | --- |
> | 1) ADF | p = 0.81, 0.11, 0.999: birim kök reddedilemez | p = 0.015, 0.015, < 0.001: üçü de durağan |
> | 3) En büyük öz değer modülü | 0.996: sınırda | 0.554: rahatça stabil |
> | 4) Portmanteau | p ≈ 0.000004 | p = 0.00014: iyileşir ama hâlâ reddedilir |
> | 5) Kur → enflasyon | p < 0.001 | p < 0.001: ilişki sürer |
> | 6) Kur şokuna enflasyon tepkisi | 12. ayda hâlâ +5.9 | 6. ayda +0.11: söner |
>
> 1. **Durağanlık ve stabilite düzelir.** Fark alınca ADF p-değerleri 0.05'in altına iner ve en büyük öz değer 0.996'dan 0.554'e düşer. Şoklar artık "neredeyse hiç sönmeyen" değil, birkaç ayda sönen etkiler bırakır (6. satır).
> 2. **Sağlam sonuç her iki belirtimde de kalır.** Kurun geçmişi enflasyonu ve faizi öngörmeye yardım eder; faizin geçmişi enflasyonu öngörmez. Bir sonuç iki makul belirtimde de görülüyorsa ona daha çok güvenebiliriz.
> 3. **Model hâlâ eksiktir.** Portmanteau testi artıklarda otokorelasyon kaldığını söyler. Fark modeli 18.9'daki Not'ta anlatılan uzun dönem dengesini ("tasma") taşımaz; bu veride VECM daha uygun bir aday olabilir. Raporda bu sınırlılık açıkça yazılmalıdır.
> 4. **Tepkiler farkların dilindedir.** 6. satır "kurun aylık değişimindeki 1 TL'lik bir sürpriz, enflasyonun aylık değişimini bir ay sonra yaklaşık 3 puan artırır" diye okunur. Düzey VAR'daki tepkilerle doğrudan karşılaştırılamaz.
>
> **Şimdi siz:** Fark modelinin tahmin başarısını Uygulama 18.9'daki düzeneğe koyun. 2024'ü test yılı yapın, değişimleri tahmin edip biriktirerek düzeye dönün:
>
> ```python
> egitim, test = veri[:-12], veri[-12:]                         # 2015-2023 eğitim, 2024 test
> fd = egitim.diff().dropna()
> d_tahmin = VAR(fd).fit(1).forecast(fd.values[-1:], steps=12)   # 2024'ün 12 aylık değişimi
> tahmin = egitim.values[-1] + d_tahmin.cumsum(axis=0)            # değişimleri biriktirip düzeye dön
> print(np.abs(test.values - tahmin).mean(axis=0).round(2))
> ```
>
> `cumsum(axis=0)` değişimleri ay ay biriktirir; Aralık 2023'ün değerine eklenince her ayın düzey tahmini bulunur. Bu, fark operatörünün tersidir (Bölüm 2.1). Sonucu Uygulama 18.9'daki düzey VAR(2) ve naive satırlarıyla karşılaştırın.
>
> <details><summary>Cevap</summary>
>
> `[12.33  2.58  1.8 ]` (enflasyon, faiz, kur). Uygulama 18.9'un tablosuyla yan yana:
>
> | Değişken | Fark VAR(1) | Düzey VAR(2) | Naive |
> | --- | --- | --- | --- |
> | Enflasyon | 12.33 | 24.00 | 9.51 |
> | Faiz | 2.58 | 10.91 | 6.46 |
> | Kur | 1.80 | 2.88 | 3.50 |
>
> Fark modeli üç değişkende de düzey VAR'dan iyidir; faiz ve kurda naive'i de açık farkla yener. Enflasyonda ise naive hâlâ öndedir: 2024'teki keskin dönüşü (Mayıs'taki tepeden düşüş) geçmiş değişimlerden öngörmek zordur. Bu tek bir test yılıdır; Bölüm 8.6'daki gibi birkaç kesim noktasıyla tekrarlamadan "fark VAR'ı her zaman daha iyidir" denemez.
>
> </details>

---

[İçindekiler](../Course_notes.md) · [← 17. İleri Konular ve Dönem Projesi](17_ileri_konular_ve_donem_projesi.md) · [19. Gretl: Ekonometrik Analiz için Görsel Ortam →](19_gretl_ekonometrik_analiz_icin_gorsel_ortam.md)
