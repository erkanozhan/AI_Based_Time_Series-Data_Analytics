# %% [markdown]
# # Ortak tahmin deneyi
# Öğrenme çıktısı: sabit başlangıçlı bir tahmin deneyinde model seçimi,
# referans kıyası ve tohum duyarlılığını ayrı ayrı incelemek.

# %%
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from xgboost import XGBRegressor

MEVSIM = 12
UFUKLAR = (1, 3, 12)
DOGRULAMA = (84, 96)
TEST = (108, 120, 132)
TOHUMLAR = (7, 42, 123)


def serileri_yukle():
    yerel = Path("data/AirPassengers.csv")
    kaynak = yerel if yerel.is_file() else (
        "https://raw.githubusercontent.com/erkanozhan/"
        "AI_Based_Time_Series-Data_Analytics/main/data/AirPassengers.csv"
    )
    seriler = {"AirPassengers": pd.read_csv(kaynak)["Passengers"].to_numpy(dtype=float)}
    rng = np.random.default_rng(123)
    zaman = np.arange(144)
    for ad, faz in (("Sensör A", 0), ("Sensör B", 2), ("Sensör C", 4)):
        seri = 40 + 0.08 * zaman + 7 * np.sin(2 * np.pi * (zaman + faz) / MEVSIM)
        seri += rng.normal(0, 1.2, size=len(zaman))
        seri[120:] += 8
        seriler[ad] = seri
    return seriler


# %% [markdown]
# Her model son bilinen ölçüme kadar eğitilir. Çok adımlı öğreniciler
# bir önceki tahminlerini kullanır. Takvim tahmin anında bilinir.

# %%
def ozellik(gecmis, hedef):
    aci = 2 * np.pi * hedef / MEVSIM
    return [gecmis[-1], gecmis[-3], gecmis[-12], np.sin(aci), np.cos(aci)]


def ozyinelemeli_tahmin(model, egitim):
    x = [ozellik(egitim[:t], t) for t in range(MEVSIM, len(egitim))]
    model.fit(x, egitim[MEVSIM:])
    gecmis = egitim.tolist()
    tahmin = []
    for _ in range(max(UFUKLAR)):
        sonraki = model.predict([ozellik(gecmis, len(gecmis))])[0]
        tahmin.append(sonraki)
        gecmis.append(sonraki)
    return np.asarray(tahmin)


def ridge_tahmini(egitim, alpha):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    return ozyinelemeli_tahmin(model, egitim)


def ridge_alpha(seri):
    secenekler = (0.1, 10.0)
    indis = np.asarray(UFUKLAR) - 1
    hatalar = {
        alpha: np.mean([
            np.abs(seri[baslangic + indis] - ridge_tahmini(seri[:baslangic], alpha)[indis])
            for baslangic in DOGRULAMA
        ])
        for alpha in secenekler
    }
    return min(hatalar, key=hatalar.get)


def tahminler(egitim, alpha):
    yield "Mevsimsel naive", None, egitim[-MEVSIM:].copy()
    ets = ExponentialSmoothing(
        egitim, trend="add", damped_trend=True, seasonal="add", seasonal_periods=MEVSIM
    ).fit()
    yield "Holt–Winters", None, ets.forecast(max(UFUKLAR))
    yield "Ridge", None, ridge_tahmini(egitim, alpha)
    xgb = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, n_jobs=1, random_state=42)
    yield "XGBoost", None, ozyinelemeli_tahmin(xgb, egitim)
    for tohum in TOHUMLAR:
        mlp = TransformedTargetRegressor(
            regressor=make_pipeline(
                StandardScaler(),
                MLPRegressor(hidden_layer_sizes=(8,), solver="lbfgs", alpha=2,
                             max_iter=500, random_state=tohum),
            ),
            transformer=StandardScaler(),
        )
        yield "MLP", tohum, ozyinelemeli_tahmin(mlp, egitim)


# %% [markdown]
# Sonuçlar önce seri, ufuk ve tohum bazında hesaplanır. MASE paydası
# her başlangıcın kendi eğitim dilimindeki mevsimsel naive hatasıdır.

# %%
def calistir():
    satirlar = []
    for ad, seri in serileri_yukle().items():
        alpha = ridge_alpha(seri)
        print(f"{ad}: doğrulamada seçilen Ridge alpha = {alpha:g}")
        for baslangic in TEST:
            egitim = seri[:baslangic]
            olcek = np.mean(np.abs(egitim[MEVSIM:] - egitim[:-MEVSIM]))
            for model, tohum, tahmin in tahminler(egitim, alpha):
                for ufuk in UFUKLAR:
                    hedef = baslangic + ufuk - 1
                    hata = abs(seri[hedef] - tahmin[ufuk - 1])
                    satirlar.append((ad, baslangic, ufuk, model, tohum, hata, hata / olcek))
    detay = pd.DataFrame(satirlar, columns=["seri", "başlangıç", "ufuk", "model", "tohum", "AE", "ASE"])
    ozet = detay.groupby(["seri", "ufuk", "model", "tohum"], dropna=False)[["AE", "ASE"]].mean()
    ozet = ozet.rename(columns={"AE": "MAE", "ASE": "MASE"}).reset_index()
    referans = ozet.loc[ozet["model"] == "Mevsimsel naive", ["seri", "ufuk", "MAE"]]
    ozet = ozet.merge(referans.rename(columns={"MAE": "referans MAE"}), on=["seri", "ufuk"])
    ozet["referansa göre MAE kazanımı (%)"] = 100 * (1 - ozet["MAE"] / ozet["referans MAE"])
    print(ozet.round(2).to_string(index=False))
    mlp = ozet.loc[ozet["model"] == "MLP"]
    tohum_ozeti = mlp.groupby(["seri", "ufuk"])["MAE"].agg(["mean", "std", "min", "max"])
    print("\nMLP tohumları arasında MAE dağılımı")
    print(tohum_ozeti.round(2).to_string())
    return detay, ozet


if __name__ == "__main__":
    detay, ozet = calistir()
