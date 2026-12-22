import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import convolve, gaussian_filter, grey_opening, maximum_filter, median_filter, minimum_filter
from skimage.color import rgb2gray
from skimage.draw import line as bresenham_line
from skimage.exposure import equalize_adapthist
from skimage.io import imread
from skimage.morphology import diamond, dilation, disk, opening
from skimage.util import img_as_float




PROJE_KOKU = Path(__file__).resolve().parent
IMAGES_DIR = PROJE_KOKU / "images"
OUTPUT_DIR = PROJE_KOKU / "output"

GORUNTULER = ["cameraman.png", "Lenna.png", "sehir.png", "gumball.jpg", "meyve.jpg"]
YAGMUR = {"yogunluk": 0.02, "uzunluk": 15, "aci": 75}
YONTEM = {"aci": 75, "L": 15, "esik": 0.01, "disk_yaricap": 2}
TOHUM = 42
HATA_ESIGI = 20

CSV_SUTUNLARI = ["Goruntu", "Yontem", "Ortalama_Fark", "Kalan_Yagmur_%", "Bozulan_Temiz_%", "Hatali_Piksel_%"]
YONTEM_ADLARI = {
    "Yagmurlu": "Yağmurlu giriş",
    "Median": "Median filter",
    "Adaptive_Median": "Adaptive Median Filtering",
    "Alpha_Trimmed": "Alpha trimmed mean filter",
    "Midpoint": "Midpoint filter",
    "Min": "Min filter",
    "Max": "Max filter",
    "Opening_Maskesiz": "Opening (maskesiz)",
    "TopHat_Opening": "Top-hat + Opening",
    "TopHat_Opening_Kontrast": "Top-hat + Opening + kontrast",
}




# Gri seviyeye cevirme
def gri_float01(img):
    arr = np.asarray(img)
    arr = arr.astype(np.float64) / 255.0 if arr.dtype == np.uint8 else arr.astype(np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, 0] if arr.shape[2] == 1 else rgb2gray(arr[:, :, :3])
    return np.clip(arr, 0.0, 1.0)


# Goruntu okuma
def goruntu_oku(dosya_yolu):
    img = imread(str(dosya_yolu))
    if img.ndim == 3:
        img = img[:, :, 0] if img.shape[2] == 1 else rgb2gray(img[:, :, :3])
    return np.clip(img_as_float(img), 0.0, 1.0)


# cizgi yapilandirma elemani
def cizgi_strel(L=15, aci=75, kirp=True):
    L = max(1, int(round(L)))
    if L == 1:
        return np.ones((1, 1), dtype=bool)

    rad = np.deg2rad(float(aci))
    yarim = (L - 1) / 2.0
    dx = yarim * np.cos(rad)
    dy = -yarim * np.sin(rad)

    boyut = int(max(3, 2 * np.ceil(yarim) + 1))
    if boyut % 2 == 0:
        boyut += 1
    merkez = boyut // 2

    r0 = int(np.clip(round(merkez - dy), 0, boyut - 1))
    c0 = int(np.clip(round(merkez - dx), 0, boyut - 1))
    r1 = int(np.clip(round(merkez + dy), 0, boyut - 1))
    c1 = int(np.clip(round(merkez + dx), 0, boyut - 1))

    se = np.zeros((boyut, boyut), dtype=bool)
    rr, cc = bresenham_line(r0, c0, r1, c1)
    se[rr, cc] = True
    if not kirp:
        return se
    return se[np.ix_(np.any(se, axis=1), np.any(se, axis=0))]


#Sentetik yagmur 

# Hareket bulanikligi cekirdegi
def motion_cekirdek(uzunluk=15, aci=75):
    cekirdek = cizgi_strel(uzunluk, aci, kirp=False).astype(np.float64)
    return cekirdek / cekirdek.sum()


# Yagmur ekleme: O = B + S
def yagmur_ekle(I, yogunluk=0.02, uzunluk=15, aci=75, rng=None):
    if rng is None:
        rng = np.random.default_rng()

    B = gri_float01(I)
    H, W = B.shape

    # Damla noktalari
    tohum = rng.random((H, W)) < (yogunluk / 2.0)
    noktalar = tohum * (0.65 + 0.35 * rng.random((H, W)))

    # Yagmur cizgileri
    cekirdek = motion_cekirdek(uzunluk, aci)
    cizgiler = convolve(noktalar, cekirdek, mode="nearest")
    cizgiler = np.minimum(cizgiler * (0.50 * uzunluk), 0.90)
    cizgiler = gaussian_filter(cizgiler, sigma=0.4)

    # Gercek maske ve yagmurlu goruntu
    maske = cizgiler > 0.06
    R = np.clip(B + cizgiler, 0.0, 1.0)
    return R, maske


# Karsilastirma filtreleri

# Adaptive Median Filtering
def _adaptif_medyan(kanal, smax=7):
    cikti = kanal.copy()
    tamamlandi = np.zeros(kanal.shape, dtype=bool)
    z_med = kanal
    for s in range(3, smax + 1, 2):
        z_min = minimum_filter(kanal, size=s, mode="reflect")
        z_max = maximum_filter(kanal, size=s, mode="reflect")
        z_med = median_filter(kanal, size=s, mode="reflect")
        asama_a = (z_med > z_min) & (z_med < z_max)
        cikti_b = np.where((kanal > z_min) & (kanal < z_max), kanal, z_med)
        guncelle = asama_a & ~tamamlandi
        cikti[guncelle] = cikti_b[guncelle]
        tamamlandi |= guncelle
        if np.all(tamamlandi):
            break
    cikti[~tamamlandi] = z_med[~tamamlandi]
    return cikti


# Alpha trimmed mean filter
def _alfa_kirpilmis_ortalama(kanal, m=3, d=2):
    n = m * m
    kirp = min(max(0, int(d) // 2), (n - 1) // 2)
    pencereler = sliding_window_view(np.pad(kanal, m // 2, mode="reflect"), (m, m))
    H, W = kanal.shape
    sirali = np.sort(pencereler.reshape(H, W, n), axis=-1)
    return np.mean(sirali[:, :, kirp:n - kirp], axis=-1)


# Siralama istatistigi filtreleri
def yontem_klasik(R, yontem="median", pencere=3, ek_param=2):
    gri = gri_float01(R)
    if yontem == "median":
        sonuc = median_filter(gri, size=pencere, mode="reflect")
    elif yontem == "adaptive_median":
        sonuc = _adaptif_medyan(gri, pencere)
    elif yontem == "alpha_trimmed":
        sonuc = _alfa_kirpilmis_ortalama(gri, pencere, ek_param)
    elif yontem == "midpoint":
        sonuc = 0.5 * (minimum_filter(gri, size=pencere, mode="reflect") + maximum_filter(gri, size=pencere, mode="reflect"))
    elif yontem == "min":
        sonuc = minimum_filter(gri, size=pencere, mode="reflect")
    elif yontem == "max":
        sonuc = maximum_filter(gri, size=pencere, mode="reflect")
    else:
        raise ValueError(f"Bilinmeyen filtre: {yontem}")
    return np.clip(sonuc, 0.0, 1.0)


#Top-hat + Opening 

# Yagmur maskesi
def yagmur_maskesi(R, aci=75, L=15, esik=0.01, disk_yaricap=2):
    gri = gri_float01(R)

    # Top-hat
    D = disk(disk_yaricap)
    acik = grey_opening(gri, footprint=D)
    th = np.maximum(gri - acik, 0.0)

    # Esikleme
    ikili = th > esik

    # Cizgi elemaniyla Opening
    se = cizgi_strel(L, aci)
    maske = opening(ikili, footprint=se)

    # Dilation
    maske = dilation(maske, footprint=diamond(1))
    return maske, th


# Maskeli onarim
def tophat_opening(R, aci=75, L=15, esik=0.01, disk_yaricap=2, kontrast=False, gamma=0.95, clip_limit=0.01):
    gri = gri_float01(R)
    maske, tophat = yagmur_maskesi(gri, aci=aci, L=L, esik=esik, disk_yaricap=disk_yaricap)

    # Opening ve maskeli onarim
    D = disk(disk_yaricap)
    acik = grey_opening(gri, footprint=D)
    sonuc = np.where(maske, acik, gri)

    # Kontrast (istege bagli)
    if kontrast:
        sonuc = equalize_adapthist(np.power(sonuc, gamma), clip_limit=clip_limit)

    return np.clip(sonuc, 0.0, 1.0), {"maske": maske, "tophat": tophat, "acik": acik}


# Degerlendirme

# Fark goruntusu
def fark_goruntusu(referans, tahmin):
    return np.abs(gri_float01(tahmin) - gri_float01(referans)) * 255.0


# Ortalama fark ve hatali piksel oranlari
def olcut_hesapla(referans, tahmin, gercek_maske, hata_esigi=HATA_ESIGI):
    D = fark_goruntusu(referans, tahmin)
    hatali = D > float(hata_esigi)
    m = np.asarray(gercek_maske, dtype=bool)
    return {
        "Ortalama_Fark": float(D.mean()),
        "Kalan_Yagmur_%": float(100.0 * hatali[m].mean()) if m.any() else 0.0,
        "Bozulan_Temiz_%": float(100.0 * hatali[~m].mean()) if (~m).any() else 0.0,
        "Hatali_Piksel_%": float(100.0 * hatali.mean()),
    }


# Sonuc tablosu (CSV)
def tablo_kaydet(satirlar, csv_yolu):
    yontemler = list(dict.fromkeys(s["Yontem"] for s in satirlar))
    for y in yontemler:
        grup = [s for s in satirlar if s["Yontem"] == y]
        satirlar.append({"Goruntu": "ORTALAMA", "Yontem": y,
                         **{k: float(np.mean([s[k] for s in grup])) for k in CSV_SUTUNLARI[2:]}})
    yuvarli = [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()} for s in satirlar]
    csv_yolu.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_yolu, "w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=CSV_SUTUNLARI)
        yazici.writeheader()
        yazici.writerows(yuvarli)
    return yuvarli


# Sonuc tablosu (ekran)
def tablo_yazdir(satirlar):
    baslik = f"{'Goruntu':<12} {'Yontem':<24} {'Ort. Fark':>9} {'Kalan Yag.%':>11} {'Boz. Tem.%':>10} {'Hatali %':>9}"
    print(baslik)
    print("-" * len(baslik))
    onceki = None
    for s in satirlar:
        if onceki is not None and s["Goruntu"] != onceki:
            print("-" * len(baslik))
        onceki = s["Goruntu"]
        print(f"{s['Goruntu']:<12} {s['Yontem']:<24} {s['Ortalama_Fark']:>9.2f} {s['Kalan_Yagmur_%']:>11.2f} "
              f"{s['Bozulan_Temiz_%']:>10.2f} {s['Hatali_Piksel_%']:>9.2f}")


# Deney

# Yagmurlu goruntu
def yagmurlu_goruntu(dosya):
    I = goruntu_oku(IMAGES_DIR / dosya)
    R, maske = yagmur_ekle(I, **YAGMUR, rng=np.random.default_rng(TOHUM))
    return I, R, maske


# Karsilastirilan yontemler
def yontemleri_uygula(R):
    return {
        "Yagmurlu": R,
        "Median": yontem_klasik(R, "median", 3),
        "Adaptive_Median": yontem_klasik(R, "adaptive_median", 7),
        "Alpha_Trimmed": yontem_klasik(R, "alpha_trimmed", 3, 2),
        "Midpoint": yontem_klasik(R, "midpoint", 3),
        "Min": yontem_klasik(R, "min", 3),
        "Max": yontem_klasik(R, "max", 3),
        "Opening_Maskesiz": grey_opening(R, footprint=disk(YONTEM["disk_yaricap"])),
        "TopHat_Opening": tophat_opening(R, **YONTEM)[0],
        "TopHat_Opening_Kontrast": tophat_opening(R, **YONTEM, kontrast=True)[0],
    }


# Goruntu cizme
def _goster(ax, img, baslik, vmax=1.0):
    ax.imshow(np.clip(img, 0.0, vmax), cmap="gray", vmin=0.0, vmax=vmax)
    ax.set_title(baslik, fontsize=10)
    ax.axis("off")


# Gorsel 1: yontemin adimlari
def adimlar_kaydet(ad, I, R, ara, J, fark):
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.8), dpi=130, layout="constrained")
    fig.suptitle(f"{ad} - Top-hat + Opening adımları", fontsize=13, fontweight="bold")
    _goster(ax[0], I, "Orijinal")
    _goster(ax[1], R, "Yağmurlu")
    _goster(ax[2], ara["tophat"] / ara["tophat"].max(), "Top-hat")
    _goster(ax[3], ara["maske"], "Yağmur maskesi")
    _goster(ax[4], J, f"Top-hat + Opening\nOrt. fark: {fark:.2f}")
    fig.savefig(OUTPUT_DIR / f"{ad}_adimlar.png", bbox_inches="tight")
    plt.close(fig)


# Gorsel 2: fark goruntuleri ve histogramlar
def fark_histogram_kaydet(ad, I, sonuclar, farklar):
    fig, ax = plt.subplots(2, 3, figsize=(13, 7.2), dpi=130, layout="constrained")
    fig.suptitle(f"{ad} - Fark Görüntüleri ve Histogramlar", fontsize=13, fontweight="bold")
    for a, k in zip(ax[0], ["Median", "Min", "TopHat_Opening"]):
        _goster(a, fark_goruntusu(I, sonuclar[k]), f"{YONTEM_ADLARI[k]}\nOrt. fark: {farklar[k]:.2f}", vmax=60.0)

    paneller = [(I, "Temiz görüntü"), (sonuclar["Yagmurlu"], "Yağmurlu görüntü"), (sonuclar["TopHat_Opening"], "Top-hat + Opening")]
    sayimlar = [np.histogram(img * 255.0, bins=256, range=(0.0, 255.0))[0] for img, _ in paneller]
    y_ust = max(int(s.max()) for s in sayimlar) * 1.08
    for i, (a, (_, baslik), sayim) in enumerate(zip(ax[1], paneller, sayimlar)):
        a.bar(np.arange(256), sayim, width=1.0, color="0.25", edgecolor="none")
        a.set_title(baslik, fontsize=10)
        a.set_xlim(0, 255)
        a.set_ylim(0, y_ust)
        a.set_xlabel("Gri seviye (0-255)", fontsize=9)
        if i == 0:
            a.set_ylabel("Piksel sayısı", fontsize=9)
        a.grid(True, color="0.85", linewidth=0.5)
    fig.savefig(OUTPUT_DIR / f"{ad}_fark_histogram.png", bbox_inches="tight")
    plt.close(fig)


# Deneyi calistirma
def deney():
    t0 = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    satirlar = []
    for no, dosya in enumerate(GORUNTULER, start=1):
        ad = Path(dosya).stem
        print(f"[{no}/{len(GORUNTULER)}] Isleniyor: {dosya}")
        I, R, gercek = yagmurlu_goruntu(dosya)
        sonuclar = yontemleri_uygula(R)
        olcutler = {k: olcut_hesapla(I, J, gercek) for k, J in sonuclar.items()}
        satirlar += [{"Goruntu": ad, "Yontem": k, **o} for k, o in olcutler.items()]
        farklar = {k: o["Ortalama_Fark"] for k, o in olcutler.items()}

        J, ara = tophat_opening(R, **YONTEM)
        adimlar_kaydet(ad, I, R, ara, J, farklar["TopHat_Opening"])
        fark_histogram_kaydet(ad, I, sonuclar, farklar)

    csv_yolu = OUTPUT_DIR / "sonuclar.csv"
    satirlar = tablo_kaydet(satirlar, csv_yolu)
    print(f"\n=== Fark goruntusu ve esikleme (D > {HATA_ESIGI}) sonuclari ===\n")
    tablo_yazdir(satirlar)
    print(f"\nSonuclar : {csv_yolu}\nSekiller : {OUTPUT_DIR}\nSure     : {time.perf_counter() - t0:.1f} sn")


#Parametre taramasi

def tarama():
    veri = [yagmurlu_goruntu(d) for d in GORUNTULER]

    def ort_fark(**p):
        ayar = {**YONTEM, **p}
        return round(float(np.mean([olcut_hesapla(I, tophat_opening(R, **ayar)[0], m)["Ortalama_Fark"] for I, R, m in veri])), 2)

    print("Cizgi uzunlugu L:", {L: ort_fark(L=L) for L in range(3, 16, 2)})
    print("Esik            :", {e: ort_fark(esik=e) for e in (0.005, 0.01, 0.02)})
    print("Disk yaricapi   :", {r: ort_fark(disk_yaricap=r) for r in (1, 2, 3)})
    for T in (10, 20, 30):
        toplam = {}
        for I, R, m in veri:
            for k, J in yontemleri_uygula(R).items():
                toplam.setdefault(k, []).append(olcut_hesapla(I, J, m, hata_esigi=T)["Hatali_Piksel_%"])
        sira = sorted(toplam, key=lambda k: np.mean(toplam[k]))
        print(f"Hata esigi {T:2d}   : ilk uc ->", [(k, round(float(np.mean(toplam[k])), 2)) for k in sira[:3]])
    oran = float(np.mean([tophat_opening(R, **YONTEM)[1]["maske"].mean() * 100 for _, R, _ in veri]))
    print(f"Ortalama maske orani: %{oran:.1f} (hic degismeyen piksel: %{100 - oran:.1f})")


#Calistirma

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Top-hat + Opening ile tek goruntuden yagmur giderme")
    ap.add_argument("komut", nargs="?", default="deney", choices=["deney", "tarama"])
    if ap.parse_args().komut == "tarama":
        tarama()
    else:
        deney()
