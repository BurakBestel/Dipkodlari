# Gri Seviye Görüntülerde Tek Görüntüden Yağmur Giderme

Sayısal Görüntü İşleme dersi dönem projesi. Projenin bütün kodu tek bir dosyadadır: **`DipProjeKod.py`**.

Proje yalnızca gri seviye (siyah-beyaz ve tonları) görüntüler üzerinde çalışır; renkli bir görüntü okunurken gri seviyeye çevrilir ve sonraki hiçbir adımda renkliye dönülmez.

Yağmur çizgileri **Top-hat + Opening** yöntemiyle bulunur ve yalnızca yağmur pikselleri düzeltilir:

1. **Top-hat:** `T = I − Opening(I, disk(2))` ince parlak yapıları (yağmuru) ortaya çıkarır.
2. **Eşikleme + Opening:** `T > 0,01` ikili görüntüsü, 75° ve 15 piksellik çizgi yapılandırma elemanıyla Opening'den geçirilir; yalnızca yağmur yönündeki uzun çizgiler kalır.
3. **Dilation:** `diamond(1)` ile maske 1 piksel genişletilir (son maske M).
4. **Maskeli onarım:** `J = M · Opening(I) + (1 − M) · I`; maske dışındaki pikseller değişmez.

## Değerlendirme

Temiz görüntülere sentetik yağmur eklenir (O = B + S), her yöntemin sonucu temiz görüntüyle karşılaştırılır:

- **Fark görüntüsü:** `D = |sonuç − temiz|` (0-255 gri seviye); ortalaması = ortalama fark.
- **Eşikleme:** `D > 20` olan pikseller hatalı sayılır: gerçek yağmur maskesi içinde *kalan yağmur %*, dışında *bozulan temiz piksel %*.
- **Histogram:** temiz, yağmurlu ve temizlenmiş görüntünün histogramları (görsel).

Karşılaştırılan yöntemler: Median filter, Adaptive Median Filtering, Alpha trimmed mean filter, Midpoint filter, Min filter, Max filter, maskesiz Opening, Top-hat + Opening (ve kontrast iyileştirmeli hâli).

## Çalıştırma

Gereksinimler: Python 3, `numpy`, `scipy`, `scikit-image`, `matplotlib` (`requirements.txt`).

```
python DipProjeKod.py           # deney
python DipProjeKod.py tarama    # eşik, çizgi uzunluğu, disk yarıçapı ve hata eşiği taraması
```

Deney yarım dakikadan kısa sürer ve `output/` klasörüne şunları yazar: `sonuclar.csv` (tüm ölçütler ve yöntem ortalamaları), her görüntü için `<ad>_adimlar.png` (orijinal, yağmurlu, Top-hat, yağmur maskesi, sonuç) ve `<ad>_fark_histogram.png` (fark görüntüleri ve histogramlar). Parametreler dosyanın başındaki sabitlerdedir (`YAGMUR`, `YONTEM`, `TOHUM`, `HATA_ESIGI`). Kod, görüntüleri kendi yanındaki `images/` klasöründen okur.

## DipProjeKod.py içindeki bölümler

| Bölüm | İçerik |
| --- | --- |
| Dosya başı | Görüntü listesi, yağmur ve yöntem parametreleri, tohum (42), hata eşiği (20) |
| Gri seviyeye çevirme, görüntü okuma, çizgi yapılandırma elemanı | `gri_float01`, `goruntu_oku`, `cizgi_strel` |
| Sentetik yağmur | `motion_cekirdek`, `yagmur_ekle` |
| Karşılaştırma filtreleri | `yontem_klasik`: Median, Adaptive Median, Alpha trimmed mean, Midpoint, Min, Max |
| Yağmur maskesi, maskeli onarım | `yagmur_maskesi`, `tophat_opening` |
| Değerlendirme | `fark_goruntusu`, `olcut_hesapla`, `tablo_kaydet`, `tablo_yazdir` |
| Deney | `yagmurlu_goruntu`, `yontemleri_uygula`, `adimlar_kaydet`, `fark_histogram_kaydet`, `deney` |
| Parametre taraması | `tarama` |

## Klasör yapısı

| Klasör / dosya | İçerik |
| --- | --- |
| `DipProjeKod.py` | Projenin bütün kodu |
| `images/` | Test görüntüleri: cameraman, Lenna, şehir, gumball, meyve |
| `requirements.txt` | Gerekli Python kütüphaneleri |
| `output/` | Kod çalıştırılınca oluşur: `sonuclar.csv` ve şekiller |

Kurulum: `pip install -r requirements.txt`
