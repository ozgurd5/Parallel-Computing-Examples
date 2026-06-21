# Temel Kavramlar (Pür Teori)

Kodu olmayan, kavramsal/hesap konuları. **Kaynaklar:** `1-Hafta_1.pdf`, `2-Hafta_2.pdf`
(+ vize hesap soruları). Kodlu konuların teorisi ilgili `.c`/`.cu` dosyalarının başındadır.

---

## 1. Paralel Hesaplama Nedir, Neden Gerekli?

**Paralel hesaplama:** Bir problemi daha hızlı çözmek için, problemi aynı anda
çözülebilen küçük alt görevlere bölüp birden çok işlemci/bilgisayarda **eşzamanlı**
yürütmektir.

İki temel amaç:
1. **Daha hızlı hesaplama** — sonucu makul sürede elde etmek.
2. **Daha büyük problemleri çözebilme** — tek makinenin bellek/kapasite sınırını aşmak.

*n* işlemci teorik olarak *n* kat hızlanma verir ama iletişim, senkronizasyon ve
programın seri kalan kısmı nedeniyle pratikte bu sınıra ulaşılamaz. Ek faydalar: hata
dayanıklılığı, daha çok bellek.

### Büyük Mücadele Problemleri (Grand Challenge)
Günümüz makineleriyle makul sürede çözülemeyen problemler. Örnekler:
- **Küresel hava durumu tahmini:** Atmosfer 3B hücrelere bölünür. Örnek hesap: ~5×10⁸
  hücre, hücre başına 200 işlem → tur başına ~10¹¹ işlem. 7 günlük tahmini 1 Gflop
  makine ~10 günde yapar; 5 dakikada bitirmek için **~3.4 Tflops** gerekir.
- **N-cisim (gök cisimleri):** Her cisim diğer N−1 cisimden etkilenir → **O(N²)**. Bir
  galakside ~10¹¹ cisim; O(N²) milyarlarca yıl, O(N log N) ~1 yıl.
- Büyük DNA yapılarını modelleme, biyomedikal simülasyonlar.

### Neden Paralele Geçildi? (Fiziksel Darboğazlar)
1986–2002 arası tek işlemci performansı yılda ~%50 arttı; 2002 sonrası ~%20'ye düştü.
Saat hızını artırmanın önündeki engeller:
- **Güç/Isı Duvarı (Power Wall):** Saat frekansındaki küçük artış güç tüketimini ve ısıyı
  katlanarak büyütür. Hava soğutmanın ısı atma kapasitesi sınıra dayandı; aşırı ısınan
  monolitik işlemci kararsızlaşır.
- **Sinyal gecikmesi:** Işık/elektron hızı sabit; çekirdek karmaşıklaşıp yollar uzayınca
  gecikme saat hızı avantajını nötrler.

Çözüm: tek karmaşık işlemci yerine **çok çekirdekli** mimariler (2005~). Seri programlar
çoklu çekirdekten kendiliğinden faydalanamaz → paralel olarak yeniden yazılmalıdır.
Otomatik seri→paralel çeviri (C/C++ için) başarımı düşüktür.

---

## 2. Flynn Taksonomisi
Michael Flynn (1966) — bilgisayarları **komut akışı** ve **veri akışı** sayısına göre
4 sınıfa ayırır:

| Sınıf | Açılım | Mantık | Örnek |
|---|---|---|---|
| **SISD** | Single Instruction, Single Data | Tek komut tek veriye | Geleneksel tek çekirdek (Von Neumann) |
| **SIMD** | Single Instruction, Multiple Data | Tek komut çok veriye aynı anda | **GPU**, vektör işlemcileri, MMX/SSE |
| **MISD** | Multiple Instruction, Single Data | Çok komut tek veriye | Nadir; hata toleransı/güvenlik (uzay mekiği) |
| **MIMD** | Multiple Instruction, Multiple Data | Bağımsız işlemciler kendi komut+verisiyle | **Çok çekirdek, süper bilgisayar** |

**MIMD alt türleri:** Ortak bellek (shared memory — tek adres uzayı, programlaması kolay,
bus darboğazı) ve dağıtık bellek (distributed/message-passing — her işlemcinin kendi
belleği, ağ üzerinden haberleşme, çok ölçeklenir).

> Sınav notu: **GPU → SIMD**, **çok çekirdekli süper bilgisayar → MIMD**.

---

## 3. Donanım ve Bellek Mimarileri
- **Ortak bellekli çok-işlemci:** Tek adres uzayı; tüm işlemciler tüm belleğe erişir.
  Çok çekirdekli işlemciler böyledir. Önbellek seviyeleri: L1 (çekirdeğe özel),
  L2/L3 (genelde paylaşımlı). Von Neumann darboğazı: CPU-bellek arası kanal.
- **Dağıtık bellekli (mesaj geçmeli) çok bilgisayar:** Tam yapılı bilgisayarlar bir ara
  bağlantı ağıyla bağlı. Ağ topolojileri: mesh, hiperküp, crossbar, ağaç, çok aşamalı.
- **Cluster (öbek):** Ucuz standart bilgisayarların ağla bağlanması. **Beowulf** (Linux +
  yüksek hızlı Ethernet, master/compute düğümler). **GPU öbekleri** (her kartta 1000+
  çekirdek).
- **Yazılım:** PVM (eski), **MPI** (güncel standart). Ortak bellek için: Pthreads/Java
  threads, OpenMP, UPC.

---

## 4. Performans: Hızlanma (Speedup)
$$S(p) = \frac{t_s}{t_p}$$
- `ts`: en iyi **seri** algoritmanın tek işlemcideki süresi
- `tp`: paralel algoritmanın p işlemcideki süresi

Karşılaştırmanın **en iyi seri** algoritma ile yapılması önemlidir; en iyi seri
algoritmanın paralel versiyonu çoğu zaman en hızlı paralel algoritma değildir. Bazen
paralelleştirmek yerine daha iyi bir seri algoritma bulmak daha faydalıdır (örn. 1-bit
sayma: 32 döngülü naif sürüm yerine bit-hile algoritması).

Hızlanma, çalışma süresi yerine **hesaplama adımı sayısı** cinsinden de ifade edilebilir.

**Hızlanma türleri:**
- **Doğrusal hızlanma:** `S(p) = p` (ideal).
- **Süperdoğrusal (superlinear):** `S(p) > p`. Özel durumlar: çok bellek (p×M),
  deterministik olmayan arama. Örnek: bir çözümü alt-uzaylarda arama — seri arama
  çözümü en son alt-uzayda bulursa, paralel arama çok büyük avantaj sağlar (en iyi
  durumda Δt→0 iken hızlanma p'yi çok aşar; en kötü durumda çözüm ilk alt-uzayda).

---

## 5. Amdahl Yasası
Programın **seri kalan oranı** *f* ise, p işlemciyle hızlanma üst sınırı:
$$S(p) = \frac{1}{f + \frac{1-f}{p}}$$

- Sonsuz işlemcide (p→∞) bile en fazla **`1/f`** hızlanma olur.
- Örn. %5 seri (f = 0.05) → işlemci sayısı ne olursa olsun üst sınır **20**.
- Amdahl karamsar bir tablo çizer (1960'larda süper-hızlı tek işlemci önerisine dayanak).
- **Yanılgısı:** seri kısmın *sabit* olduğunu varsayar. Oysa problem boyu büyüdükçe
  (ve p arttıkça) seri oran çoğu problemde **azalır**.

### Çözümlü örnek (görüntü işleme — kaynak 2)
Veri yükleme 1 dk (seri), işleme 3 dk (paralelleşebilir). Toplam 4 dk; paralel oran
P = 3/4 = 0.75. Hızı 2'ye katlamak (S=2) için gereken işlemci:
`S = 1/((1−P) + P/N)` denkleminden N çekilir: `N = P / (1/S − (1−P)) = P / (P − 1 + 1/S)`
→ `0.75 / (0.75 − 1 + 0.5) = 0.75 / 0.25` = **3 çekirdek** → işleme 3 dk'dan 1 dk'ya iner, yükleme
hâlâ 1 dk. Donanımı 3'e katladık, hızı yalnızca 2'ye → seri kısım darboğaz.

---

## 6. Verimlilik (Efficiency / Kapasite Kullanımı)
$$E_p = \frac{S(p)}{p}$$
İşlemci başına hızlanma; kaynakların ne kadar etkin kullanıldığı.
- `E_p = 1` (%100): mükemmel kullanım.
- `E_p < 1`: işlemcilerin bir kısmı boş bekliyor veya overhead var.

**Düşüren faktörler:** Overhead (iletişim, senkronizasyon/kilitler, paralel yönetim
kodu) ve **yük dengesizliği** (toplam süre en yavaş bitirene bağlıdır).

---

## 7. Ölçeklenebilirlik (Scalability)
İşlemci sayısı ve problem boyutu arttığında verimliliği koruma yeteneği.
- **Strong scaling:** Problem sabit, işlemci artar → amaç süreyi azaltmak.
- **Weak scaling:** İşlemci ile problem birlikte artar → amaç büyük veriyi aynı sürede.
- **Gustafson Yasası:** Amdahl'ın aksine, işlemci arttıkça **daha büyük** problemlerin
  çözülebileceğini savunur — paralelin asıl gücü burada. İşlemciyi 2'ye katlayınca 2 kat
  büyük veriyi aynı sürede işleyebiliyorsan sistem ölçeklenebilirdir.

---

## 8. Çözümlü Hesap Problemleri

### 8.1 Lidar — süre ve hızlanma (vize S2)
Bir Lidar saniyede N = 1.000.000 veri üretir. Her veri için işlem (birim dönüşümü +
güvenlik katsayısı filtresi) `y = ((x · 0.15) − 5) / 1.25` + minimum için 1 karşılaştırma.
Birim süreler (ms): çarpma 0.005, çıkarma 0.003, bölme 0.007, karşılaştırma 0.005, iletişim
`T_comm` = 0.500. (4 işlem: çarpma + çıkarma + bölme + karşılaştırma.)

- **Bir veri:** `T = 0.005 + 0.003 + 0.007 + 0.005 = 0.020 ms`.
- **Seri (N=10⁶):** `T_seri = 10⁶ × 0.020 = 20.000 ms = 20 s`.
- **Paralel (P=10):** Çekirdek başına 10⁵ veri → yerel hesap `10⁵ × 0.020 = 2000 ms`.
  İki kolektif adım (dağıt + topla) → `2 × 0.500 = 1 ms`. Toplam
  `T_paralel = 2000 + 1 = 2001 ms ≈ 2.001 s`.
- **Hızlanma:** `S = 20000 / 2001 ≈ 9.995`.
- **N=100 olursa:** Seri 2 ms; paralel = 0.2 (hesap) + 1 (iletişim) = 1.2 ms →
  `S ≈ 1.67`. **Yorum:** Veri küçülünce iletişim maliyeti toplam içinde baskın hale
  gelir; haberleşme darboğaz olur. Hesap yükü büyükken paralelin avantajı yüksektir.

### 8.2 Amdahl üst sınırı
f = 0.10 (%10 seri), p = 8 → `S = 1/(0.1 + 0.9/8) = 1/0.2125 ≈ 4.7`. p→∞ iken sınır
`1/0.1 = 10`.

---

## 9. Vize Sözel Soru Çatısı (referans)
Kaynak `8`'deki sözel sorular bu dosyadaki konulardan: Flynn taksonomisi (4 sınıf + GPU
=SIMD, süper bilgisayar=MIMD), paralel hesaplama tanımı/amacı, güç duvarı/fiziksel
darboğazlar, Tflops ihtiyacı (grand challenge). Kod/algoritma soruları ise ilgili MPI
dosyalarında işlenir.
