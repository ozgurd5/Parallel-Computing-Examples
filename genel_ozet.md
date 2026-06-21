# Paralel Hesaplama — Genel Özet (Sözel + Kısa Örnekli)

Tüm konuların sınav odaklı, anlatımlı özeti. Çalışan kodlar numaralı dosyalarda; burada
kavramlar, formüller ve kısa örnekler var.

---

## 1. Giriş ve Mimariler  *(bkz. 01_temel_kavramlar.md)*

**Paralel hesaplama:** Bir problemi, aynı anda çözülebilen alt görevlere bölüp birden çok
işlemcide eşzamanlı yürütmek. Amaç: daha hızlı çözmek + tek makineye sığmayan büyük
problemleri çözebilmek.

**Büyük Mücadele Problemleri:** Makul sürede çözülemeyenler — hava durumu (atmosfer
hücrelere bölünür, ~3.4 Tflops), N-cisim (O(N²)).

**Neden paralel:** Saat hızını artırmak güç/ısı duvarına çarpar → tek hızlı işlemci yerine
çok çekirdek (2005~).

**Flynn Taksonomisi** (komut × veri akışı):
- **SISD** — tek komut tek veri (klasik tek çekirdek).
- **SIMD** — tek komut çok veri → **GPU**, vektör.
- **MISD** — çok komut tek veri (nadir; hata toleransı).
- **MIMD** — bağımsız işlemciler → **çok çekirdek, süper bilgisayar**. Alt türü: ortak bellek
  (tek adres uzayı) / dağıtık bellek (mesaj geçmeli).

> Sınav: GPU=SIMD, süper bilgisayar=MIMD.

---

## 2. Performans Metrikleri  *(bkz. 01_temel_kavramlar.md, 05_mpi_stddev.c)*

**Hızlanma:** `S(p) = ts / tp` (en iyi seri süre / p işlemcili paralel süre).

**Amdahl Yasası:** seri oran `f` ise `S(p) = 1 / (f + (1−f)/p)`. Üst sınır `1/f`
(p→∞). Örn. f=0.05 → en fazla 20× hızlanma. *Yanılgısı:* f'i sabit sayar; oysa problem
büyüdükçe f azalır (→ Gustafson).

**Verimlilik:** `E_p = S(p)/p`. 1 = mükemmel. Düşürücüler: overhead (iletişim,
senkronizasyon), yük dengesizliği (süre en yavaşa bağlı).

**Ölçeklenebilirlik:** strong (problem sabit, p artar → süreyi azalt) / weak (p ile problem
birlikte artar). **Gustafson:** p arttıkça daha büyük problem çözülür — paralelin gücü.

*Kısa örnek (Lidar, vize):* 1 veri 0.020 ms → seri 20 s; P=10 paralel = 2000 ms hesap +
1 ms iletişim ≈ 2.001 s → `S ≈ 9.995`. Veri küçülünce iletişim baskınlaşır, hızlanma düşer.

---

## 3. MPI Temelleri  *(bkz. 02_mpi_temeller.c)*

Dağıtık bellek, mesaj geçmeli. **SPMD:** tüm süreçler aynı programı çalıştırır, `rank`
belirler. **Master-slave:** rank 0 yönetir.

**6 temel fonksiyon:** `MPI_Init/Finalize`, `MPI_Comm_size` (süreç sayısı), `MPI_Comm_rank`
(kendi no'su), `MPI_Send`, `MPI_Recv`.

```c
if (rank == 0) MPI_Send(&x, 1, MPI_INT, 1, tag, MPI_COMM_WORLD);
else if (rank == 1) MPI_Recv(&x, 1, MPI_INT, 0, tag, MPI_COMM_WORLD, &status);
```

**Bloklanma:** `Send` mesaj yola çıkana, `Recv` mesaj gelene kadar bekler. **Tag** mesajları
ayırır; **status** kaynağı/etiketi taşır (`status.MPI_SOURCE`). **`MPI_COMM_WORLD`**
varsayılan iletişimci. **`MPI_Wtime()`** süre ölçer.

**Bloklanmayan:** `MPI_Isend/Irecv` hemen döner → `MPI_Wait/Waitall`. **Senkron:** `MPI_Ssend`
alıcı almaya başlayınca döner.

---

## 4. Kolektif Haberleşme  *(bkz. 03_mpi_kolektif.c, 04_mpi_integral_pi.c)*

İletişimcideki TÜM süreçler katılır; "herkes ya da hiç kimse" (biri çağırmazsa deadlock).
Arka planda O(log N) ağaç → tek tek Send/Recv'den hızlı.

| Fonksiyon | Ne yapar |
|---|---|
| `MPI_Bcast` | kökten herkese aynı veri |
| `MPI_Scatter` | diziyi parçalara böl-dağıt (sendcount = **süreç başına**!) |
| `MPI_Gather` | parçaları kökte topla |
| `MPI_Allgather` | Gather + herkese dağıt |
| `MPI_Alltoall` | her süreç her sürece (devrik) |
| `MPI_Reduce` | SUM/MAX/MIN/PROD/MAXLOC ile tek değere indir |
| `MPI_Scan` | önek (prefix) indirgeme |
| `MPI_Barrier` | senkronizasyon |

*Kısa örnek (π):* `MPI_Bcast(&n,...)` ile n dağıt → her süreç kısmi toplam → `MPI_Reduce(SUM)`
ile birleştir. Birleştirme maliyeti manuel Send/Recv'e göre O(p)→O(log p) (p = süreç sayısı).

---

## 5. Doğal Paralellik (Embarrassingly Parallel)  *(bkz. 06_mpi_dogal.c)*

Tümüyle bağımsız parçalar, iletişim yok/çok az. Master-worker ile dağıt-topla.
- **Görüntü işleme:** her piksel bağımsız (kaydırma `x'=x+Δx`, döndürme `x'=x cosθ+y sinθ`).
- **Mandelbrot:** `z = z² + c`, |z|>2 olana kadar yineleme sayısı (renk). Dengesiz → dinamik atama iyi.
- **Monte Carlo:** rastgele nokta; karenin içinde daireye düşen oranı → `π ≈ 4·(içerideki/toplam)`.

---

## 6. Böl-Yönet (Divide & Conquer)  *(bkz. 07_mpi_bol_yonet.c)*

Problemi aynı formda alt problemlere böl, çöz, birleştir (ağaç). Örnekler:
- **Dizi toplama:** parçala → yerel topla → `Reduce` (ağaç birleştirme).
- **Bucket sort:** sayıları değer aralıklı kovalara ayır, her kovayı bir işlemci sıralar;
  sıralı kovalar birleşince dizi sıralı.
- **Sayısal integral:** dikdörtgen / **yamuk** / adaptive quadrature.
- **N-cisim:** naif O(N²); **Barnes-Hut** O(N log N) — uzak grupları kütle merkeziyle temsil
  (octree).

---

## 7. İş Hattı (Pipeline)  *(bkz. 08_mpi_pipeline.c)*

Problem seri aşamalara bölünür; her aşama bir süreç, komşusuyla (Pi-1, Pi+1) haberleşir.
Tipler: **1** (çok örnek akıtılır), **2** (bir eleman çok işlemden geçer), **3** (sonraki
aşama süreç bitmeden başlar).

```c
recv(&acc, Pi-1);  acc += number;  send(&acc, Pi+1);   // sayı toplama (Tip 1)
```
Örnekler: sayı toplama, insertion sort, Eratosten kalburu (asal eleme), geri yerine koyma
(üçgen denklem).

---

## 8. Senkron Hesaplamalar  *(bkz. 09_mpi_senkron.c)*

Süreçler bir noktada buluşur (engel), veri paylaşır, birlikte ilerler.
- **Barrier:** `MPI_Barrier` — herkes gelene dek bekler (ağaç/kelebek ile O(log p)).
- **Prefix-sum** ("daha önceki toplamlar"): `MPI_Scan`.
- **Jacobi yinelemesi:** doğrusal sistemi yineleyerek çözer; **köşegen baskınsa** yakınsar.
  Her adım: `xi = (bi − Σ aij·xj)/aii`, sonra `Allgather` + `Barrier`.
- **Isı dağılımı:** her nokta = 4 komşunun ortalaması; şeritlere böl + **hayalet (ghost)
  satır** komşularla değişilir (Isend/Irecv/Waitall).
- **Hücresel otomat (Hayat Oyunu):** 2-3 komşu yaşar, 3 komşulu boş hücre doğar, gerisi ölür.
- **Asenkron (chaotic) yineleme:** senkronizasyonu azaltmak için bazen eski veriyle çalışır.

---

## 9. Yük Dengeleme ve Sonlandırma  *(bkz. 10_mpi_yuk_dengeleme.c, 11_mpi_moore.c)*

Amaç işlemcileri meşgul tutmak (süre en yavaşa bağlı).
- **Statik:** round robin, rastgele, öz-yineli ikiye bölme, simulated annealing, genetik.
- **Dinamik:** merkezi **iş havuzu** (patron iş dağıtır, biten yenisini ister), merkezi olmayan/dağıtık.
  İş transferi: alıcı-başlatan (yüksek yük) / gönderici-başlatan (düşük yük).
- **Sonlandırma tespiti:** tüm süreçler yerel bitmiş + yolda mesaj yok. Algoritmalar: ack,
  **zincir** (tek/çift geçiş, siyah-beyaz jeton), ağaç, sabit enerji.
- **En kısa yol (Moore):** `dj = min(dj, di + w[i][j])`; iyileşen köşe FIFO kuyruğa eklenir.
  Paralel: patron mesafe dizisini tutar, işçiler köşe işleyip güncelleme bildirir.

---

## 10. Paylaşımlı Bellek — Pthreads  *(bkz. 12_pth_temeller.c, 13_pth_dizi_toplama.c)*

Thread'ler aynı bellek/değişkenleri paylaşır (süreçler ayrı). Tehlike: **yarış durumu**
(iki thread `x++` → kayıp güncelleme).
- **Kritik bölge + kilit (mutex):** `pthread_mutex_lock/unlock` — bir anda tek thread.
  Serileştirir, az olmalı.
- **Koşul değişkeni:** `pthread_cond_wait/signal` — koşul sağlanınca çalış (meşgul beklemeyi önler).
- **Semafor** (P: bekle-azalt / V: artır-bırak), **monitör**, **deadlock**, **trylock**.

```c
pthread_mutex_lock(&m);  sum += partial;  pthread_mutex_unlock(&m);   // güvenli ekleme
```

---

## 11. CUDA / GPU  *(bkz. 14–19)*

GPU throughput odaklı: binlerce basit çekirdek aynı işlemi farklı veriye (**SIMT**, 32'lik
**warp**). **Host** (CPU) yönetir, **device** (GPU) kernel çalıştırır.

**5 adım:** veri hazırla → `cudaMalloc` → `cudaMemcpy(H→D)` → `kernel<<<grid,block>>>` →
`cudaMemcpy(D→H)` + `cudaFree`. Kernel asenkron → `cudaDeviceSynchronize()`.

```c
int i = blockIdx.x*blockDim.x + threadIdx.x;   // global indeks
if (i < n) c[i] = a[i] + b[i];                 // daima sınır koruması
```

- **Grid-stride:** `for(; i<n; i += gridDim.x*blockDim.x)` — her thread çok eleman.
- **Bellek hiyerarşisi:** register > **shared** (`__shared__`, blok içi, hızlı) > global (yavaş)
  > constant. Optimizasyon = global erişimi azalt.
- **Coalesced erişim:** warp'taki ardışık thread → ardışık adres (maks bant genişliği).
- **`__syncthreads()`:** blok içi bariyer (if içinde çağırma → deadlock).
- **Tiled matmul:** A/B parçalarını shared'e yükle → global okuma N kat azalır.
- **Atomics:** `atomicAdd` yarış durumunu önler (histogram). Serileştirir.
- **Reduction:** ağaç deseni (her adım yarıya), log₂n adım, shared + `__syncthreads`.
- **Profilleme:** `cudaEvent` (gerçek kernel süresi; CPU saatleri asenkron yüzünden yanıltır).
- **Yük dengeleme:** dengesiz işte dinamik kuyruk (`atomicAdd` ile iş çek) statikten iyi.
- **CUDA + MPI:** her MPI rank bir GPU'ya (`cudaSetDevice`), sonuçlar `MPI_Allreduce` ile.

---

## Hızlı Hatırlatmalar (sınav)
- `S(p)=ts/tp`, Amdahl üst sınır `1/f`, `E_p=S/p`.
- MPI kolektif = "herkes ya da hiç"; Scatter `sendcount` = süreç başına.
- Pipeline 3 tip; Jacobi köşegen baskınlık şartı; ısı = 4 komşu ortalaması + ghost.
- Pthreads: yarış → mutex/kritik bölge. CUDA: global indeks + `if(i<n)`, warp=32, shared hızlı.
- GPU=SIMD, süper bilgisayar=MIMD.
