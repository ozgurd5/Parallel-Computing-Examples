# Paralel Hesaplama — Çalışma Planı

> Bu bir **plan** dosyasıdır; konu anlatımı içermez.
> - Pür-teori → `01_temel_kavramlar.md`
> - Kodlu konuların teorisi → ilgili kaynak dosyasının **baş yorum bloğunda** (Türkçe)
> Etiketler: `[demo]` fonksiyon kullanımı · `[örnek]` kodlanmış örnek · `[problem]` kaynaktaki problem ·
> `[Lab]` `[Keşif]` `[Ödev]` `[Alıştırma]` `[Mini]` kaynaktaki uygulamalı görevler.
> ("kodlanmadı" notu: kaynakta geçen ama bu projede kodlanmamış örnek/teori.)

## Çalışma yöntemi
- **Yapı C (konu-modülü):** Düz/klasörsüz, numara önekli. Konu başına tek dosya; üstte
  Türkçe teori bloğu + altında demo/problem fonksiyonları, `main`'den sırayla çağrılır.
- **Yorumlar/çıktılar Türkçe; sadece değişken/fonksiyon adları İngilizce. Allman brace + snake_case. Her printf sonrası `fflush(stdout)`.**
- **Sıra:** MPI → Pthreads → CUDA. Çalıştırma: CLion (MinGW: MPI+Pthread; CUDA: VS profili).

---

## İçerik Envanteri (her öğe bir dosyada)

### `01_temel_kavramlar.md` — pür teori (kaynak 1, 2; vize S2/S3/S4)
- Paralel hesaplama tanımı ve amaçları
- Büyük mücadele problemleri: hava durumu tahmini, N-body (O(N²) vs O(N log N))
- Neden paralel: performans tarihi, güç/ısı duvarı, sinyal gecikmesi, çok çekirdek geçişi; Gill 1958
- Paralel toplama sözde-kodu (n=24, p=8 örneği; master-worker iki yöntem)
- Flynn taksonomisi (SISD/SIMD/MISD/MIMD) + örnek mimariler
- Von Neumann darboğazı, ortak/dağıtık bellek, önbellek (L1/L2/L3, Nehalem), çok çekirdek örnekleri (Intel/Xbox/PS3)
- Cluster, Beowulf, GPU öbekleri, ara bağlantı ağları, PVM/MPI, programlama yaklaşımları
- Hızlanma S(p); Amdahl; hızlanma üst sınırı; doğrusal/süperdoğrusal (alt-uzay arama)
- Verimlilik E_p; ölçeklenebilirlik (strong/weak); Gustafson
- `[örnek]` 1-bit sayma (2 versiyon, seri)
- `[problem]` Amdahl görüntü-işleme hesabı; Lidar timing (vize S2); Amdahl üst sınır

### `02_mpi_temeller.c` — kaynak 3, 5; vize S5  ✅ yazıldı
- `[demo]` hello (rank/size) · master→herkese (Send/Recv) · producer/consumer · tag+status · non-blocking (Isend/Irecv/Wait) · senkron (Ssend)
- `[problem]` vize S5: rastgele sayı → rank 0'da toplam
- teori (header): 6 fonksiyon, SPMD, master-slave, blocking, tag, communicator, datatype, static/dynamic process, MS-MPI kurulumu + machinefile, MPI_Wtime

### `03_mpi_kolektif.c` — kaynak 4, 6
- `[demo]` Bcast · Scatter · Gather · Reduce (SUM/MAX/MIN/PROD) · Allgather · Alltoall · Scan · Barrier
- `[örnek]` vektör toplama (Bcast+yerel+Reduce) [k4]; Scatter+Reduce kombinasyonu [k6]
- `[Keşif 1]` Scatter sendcount tuzağı · `[Keşif 2]` kolektif deadlock (if içinde) · `[Keşif 3]` MAX + ortalama + MAXLOC
- `[Lab]` Lab1.c: dağıt → kareni al → Gather; 4 ve 8 süreç testi

### `04_mpi_integral_pi.c` — kaynak 6, 7, 10
- `[problem]` π manuel (Send/Recv, n=100M) · π kolektif (Bcast/Reduce)
- teori: sayısal integral (Riemann/dikdörtgen-orta nokta); pi_calc.cpp [k10] referansı

### `05_mpi_stddev.c` — vize S1
- `[problem]` standart sapma: Scatter → yerel toplam → Reduce → ortalama Bcast → kareli fark → Reduce → karekök

### `06_mpi_dogal.c` — kaynak 9; Ödev 2
- `[örnek]` görüntü kaydırma · Mandelbrot (calc_pixel) · Monte Carlo π · Monte Carlo integral (f(x)=x²−3x)
  (boyutlandırma/döndürme: header teorisinde formül olarak var, kodlanmadı)
- `[Ödev 2]` doğal paralel program (seri → MPI, machinefile, MPI_Wtime) — **BİLEREK ATLANDI** (kullanıcı isteği, 2026-06-12)

### `07_mpi_bol_yonet.c` — kaynak 10
- `[örnek]` böl-yönet dizi toplama · bucket sort · sayısal integral yamuk · N-body O(N²) (F=ma, hız/pozisyon)
  (all-to-all matris devriği → 03_mpi_kolektif'te; adaptive quadrature / p·m kova versiyonu: kaynakta var, kodlanmadı)
- teori: Barnes-Hut octree, orthogonal recursive bisection

### `08_mpi_pipeline.c` — kaynak 11
- `[örnek]` sayı toplama (Tip1) · insertion sort (Tip2) · Eratosten kalburu (Tip2, terminator) · geri yerine koyma / lineer denklem (Tip3)
- teori: Tip 1/2/3, frekans filtresi örneği

### `09_mpi_senkron.c` — kaynak 12
- `[demo]` barrier · `[örnek]` prefix-sum (daha önceki toplamlar) · Jacobi yinelemesi (Allgather+Barrier) · ısı dağılımı (ghost points, blok/şerit) · hücresel otomat / Hayat Oyunu
- teori: barrier (sayaç/ağaç/kelebek), forall, Sendrecv/deadlock, asenkron (chaotic) yineleme

### `10_mpi_yuk_dengeleme.c` — kaynak 13, 14
- `[problem]` merkezi iş havuzu (patron-işçi, SPLIT_TAG ile iş bölme) [k13]
- `[örnek]` çizgi yapısında yük dengeleme
- teori: statik (round robin/random/recursive bisection/SA/genetik), dinamik (merkezi/dağıtık), receiver/sender-initiated, ağaç dengeleme, sonlandırma tespiti (ack/zincir tek-çift/ağaç/sabit enerji)

### `11_mpi_moore.c` — kaynak 14, 15
- `[problem]` Moore seri (FIFO kuyruk) · Moore paralel (master-slave iş havuzu)
- teori: çizge gösterimi (komşuluk matrisi/listesi), Moore vs Dijkstra

### `12_pth_temeller.c` — kaynak 16
- `[demo]` create/join · race condition (kilitsiz x++) · mutex (kritik bölge) · koşul değişkeni (signal/wait) · trylock
  (detached thread: teoride header'da anlatılır, ayrı demo yok)
- teori: süreç vs thread, fork-join, thread-safe, kod yeniden sıralama, semafor (P/V, binary/counting), monitör, deadlock

### `13_pth_dizi_toplama.c` — kaynak 16, 17
- `[problem]` kilitli dizi toplama (global_index + mutex, 10 thread)

### `14_cuda_temeller.cu` — kaynak 18, 19
- `[demo]` hello kernel · block/grid index · vector add · grid-stride · CUDA_CHECK
- `[Alıştırma]` vektör çıkarma · SAXPY · eleman çarpımı · threads 128/256/512 · grid-stride tek blok · if(i<n) kaldırıp gözlem

### `15_cuda_bellek.cu` — kaynak 18, 19
- `[demo]` shared memory (shift_avg, __syncthreads) · CPU vs GPU zamanlama (cudaEvent)
- teori: bellek hiyerarşisi, coalescing, occupancy/warp/divergence, profiling (Nsight)

### `16_cuda_matmul.cu` — kaynak 18, 19
- `[örnek]` matmul naive (2D index) · matmul tiled (shared memory)
- `[Alıştırma]` N=512 naive vs tiled süre karşılaştırması

### `17_cuda_atomics_reduction.cu` — kaynak 18, 19
- `[örnek]` histogram (atomicAdd) · reduction (ağaç)
- `[Alıştırma]` shared-mem histogram · çok-bloklu reduction

### `18_cuda_yuk_dengeleme.cu` — kaynak 18, 19
- `[örnek]` statik vs dinamik (atomic kuyruk) yük dengeleme
- `[Alıştırma]` yük dağılımı/parça boyu tuning

### `19_cuda_mini_proje.cu` — kaynak 18, 19
- `[Mini]` Mandelbrot / Monte Carlo π / gri tonlama → CPU vs GPU hızlanma raporu
- teori: CUDA + MPI çoklu-GPU

---

## Kaynak kapsama haritası (19/19)
| # | Kaynak | Dosya |
|---|---|---|
| 1 | Hafta_1 | `01` |
| 2 | Hafta_2 | `01` |
| 3 | mpi_giris | `02` |
| 4 | mpi_2 kolektif | `03` |
| 5 | MPI örnek nb | `02` |
| 6 | Kolektif+π+Lab+Keşif | `03`, `04` |
| 7 | Pi nb | `04` |
| 8 | Vize (S1→05, S2/3/4→01, S5→02) | `05`, `01`, `02` |
| 9 | Doğal + Ödev2 | `06` |
| 10 | Böl-yönet, bucket, integral, N-body | `07`, `04` |
| 11 | Pipeline | `08` |
| 12 | Senkron, Jacobi, ısı, otomat | `09` |
| 13 | Yük dengeleme nb | `10` |
| 14 | Yük dengeleme, sonlandırma, Moore | `10`, `11` |
| 15 | Moore nb | `11` |
| 16 | Paylaşımlı bellek | `12` |
| 17 | Pthread lock nb | `13` |
| 18 | CUDA nb (11 örnek + alıştırma) | `14`–`19` |
| 19 | CUDA pdf + alıştırma + mini | `14`–`19` |
