# Genel Notlar — Sınavda Sıfırdan Kod (MPI, Pthreads & CUDA)

Her fonksiyon için: **ne işe yarar**, parametreleri ve **somut bir örnek** (ne sonuç verir).

---

# MPI

MPI = **dağıtık bellek**, mesaj geçmeli model. Aynı program tüm süreçlerde çalışır (SPMD);
her sürecin bir **`rank`** (numarası) ve toplam **`size`** (süreç sayısı) vardır. Süreçler
ortak bellek paylaşmaz — veriyi yalnızca **mesajlaşarak** alışveriş eder.

**Başlık:** `#include <mpi.h>`  ·  **Çalıştırma:** `mpiexec -n 8 program.exe` → 8 süreç açar.

## MPI_Init / MPI_Finalize
MPI ortamını **açar / kapatır**. Init en başta (diğer MPI çağrılarından önce), Finalize en
sonda çağrılır.
```c
MPI_Init(&argc, &argv);   // argc/argv adresleri (MPI kendi argümanlarını ayıklar)
/* ... tüm MPI işleri ... */
MPI_Finalize();
```

## MPI_Comm_rank / MPI_Comm_size
Sürecin **kendi numarasını** (`rank`, 0..size-1) ve **toplam süreç sayısını** (`size`) verir.
`rank` ile "kim ne yapacak" ayrılır.
```c
int rank, size;
MPI_Comm_rank(MPI_COMM_WORLD, &rank);   // bu süreç kim? -> rank
MPI_Comm_size(MPI_COMM_WORLD, &size);   // kaç süreç var? -> size
```
**Örnek:** `mpiexec -n 4` → 4 süreç; her biri rank ∈ {0,1,2,3}, size=4 görür. `if (rank==0)`
ile yalnızca patron çalışır.

## MPI_Send / MPI_Recv (noktadan-noktaya)
Bir süreçten diğerine **veri gönderir / alır**. **Bloklanan:** Send mesaj yola çıkana, Recv
mesaj gelene kadar bekler.
```c
MPI_Send(buf, count, type, dest, tag, comm);
//  buf=verinin adresi(&x) · count=eleman sayısı · type=MPI_INT.. · dest=hedef rank
//  tag=mesaj etiketi (Send & Recv'de aynı olmalı) · comm=MPI_COMM_WORLD
MPI_Recv(buf, count, type, src, tag, comm, &status);
//  src=kaynak rank (MPI_ANY_SOURCE=herhangi biri) · status=MPI_Status (gelen mesaj bilgisi)
```
**Örnek:** rank 0 → rank 1'e bir tamsayı:
```c
int x;
if (rank == 0)      { x = 5; MPI_Send(&x, 1, MPI_INT, 1, 0, MPI_COMM_WORLD); }
else if (rank == 1) { MPI_Recv(&x, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, &status); /* x = 5 oldu */ }
```
`status.MPI_SOURCE` / `status.MPI_TAG` → gelen mesajın kaynağı / etiketi.

## Kolektif fonksiyonlar (TÜM süreçler çağırır)
"Herkes ya da hiç" — bir süreç çağırmazsa **deadlock**. Tek tek Send/Recv'den hızlı (O(log N)).

### MPI_Bcast — yayınla
root'taki veriyi **herkese kopyalar** (hepsi aynı veriyi alır). Kullanım: ortak parametre dağıtmak.
```c
MPI_Bcast(buf, count, type, root, comm);   // root = yayıncı rank (örn. 0)
```
**Örnek:** `MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);` → rank 0'daki `n` artık tüm süreçlerde aynı.

### MPI_Scatter — parçala-dağıt
root'taki diziyi eşit parçalara böler, **her sürece BİR parça** verir.
```c
MPI_Scatter(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, root, comm);
//          sendcount = HER SÜRECE düşen eleman (TOPLAM değil! — sık hata)
```
**Örnek:** rank 0'da `data[8]={10,20,30,40,50,60,70,80}`, 4 süreç, sendcount=2:
rank0 {10,20}, rank1 {30,40}, rank2 {50,60}, rank3 {70,80} alır.

### MPI_Gather — topla
Scatter'ın tersi: her sürecin parçasını **root'ta tek dizide** birleştirir.
**Örnek:** her süreç bir değer üretir, rank 0 hepsini `arr[size]`'e toplar:
`MPI_Gather(&deger, 1, MPI_INT, arr, 1, MPI_INT, 0, MPI_COMM_WORLD);`

### MPI_Reduce — indirge
Tüm süreçlerin verilerini bir **işlemle (op)** birleştirip **tek sonuç** üretir (root'ta).
op: `MPI_SUM / MPI_MAX / MPI_MIN / MPI_PROD / MPI_MAXLOC (değer+rank)`.
```c
MPI_Reduce(sendbuf, recvbuf, count, type, op, root, comm);
```
**Örnek:** her süreç `yerel = rank+1`; toplamı rank 0'da bul:
`MPI_Reduce(&yerel, &toplam, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);` → 4 süreçte toplam = 1+2+3+4 = 10.

### MPI_Allgather / MPI_Alltoall / MPI_Scan / MPI_Reduce_scatter
- **Allgather:** Gather + sonucu **herkese** dağıtır (hepsinde tam dizi).
- **Alltoall:** her süreç her sürece bir parça gönderir (matris **devriği** mantığı).
- **Scan:** önek (prefix) indirgeme — rank i, 0..i toplamını alır. Örn. değerler 1,1,1,1 → 1,2,3,4.
- **Reduce_scatter:** indirger, sonra sonucu parçalayıp dağıtır.

### MPI_Barrier — engel
Tüm süreçler bu noktaya **gelene dek bekler** (senkronizasyon).  `MPI_Barrier(MPI_COMM_WORLD);`

## Senkron / bloklanmayan
- **MPI_Ssend** — senkron gönder: alıcı almaya başlayınca döner.
- **MPI_Isend / MPI_Irecv** — bloklanmayan: hemen döner, `MPI_Request` verir (hesap–haberleşme örtüşmesi).
- **MPI_Wait / MPI_Waitall / MPI_Test** — Isend/Irecv tamamlandı mı? bekle / kontrol et.
- **MPI_Sendrecv** — gönder+al tek çağrıda, **deadlock'suz** (komşu değişimi için ideal).
```c
MPI_Request req; MPI_Status st;
MPI_Irecv(&x, 1, MPI_INT, src, 0, comm, &req);   // hemen döner
/* bu sırada hesap yap */
MPI_Wait(&req, &st);                              // x gelene kadar bekle
```

## MPI_Wtime — süre ölç
```c
double t0 = MPI_Wtime();   /* ... iş ... */   double sure = MPI_Wtime() - t0;   // saniye
```

## İskelet (SPMD master-slave)
```c
#include <mpi.h>
#include <stdio.h>
int main(int argc, char** argv)
{
    int rank, size;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rank == 0) { /* patron: veri dağıt / sonuç topla */ }
    else           { /* işçi: kendi parçasını işle */ }

    MPI_Finalize();
    return 0;
}
```

## MPI örnek algoritmaları (adım adım)

**π (sayısal integral):** [0,1] aralığı n dikdörtgene bölünür. Her süreç i = rank, rank+size,
… indeksli dikdörtgenlerin alanını (4/(1+x²)·step) toplar. Kısmi toplamlar Reduce(SUM) ile
rank 0'da birleşir = π.

**Standart sapma (vize):** (1) Scatter ile dizi parçalanır. (2) Her süreç yerel toplam. (3)
Reduce → genel toplam → ortalama (rank 0). (4) Bcast ile ortalama dağıtılır. (5) Her süreç
(xi−ort)² toplamı. (6) Reduce → genel kareli fark. (7) rank 0: /N + karekök = σ.

**Mandelbrot (doğal paralel):** Düzlem satırlara bölünür (iletişim yok). Her süreç kendi
piksellerinde z=z²+c yinelemesini |z|>2 ya da max'a kadar yapar, yineleme sayısını saklar.
Gather ile toplanır.

**Monte Carlo π:** Her süreç bağımsız N/p rastgele nokta atar, çeyrek daire içinde kalanı
sayar. Reduce(SUM) → toplam isabet. π ≈ 4·isabet/toplam.

**Monte Carlo integral:** Her süreç [x1,x2]'de rastgele x'lerde f(x) toplar; Reduce ile
birleşir; alan = ortalama·(x2−x1).

**Bucket sort:** Sayılar değer aralıklı kovalara ayrılır; kova i süreç i'ye gönderilir; her
süreç kendi kovasını sıralar; sıralı kovalar sırayla birleşince tüm dizi sıralı olur.

**N-body (O(N²)):** Cisimler süreçlere bölünür. Her zaman adımında: pozisyonlar Allgather ile
paylaşılır → her süreç kendi cisimlerine diğerlerinden kuvveti toplar (F=G·mₐ·m_b/r²) → hız ve
konum güncellenir. Tekrarla.

**Pipeline — sayı toplama (Tip 1):** Her süreç soldan birikimi alır, kendi sayısını ekler, sağa
iletir. Sonuç son süreçte.

**Pipeline — insertion sort (Tip 2):** Patron sayıları hatta tek tek besler. Her süreç gördüğü
EN BÜYÜK sayıyı tutar, küçüğü öne iletir. Sonunda her süreç bir sıralı değer tutar (azalan).

**Pipeline — Eratosten kalburu (Tip 2):** Patron 2..N'i hatta yollar. Her süreç ilk aldığı sayıyı
ASAL kabul eder, katlarını eler, kalanları öne iletir. Her süreçte bir asal birikir; terminator
ile biter.

**Pipeline — geri yerine koyma (Tip 3):** Üçgen denklem sistemi. Süreç i, x0..x(i-1)'i soldan
alıp sağa iletir, kendi xi'sini hesaplar: xi = (bi − Σ aij·xj)/aii, sağa iletir.

**Prefix-sum:** Her süreç değerini koyar; MPI_Scan(SUM) ile rank i, 0..i toplamını alır.

**Jacobi yinelemesi:** Her süreç bir bilinmeyen xi tutar. Her yinelemede xi = (bi − Σ_{j≠i}
aij·xj)/aii hesaplar; tüm x'ler Allgather ile güncellenir; Barrier. Köşegen baskınsa yakınsar.

**Isı dağılımı:** Izgara şeritlere bölünür. Her yinelemede komşu süreçlerle HAYALET (ghost)
satırlar değişilir (Isend/Irecv/Waitall); her iç nokta = 4 komşunun ortalaması.

**Hayat Oyunu (hücresel otomat):** Izgara şerit + hayalet satır. Her hücre 8 komşusuna göre
kural uygular (2-3 yaşar; 3 komşulu boş hücre doğar; gerisi ölür). Her nesil senkron.

**Yük dengeleme (iş havuzu):** Patron havuzu tutar. İşçi iş ister (REQUEST), patron iş yollar
(TASK). İşçi büyük işi parçalar, kalanı geri yollar (SPLIT). Havuz boşalınca EXIT. Dinamik denge.

**Moore (en kısa yol):** Patron mesafe dizisi + köşe kuyruğu tutar. İşçiye köşe + mesafeler
yollar; işçi komşuları tarar (dj = min(dj, di+w[i][j])), iyileşmeyi bildirir (UPDATE); patron
günceller, köşeyi kuyruğa ekler. Kuyruk boş + işçi yoksa biter.

---

# PTHREADS

Pthreads = **paylaşımlı bellek**. Thread'ler AYNI bellek uzayını ve ortak (global) değişkenleri
paylaşır → veri paylaşmak için mesaj gerekmez, ama paylaşılan veriye erişimi **kilitle korumak**
gerekir (yarış durumu).

**Başlık:** `#include <pthread.h>`  ·  **Derleme:** `-pthread` (CLion'da `Threads::Threads`).
**Tipler:** `pthread_t` (thread handle), `pthread_mutex_t` (kilit), `pthread_cond_t` (koşul değişkeni).

## Thread fonksiyonu imzası (ZORUNLU)
Bir thread'in çalıştıracağı fonksiyon **`void*` döner, `void*` alır** — başka türlü olamaz.
```c
void* worker(void* arg)
{
    long id = (long)arg;     // arg'ı kullanmak için doğru tipe cast et
    /* ... */
    return NULL;             // (veya bir sonuç işaretçisi)
}
```

## pthread_create / pthread_join
**create** yeni bir thread başlatır (fonksiyonu çalıştırmaya başlar). **join** o thread bitene
kadar ana thread'i **bekletir** (senkronizasyon + kaynakların geri alınması).
```c
pthread_t t;
pthread_create(&t, NULL, worker, arg);   // &handle, attr(NULL=varsayılan), fonksiyon, void* arg
pthread_join(t, NULL);                    // t bitene kadar bekle (2. param: dönüş değeri, NULL)
```
**Örnek:** 4 işçi başlat, hepsini bekle:
```c
pthread_t th[4];
for (long i = 0; i < 4; i++) pthread_create(&th[i], NULL, worker, (void*)i);
for (int i = 0; i < 4; i++)  pthread_join(th[i], NULL);
```

## Mutex (kritik bölge) — yarış durumunu önler
İki thread paylaşılan `x`'i aynı anda artırırsa güncelleme kaybolur. **mutex**, kritik bölgeye
bir anda tek thread sokar.
```c
pthread_mutex_t m;
pthread_mutex_init(&m, NULL);   // kur
pthread_mutex_lock(&m);         // kilidi al (başkası tutuyorsa bekle)
sum = sum + 1;                  // KRİTİK BÖLGE (güvenli)
pthread_mutex_unlock(&m);       // kilidi bırak
pthread_mutex_destroy(&m);      // yok et
```
**Örnek:** kilitsiz `sum++` (8 thread × 1M) → beklenenden AZ çıkar (kayıp güncelleme); mutex'le
→ tam doğru sonuç.

## Koşul değişkeni (signal / wait)
Bir thread bir koşulun sağlanmasını **CPU'yu boşa harcamadan (uyuyarak)** bekler; başka thread
koşulu sağlayınca **uyandırır**.
```c
// BEKLEYEN:
pthread_mutex_lock(&m);
while (!hazir)                  // 'if' değil 'while' (sahte uyanma + kaçan sinyal için)
    pthread_cond_wait(&c, &m);  // kilidi BIRAKIP uyur; sinyalde kilidi GERİ alıp uyanır
pthread_mutex_unlock(&m);
// UYANDIRAN:
pthread_mutex_lock(&m);
hazir = 1;                      // önce koşulu sağla
pthread_cond_signal(&c);        // sonra uyandır (hepsi için: pthread_cond_broadcast)
pthread_mutex_unlock(&m);
```

## trylock — bloklamadan dene
```c
if (pthread_mutex_trylock(&m) == 0) { /* aldı */ pthread_mutex_unlock(&m); }
else { /* EBUSY: meşgul, beklemeden döndü (deadlock önlemeye yarar) */ }
```

## pthread_detach — ayrılan thread
`pthread_detach(t);` → thread join GEREKTİRMEZ; bitince kaynağını kendi temizler (artık join
edilemez). "Ateşle-unut" işler için. (Semafor: derste kavramsaldır; Pthreads'te hazır sayaç
semaforu yok — POSIX'in ayrı `sem_t`/`sem_wait`/`sem_post` API'si var.)

## Örnek algoritma: kilitli dizi toplama
n thread, paylaşılan `global_index` ve `sum`. Her thread döngüde: **mutex al → sıradaki indeksi
oku, global_index++ → mutex bırak →** o elemanı kendi yerel toplamına ekler. İndeks dizi boyutunu
aşınca durur; sonra **mutex altında** yerel toplamını ortak `sum`'a ekler. (Ortak değişkenler
yalnızca kritik bölgede değişir → yarış yok.)

```c
#define N 8
pthread_t t[N];
int ids[N];
for (int i = 0; i < N; i++) { ids[i] = i; pthread_create(&t[i], NULL, worker, &ids[i]); }
for (int i = 0; i < N; i++) pthread_join(t[i], NULL);
// SIK HATA: pthread_create(..., &i) — hepsi aynı i'yi görür. Ayrı ids[] kullan.
```

---

# CUDA

CUDA = GPU'da **binlerce thread**, aynı işlemi farklı veriye (SIMT). **Host** (CPU) akışı yönetir,
belleği ayırır/kopyalar, kernel'i başlatır; **Device** (GPU) kernel'i çalıştırır.

**Başlık:** `#include <cstdio>` (CUDA runtime `.cu`'da otomatik gelir).

## Fonksiyon nitelikleri (kimden çağrılır / nerede çalışır)
- `__global__` : **host'tan** çağrılır, **device'ta** çalışır → **kernel**; `<<<...>>>` ile başlatılır, dönüş `void`.
- `__device__` : device'tan çağrılır, device'ta çalışır (kernel içi yardımcı; host'tan çağrılamaz).
- `__host__` : CPU fonksiyonu (nitelik yazılmazsa varsayılan budur).

## Yerleşik indeks değişkenleri
`threadIdx.x` (blok içi sıra) · `blockDim.x` (blok başına thread) · `blockIdx.x` (blok no) ·
`gridDim.x` (toplam blok). 2B/3B için `.y`, `.z`.

## Kernel + global indeks
Her thread, dizinin tek bir elemanını işler. Benzersiz indeks:
```c
__global__ void vadd(const float* a, const float* b, float* c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // benzersiz global indeks
    if (i < n)                                       // SINIR KORUMASI (şart — fazla thread'i eler)
        c[i] = a[i] + b[i];
}
```

## Başlatma sözdizimi
```c
kernel<<<BLOK_SAYISI, BLOK_BASINA_THREAD>>>(args);   // 1. = kaç blok, 2. = blok başına thread
```
**Örnek:** `<<<3, 4>>>` = 3 blok × 4 thread = 12 thread. (Tek grid; "kaç grid" parametresi yok.)

## 2B indeksleme (matris / görüntü) — dim3
```c
dim3 block(16, 16);                        // 16×16 = 256 thread / blok
dim3 grid((W + 15) / 16, (H + 15) / 16);   // her boyutta yukarı yuvarla
kernel<<<grid, block>>>(...);
// kernel içinde:
int col = blockIdx.x * blockDim.x + threadIdx.x;   // sütun (x)
int row = blockIdx.y * blockDim.y + threadIdx.y;   // satır (y)
if (row < H && col < W) C[row * W + col] = /* ... */;
```

## Bellek yönetimi (5 adım) — ne yapar
GPU'nun belleği CPU'nunkinden AYRI; veriyi elle kopyalamak gerekir.
```c
size_t bytes = n * sizeof(float);                       // bayt = eleman × tip boyutu
float* d_a;
cudaMalloc(&d_a, bytes);                                // 1) device'ta yer aç (DİKKAT: &d_a)
cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice);    // 2) veriyi GPU'ya kopyala (H->D)
int threads = 256, blocks = (n + threads - 1) / threads;
vadd<<<blocks, threads>>>(d_a, d_b, d_c, n);            // 3) kernel'i başlat
cudaDeviceSynchronize();                                // 4) kernel bitsin (printf/hata için)
cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost);    // 5) sonucu geri al (D->H)
cudaFree(d_a);                                          //    belleği bırak
```
Adlandırma: `h_` host, `d_` device pointer'ı. `cudaMemcpy(dst, src, bytes, yön)`.

## Shared memory + __syncthreads
`__shared__` = **blok içi paylaşımlı, çok hızlı** bellek. Yavaş global belleği tekrar tekrar
okumak yerine, bloktaki thread'ler veriyi bir kez shared'e yükler, oradan defalarca okur.
```c
__shared__ float tile[256];
tile[threadIdx.x] = g[threadIdx.x];   // global'den shared'e yükle
__syncthreads();                      // TÜM thread'ler yüklemeyi bitirsin (blok içi bariyer)
float v = tile[threadIdx.x] + tile[(threadIdx.x + 1) % 256];   // artık shared'den hızlı oku
// UYARI: __syncthreads()'i if/koşul içinde çağırma -> deadlock
```

## Atomik işlemler — yarış durumunu önler
Çok thread aynı bellek konumunu güncellerse sonuç bozulur. atomik işlem güncellemeyi **bölünmez**
yapar.
```c
atomicAdd(&hist[idx], 1);   // güvenli artırım (örn. histogram)
atomicMax(&m, val);         // bölünmez maksimum (atomicMin de var)
atomicCAS(&x, eski, yeni);  // compare-and-swap: x==eski ise x=yeni
```

## cudaEvent — GPU süresi ölç
Kernel asenkron olduğu için CPU saati (`clock()`) yanıltır; GPU süresini cudaEvent ölçer.
```c
cudaEvent_t s, e;
cudaEventCreate(&s); cudaEventCreate(&e);
cudaEventRecord(s);
kernel<<<g, b>>>(...);
cudaEventRecord(e);
cudaEventSynchronize(e);            // e olayına kadar bekle
float ms;  cudaEventElapsedTime(&ms, s, e);   // s..e arası süre (ms)
// (cudaEventDestroy ders kaynaklarında geçmez; eventler program bitince OS'a bırakılır)
```

## Diğer
- `cudaMemset(d_ptr, 0, bytes);` — device belleğini bir değerle doldur (örn. histogramı sıfırla).
- `cudaMemcpyToSymbol(device_global, &h_val, sizeof(int));` — `__device__` global değişkene kopyala.
- Hata: `cudaGetLastError()` (kernel başlatma), `cudaDeviceSynchronize()` (çalışma-zamanı),
  `cudaGetErrorString(err)` (kodu metne çevirir).

---

# EKSTRA

## 1) Global indeks tablosu
`blockDim.x = 4` ve 3 blok için (yani `<<<3, 4>>>`),  `i = blockIdx.x*blockDim.x + threadIdx.x`:

| blok (blockIdx.x) | threadIdx.x | global `i` |
|---|---|---|
| 0 | 0, 1, 2, 3 | 0, 1, 2, 3 |
| 1 | 0, 1, 2, 3 | 4, 5, 6, 7 |
| 2 | 0, 1, 2, 3 | 8, 9, 10, 11 |

Her thread benzersiz bir `i` alır → dizinin bir elemanını işler.

## 2) Blok sayısını yukarı yuvarlama
```
blocks = (n + threads - 1) / threads        // = ceil(n / threads)
```
- **Neden:** `n / threads` tam bölmesi aşağı yuvarlar → son eksik blok kapsanmaz. `+ (threads-1)`
  bölmeyi yukarı yuvarlar.
- **Örnek:** n=1000, threads=256 → `(1000+255)/256 = 4 blok` (=1024 thread). 1000'i kapsar;
  fazladan 24 thread `if(i<n)` ile elenir.

## 3) Grid-stride hesabı
```c
int i      = blockIdx.x * blockDim.x + threadIdx.x;   // başlangıç
int stride = gridDim.x  * blockDim.x;                 // grid'deki TOPLAM thread sayısı
for (; i < n; i += stride)                            // her thread çok eleman işler
    c[i] = a[i] + b[i];
```
- **Örnek:** 8 thread (stride=8), n=20 → thread 0: 0,8,16 ; thread 1: 1,9,17 ; … ; thread 7: 7,15.
- Az thread'le büyük diziyi işler; kaç thread başlatırsan başlat doğru çalışır.
