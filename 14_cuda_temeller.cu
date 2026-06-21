/*
 * 14_cuda_temeller.cu — CUDA Temelleri
 * Kaynaklar: 18-CUDA_Uygulamali_Colab.ipynb, 19-CUDA_Paralel_Hesaplama.pdf
 *
 * --- TEORİ ---
 * GPU throughput odaklıdır: binlerce basit çekirdek aynı işlemi farklı veriye uygular
 * (SIMT). Host (CPU) akışı yönetir, belleği ayırır/kopyalar, kernel'i başlatır; device
 * (GPU) kernel'leri çalıştırır.
 *
 * Fonksiyon nitelikleri (kimden ÇAĞRILIR / nerede ÇALIŞIR):
 *   __global__ : HOST'tan çağrılır, DEVICE'ta çalışır. "Kernel" budur; <<<grid,block>>>
 *                ile başlatılır ve dönüş tipi void olmalıdır.
 *   __device__ : DEVICE'tan çağrılır, DEVICE'ta çalışır. Yalnızca kernel'lerin (veya başka
 *                __device__ fonksiyonların) içinden çağrılabilir; host'tan çağrılamaz.
 *                (Örn. kernel'in kullandığı yardımcı fonksiyon — bkz. 18'deki do_work.)
 *   __host__   : HOST'tan çağrılır, HOST'ta (CPU) çalışır. Nitelik yazılmazsa VARSAYILAN
 *                budur; sıradan C/C++ fonksiyonları __host__'tur.
 *   __host__ __device__ : ikisi birden — hem CPU hem GPU için derlenir, her ikisinden çağrılır.
 *
 * 5 adımlık iş akışı: 1) host'ta veri hazırla, 2) cudaMalloc ile device belleği ayır,
 * 3) cudaMemcpy ile Host->Device kopyala, 4) kernel<<<grid,block>>> başlat, 5) sonucu
 * Device->Host kopyala + cudaFree.
 *
 * cudaDeviceSynchronize(): Kernel başlatma ASENKRONDUR — CPU, kernel'i başlatıp GPU işi
 * bitmeden hemen devam eder (CPU ve GPU paralel çalışır). Bu çağrı CPU'yu, başlatılmış tüm
 * GPU işleri bitene dek BEKLETİR (host-GPU bariyeri). Gerekli olduğu yerler: (a) kernel içi
 * printf çıktısını görmek (tampon sync'te boşalır), (b) asenkron kernel hatasını yakalamak.
 * NOT: cudaMemcpy (D->H) zaten bloklayıcıdır ve önceki GPU işini bekler; kernel'den sonra
 * hemen kopyalıyorsan ayrıca sync şart değildir. Aşırı kullanım CPU-GPU paralelliğini bozar.
 *
 * --- THREAD HİYERARŞİSİ VE İNDEKSLEME ---
 * Thread'ler hiyerarşiktir: grid -> bloklar -> thread'ler. Yerleşik değişkenler:
 *   threadIdx : thread'in KENDİ BLOĞU içindeki sırası
 *   blockDim  : bir bloktaki thread sayısı
 *   blockIdx  : bloğun grid içindeki sırası
 *   gridDim   : grid'deki toplam blok sayısı
 *
 * Başlatma sözdizimi: kernel<<<BLOK_SAYISI, BLOK_BASINA_THREAD>>>(...). 1. sayı grid'in kaç
 * BLOK içerdiğidir (gridDim), 2. sayı her bloktaki THREAD sayısıdır (blockDim). Her başlatma
 * TEK bir grid'dir ("kaç grid" diye bir parametre YOKTUR). Örn. <<<3, 4>>> = 3 blok x 4
 * thread = 12 thread. Yani "blockDim.x=4 ve 3 blok" demek <<<3, 4>>> demektir.
 *
 * .x / .y / .z bileşenleri: grid ve bloklar 1B/2B/3B tanımlanabilir (dim3 tipi), bu yüzden
 * her değişkenin x, y, z bileşeni vardır. 1B problemde (vektör) sadece .x; 2B'de
 * (matris/görüntü) .x ve .y; 3B'de (hacim) .x, .y, .z kullanılır. Örn. <<<3,4>>> 1B'dir,
 * yalnızca .x anlamlıdır; matris çarpımında .x (sütun) ve .y (satır) birlikte kullanılır.
 *
 * Global indeks (1B): i = blockIdx.x * blockDim.x + threadIdx.x
 *   = (önümdeki blokların toplam thread sayısı) + (kendi blok-içi sıram).
 *   blockDim.x = 4 (blok başına 4 thread) ve 3 blok için (yani <<<3, 4>>>):
 *     Blok 0: threadIdx 0,1,2,3 -> i = 0,1,2,3
 *     Blok 1: threadIdx 0,1,2,3 -> i = 4,5,6,7
 *     Blok 2: threadIdx 0,1,2,3 -> i = 8,9,10,11
 *   Böylece her thread benzersiz bir i alır -> c[i] = a[i] + b[i].
 *
 * Blok çalışma SIRASI belirsizdir: GPU blokları SM'lere keyfi sırada dağıtıp eşzamanlı
 * çalıştırır; bu yüzden printf çıktısının blok sırası karışık çıkar ve her çalıştırmada
 * değişebilir (blok-içi thread'ler aynı warp'ta olduğundan genelde sıralı görünür). Blok
 * sırasına GÜVENME — doğruluk indekslemeye dayanır. (Blokların bağımsızlığı ölçeklenebilirliği sağlar.)
 *
 * Sınır koruması if(i<n): thread'ler tam bloklar halinde başlatılır; blok boyutu sabittir
 *   (örn. 256) ve blok sayısı yukarı yuvarlanır: blocks = (n + 255) / 256. Bu genelde
 *   n'den FAZLA thread başlatır. Örn. n=1000 -> 1024 thread; son 24 thread dizi dışını
 *   gösterir. if(i<n) olmazsa bellek-dışı erişim (çökme) olur -> DAİMA sınır koruması.
 *
 * Grid-stride döngü: az sayıda thread başlatıp her thread'e BİRDEN ÇOK eleman işletmek için.
 *   stride = gridDim.x * blockDim.x (grid'deki TOPLAM thread sayısı). Her thread
 *   i, i+stride, i+2*stride, ... elemanlarını işler. Örn. 8 thread (stride=8), n=20:
 *     thread 0 -> 0, 8, 16 ;  thread 1 -> 1, 9, 17 ;  ... ;  thread 7 -> 7, 15
 *   Avantaj: esnek başlatma (kaç thread olursa olsun doğru çalışır) + doğal yük dengesi +
 *   ardışık atlama sayesinde coalesced (birleştirilmiş) erişim korunur.
 *
 * Alıştırmalar (kaynak 18/19): vektör çıkarma, SAXPY (y=a*x+y), eleman çarpımı.
 *
 * Çalıştırma: Visual Studio toolchain'li CMake profili (VS-CUDA) ile derlenip
 * doğrudan çalıştırılır.
 */

#include <cstdio>
#include <cstdlib>

/* Her CUDA çağrısını saran hata kontrol makrosu (kaynak 18). */
#define CUDA_CHECK(call)                                                  \
    do                                                                    \
    {                                                                     \
        cudaError_t e = (call);                                           \
        if (e != cudaSuccess)                                             \
        {                                                                 \
            printf("CUDA hata %s:%d: %s\n", __FILE__, __LINE__,           \
                   cudaGetErrorString(e));                                \
            exit(1);                                                      \
        }                                                                 \
    } while (0)

/* Hello: her thread kendi indeksini yazar. */
__global__ void hello_kernel()
{
    int id = threadIdx.x;
    printf("selam, ben thread %d\n", id);
}

/* Block/grid global indeksini gösterir. */
__global__ void whoami_kernel()
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    printf("blok %d, yerel %d -> global i = %d\n", blockIdx.x, threadIdx.x, i);
}

/* Vektör toplama: c = a + b (her thread bir eleman). */
__global__ void vadd_kernel(const float* a, const float* b, float* c, const int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        c[i] = a[i] + b[i];
    }
}

/* Grid-stride vektör toplama: her thread birden çok eleman işler. */
__global__ void vadd_stride_kernel(const float* a, const float* b, float* c, const int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (; i < n; i += stride)
    {
        c[i] = a[i] + b[i];
    }
}

/* Alıştırma: vektör çıkarma. */
__global__ void vsub_kernel(const float* a, const float* b, float* c, const int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        c[i] = a[i] - b[i];
    }
}

/* Alıştırma: SAXPY  y = alpha * x + y. */
__global__ void saxpy_kernel(const float alpha, const float* x, float* y, const int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        y[i] = alpha * x[i] + y[i];
    }
}

/* Alıştırma: eleman bazlı çarpım. */
__global__ void vmul_kernel(const float* a, const float* b, float* c, const int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        c[i] = a[i] * b[i];
    }
}

/* NE YAPAR: 1 blok × 8 thread başlatır; her thread kendi threadIdx.x'ini yazar (8 satır, sırası
   karışık olabilir). cudaDeviceSynchronize ile kernel printf'i ekrana basılır. */
static void demo_hello()
{
    printf("\n===== Hello kernel =====\n");
    hello_kernel<<<1, 8>>>();          /* 1 blok, 8 thread */
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    fflush(stdout);
}

/* NE YAPAR: <<<3,4>>> = 3 blok × 4 thread = 12 thread; her thread blok/yerel/global indeksini
   yazar (global i = 0..11). Blok sırası belirsiz olduğundan çıktı sırası karışık olur. */
static void demo_index()
{
    printf("\n===== Block / grid indeksleme =====\n");
    whoami_kernel<<<3, 4>>>();         /* 3 blok x 4 thread = 12 thread */
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    fflush(stdout);
}

/* NE YAPAR: ~1M elemanlı a=1.0, b=2.0 vektörlerini GPU'da toplar (5 adım: malloc → memcpy H→D →
   kernel → sync → memcpy D→H → free). Sonuç c[i]=3.0 beklenir. */
static void demo_vector_add()
{
    printf("\n===== Vektor toplama (5 adim) =====\n");
    int n = 1 << 20;                   /* ~1M eleman */
    size_t bytes = n * sizeof(float);

    float* h_a = (float*)malloc(bytes);
    float* h_b = (float*)malloc(bytes);
    float* h_c = (float*)malloc(bytes);
    for (int i = 0; i < n; i++)
    {
        h_a[i] = 1.0f;
        h_b[i] = 2.0f;
    }

    float* d_a;
    float* d_b;
    float* d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;   /* yukarı yuvarla */
    vadd_kernel<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
    printf("c[0]=%.1f  c[n-1]=%.1f  (beklenen 3.0)\n", h_c[0], h_c[n - 1]);
    fflush(stdout);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    free(h_a);
    free(h_b);
    free(h_c);
}

/* NE YAPAR: ~4M elemanlı vektör toplamayı BİLEREK az thread'le (64 blok × 128 = 8192) grid-stride
   ile yapar; her thread çok eleman işler. Sonuç yine c[i]=3.0 (az thread'le büyük dizi kapsanır). */
static void demo_grid_stride()
{
    printf("\n===== Grid-stride vektor toplama =====\n");
    int n = 1 << 22;                   /* ~4M eleman */
    size_t bytes = n * sizeof(float);

    float* h_a = (float*)malloc(bytes);
    float* h_b = (float*)malloc(bytes);
    float* h_c = (float*)malloc(bytes);
    for (int i = 0; i < n; i++)
    {
        h_a[i] = 1.0f;
        h_b[i] = 2.0f;
    }

    float* d_a;
    float* d_b;
    float* d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    /* bilerek az thread: 64 blok x 128, grid-stride ile 4M elemani isler */
    vadd_stride_kernel<<<64, 128>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
    printf("c[0]=%.1f  c[n-1]=%.1f  (beklenen 3.0)\n", h_c[0], h_c[n - 1]);
    fflush(stdout);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    free(h_a);
    free(h_b);
    free(h_c);
}

/* NE YAPAR: x=3.0, y=2.0 vektörlerinde üç alıştırma: çıkarma (3−2=1), eleman çarpımı (3·2=6),
   SAXPY y=2·x+y (2·3+2=8). İlk elemanları yazdırıp beklenenle karşılaştırır. */
static void demo_exercises()
{
    printf("\n===== Alistirmalar: cikarma, SAXPY, carpim =====\n");
    int n = 1 << 20;
    size_t bytes = n * sizeof(float);

    float* h_x = (float*)malloc(bytes);
    float* h_y = (float*)malloc(bytes);
    float* h_out = (float*)malloc(bytes);
    for (int i = 0; i < n; i++)
    {
        h_x[i] = 3.0f;
        h_y[i] = 2.0f;
    }

    float* d_x;
    float* d_y;
    float* d_out;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_y, bytes));
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    /* çıkarma: 3 - 2 = 1 */
    vsub_kernel<<<blocks, threads>>>(d_x, d_y, d_out, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    printf("cikarma  c[0]=%.1f (beklenen 1.0)\n", h_out[0]);

    /* eleman çarpımı: 3 * 2 = 6 */
    vmul_kernel<<<blocks, threads>>>(d_x, d_y, d_out, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));
    printf("carpim   c[0]=%.1f (beklenen 6.0)\n", h_out[0]);

    /* SAXPY: y = 2*x + y = 2*3 + 2 = 8 (d_y guncellenir) */
    saxpy_kernel<<<blocks, threads>>>(2.0f, d_x, d_y, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_out, d_y, bytes, cudaMemcpyDeviceToHost));
    printf("saxpy    y[0]=%.1f (beklenen 8.0)\n", h_out[0]);
    fflush(stdout);

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_out));
    free(h_x);
    free(h_y);
    free(h_out);
}

int main()
{
    demo_hello();
    demo_index();
    demo_vector_add();
    demo_grid_stride();
    demo_exercises();
    return 0;
}
