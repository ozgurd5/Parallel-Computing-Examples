/*
 * 15_cuda_bellek.cu — CUDA Bellek Hiyerarşisi ve Performans
 * Kaynaklar: 18-CUDA_Uygulamali_Colab.ipynb, 19-CUDA_Paralel_Hesaplama.pdf
 *
 * --- TEORİ ---
 * Bellek hiyerarşisi (hızlı->yavaş, küçük->büyük):
 *   register   : thread'e özel, en hızlı, çok kısıtlı (yerel değişkenler).
 *   shared     : __shared__, blok içinde paylaşımlı, ~kB, çok hızlı (~100x).
 *   global     : cudaMalloc, GB, yavaş, tüm thread'ler erişir.
 *   constant   : __constant__, salt-okunur, cache'li.
 * Optimizasyon = yavaş (global) belleğe erişimi azaltmak.
 *
 * Coalesced (birleştirilmiş) erişim: bir warp'taki ARDIŞIK thread'ler ardışık adrese
 * erişirse donanım tek işlemde birleştirir -> maksimum bant genişliği. Dağınık/atlamalı
 * erişimde bant genişliği çöker. Veri düzeni bu yüzden kritiktir.
 *
 * __syncthreads(): blok içi TÜM thread'leri bekleten bariyer. Yükleme bitmeden okuma
 * yapılmasın diye gerekli. UYARI: if içinde koşullu çağırma -> kilitlenme.
 *
 * Performans: warp = 32 thread (blok boyutunu 32'nin katı seç). Occupancy = SM'deki
 * aktif warp oranı, bellek gecikmesini gizler. Warp divergence (warp içi if/else
 * ayrışması) iki yolu da çalıştırır, yavaşlatır. Profilleme: cudaEvent (gerçek kernel
 * süresi; CPU saatleri asenkron yüzünden yanıltır), Nsight.
 *
 * Bu dosya: 1) shared memory + __syncthreads (komşu ortalaması), 2) CPU vs GPU
 * zamanlama (cudaEvent).
 */

#include <cstdio>
#include <cstdlib>
#include <ctime>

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

#define TILE_N 16

/* NE YAPAR: out[t] = (g[t] + g[t+1]) / 2 — her elemanın bir sonraki komşusuyla ortalaması
   (son eleman başa döner: (t+1) % TILE_N).
   NASIL ÇALIŞIR: bloktaki TÜM thread'ler önce g'yi shared belleğe (tile) yükler; __syncthreads
   ile herkesin yüklemeyi bitirmesi beklenir; sonra her thread komşu elemanı YAVAŞ global yerine
   HIZLI shared'den okur. Amaç: shared memory'nin global belleğe göre çok hızlı olduğunu göstermek.
   Örnek: girdi 0,1,2,...,15 -> çıktı 0.5, 1.5, ..., 14.5, 7.5 (out[0..14]=t+0.5 artar; son out[15]
   sarmayla (15+0)/2 = 7.5). */
__global__ void shift_avg_kernel(const float* g, float* out)
{
    __shared__ float tile[TILE_N];
    int t = threadIdx.x;

    tile[t] = g[t];                 /* global'den shared'e yükle */
    __syncthreads();                /* tüm yüklemeler bitsin */
    out[t] = 0.5f * (tile[t] + tile[(t + 1) % TILE_N]);   /* komşu ortalaması */
}

/* Zamanlama için kernel: c = a + b (her thread bir eleman). */
__global__ void vadd_kernel(const float* a, const float* b, float* c, const int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        c[i] = a[i] + b[i];
    }
}

/* NE YAPAR: 16 elemanlı diziyi (0..15) GPU'ya kopyalar, shift_avg_kernel'i TEK blokla (her
   thread bir eleman) çalıştırır, sonucu geri alıp yazdırır. shared memory + __syncthreads
   kullanımını gösterir. */
static void shared_memory_demo()
{
    printf("\n===== Shared memory + __syncthreads =====\n");
    float h[TILE_N];
    for (int i = 0; i < TILE_N; i++)
    {
        h[i] = (float)i;
    }

    float* d;
    float* o;
    CUDA_CHECK(cudaMalloc(&d, sizeof(h)));
    CUDA_CHECK(cudaMalloc(&o, sizeof(h)));
    CUDA_CHECK(cudaMemcpy(d, h, sizeof(h), cudaMemcpyHostToDevice));

    shift_avg_kernel<<<1, TILE_N>>>(d, o);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h, o, sizeof(h), cudaMemcpyDeviceToHost));
    printf("komsu ortalamasi: ");
    for (int i = 0; i < TILE_N; i++)
    {
        printf("%.1f ", h[i]);
    }
    printf("\n");
    fflush(stdout);

    CUDA_CHECK(cudaFree(d));
    CUDA_CHECK(cudaFree(o));
}

/* NE YAPAR: ~16M elemanlı iki vektörü hem CPU'da (seri for döngüsü) hem GPU'da (vadd_kernel)
   toplar, iki süreyi ölçer ve hızlanmayı yazdırır. Büyük veri-paralel işte GPU'nun CPU'ya
   üstünlüğünü gösterir. CPU süresi clock() ile, GPU süresi cudaEvent ile ölçülür (kernel
   asenkron olduğundan clock() GPU'yu yanıltır). */
static void cpu_vs_gpu_timing()
{
    printf("\n===== CPU vs GPU zamanlama (cudaEvent) =====\n");
    int n = 1 << 24;                /* ~16M eleman */
    size_t bytes = n * sizeof(float);

    float* h_a = (float*)malloc(bytes);
    float* h_b = (float*)malloc(bytes);
    float* h_c = (float*)malloc(bytes);
    for (int i = 0; i < n; i++)
    {
        h_a[i] = 1.0f;
        h_b[i] = 2.0f;
    }

    /* CPU süresi (clock) */
    clock_t t0 = clock();
    for (int i = 0; i < n; i++)
    {
        h_c[i] = h_a[i] + h_b[i];
    }
    double cpu_ms = 1000.0 * (double)(clock() - t0) / CLOCKS_PER_SEC;

    /* GPU süresi (cudaEvent — kernel asenkron olduğu için CPU saatleri yanıltır) */
    float* d_a;
    float* d_b;
    float* d_c;
    CUDA_CHECK(cudaMalloc(&d_a, bytes));
    CUDA_CHECK(cudaMalloc(&d_b, bytes));
    CUDA_CHECK(cudaMalloc(&d_c, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    /* WARMUP (ölçüm dışı): ilk kernel GPU'nun cold-start/clock-ramp maliyetini üstlenir;
       bu olmadan aşağıdaki ölçüm şişip GPU'yu yanıltıcı şekilde yavaş gösterir. */
    vadd_kernel<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    vadd_kernel<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float gpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, start, stop));
    printf("CPU: %.2f ms\nGPU kernel: %.2f ms\nhizlanma: ~%.1fx\n",
           cpu_ms, gpu_ms, cpu_ms / gpu_ms);
    fflush(stdout);

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    free(h_a);
    free(h_b);
    free(h_c);
}

int main()
{
    shared_memory_demo();
    cpu_vs_gpu_timing();
    return 0;
}
