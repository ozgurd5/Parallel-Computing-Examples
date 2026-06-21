/*
 * 17_cuda_atomics_reduction.cu — Atomics ve Reduction
 * Kaynaklar: 18-CUDA_Uygulamali_Colab.ipynb, 19-CUDA_Paralel_Hesaplama.pdf
 *
 * --- TEORİ ---
 * Yarış durumu: çok sayıda thread aynı bellek konumunu (örn. ortak sayaç) aynı anda
 * güncellerse sonuç bozulur. Çözüm: atomik işlem. atomicAdd/atomicMax/atomicCAS bir
 * güncellemeyi bölünmez (atomic) hale getirir; donanım sıraya koyar. Atomic'ler
 * serileştirir -> aşırı kullanım yavaşlatır (ipucu: önce shared'de topla, sonra global'e
 * tek atomicAdd).
 *
 * Reduction (indirgeme = paralel toplam): ağaç deseni. Her adımda aktif thread sayısı
 * yarıya iner (s = blockDim/2, /2, ...); log2(n) adımda biter. shared memory +
 * __syncthreads ile yapılır. Tek blok bir parçayı toplar; çok bloklu durumda her blok
 * kısmi toplam üretir, ikinci bir kernel bu kısmi toplamları toplar.
 *
 * Bu dosya: 1) histogram (atomicAdd), 2) tek-blok reduction, 3) çok-bloklu reduction
 * (Ders2 alıştırması).
 *
 * Çalıştırma: VS-CUDA profili ile derlenip doğrudan çalıştırılır.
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

#define BINS  10
#define BLOCK 256

/* NE YAPAR: data[] içindeki her değer için o değerin kutusunu (hist[data[i]]) 1 artırır →
   frekans/histogram. Çok thread aynı kutuya yazabileceği için atomicAdd (yarış durumunu önler).
   Örn. data={3,3,7,...} → hist[3] 2 artar, hist[7] 1 artar. */
__global__ void histogram_kernel(const int* data, int* hist, const int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        atomicAdd(&hist[data[i]], 1);
    }
}

/* NE YAPAR: bir bloğun elemanlarını TOPLAR (paralel indirgeme). NASIL: veriler shared'e (sdata)
   yüklenir; her adımda aktif thread sayısı yarıya iner (s = blockDim/2, /2, …), thread t
   sdata[t] += sdata[t+s] yapar; __syncthreads. log2 adımda sdata[0] = blok toplamı → out[blockIdx.x].
   Örn. 256 eleman hepsi 1 → out = 256. */
__global__ void reduce_kernel(const float* in, float* out, const int n)
{
    __shared__ float sdata[BLOCK];
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;

    sdata[t] = (i < n) ? in[i] : 0.0f;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (t < s)
        {
            sdata[t] += sdata[t + s];
        }
        __syncthreads();
    }
    if (t == 0)
    {
        out[blockIdx.x] = sdata[0];
    }
}

/* NE YAPAR: 10000 rastgele sayı (0..9) üretir, GPU'da histogramını atomicAdd ile hesaplar,
   kutu sayılarını ve toplamı (=10000 beklenir) yazdırır. */
static void demo_histogram()
{
    printf("\n===== Histogram (atomicAdd) =====\n");
    int n = 10000;
    int* h_data = (int*)malloc(n * sizeof(int));
    srand((unsigned int)time(NULL));
    for (int i = 0; i < n; i++)
    {
        h_data[i] = rand() % BINS;
    }

    int* d_data;
    int* d_hist;
    CUDA_CHECK(cudaMalloc(&d_data, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_hist, BINS * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_data, h_data, n * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_hist, 0, BINS * sizeof(int)));

    histogram_kernel<<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(d_data, d_hist, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    int hist[BINS];
    CUDA_CHECK(cudaMemcpy(hist, d_hist, BINS * sizeof(int), cudaMemcpyDeviceToHost));
    int total = 0;
    for (int b = 0; b < BINS; b++)
    {
        printf("kutu %d: %d\n", b, hist[b]);
        total += hist[b];
    }
    printf("toplam = %d (beklenen %d)\n", total, n);
    fflush(stdout);

    CUDA_CHECK(cudaFree(d_data));
    CUDA_CHECK(cudaFree(d_hist));
    free(h_data);
}

/* NE YAPAR: 256 elemanlı dizi (hepsi 1.0) tek blokta ağaç toplamıyla toplanır → 256 beklenir. */
static void demo_reduction()
{
    printf("\n===== Reduction (tek blok) =====\n");
    int n = BLOCK;
    float h[BLOCK];
    for (int i = 0; i < n; i++)
    {
        h[i] = 1.0f;          /* toplam = n */
    }

    float* d_in;
    float* d_out;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h, n * sizeof(float), cudaMemcpyHostToDevice));

    reduce_kernel<<<1, BLOCK>>>(d_in, d_out, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float result = 0.0f;
    CUDA_CHECK(cudaMemcpy(&result, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    printf("toplam = %.0f (beklenen %d)\n", result, n);
    fflush(stdout);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
}

/* NE YAPAR: 65536 eleman (hepsi 1.0). 1. kernel: 256 blok, her biri 256 elemanı toplar →
   partial[256] (her biri 256). 2. kernel: bu 256 kısmi toplamı tek blokta toplar → 65536. */
static void demo_reduction_multiblock()
{
    printf("\n===== Reduction (cok bloklu, iki kernel) =====\n");
    int n = BLOCK * BLOCK;            /* 65536 */
    int blocks = n / BLOCK;           /* 256 */
    float* h_in = (float*)malloc(n * sizeof(float));
    for (int i = 0; i < n; i++)
    {
        h_in[i] = 1.0f;               /* toplam = n */
    }

    float* d_in;
    float* d_partial;
    float* d_out;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partial, blocks * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));

    /* 1. kernel: her blok kendi parçasını toplar -> partial[blocks] */
    reduce_kernel<<<blocks, BLOCK>>>(d_in, d_partial, n);
    CUDA_CHECK(cudaGetLastError());
    /* 2. kernel: kısmi toplamları tek blokta topla -> out */
    reduce_kernel<<<1, BLOCK>>>(d_partial, d_out, blocks);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    float result = 0.0f;
    CUDA_CHECK(cudaMemcpy(&result, d_out, sizeof(float), cudaMemcpyDeviceToHost));
    printf("toplam = %.0f (beklenen %d)\n", result, n);
    fflush(stdout);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_partial));
    CUDA_CHECK(cudaFree(d_out));
    free(h_in);
}

int main()
{
    demo_histogram();
    demo_reduction();
    demo_reduction_multiblock();
    return 0;
}
