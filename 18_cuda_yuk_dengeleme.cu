/*
 * 18_cuda_yuk_dengeleme.cu — CUDA Yük Dengeleme (Statik vs Dinamik)
 * Kaynaklar: 18-CUDA_Uygulamali_Colab.ipynb, 19-CUDA_Paralel_Hesaplama.pdf
 *
 * --- TEORİ ---
 * İş yükü dengesizse (bazı işler çok, bazıları az) statik paylaşım kötüdür: hızlı
 * biten thread'ler boşta bekler (kuyruk etkisi: en uzun thread tüm kernel'i geciktirir).
 *   - Statik: her thread'e sabit indeks verilir (out[i] = is(load[i])).
 *   - Dinamik: tüm thread'ler ortak bir sayaçtan atomicAdd ile sıradaki işi "çeker";
 *     işini bitiren hemen yenisini alır -> hiçbir thread boşta kalmaz. Maliyet: atomic
 *     erişim serileşir; iş parçaları yeterince büyükse kazanç net olur.
 *
 * GERÇEKÇİLİK NOTU: dinamik kazanç donanıma ve yük profiline bağlıdır. Bu boyutta (4096 iş,
 * tek next_job atomiğinde yoğun çekişme) dinamik statiği yenemeyebilir (kazanç ~1x veya altı);
 * üstünlük iş tanesi büyük + dengesizlik şiddetli + thread<<iş olduğunda netleşir.
 *
 * Bu dosya: kasıtlı dengesiz iş yükü üretip statik ve dinamik kernel'leri cudaEvent
 * ile karşılaştırır.
 *
 * Çalıştırma: VS-CUDA profili ile derlenip doğrudan çalıştırılır.
 */

#include <cstdio>
#include <cstdlib>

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

/* NE YAPAR: load kadar tekrar sinf toplar (yapay hesap yükü). load büyükse uzun sürer →
   farklı thread'lere farklı load verilince DENGESİZ iş yükü simüle edilir. */
__device__ float do_work(const int load)
{
    float s = 0.0f;
    for (int k = 0; k < load; k++)
    {
        s += sinf(k * 0.001f);
    }
    return s;
}

/* NE YAPAR: STATİK paylaşım — her thread sabit bir i indeksli işi yapar (out[i]=do_work(load[i])).
   Dengesiz yükte kötü: ağır iş düşen thread uzun sürer, hafif iş bitiren boşta bekler. */
__global__ void static_kernel(const int* load, float* out, const int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        out[i] = do_work(load[i]);
    }
}

/* NE YAPAR: DİNAMİK paylaşım — thread'ler ortak sayaçtan (next_job) atomicAdd ile sıradaki işi
   "çeker"; işini bitiren hemen yenisini alır → hiçbir thread boşta kalmaz (denge sağlanır). */
__device__ int next_job = 0;

__global__ void dynamic_kernel(const int* load, float* out, const int n)
{
    while (true)
    {
        int j = atomicAdd(&next_job, 1);   /* sıradaki işi al */
        if (j >= n)
        {
            break;
        }
        out[j] = do_work(load[j]);
    }
}

/* NE YAPAR: 4096 iş üretir; %10'u ağır (200000 iterasyon), gerisi hafif (1000) → kasıtlı
   dengesiz yük. Statik ve dinamik kernel'leri cudaEvent ile zamanlar, süreleri ve kazancı yazdırır. */
static void compare()
{
    int n = 4096;
    int* h_load = (int*)malloc(n * sizeof(int));
    for (int i = 0; i < n; i++)
    {
        h_load[i] = (i % 10 == 0) ? 200000 : 1000;   /* %10  agir, gerisi hafif */
    }

    int* d_load;
    float* d_out;
    CUDA_CHECK(cudaMalloc(&d_load, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_load, h_load, n * sizeof(int), cudaMemcpyHostToDevice));

    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    int threads = 128;
    int blocks = (n + threads - 1) / threads;

    /* WARMUP (ölçüm dışı): cold-start maliyeti statik ölçümüne karışmasın diye önce bir kez çağrılır. */
    static_kernel<<<blocks, threads>>>(d_load, d_out, n);
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Statik */
    CUDA_CHECK(cudaEventRecord(start));
    static_kernel<<<blocks, threads>>>(d_load, d_out, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float t_static = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&t_static, start, stop));

    /* Dinamik (sayacı sıfırla) */
    int zero = 0;
    CUDA_CHECK(cudaMemcpyToSymbol(next_job, &zero, sizeof(int)));
    CUDA_CHECK(cudaEventRecord(start));
    dynamic_kernel<<<64, 128>>>(d_load, d_out, n);   /* SM'leri dolduracak kadar blok */
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float t_dynamic = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&t_dynamic, start, stop));

    printf("statik : %.2f ms\ndinamik: %.2f ms\nkazanc : ~%.2fx\n",
           t_static, t_dynamic, t_static / t_dynamic);
    fflush(stdout);

    CUDA_CHECK(cudaFree(d_load));
    CUDA_CHECK(cudaFree(d_out));
    free(h_load);
}

int main()
{
    printf("===== Statik vs Dinamik yuk dengeleme =====\n");
    fflush(stdout);
    compare();
    return 0;
}
