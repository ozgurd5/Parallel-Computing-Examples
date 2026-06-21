/*
 * 19_cuda_mini_proje.cu — Mini Proje: Mandelbrot (CPU vs GPU)
 * Kaynaklar: 18-CUDA_Uygulamali_Colab.ipynb, 19-CUDA_Paralel_Hesaplama.pdf
 *
 * --- TEORİ ---
 * Mini proje önerileri (kaynak 18/19): gri tonlama, Mandelbrot, Monte Carlo pi,
 * N-body, histogram, matris çarpımı. Burada Mandelbrot seçildi: her piksel bağımsız
 * hesaplanır -> mükemmel veri paralelliği. CPU (seri) ve GPU (kernel) sürelerini
 * cudaEvent/clock ile karşılaştırırız.
 *
 * CUDA + MPI (çoklu GPU): MPI düğümler arası iletişimi, CUDA düğüm içi GPU hesabını
 * yönetir. Tipik desen: her MPI rank bir GPU'ya atanır (cudaSetDevice), rank kendi
 * verisini GPU'da işler, sonuçlar MPI_Allreduce/Send ile birleştirilir. (Teori; burada
 * tek-GPU mini proje kodlanmıştır.)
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

#define WIDTH    70
#define HEIGHT   30
#define MAX_ITER 100

/* NE YAPAR: Her thread BİR pikseli (row,col → 2B indeks) hesaplar: o pikselin c değeri için
   z=z²+c yinelemesini |z|>2 ya da MAX_ITER'e kadar yapar, yineleme sayısını out'a yazar.
   Pikseller bağımsız → mükemmel veri paralelliği. */
__global__ void mandelbrot_kernel(int* out, const int width, const int height)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height)
    {
        float cr = -2.0f + 3.0f * col / width;      /* gerçel eksen [-2, 1] */
        float ci = -1.0f + 2.0f * row / height;     /* sanal eksen  [-1, 1] */
        float zr = 0.0f;
        float zi = 0.0f;
        int count = 0;
        while (zr * zr + zi * zi < 4.0f && count < MAX_ITER)
        {
            float t = zr * zr - zi * zi + cr;
            zi = 2.0f * zr * zi + ci;
            zr = t;
            count++;
        }
        out[row * width + col] = count;
    }
}

/* NE YAPAR: GPU kernel ile AYNI hesabı seri (iç içe döngü) yapar — CPU vs GPU süre
   karşılaştırması için. */
static void mandelbrot_cpu(int* out, const int width, const int height)
{
    for (int row = 0; row < height; row++)
    {
        for (int col = 0; col < width; col++)
        {
            float cr = -2.0f + 3.0f * col / width;
            float ci = -1.0f + 2.0f * row / height;
            float zr = 0.0f;
            float zi = 0.0f;
            int count = 0;
            while (zr * zr + zi * zi < 4.0f && count < MAX_ITER)
            {
                float t = zr * zr - zi * zi + cr;
                zi = 2.0f * zr * zi + ci;
                zr = t;
                count++;
            }
            out[row * width + col] = count;
        }
    }
}

/* NE YAPAR: Izgarayı ASCII çizer — yineleme sayısı MAX_ITER'e ulaşan (sete ait) pikseller '*',
   diğerleri boşluk. */
static void print_mandelbrot(const int* grid, const int width, const int height)
{
    for (int row = 0; row < height; row++)
    {
        for (int col = 0; col < width; col++)
        {
            printf("%c", grid[row * width + col] >= MAX_ITER ? '*' : ' ');
        }
        printf("\n");
    }
    fflush(stdout);
}

int main()
{
    int width = WIDTH;
    int height = HEIGHT;
    size_t bytes = (size_t)width * height * sizeof(int);
    int* h_cpu = (int*)malloc(bytes);
    int* h_gpu = (int*)malloc(bytes);

    /* CPU süresi */
    clock_t t0 = clock();
    mandelbrot_cpu(h_cpu, width, height);
    double cpu_ms = 1000.0 * (double)(clock() - t0) / CLOCKS_PER_SEC;

    /* GPU süresi */
    int* d_out;
    CUDA_CHECK(cudaMalloc(&d_out, bytes));
    dim3 block(16, 16);
    dim3 grid((width + 15) / 16, (height + 15) / 16);

    /* WARMUP (ölçüm dışı): cold-start GPU süresine eklenip CPU-GPU karşılaştırmasını
       şişirmesin diye önce bir kez çağrılır. */
    mandelbrot_kernel<<<grid, block>>>(d_out, width, height);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    mandelbrot_kernel<<<grid, block>>>(d_out, width, height);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float gpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, start, stop));
    CUDA_CHECK(cudaMemcpy(h_gpu, d_out, bytes, cudaMemcpyDeviceToHost));

    printf("Mandelbrot %dx%d (GPU):\n", width, height);
    print_mandelbrot(h_gpu, width, height);
    printf("\nCPU: %.3f ms | GPU kernel: %.3f ms | hizlanma: ~%.1fx\n",
           cpu_ms, gpu_ms, cpu_ms / gpu_ms);
    fflush(stdout);

    CUDA_CHECK(cudaFree(d_out));
    free(h_cpu);
    free(h_gpu);
    return 0;
}
