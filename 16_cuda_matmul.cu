/*
 * 16_cuda_matmul.cu — CUDA Matris Çarpımı (Naive vs Tiled)
 * Kaynaklar: 18-CUDA_Uygulamali_Colab.ipynb, 19-CUDA_Paralel_Hesaplama.pdf
 *
 * --- TEORİ ---
 * C = A * B, N×N matrisler. Her thread C'nin bir hücresini hesaplar; 2D grid/blok
 * (dim3) kullanılır: row = blockIdx.y*blockDim.y+threadIdx.y, col = ...x...
 *
 * Naive: her thread A'nın bir satırını ve B'nin bir sütununu global bellekten N kez
 * okur -> bant genişliği darboğazı.
 *
 * Tiled (shared memory): A ve B, TILE×TILE parçalara bölünür. Her blok bir tile'ı
 * shared memory'e yükler, __syncthreads ile beklenir, thread'ler tile içinden hızlıca
 * okuyup kısmi toplam biriktirir, sonraki tile'a geçer. Global okuma N kat azalır ->
 * naive'e göre hızlanma.
 *
 * Alıştırma (kaynak 18 Ders2): N=512 için naive ve tiled'i cudaEvent ile karşılaştır.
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

#define MAT_N 512
#define TILE  16

/* NE YAPAR: C = A×B. Her thread C'nin BİR hücresini (row,col) hesaplar — o satır ile o sütunun
   iç çarpımı. NASIL: A'nın row satırını ve B'nin col sütununu GLOBAL bellekten N kez okur →
   bant genişliği darboğazı. Örn. A=B=birler (N=512) → her hücre C[i][j]=512. */
__global__ void matmul_naive(const float* A, const float* B, float* C, const int n)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < n && col < n)
    {
        float sum = 0.0f;
        for (int k = 0; k < n; k++)
        {
            sum += A[row * n + k] * B[k * n + col];
        }
        C[row * n + col] = sum;
    }
}

/* NE YAPAR: Aynı C=A×B ama HIZLI. NASIL: A ve B, TILE×TILE parçalara (As, Bs) bölünür; her blok
   bir parçayı shared belleğe yükler, __syncthreads ile beklenir, thread'ler parça içinden HIZLI
   okuyup kısmi toplam biriktirir, sonraki parçaya geçer. Global okuma N/TILE kat azalır →
   naive'den hızlı. Sonuç naive ile aynı (C=512).
   VARSAYIM: n % TILE == 0 (MAT_N=512, TILE=16). Sınır koruması yok; bölünmezse kenar parçalar
   sessizce yanlış hesaplanır. */
__global__ void matmul_tiled(const float* A, const float* B, float* C, const int n)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float sum = 0.0f;

    for (int m = 0; m < n / TILE; m++)
    {
        As[ty][tx] = A[row * n + m * TILE + tx];        /* A parçasını yükle */
        Bs[ty][tx] = B[(m * TILE + ty) * n + col];      /* B parçasını yükle */
        __syncthreads();                                /* yükleme bitsin */
        for (int k = 0; k < TILE; k++)
        {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();                                /* sonraki tile'a geçmeden bekle */
    }
    C[row * n + col] = sum;
}

/* NE YAPAR: N×N matrisler (A=B=birler) ile hem naive hem tiled çarpımı çalıştırır, ikisini de
   cudaEvent ile zamanlar, sonucu (C[0]=N beklenir) ve hızlanmayı (naive/tiled) yazdırır. */
static void matmul_compare()
{
    int n = MAT_N;
    size_t bytes = (size_t)n * n * sizeof(float);

    float* h_A = (float*)malloc(bytes);
    float* h_B = (float*)malloc(bytes);
    float* h_C = (float*)malloc(bytes);
    for (int i = 0; i < n * n; i++)
    {
        h_A[i] = 1.0f;
        h_B[i] = 1.0f;     /* A=B=birler -> C[i][j] = n (her hücre) */
    }

    float* d_A;
    float* d_B;
    float* d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    dim3 block(TILE, TILE);
    dim3 grid(n / TILE, n / TILE);

    /* WARMUP (ölçüm dışı): cold-start/clock-ramp ilk kernele yüklenip naive-tiled
       karşılaştırmasını bozmasın diye önce bir kez çağrılır. */
    matmul_naive<<<grid, block>>>(d_A, d_B, d_C, n);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start;
    cudaEvent_t stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    /* Naive */
    CUDA_CHECK(cudaEventRecord(start));
    matmul_naive<<<grid, block>>>(d_A, d_B, d_C, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float naive_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&naive_ms, start, stop));
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));
    printf("naive  : C[0]=%.0f (beklenen %d), sure = %.3f ms\n", h_C[0], n, naive_ms);
    fflush(stdout);

    /* Tiled */
    CUDA_CHECK(cudaEventRecord(start));
    matmul_tiled<<<grid, block>>>(d_A, d_B, d_C, n);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float tiled_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&tiled_ms, start, stop));
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));
    printf("tiled  : C[0]=%.0f (beklenen %d), sure = %.3f ms\n", h_C[0], n, tiled_ms);
    printf("hizlanma (naive/tiled): ~%.2fx\n", naive_ms / tiled_ms);
    fflush(stdout);

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    free(h_A);
    free(h_B);
    free(h_C);
}

int main()
{
    printf("===== Matris carpimi (N=%d): naive vs tiled =====\n", MAT_N);
    fflush(stdout);
    matmul_compare();
    return 0;
}
