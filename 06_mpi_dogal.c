/*
 * 06_mpi_dogal.c — Doğal Paralel Hesaplama (Embarrassingly Parallel)
 * Kaynak: 9-04.dogal.ppt.pdf
 *
 * --- TEORİ ---
 * Doğal paralellik: hesaplama tümüyle BAĞIMSIZ parçalara bölünür, süreçler arası
 * iletişim ya yoktur ya çok azdır. Pratikte master-worker ile çözülür (veri dağıt,
 * sonuç topla). Örnekler: piksel-seviyesi görüntü işleme, Mandelbrot, Monte Carlo.
 *
 * Görüntü dönüşümleri (her piksel bağımsız -> doğal paralel):
 *   Kaydırma:      x' = x + dx,        y' = y + dy
 *   Boyutlandırma: x' = x * Sx,        y' = y * Sy
 *   Döndürme:      x' = x cosθ + y sinθ, y' = -x sinθ + y cosθ
 *
 * Mandelbrot: zk+1 = zk² + c özyinelemesi; |z| > 2 olana veya MB_MAX yinelemeye
 * kadar sürer. Dönüş değeri yineleme sayısıdır.
 *
 * Monte Carlo: rastgele örneklerle alan/integral. π için karenin içine atılan
 * noktaların çeyrek daire içinde kalma oranı; integral için f(xr) ortalaması.
 *
 * Çalıştırma: mpiexec -n 4 mpi_dogal.exe
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define MB_WIDTH   70
#define MB_HEIGHT  24
#define MB_MAX     100
#define MC_POINTS  4000000
#define NUM_PIXELS 16

struct complex_num
{
    float real;
    float imag;
};

/* rank 0'dan bölüm başlığı yazdırır, sonra tüm süreçleri senkronize eder. */
static void print_header(const int rank, const char* title)
{
    if (rank == 0)
    {
        printf("\n===== %s =====\n", title);
    }
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);
}

/* NE YAPAR: bir c noktasının Mandelbrot yineleme sayısını döndürür — z=z²+c yinelemesi |z|>2
   ya da MB_MAX'e kadar. Dönüş = yineleme sayısı (sete aitse MB_MAX). (Kaynak 9.) */
static int calc_pixel(const struct complex_num c)
{
    struct complex_num z;
    int count = 0;
    float length_sq = 0.0f;

    z.real = 0.0f;
    z.imag = 0.0f;
    do
    {
        float temp = z.real * z.real - z.imag * z.imag + c.real;
        z.imag = 2.0f * z.real * z.imag + c.imag;
        z.real = temp;
        length_sq = z.real * z.real + z.imag * z.imag;
        count++;
    } while ((length_sq < 4.0f) && (count < MB_MAX));

    return count;
}

/* NE YAPAR: görüntü kaydırma (her piksel bağımsız → doğal paralel). x koordinatları Scatter ile
   dağıtılır, her süreç kendi parçasına dx=100 ekler, Gather ile toplanır.
   Örn. {0,1,2,…} → {100,101,102,…}. */
static void image_shift(const int rank, const int size)
{
    const int dx = 100;
    const int per_proc = NUM_PIXELS / size;
    const int effective = per_proc * size;
    int* full = NULL;
    int* local = (int*)malloc(per_proc * sizeof(int));

    if (rank == 0)
    {
        full = (int*)malloc(effective * sizeof(int));
        for (int i = 0; i < effective; i++)
        {
            full[i] = i;   /* örnek x koordinatları */
        }
    }

    MPI_Scatter(full, per_proc, MPI_INT, local, per_proc, MPI_INT, 0, MPI_COMM_WORLD);
    for (int i = 0; i < per_proc; i++)
    {
        local[i] = local[i] + dx;
    }
    MPI_Gather(local, per_proc, MPI_INT, full, per_proc, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        printf("kaydirilmis x degerleri: ");
        for (int i = 0; i < effective; i++)
        {
            printf("%d ", full[i]);
        }
        printf("\n");
        fflush(stdout);
        free(full);
    }
    free(local);
}

/* NE YAPAR: Mandelbrot kümesi. Her süreç bir satır bloğunu hesaplar (blok dağıtım; süreçler arası
   iletişim yok), Gather ile kökte birleştirilir. Çıktı: ASCII siluet — sete ait pikseller '*',
   diğerleri boşluk. */
static void mandelbrot(const int rank, const int size)
{
    const int rows_per_proc = MB_HEIGHT / size;
    const int effective_h = rows_per_proc * size;
    int* local = (int*)malloc(rows_per_proc * MB_WIDTH * sizeof(int));
    int* full = NULL;

    if (rank == 0)
    {
        full = (int*)malloc(effective_h * MB_WIDTH * sizeof(int));
    }

    for (int r = 0; r < rows_per_proc; r++)
    {
        int global_row = rank * rows_per_proc + r;
        for (int col = 0; col < MB_WIDTH; col++)
        {
            struct complex_num c;
            c.real = -2.0f + 3.0f * col / MB_WIDTH;             /* gerçel eksen [-2, 1] */
            c.imag = -1.0f + 2.0f * global_row / effective_h;   /* sanal eksen [-1, 1] */
            local[r * MB_WIDTH + col] = calc_pixel(c);
        }
    }

    MPI_Gather(local, rows_per_proc * MB_WIDTH, MPI_INT,
               full, rows_per_proc * MB_WIDTH, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        for (int row = 0; row < effective_h; row++)
        {
            for (int col = 0; col < MB_WIDTH; col++)
            {
                int count = full[row * MB_WIDTH + col];
                printf("%c", count >= MB_MAX ? '*' : ' ');
            }
            printf("\n");
        }
        fflush(stdout);
        free(full);
    }
    free(local);
}

/* NE YAPAR: Monte Carlo ile π. Her süreç bağımsız N/p rastgele nokta atar, çeyrek daire içinde
   (x²+y²≤1) kalanları sayar; Reduce(SUM) ile toplam isabet birleşir → π ≈ 4·isabet/toplam ≈ 3.14. */
static void monte_carlo_pi(const int rank, const int size)
{
    const long n_per_proc = MC_POINTS / size;
    long hits = 0;
    long total_hits = 0;

    srand((unsigned int)(time(NULL) + rank));
    for (long i = 0; i < n_per_proc; i++)
    {
        double x = (double)rand() / RAND_MAX;
        double y = (double)rand() / RAND_MAX;
        if (x * x + y * y <= 1.0)
        {
            hits++;
        }
    }

    MPI_Reduce(&hits, &total_hits, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0)
    {
        long total_points = n_per_proc * size;
        double pi = 4.0 * (double)total_hits / (double)total_points;
        printf("Monte Carlo pi = %.6f (%ld nokta)\n", pi, total_points);
        fflush(stdout);
    }
}

/* NE YAPAR: Monte Carlo ile integral; f(x)=x²−3x, [0,2] aralığında rastgele x'lerde f'in ortalaması
   × (x2−x1). Reduce ile birleşir. Sonuç ≈ −3.333 (analitik değer). */
static void monte_carlo_integral(const int rank, const int size)
{
    const double x1 = 0.0;
    const double x2 = 2.0;
    const long n_per_proc = MC_POINTS / size;
    double local_sum = 0.0;
    double total_sum = 0.0;

    srand((unsigned int)(time(NULL) + rank + 1));
    for (long i = 0; i < n_per_proc; i++)
    {
        double xr = x1 + (x2 - x1) * ((double)rand() / RAND_MAX);
        local_sum += xr * xr - 3.0 * xr;   /* f(xr) */
    }

    MPI_Reduce(&local_sum, &total_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0)
    {
        long total_points = n_per_proc * size;
        double area = (total_sum / (double)total_points) * (x2 - x1);
        printf("Monte Carlo integral [%.1f, %.1f] f(x)=x^2-3x  alan = %.6f (analitik -3.333)\n",
               x1, x2, area);
        fflush(stdout);
    }
}

int main(int argc, char** argv)
{
    int world_rank = 0;
    int world_size = 0;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    print_header(world_rank, "Goruntu kaydirma (Scatter/Gather)");
    image_shift(world_rank, world_size);

    print_header(world_rank, "Mandelbrot (blok dagitim + Gather)");
    mandelbrot(world_rank, world_size);

    print_header(world_rank, "Monte Carlo pi");
    monte_carlo_pi(world_rank, world_size);

    print_header(world_rank, "Monte Carlo integral");
    monte_carlo_integral(world_rank, world_size);

    MPI_Finalize();
    return 0;
}
