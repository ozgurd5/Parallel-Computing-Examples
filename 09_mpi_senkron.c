/*
 * 09_mpi_senkron.c — Senkron Hesaplamalar
 * Kaynak: 12-07.senkron.ppt.pdf
 *
 * --- TEORİ ---
 * Senkron hesaplamada süreçler belirli bir noktada buluşur (engel/barrier), veri
 * paylaşır ve birlikte ilerler. İki tür: tümüyle senkron (herkes aynı hesaba katılır)
 * ve yerel senkron (sadece komşularla).
 *
 * Engel (barrier): tüm süreçler gelene dek bekletir. Sayaç-tabanlı (doğrusal),
 * ağaç (O(log p)) veya kelebek yapılarıyla gerçeklenebilir. MPI'da MPI_Barrier.
 *
 * Bu dosyadaki örnekler:
 *   1) Barrier — senkronizasyon noktası.
 *   2) Prefix-sum ("daha önceki toplamlar") — her süreç 0..rank toplamını alır (Scan).
 *   3) Jacobi yinelemesi — doğrusal denklem sistemini yineleyerek çözer; köşegen
 *      baskınsa yakınsar. Her süreç bir bilinmeyeni tutar; her adımda Allgather + Barrier.
 *   4) Isı dağılımı — her nokta 4 komşusunun ortalaması; şerit (strip) bölme +
 *      hayalet (ghost) satır değişimi (bloklanmayan Isend/Irecv + Waitall).
 *   5) Hücresel otomat (Conway Hayat Oyunu) — 8 komşuya göre kurallar; yine şerit +
 *      hayalet satır.
 * (Parçalı/asenkron yineleme — "chaotic relaxation" — teoridir; burada senkron sürüm.)
 *
 * Çalıştırma: mpiexec -n 8 mpi_senkron.exe   (ızgara yükseklikleri süreç sayısına
 * bölünebilmeli; 16 -> 1/2/4/8/16 süreçte çalışır)
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define MAX_EQ      64
#define JAC_ITERS   50
#define GRID_H      16
#define GRID_W      16
#define HEAT_ITERS  200
#define LIFE_GENS   5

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

/* 1) Barrier: tüm süreçler buluşur, en yavaş beklenir, sonra birlikte devam.
   Çıktı: her rank "engele geldim", ardından "tum surecler engeli gecti". */
static void demo_barrier(const int rank, const int size)
{
    printf("rank %d: engele geldim\n", rank);
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0)
    {
        printf("tum surecler engeli gecti\n");
        fflush(stdout);
    }
}

/* 2) Prefix-sum ("daha önceki toplamlar"): her sürecin değeri rank+1; Scan ile
   her süreç 1+2+...+(rank+1) önek toplamını alır. Örn. 4 süreç → 1, 3, 6, 10. */
static void prefix_sum(const int rank, const int size)
{
    const int my_value = rank + 1;
    int prefix = 0;

    MPI_Scan(&my_value, &prefix, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    printf("rank %d: onek toplami = %d\n", rank, prefix);
    fflush(stdout);
}

/* 3) Jacobi: a köşegen baskın, b[i]=2*size-1, a[i][i]=size, a[i][j]=1 -> çözüm
   x[i]=1. Her süreç bilinmeyen i=rank'i tutar; her adımda Allgather + Barrier.
   Çıktı: tüm x[i] ≈ 1.0000 (köşegen baskınlık → yakınsar). */
static void jacobi_iteration(const int rank, const int size)
{
    double a[MAX_EQ][MAX_EQ];
    double b[MAX_EQ];
    double x[MAX_EQ];
    const int i = rank;

    if (rank == 0)
    {
        for (int r = 0; r < size; r++)
        {
            b[r] = 2.0 * size - 1.0;
            for (int c = 0; c < size; c++)
            {
                a[r][c] = (r == c) ? (double)size : 1.0;
            }
        }
    }
    MPI_Bcast(a, MAX_EQ * MAX_EQ, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Bcast(b, MAX_EQ, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    for (int j = 0; j < size; j++)
    {
        x[j] = 0.0;
    }
    x[i] = b[i];

    for (int k = 0; k < JAC_ITERS; k++)
    {
        double sum = -a[i][i] * x[i];
        for (int j = 0; j < size; j++)
        {
            sum += a[i][j] * x[j];
        }
        double xi = (b[i] - sum) / a[i][i];
        MPI_Allgather(&xi, 1, MPI_DOUBLE, x, 1, MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Barrier(MPI_COMM_WORLD);
    }

    if (rank == 0)
    {
        printf("Jacobi cozumu (hepsi ~1 beklenir): ");
        for (int j = 0; j < size; j++)
        {
            printf("%.4f ", x[j]);
        }
        printf("\n");
        fflush(stdout);
    }
}

/* Hayalet satır değişimi: kendi üst/alt satırını komşuya gönderir, komşunun
   satırını hayalet satıra alır (bloklanmayan, deadlock'suz). double sürüm. */
static void exchange_ghost_double(double* grid, const int rpp, const int width,
                                  const int rank, const int size)
{
    MPI_Request reqs[4];
    MPI_Status st[4];
    int nr = 0;

    if (rank > 0)
    {
        MPI_Isend(&grid[1 * width], width, MPI_DOUBLE, rank - 1, 0, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Irecv(&grid[0 * width], width, MPI_DOUBLE, rank - 1, 0, MPI_COMM_WORLD, &reqs[nr++]);
    }
    if (rank < size - 1)
    {
        MPI_Isend(&grid[rpp * width], width, MPI_DOUBLE, rank + 1, 0, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Irecv(&grid[(rpp + 1) * width], width, MPI_DOUBLE, rank + 1, 0, MPI_COMM_WORLD, &reqs[nr++]);
    }
    if (nr > 0)
    {
        MPI_Waitall(nr, reqs, st);
    }
}

/* 4) Isı dağılımı: üst sınır 100, diğerleri 0; her iç nokta 4 komşunun ortalaması.
   Izgara şeritlere bölünür, her adımda hayalet satırlar değişilir.
   Çıktı: üstten alta azalan ısı haritası (yuvarlanmış tamsayılar). */
static void heat_distribution(const int rank, const int size)
{
    const int rpp = GRID_H / size;
    const int base = rank * rpp;
    const int rows = rpp + 2;
    double* g = (double*)malloc(rows * GRID_W * sizeof(double));
    double* g2 = (double*)malloc(rows * GRID_W * sizeof(double));

    for (int idx = 0; idx < rows * GRID_W; idx++)
    {
        g[idx] = 0.0;
        g2[idx] = 0.0;
    }
    for (int r = 1; r <= rpp; r++)
    {
        int global_row = base + (r - 1);
        for (int c = 0; c < GRID_W; c++)
        {
            g[r * GRID_W + c] = (global_row == 0) ? 100.0 : 0.0;
        }
    }

    for (int it = 0; it < HEAT_ITERS; it++)
    {
        exchange_ghost_double(g, rpp, GRID_W, rank, size);
        for (int r = 1; r <= rpp; r++)
        {
            int global_row = base + (r - 1);
            for (int c = 0; c < GRID_W; c++)
            {
                if (global_row == 0 || global_row == GRID_H - 1 || c == 0 || c == GRID_W - 1)
                {
                    g2[r * GRID_W + c] = g[r * GRID_W + c];   /* sabit sınır */
                }
                else
                {
                    g2[r * GRID_W + c] = 0.25 * (g[(r - 1) * GRID_W + c] + g[(r + 1) * GRID_W + c]
                                               + g[r * GRID_W + c - 1] + g[r * GRID_W + c + 1]);
                }
            }
        }
        for (int r = 1; r <= rpp; r++)
        {
            for (int c = 0; c < GRID_W; c++)
            {
                g[r * GRID_W + c] = g2[r * GRID_W + c];
            }
        }
    }

    double* full = NULL;
    if (rank == 0)
    {
        full = (double*)malloc(GRID_H * GRID_W * sizeof(double));
    }
    MPI_Gather(&g[1 * GRID_W], rpp * GRID_W, MPI_DOUBLE, full, rpp * GRID_W, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (rank == 0)
    {
        printf("isi dagilimi (yuvarlanmis):\n");
        for (int r = 0; r < GRID_H; r++)
        {
            for (int c = 0; c < GRID_W; c++)
            {
                printf("%3d ", (int)(full[r * GRID_W + c] + 0.5));
            }
            printf("\n");
        }
        fflush(stdout);
        free(full);
    }
    free(g);
    free(g2);
}

/* Hayalet satır değişimi (int sürüm). */
static void exchange_ghost_int(int* grid, const int rpp, const int width,
                               const int rank, const int size)
{
    MPI_Request reqs[4];
    MPI_Status st[4];
    int nr = 0;

    if (rank > 0)
    {
        MPI_Isend(&grid[1 * width], width, MPI_INT, rank - 1, 0, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Irecv(&grid[0 * width], width, MPI_INT, rank - 1, 0, MPI_COMM_WORLD, &reqs[nr++]);
    }
    if (rank < size - 1)
    {
        MPI_Isend(&grid[rpp * width], width, MPI_INT, rank + 1, 0, MPI_COMM_WORLD, &reqs[nr++]);
        MPI_Irecv(&grid[(rpp + 1) * width], width, MPI_INT, rank + 1, 0, MPI_COMM_WORLD, &reqs[nr++]);
    }
    if (nr > 0)
    {
        MPI_Waitall(nr, reqs, st);
    }
}

/* 5) Conway Hayat Oyunu: 2-3 komşu yaşar, 3 komşulu boş hücre doğar, gerisi ölür.
   Şerit bölme + hayalet satır; başlangıç rastgele.
   Çıktı: LIFE_GENS nesil sonrası ızgara ('*' = canlı, '.' = ölü). */
static void game_of_life(const int rank, const int size)
{
    const int rpp = GRID_H / size;
    const int rows = rpp + 2;
    int* g = (int*)malloc(rows * GRID_W * sizeof(int));
    int* g2 = (int*)malloc(rows * GRID_W * sizeof(int));

    for (int idx = 0; idx < rows * GRID_W; idx++)
    {
        g[idx] = 0;
        g2[idx] = 0;
    }
    srand((unsigned int)(time(NULL) + rank));
    for (int r = 1; r <= rpp; r++)
    {
        for (int c = 0; c < GRID_W; c++)
        {
            g[r * GRID_W + c] = rand() % 2;
        }
    }

    for (int gen = 0; gen < LIFE_GENS; gen++)
    {
        exchange_ghost_int(g, rpp, GRID_W, rank, size);
        for (int r = 1; r <= rpp; r++)
        {
            for (int c = 0; c < GRID_W; c++)
            {
                int neighbors = 0;
                for (int dr = -1; dr <= 1; dr++)
                {
                    for (int dc = -1; dc <= 1; dc++)
                    {
                        if (dr == 0 && dc == 0)
                        {
                            continue;
                        }
                        int cc = c + dc;
                        if (cc < 0 || cc >= GRID_W)
                        {
                            continue;            /* ölü sınır */
                        }
                        neighbors += g[(r + dr) * GRID_W + cc];
                    }
                }
                int alive = g[r * GRID_W + c];
                if ((alive && (neighbors == 2 || neighbors == 3)) || (!alive && neighbors == 3))
                {
                    g2[r * GRID_W + c] = 1;
                }
                else
                {
                    g2[r * GRID_W + c] = 0;
                }
            }
        }
        for (int r = 1; r <= rpp; r++)
        {
            for (int c = 0; c < GRID_W; c++)
            {
                g[r * GRID_W + c] = g2[r * GRID_W + c];
            }
        }
    }

    int* full = NULL;
    if (rank == 0)
    {
        full = (int*)malloc(GRID_H * GRID_W * sizeof(int));
    }
    MPI_Gather(&g[1 * GRID_W], rpp * GRID_W, MPI_INT, full, rpp * GRID_W, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0)
    {
        printf("%d nesil sonrasi:\n", LIFE_GENS);
        for (int r = 0; r < GRID_H; r++)
        {
            for (int c = 0; c < GRID_W; c++)
            {
                printf("%c", full[r * GRID_W + c] ? '*' : '.');
            }
            printf("\n");
        }
        fflush(stdout);
        free(full);
    }
    free(g);
    free(g2);
}

int main(int argc, char** argv)
{
    int world_rank = 0;
    int world_size = 0;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    print_header(world_rank, "Barrier");
    demo_barrier(world_rank, world_size);

    print_header(world_rank, "Prefix-sum (daha onceki toplamlar / Scan)");
    prefix_sum(world_rank, world_size);

    print_header(world_rank, "Jacobi yinelemesi");
    jacobi_iteration(world_rank, world_size);

    print_header(world_rank, "Isi dagilimi (ghost points)");
    heat_distribution(world_rank, world_size);

    print_header(world_rank, "Hayat Oyunu (hucresel otomat)");
    game_of_life(world_rank, world_size);

    MPI_Finalize();
    return 0;
}
