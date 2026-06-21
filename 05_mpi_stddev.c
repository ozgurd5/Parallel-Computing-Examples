/*
 * 05_mpi_stddev.c — Standart Sapma (Vize Soru 1)
 * Kaynak: 8-Cevap-Anahtari-PH_Vize_2026.pdf (Soru 1)
 *
 * --- TEORİ ---
 * N elemanlı bir dizinin standart sapması:  sigma = sqrt( Σ(xi - x̄)² / N )
 * (Cevap anahtarı toplamı N'e böler — kitle/population standart sapması.)
 *
 * Paralel algoritma (cevap anahtarındaki 7 adım):
 *   1. Master (rank 0) 1.000.000 elemanlı veriyi eşit parçalara böler  -> MPI_Scatter
 *   2. Her çekirdek kendi parçasının yerel toplamını hesaplar
 *   3. Yerel toplamlar rank 0'da birleştirilir                          -> MPI_Reduce (SUM)
 *   4. Rank 0 genel ortalamayı (x̄) hesaplar ve herkese yayınlar         -> MPI_Bcast
 *   5. Her çekirdek kendi elemanları için (xi - x̄)² toplamını hesaplar
 *   6. Kareli fark toplamları rank 0'da birleştirilir                   -> MPI_Reduce (SUM)
 *   7. Rank 0 toplamı N'e böler ve karekökünü alır                      -> sigma
 *
 * Çalıştırma: mpiexec -n 4 mpi_stddev.exe   (N süreç sayısına bölünebilmeli)
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define N_TOTAL 1000000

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

/* NE YAPAR: 1.000.000 elemanlı dizinin standart sapmasını paralel hesaplar (vize S1).
   NASIL: Scatter (dağıt) → yerel toplam → Reduce → ortalama (rank 0) → Bcast → her süreç
   (xi−ort)² yerel toplam → Reduce → rank 0: /N + karekök = σ.
   Örnek veri 0..99 tekrarlı (i%100) → ortalama ≈ 49.5, σ ≈ 28.87. */
static void standard_deviation(const int rank, const int size)
{
    const int per_proc = N_TOTAL / size;                 /* her sürece düşen eleman */
    const long effective_n = (long)per_proc * size;      /* fiilen işlenen toplam */
    double* data = NULL;                                  /* tam veri: sadece rank 0 */
    double* local = (double*)malloc(per_proc * sizeof(double));   /* parça: her süreç */
    double local_sum = 0.0;
    double total_sum = 0.0;
    double mean = 0.0;
    double local_sq = 0.0;
    double total_sq = 0.0;

    /* rank 0 örnek veriyi oluşturur (0..99 tekrarlayan, deterministik) */
    if (rank == 0)
    {
        data = (double*)malloc(effective_n * sizeof(double));
        for (long i = 0; i < effective_n; i++)
        {
            data[i] = (double)(i % 100);
        }
    }

    /* 1. veriyi eşit parçalara dağıt */
    MPI_Scatter(data, per_proc, MPI_DOUBLE, local, per_proc, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* 2. yerel toplam */
    for (int i = 0; i < per_proc; i++)
    {
        local_sum += local[i];
    }

    /* 3. yerel toplamları birleştir */
    MPI_Reduce(&local_sum, &total_sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    /* 4. ortalamayı hesapla ve yayınla */
    if (rank == 0)
    {
        mean = total_sum / (double)effective_n;
    }
    MPI_Bcast(&mean, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* 5. yerel kareli fark toplamı */
    for (int i = 0; i < per_proc; i++)
    {
        double diff = local[i] - mean;
        local_sq += diff * diff;
    }

    /* 6. kareli fark toplamlarını birleştir */
    MPI_Reduce(&local_sq, &total_sq, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    /* 7. standart sapma = sqrt(toplam / N) */
    if (rank == 0)
    {
        double sigma = sqrt(total_sq / (double)effective_n);
        printf("N=%ld, ortalama=%.4f, standart sapma=%.4f\n", effective_n, mean, sigma);
        fflush(stdout);
        free(data);
    }

    free(local);
}

int main(int argc, char** argv)
{
    int world_rank = 0;
    int world_size = 0;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    print_header(world_rank, "Standart sapma (Scatter -> Reduce -> Bcast -> Reduce)");
    standard_deviation(world_rank, world_size);

    MPI_Finalize();
    return 0;
}
