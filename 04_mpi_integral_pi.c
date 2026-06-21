/*
 * 04_mpi_integral_pi.c — Sayısal İntegral ile Pi Hesabı
 * Kaynaklar: 7-MPI_ile_Pi_Sayisi_Hesabi.ipynb, 6-...Kolektif_Haberlesme.pdf
 *
 * --- TEORİ ---
 * Pi sayısı şu integralden bulunur:   pi = ∫₀¹ 4 / (1 + x²) dx
 * Aralığı n adet dikdörtgene bölüp (Riemann toplamı, orta-nokta kuralı) alanları
 * toplarız. n büyüdükçe sonuç hassaslaşır. Adım: step = 1/n; i. dikdörtgenin orta
 * noktası x = (i + 0.5) * step; katkısı 4/(1+x²) * step.
 *
 * İş paylaşımı: her süreç i = rank, rank+size, rank+2*size, ... indekslerini işler
 * (döngüsel/cyclic dağıtım), kendi kısmi toplamını bulur. Sonra:
 *   - Manuel sürüm: rank 0, n'i Send ile dağıtır, kısmi toplamları Recv ile tek tek
 *     toplar. Rank 0 darboğazdır, maliyet O(p) iletişim.
 *   - Kolektif sürüm: n'i Bcast, kısmi toplamları Reduce ile toplar. Daha sade ve
 *     O(log p) verimli. (Kademeli iyileştirme: manuel -> kolektif.)
 *
 * Çalıştırma: mpiexec -n 4 mpi_integral_pi.exe
 */

#include <mpi.h>
#include <stdio.h>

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

/* NE YAPAR: π'yi sayısal integralle hesaplar. rank 0, n'i (dikdörtgen sayısı) her işçiye Send ile
   yollar; her süreç i=rank, rank+size,… dikdörtgenlerinin alanını toplar; kısmi toplamlar rank 0'da
   Recv ile tek tek toplanır. Manuel olduğu için rank 0 darboğaz (O(p)). Sonuç π ≈ 3.1415926536. */
static void pi_manual(const int rank, const int size)
{
    long n = 0;
    double step = 0.0;
    double local_sum = 0.0;
    double start = 0.0;
    MPI_Status status;

    if (rank == 0)
    {
        n = 100000000;            /* 100 milyon dikdörtgen */
        start = MPI_Wtime();
        for (int dest = 1; dest < size; dest++)
        {
            MPI_Send(&n, 1, MPI_LONG, dest, 0, MPI_COMM_WORLD);
        }
    }
    else
    {
        MPI_Recv(&n, 1, MPI_LONG, 0, 0, MPI_COMM_WORLD, &status);
    }

    step = 1.0 / (double)n;
    for (long i = rank; i < n; i += size)
    {
        double x = (i + 0.5) * step;
        local_sum += 4.0 / (1.0 + x * x);
    }
    local_sum *= step;

    if (rank == 0)
    {
        double pi = local_sum;
        for (int src = 1; src < size; src++)
        {
            double partial = 0.0;
            MPI_Recv(&partial, 1, MPI_DOUBLE, src, 1, MPI_COMM_WORLD, &status);
            pi += partial;
        }
        printf("manuel   -> pi = %.16f, sure = %.4f sn\n", pi, MPI_Wtime() - start);
        fflush(stdout);
    }
    else
    {
        MPI_Send(&local_sum, 1, MPI_DOUBLE, 0, 1, MPI_COMM_WORLD);
    }
}

/* NE YAPAR: Aynı π hesabı ama n'i Bcast ile dağıtır, kısmi toplamları Reduce(SUM) ile birleştirir.
   Manuel sürüme göre daha sade ve O(log p) verimli. Sonuç π ≈ 3.1415926536. */
static void pi_collective(const int rank, const int size)
{
    long n = 0;
    double step = 0.0;
    double local_sum = 0.0;
    double pi = 0.0;
    double start = 0.0;

    if (rank == 0)
    {
        n = 100000000;
        start = MPI_Wtime();
    }
    MPI_Bcast(&n, 1, MPI_LONG, 0, MPI_COMM_WORLD);

    step = 1.0 / (double)n;
    for (long i = rank; i < n; i += size)
    {
        double x = (i + 0.5) * step;
        local_sum += 4.0 / (1.0 + x * x);
    }
    local_sum *= step;

    MPI_Reduce(&local_sum, &pi, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0)
    {
        printf("kolektif -> pi = %.16f, sure = %.4f sn\n", pi, MPI_Wtime() - start);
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

    print_header(world_rank, "Pi - manuel (Send/Recv)");
    pi_manual(world_rank, world_size);

    print_header(world_rank, "Pi - kolektif (Bcast/Reduce)");
    pi_collective(world_rank, world_size);

    MPI_Finalize();
    return 0;
}
