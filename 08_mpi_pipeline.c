/*
 * 08_mpi_pipeline.c — İş Hattı (Pipeline) Hesaplamalar
 * Kaynak: 11-06.pipeline.ppt.pdf
 *
 * --- TEORİ ---
 * Pipeline: problem, biri bitince diğeri başlayan seri iş parçacıklarına bölünür;
 * her parça bağımsız bir süreçte çalışır (montaj hattı). Süreçler komşularıyla
 * (Pi-1, Pi+1) haberleşir. Üç fayda tipi:
 *   Tip 1: tüm problemin birden çok örneği aynı anda akıtılabiliyorsa.
 *   Tip 2: bir veri elemanı birden çok işlemle işlenecekse.
 *   Tip 3: sonraki aşamanın başlama bilgisi, süreç bitmeden iletilebiliyorsa.
 * (Örnek frekans filtresi: sinyal hattan geçerken her aşama bir frekansı siler.)
 *
 * Bu dosyadaki örnekler:
 *   1) Sayı toplama (Tip 1): her süreç soldan birikimi alır, kendi sayısını ekler,
 *      sağa iletir. Sonuç en son süreçte.
 *   2) Insertion sort (Tip 2): her süreç gördüğü en büyük sayıyı tutar, küçüğü öne
 *      iletir. Hat boyunca sayılar sıralanır.
 *   3) Eratosten kalburu (Tip 2): her süreç bir asalı tutar, katlarını eler,
 *      kalanları öne iletir; "terminator" ile biter.
 *   4) Geri yerine koyma (Tip 3): alt-üçgen sistemde Pi, x0..x(i-1) değerlerini alıp
 *      iletir, kendi xi'sini hesaplar.
 *
 * Çalıştırma: mpiexec -n 8 mpi_pipeline.exe   (en az 2 süreç)
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define SIEVE_N    50
#define MAX_EQ     64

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

/* 1) Sayı toplama (Tip 1): her sürecin sayısı (rank+1); sonuç son süreçte birikir.
   Örn. 8 süreç → son süreçte 1+2+…+8 = 36. */
static void pipeline_sum(const int rank, const int size)
{
    const int tag = 99;
    const int number = rank + 1;
    int accumulation = 0;
    MPI_Status status;

    if (rank == 0)
    {
        accumulation = number;
        MPI_Send(&accumulation, 1, MPI_INT, 1, tag, MPI_COMM_WORLD);
    }
    else
    {
        MPI_Recv(&accumulation, 1, MPI_INT, rank - 1, tag, MPI_COMM_WORLD, &status);
        accumulation += number;
        if (rank < size - 1)
        {
            MPI_Send(&accumulation, 1, MPI_INT, rank + 1, tag, MPI_COMM_WORLD);
        }
        else
        {
            printf("pipeline toplam (son surecte) = %d (beklenen %d)\n",
                   accumulation, size * (size + 1) / 2);
            fflush(stdout);
        }
    }
}

/* 2) Insertion sort (Tip 2): patron sayıları hatta besler; her süreç en büyük
   sayıyı tutar, küçüğü öne iletir. Sonuç azalan sırada toplanır.
   Örn. {5,2,8,...} → "987 962 ... 13 4" (azalan).
   Gizli kısıt: number=0 başlangıcı hatta fantom değer olarak akar; girdiler negatif olmadığından
   en küçük değer kabul edilip zararsız elenir. Negatif girdi sonucu bozar. */
static void pipeline_insertion_sort(const int rank, const int size)
{
    const int tag = 99;
    int number = 0;
    int newnum = 0;
    MPI_Status status;

    if (rank == 0)
    {
        srand((unsigned int)time(NULL));
        for (int i = 1; i < size; i++)
        {
            number = rand() % 1000;
            MPI_Send(&number, 1, MPI_INT, 1, tag, MPI_COMM_WORLD);
        }
        number = -1;   /* terminator */
        MPI_Send(&number, 1, MPI_INT, 1, tag, MPI_COMM_WORLD);

        printf("sirali (azalan): ");
        for (int i = 1; i < size; i++)
        {
            MPI_Recv(&number, 1, MPI_INT, i, tag, MPI_COMM_WORLD, &status);
            printf("%d ", number);
        }
        printf("\n");
        fflush(stdout);
    }
    else
    {
        while (newnum >= 0)
        {
            MPI_Recv(&newnum, 1, MPI_INT, rank - 1, tag, MPI_COMM_WORLD, &status);
            if (rank < size - 1)
            {
                int num = number;
                if (num > newnum)
                {
                    num = newnum;            /* küçük olanı öne ilet */
                }
                MPI_Send(&num, 1, MPI_INT, rank + 1, tag, MPI_COMM_WORLD);
            }
            if (number < newnum)
            {
                number = newnum;             /* büyük olanı sakla */
            }
        }
        MPI_Send(&number, 1, MPI_INT, 0, tag, MPI_COMM_WORLD);
    }
}

/* 3) Eratosten kalburu (Tip 2): her süreç ilk aldığı sayıyı asal olarak tutar,
   katlarını eler, kalanları öne iletir. Son süreç kalan asalları toplar.
   Örn. 2..50 → "2 3 5 7 11 ... 47" (asallar).
   DİKKAT (gizli kısıt): kalbur ancak yeterli süreçle doğrudur — son işçi kalanları filtresiz
   topladığı için sqrt(SIEVE_N) altı her asal ayrı bir işçiye düşmeli (SIEVE_N=50 → >=5 süreç).
   Az süreçte (örn. -n 2) 9,15,21,... bileşik elenmez, asal sanılır. Önerilen: -n 8. */
static void pipeline_sieve(const int rank, const int size)
{
    const int tag = 99;
    const int collect_tag = 88;
    const int terminator = -1;
    MPI_Status status;

    if (rank == 0)
    {
        for (int num = 2; num <= SIEVE_N; num++)
        {
            MPI_Send(&num, 1, MPI_INT, 1, tag, MPI_COMM_WORLD);
        }
        int term = terminator;
        MPI_Send(&term, 1, MPI_INT, 1, tag, MPI_COMM_WORLD);

        printf("asallar: ");
        for (int w = 1; w < size; w++)
        {
            int count = 0;
            int primes[SIEVE_N];
            MPI_Recv(&count, 1, MPI_INT, w, collect_tag, MPI_COMM_WORLD, &status);
            MPI_Recv(primes, count, MPI_INT, w, collect_tag, MPI_COMM_WORLD, &status);
            for (int k = 0; k < count; k++)
            {
                printf("%d ", primes[k]);
            }
        }
        printf("\n");
        fflush(stdout);
    }
    else
    {
        int my_prime = 0;
        int collected[SIEVE_N];
        int count = 0;
        int got_prime = 0;
        int number = 0;

        while (1)
        {
            MPI_Recv(&number, 1, MPI_INT, rank - 1, tag, MPI_COMM_WORLD, &status);
            if (number == terminator)
            {
                if (rank < size - 1)
                {
                    MPI_Send(&number, 1, MPI_INT, rank + 1, tag, MPI_COMM_WORLD);
                }
                break;
            }
            if (!got_prime)
            {
                my_prime = number;                 /* ilk gelen sayı = bu sürecin asalı */
                got_prime = 1;
                collected[count++] = my_prime;
            }
            else if (number % my_prime != 0)
            {
                if (rank < size - 1)
                {
                    MPI_Send(&number, 1, MPI_INT, rank + 1, tag, MPI_COMM_WORLD);
                }
                else
                {
                    collected[count++] = number;   /* son süreç kalanları toplar */
                }
            }
        }
        MPI_Send(&count, 1, MPI_INT, 0, collect_tag, MPI_COMM_WORLD);
        MPI_Send(collected, count, MPI_INT, 0, collect_tag, MPI_COMM_WORLD);
    }
}

/* 4) Geri yerine koyma (Tip 3): alt-üçgen sistem a[i][j]=1 (j<=i), b[i]=i+1 ->
   çözüm x[i]=1. Pi, x0..x(i-1)'i alıp iletir, sonra xi'yi hesaplar.
   Çıktı: tüm x[i] = 1.0. */
static void pipeline_back_substitution(const int rank, const int size)
{
    const int tag = 99;
    const int collect_tag = 88;
    const double b_i = rank + 1;          /* b[rank] */
    double x[MAX_EQ];
    MPI_Status status;

    if (rank == 0)
    {
        x[0] = b_i / 1.0;                 /* a[0][0] = 1 */
        if (size > 1)
        {
            MPI_Send(&x[0], 1, MPI_DOUBLE, 1, tag, MPI_COMM_WORLD);
        }
    }
    else
    {
        for (int j = 0; j < rank; j++)
        {
            MPI_Recv(&x[j], 1, MPI_DOUBLE, rank - 1, tag, MPI_COMM_WORLD, &status);
            if (rank < size - 1)
            {
                MPI_Send(&x[j], 1, MPI_DOUBLE, rank + 1, tag, MPI_COMM_WORLD);
            }
        }
        double sum = 0.0;
        for (int j = 0; j < rank; j++)
        {
            sum += 1.0 * x[j];            /* a[rank][j] = 1 */
        }
        x[rank] = (b_i - sum) / 1.0;      /* a[rank][rank] = 1 */
        if (rank < size - 1)
        {
            MPI_Send(&x[rank], 1, MPI_DOUBLE, rank + 1, tag, MPI_COMM_WORLD);
        }
        MPI_Send(&x[rank], 1, MPI_DOUBLE, 0, collect_tag, MPI_COMM_WORLD);
    }

    if (rank == 0)
    {
        printf("cozum x[i] (hepsi 1 beklenir): %.1f ", x[0]);
        for (int i = 1; i < size; i++)
        {
            double xi = 0.0;
            MPI_Recv(&xi, 1, MPI_DOUBLE, i, collect_tag, MPI_COMM_WORLD, &status);
            printf("%.1f ", xi);
        }
        printf("\n");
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

    if (world_size < 2)
    {
        if (world_rank == 0)
        {
            printf("bu ornek en az 2 surec gerektirir\n");
            fflush(stdout);
        }
        MPI_Finalize();
        return 0;
    }

    print_header(world_rank, "Pipeline sayi toplama (Tip 1)");
    pipeline_sum(world_rank, world_size);

    print_header(world_rank, "Pipeline insertion sort (Tip 2)");
    pipeline_insertion_sort(world_rank, world_size);

    print_header(world_rank, "Pipeline Eratosten kalburu (Tip 2)");
    pipeline_sieve(world_rank, world_size);

    print_header(world_rank, "Pipeline geri yerine koyma (Tip 3)");
    pipeline_back_substitution(world_rank, world_size);

    MPI_Finalize();
    return 0;
}
