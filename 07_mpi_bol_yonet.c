/*
 * 07_mpi_bol_yonet.c — Parçalara Ayırma ve Böl-Yönet (Divide & Conquer)
 * Kaynak: 10-05.bol.yonet.ppt.pdf
 *
 * --- TEORİ ---
 * Böl-yönet: problem aynı formda alt problemlere bölünür, çözülür, sonuçlar
 * birleştirilir (genelde ağaç yapısı). Ayrı süreçler ayrı dallara atanabilir.
 *
 * Bu dosyadaki örnekler:
 *  1) Dizi toplama: parçala -> yerel topla -> ağaç birleştirme (Reduce).
 *  2) Bucket sort (basit paralel sürüm: "her kovaya bir işlemci"). Sayılar değer
 *     aralıklarına göre kovalara ayrılır, her kovayı bir süreç sıralar, kovalar
 *     sırayla birleştirilince dizi sıralı olur.
 *  3) Sayısal integral - yamuk (trapezoidal) kuralı: alan parçalara bölünür, her
 *     süreç bir kısmını toplar, Reduce ile birleştirilir.
 *  4) N-cisim (gravitational N-body), naif O(N²): her cisim diğer N-1 cisimden
 *     etkilenir. Cisimler süreçlere bölünür; her adımda pozisyonlar Allgather ile
 *     paylaşılır. (Çok büyük N için O(N log N) Barnes-Hut kullanılır: cisimler bir
 *     küpe konur, sekiz alt küpe öz-yineli bölünüp octree kurulur, uzak gruplar
 *     kütle merkeziyle temsil edilir. Dikgen öz-yineli bölme de bir yöntemdir.
 *     Bunlar teori; burada naif sürüm kodlanmıştır.)
 *
 * Not: N-cisim, iki cisim arası mesafe r = sqrt(dx²+dy²) gerektirir; bu yüzden
 * math.h/sqrt kullanılır (kaynak 10 math.h içerir; sqrt fiziğin gereği).
 *
 * Çalıştırma: mpiexec -n 4 mpi_bol_yonet.exe
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

#define DC_N       1024
#define BS_N       40
#define BS_MAX     100
#define NB_BODIES  8
#define NB_STEPS   10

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

/* Basit yerel sıralama (insertion sort). */
static void insertion_sort(int* arr, const int count)
{
    for (int i = 1; i < count; i++)
    {
        int key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j] > key)
        {
            arr[j + 1] = arr[j];
            j--;
        }
        arr[j + 1] = key;
    }
}

/* 1) Böl-yönet ile dizi toplama: Scatter ile böl, yerel topla, Reduce ile birleştir.
   Örn. data = 1..N → toplam N(N+1)/2 (N=1024 → 524800). */
static void divide_conquer_sum(const int rank, const int size)
{
    const int chunk = DC_N / size;
    const int effective = chunk * size;
    int data[DC_N];
    int* local = (int*)malloc(chunk * sizeof(int));
    long local_sum = 0;
    long total = 0;

    if (rank == 0)
    {
        for (int i = 0; i < effective; i++)
        {
            data[i] = i + 1;   /* 1, 2, ..., effective */
        }
    }

    MPI_Scatter(data, chunk, MPI_INT, local, chunk, MPI_INT, 0, MPI_COMM_WORLD);
    for (int i = 0; i < chunk; i++)
    {
        local_sum += local[i];
    }
    MPI_Reduce(&local_sum, &total, 1, MPI_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        long expected = (long)effective * (effective + 1) / 2;
        printf("toplam = %ld (beklenen %ld)\n", total, expected);
        fflush(stdout);
    }
    free(local);
}

/* 2) Bucket sort - basit paralel sürüm (her kovaya bir işlemci). rank 0 sayıları
   değer aralıklarına göre kovalara ayırır; kova b'yi süreç b sıralar; sıralı
   kovalar sırayla birleştirilince sonuç sıralı olur.
   Çıktı: BS_N rastgele sayı, baştan sona artan sıralı. */
static void bucket_sort(const int rank, const int size)
{
    MPI_Status status;

    if (rank == 0)
    {
        int data[BS_N];
        int result[BS_N];
        int result_count = 0;

        srand((unsigned int)time(NULL));
        for (int i = 0; i < BS_N; i++)
        {
            data[i] = rand() % BS_MAX;
        }

        for (int b = 0; b < size; b++)
        {
            int low = b * BS_MAX / size;
            int high = (b + 1) * BS_MAX / size;   /* kova b -> [low, high) */
            int bucket[BS_N];
            int count = 0;

            for (int i = 0; i < BS_N; i++)
            {
                if (data[i] >= low && data[i] < high)
                {
                    bucket[count++] = data[i];
                }
            }

            if (b == 0)
            {
                insertion_sort(bucket, count);
                for (int k = 0; k < count; k++)
                {
                    result[result_count++] = bucket[k];
                }
            }
            else
            {
                MPI_Send(&count, 1, MPI_INT, b, 0, MPI_COMM_WORLD);
                MPI_Send(bucket, count, MPI_INT, b, 1, MPI_COMM_WORLD);
            }
        }

        for (int b = 1; b < size; b++)
        {
            int count = 0;
            MPI_Recv(&count, 1, MPI_INT, b, 2, MPI_COMM_WORLD, &status);
            MPI_Recv(&result[result_count], count, MPI_INT, b, 3, MPI_COMM_WORLD, &status);
            result_count += count;
        }

        printf("sirali: ");
        for (int i = 0; i < result_count; i++)
        {
            printf("%d ", result[i]);
        }
        printf("\n");
        fflush(stdout);
    }
    else
    {
        int count = 0;
        int bucket[BS_N];

        MPI_Recv(&count, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, &status);
        MPI_Recv(bucket, count, MPI_INT, 0, 1, MPI_COMM_WORLD, &status);
        insertion_sort(bucket, count);
        MPI_Send(&count, 1, MPI_INT, 0, 2, MPI_COMM_WORLD);
        MPI_Send(bucket, count, MPI_INT, 0, 3, MPI_COMM_WORLD);
    }
}

/* 3) Sayısal integral - yamuk kuralı: pi = ∫₀¹ 4/(1+x²) dx. Uç noktalar yarım
   ağırlıklı, iç noktalar tam ağırlıklı. İç noktalar süreçlere bölünür. Sonuç ≈ π (3.14159…). */
static void trapezoidal_integral(const int rank, const int size)
{
    const long n = 1000000;
    const double step = 1.0 / (double)n;
    double local_sum = 0.0;
    double interior = 0.0;

    /* iç noktalar i = 1..n-1, döngüsel dağıtım */
    for (long i = rank + 1; i < n; i += size)
    {
        double x = i * step;
        local_sum += 4.0 / (1.0 + x * x);
    }
    MPI_Reduce(&local_sum, &interior, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        double f0 = 4.0 / (1.0 + 0.0);          /* x = 0 */
        double f1 = 4.0 / (1.0 + 1.0);          /* x = 1 */
        double area = step * (f0 / 2.0 + f1 / 2.0 + interior);
        printf("yamuk kurali integral = %.10f (pi)\n", area);
        fflush(stdout);
    }
}

/* 4) Naif N-cisim (O(N²)): cisimler bloklara bölünür, her adımda pozisyonlar
   Allgather ile paylaşılır, her süreç kendi cisimlerinin kuvvetini hesaplar.
   Çıktı: NB_STEPS adım sonrası her cismin (x, y) pozisyonu.
   UYARI: NB_BODIES süreç sayısına TAM bölünmeli (örn. -n 1/2/4/8). Bölünmezse artan
   cisimler (per_proc*size sonrası) hiçbir sürece düşmez -> güncellenmeden başlangıç
   konumunda kalır ve Allgather eksik olur (sessiz yanlış sonuç). */
static void nbody_naive(const int rank, const int size)
{
    const double g = 1.0;
    const double dt = 0.01;
    const double soft = 0.01;          /* yumuşatma: sıfıra bölmeyi önler */
    const int per_proc = NB_BODIES / size;
    const int my_start = rank * per_proc;
    double x[NB_BODIES];
    double y[NB_BODIES];
    double vx[NB_BODIES];
    double vy[NB_BODIES];
    double mass[NB_BODIES];
    double send_x[NB_BODIES];
    double send_y[NB_BODIES];

    for (int i = 0; i < NB_BODIES; i++)
    {
        x[i] = (double)i;
        y[i] = (double)(i % 2);
        vx[i] = 0.0;
        vy[i] = 0.0;
        mass[i] = 1.0;
    }

    for (int step = 0; step < NB_STEPS; step++)
    {
        for (int i = my_start; i < my_start + per_proc; i++)
        {
            double fx = 0.0;
            double fy = 0.0;
            for (int j = 0; j < NB_BODIES; j++)
            {
                if (j == i)
                {
                    continue;
                }
                double dx = x[j] - x[i];
                double dy = y[j] - y[i];
                double r = sqrt(dx * dx + dy * dy + soft);
                double f = g * mass[i] * mass[j] / (r * r);
                fx += f * dx / r;
                fy += f * dy / r;
            }
            vx[i] += fx / mass[i] * dt;
            vy[i] += fy / mass[i] * dt;
        }

        for (int i = my_start; i < my_start + per_proc; i++)
        {
            x[i] += vx[i] * dt;
            y[i] += vy[i] * dt;
        }

        /* kendi bloğunu gönder, herkesin güncel pozisyonunu al (blok sırası doğru) */
        for (int k = 0; k < per_proc; k++)
        {
            send_x[k] = x[my_start + k];
            send_y[k] = y[my_start + k];
        }
        MPI_Allgather(send_x, per_proc, MPI_DOUBLE, x, per_proc, MPI_DOUBLE, MPI_COMM_WORLD);
        MPI_Allgather(send_y, per_proc, MPI_DOUBLE, y, per_proc, MPI_DOUBLE, MPI_COMM_WORLD);
    }

    if (rank == 0)
    {
        printf("%d adim sonrasi pozisyonlar:\n", NB_STEPS);
        for (int i = 0; i < NB_BODIES; i++)
        {
            printf("  cisim %d: (%.3f, %.3f)\n", i, x[i], y[i]);
        }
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

    print_header(world_rank, "Bol-yonet ile dizi toplama");
    divide_conquer_sum(world_rank, world_size);

    print_header(world_rank, "Bucket sort (her kovaya bir islemci)");
    bucket_sort(world_rank, world_size);

    print_header(world_rank, "Sayisal integral - yamuk kurali");
    trapezoidal_integral(world_rank, world_size);

    print_header(world_rank, "Naif N-cisim (O(N^2), Allgather)");
    nbody_naive(world_rank, world_size);

    MPI_Finalize();
    return 0;
}
