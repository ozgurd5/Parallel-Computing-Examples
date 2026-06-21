/*
 * 03_mpi_kolektif.c — Kolektif (Birlikte Çalışan) Haberleşme
 * Kaynaklar: 4-Hafta_3_mpi_2.pdf, 6-Paralel_Algoritmalar_Hafta4 (Lab + Keşif 1/2/3)
 *
 * --- TEORİ ---
 * Kolektif haberleşme, bir iletişimcideki TÜM süreçlerin katıldığı haberleşmedir.
 * Tek tek noktadan-noktaya mesajlaşmadan daha verimlidir (arka planda O(log N) ağaç).
 * Kritik kural: "herkes ya da hiç kimse" — bir süreç çağırmazsa deadlock olur.
 *
 * Temel fonksiyonlar:
 *   MPI_Bcast    : kökten herkese AYNI veriyi yayınlar.            A -> {A,A,A,A}
 *   MPI_Scatter  : bir diziyi PARÇALARA bölüp dağıtır.            {A,B,C,D} -> A B C D
 *   MPI_Gather   : parçaları tek süreçte diziye toplar (Scatter'ın tersi).
 *   MPI_Allgather: Gather + sonucu herkese dağıtır.
 *   MPI_Alltoall : her süreç her sürece bir parça gönderir (matris devriği gibi).
 *   MPI_Reduce   : parçaları bir işlemle (SUM/MAX/MIN/PROD/MAXLOC) tek değere indirger.
 *   MPI_Scan     : önek (prefix) indirgemesi — rank i, 0..i toplamını alır.
 *   MPI_Barrier  : tüm süreçler bu noktaya gelene dek bekler.
 *
 * Not: Scatter/Gather'da sayım parametresi SÜREÇ BAŞINA adettir (toplam değil!).
 * Çıktı sırası karışmasın diye her printf sonrası fflush(stdout).
 * Çalıştırma: mpiexec -n 4 mpi_kolektif.exe
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define MAX_PROCS 64
#define VEC_SIZE  1000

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

/* Bcast: rank 0'daki değeri herkese yayınlar. Örn. rank 0 value=12345 → Bcast sonrası tüm
   süreçlerde value=12345. */
static void demo_bcast(const int rank, const int size)
{
    int value = 0;

    if (rank == 0)
    {
        value = 12345;
    }
    MPI_Bcast(&value, 1, MPI_INT, 0, MPI_COMM_WORLD);
    printf("rank %d, Bcast sonrasi value=%d\n", rank, value);
    fflush(stdout);
}

/* Scatter: kökteki dizinin her elemanını bir sürece dağıtır (süreç başına 1). Örn. 4 süreçte
   {10,20,30,40} → rank0=10, rank1=20, rank2=30, rank3=40. */
static void demo_scatter(const int rank, const int size)
{
    int send_data[MAX_PROCS];
    int recv_value = 0;

    if (rank == 0)
    {
        for (int i = 0; i < size; i++)
        {
            send_data[i] = (i + 1) * 10;   /* 10, 20, 30, ... */
        }
    }
    /* sendcount = SÜREÇ BAŞINA adet (toplam değil) */
    MPI_Scatter(send_data, 1, MPI_INT, &recv_value, 1, MPI_INT, 0, MPI_COMM_WORLD);
    printf("rank %d, Scatter ile aldi: %d\n", rank, recv_value);
    fflush(stdout);
}

/* Gather: her sürecin değerini kökte bir dizide toplar (Scatter'ın tersi). Örn. her süreç
   (rank+1)*100 → rank 0: "100 200 300 400". */
static void demo_gather(const int rank, const int size)
{
    int send_value = (rank + 1) * 100;
    int recv_data[MAX_PROCS];

    MPI_Gather(&send_value, 1, MPI_INT, recv_data, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0)
    {
        printf("rank 0, Gather ile topladi: ");
        for (int i = 0; i < size; i++)
        {
            printf("%d ", recv_data[i]);
        }
        printf("\n");
        fflush(stdout);
    }
}

/* Allgather: Gather sonucu TÜM süreçlerde oluşur (hepsinde tam dizi). Örn. değerler rank+1 →
   her süreçte {1,2,3,4}. */
static void demo_allgather(const int rank, const int size)
{
    int send_value = rank + 1;
    int recv_data[MAX_PROCS];

    MPI_Allgather(&send_value, 1, MPI_INT, recv_data, 1, MPI_INT, MPI_COMM_WORLD);
    if (rank == 0)
    {
        printf("Allgather (hepsinde ayni dizi): ");
        for (int i = 0; i < size; i++)
        {
            printf("%d ", recv_data[i]);
        }
        printf("\n");
        fflush(stdout);
    }
}

/* Alltoall: her süreç her sürece bir değer gönderir (matris devriği mantığı). Örn. süreç i,
   j'ye (i*10+j) yollar → süreç j, her i'den (i*10+j) alır (sütun→satır geçişi). */
static void demo_alltoall(const int rank, const int size)
{
    int send_data[MAX_PROCS];
    int recv_data[MAX_PROCS];

    for (int j = 0; j < size; j++)
    {
        send_data[j] = rank * 10 + j;   /* rank -> süreç j'ye gidecek değer */
    }
    MPI_Alltoall(send_data, 1, MPI_INT, recv_data, 1, MPI_INT, MPI_COMM_WORLD);
    if (rank == 0)
    {
        printf("rank 0, Alltoall ile aldi: ");
        for (int i = 0; i < size; i++)
        {
            printf("%d ", recv_data[i]);
        }
        printf("\n");
        fflush(stdout);
    }
}

/* Reduce: değerleri SUM/MAX/MIN/PROD ile kökte tek değere indirger. Örn. 4 süreçte değerler
   1,2,3,4 → SUM=10, MAX=4, MIN=1, PROD=24. */
static void demo_reduce(const int rank, const int size)
{
    int my_value = rank + 1;   /* süreçler 1, 2, ..., size katkı verir */
    int sum = 0;
    int max = 0;
    int min = 0;
    int prod = 0;

    MPI_Reduce(&my_value, &sum, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&my_value, &max, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&my_value, &min, 1, MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(&my_value, &prod, 1, MPI_INT, MPI_PROD, 0, MPI_COMM_WORLD);
    if (rank == 0)
    {
        printf("Reduce -> SUM=%d MAX=%d MIN=%d PROD=%d\n", sum, max, min, prod);
        fflush(stdout);
    }
}

/* Scan: önek (prefix) indirgemesi — rank i, 0..i toplamını alır. Örn. değerler 1,1,1,1 →
   1,2,3,4 (burada değer rank+1 → 1,3,6,10). */
static void demo_scan(const int rank, const int size)
{
    int my_value = rank + 1;
    int prefix = 0;

    MPI_Scan(&my_value, &prefix, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    printf("rank %d, Scan(SUM) onek toplami: %d\n", rank, prefix);
    fflush(stdout);
}

/* Vektör toplama (kaynak 4): tüm diziyi Bcast et, her süreç kendi parçasını
   toplasın, sonuçları Reduce ile kökte birleştir.
   Örn. VEC_SIZE eleman hepsi 1 → toplam = chunk·size (≈ 1000). */
static void vector_sum(const int rank, const int size)
{
    int data[VEC_SIZE];
    int chunk = VEC_SIZE / size;
    int low = rank * chunk;
    int high = low + chunk;
    int my_sum = 0;
    int total = 0;

    if (rank == 0)
    {
        for (int i = 0; i < VEC_SIZE; i++)
        {
            data[i] = 1;   /* toplam yaklaşık VEC_SIZE olmalı */
        }
    }
    MPI_Bcast(data, VEC_SIZE, MPI_INT, 0, MPI_COMM_WORLD);
    for (int i = low; i < high; i++)
    {
        my_sum += data[i];
    }
    MPI_Reduce(&my_sum, &total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0)
    {
        printf("vektor toplami = %d (beklenen %d)\n", total, chunk * size);
        fflush(stdout);
    }
}

/* Scatter + Reduce kombinasyonu (kaynak 6): her süreç parçasını alır, ikiyle çarpar, Reduce ile
   toplanır. Örn. {1,2,3,4} → 2·(1+2+3+4) = 20. */
static void scatter_reduce_combo(const int rank, const int size)
{
    int send_data[MAX_PROCS];
    int sub_value = 0;
    int local = 0;
    int total = 0;

    if (rank == 0)
    {
        for (int i = 0; i < size; i++)
        {
            send_data[i] = i + 1;   /* 1, 2, ..., size */
        }
    }
    MPI_Scatter(send_data, 1, MPI_INT, &sub_value, 1, MPI_INT, 0, MPI_COMM_WORLD);
    local = sub_value * 2;
    MPI_Reduce(&local, &total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0)
    {
        printf("Scatter+Reduce sonuc: %d\n", total);   /* 2*(1+2+...+size) */
        fflush(stdout);
    }
}

/* Keşif 3: her sürecin bir "sıcaklık" verisi var; en yüksek sıcaklığı VE onu
   tutan rank'i MPI_MAXLOC ile, ortalamayı MPI_SUM ile buluruz.
   Örn. sıcaklıklar 20-35 → "en yuksek 34.20 (rank 5), ortalama 27.50".
   KAPSAM: MPI_MAXLOC + MPI_DOUBLE_INT, kaynak 6'daki MAXLOC challenge sorusundan gelir. */
static void explore3_stats_maxloc(const int rank, const int size)
{
    double temperature = 0.0;
    double sum = 0.0;
    struct
    {
        double value;
        int rank;
    } local_pair, global_pair;

    srand((unsigned int)(time(NULL) + rank));
    temperature = 20.0 + (rand() % 1500) / 100.0;   /* 20.00 - 35.00 arası */
    printf("rank %d sicaklik: %.2f\n", rank, temperature);
    fflush(stdout);

    local_pair.value = temperature;
    local_pair.rank = rank;
    MPI_Reduce(&local_pair, &global_pair, 1, MPI_DOUBLE_INT, MPI_MAXLOC, 0, MPI_COMM_WORLD);
    MPI_Reduce(&temperature, &sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    if (rank == 0)
    {
        printf("en yuksek sicaklik %.2f (rank %d), ortalama %.2f\n",
               global_pair.value, global_pair.rank, sum / size);
        fflush(stdout);
    }
}

/* Keşif 1: Scatter parametre tuzağı. Orijinal hatalı kod 12 elemanı 4 sürece
   dağıtırken sendcount=12 yazıyordu; doğrusu SÜREÇ BAŞINA adet = toplam/size.
   Örn. 4 süreç, per_proc=3 → rank0: 0 1 2, rank1: 3 4 5, rank2: 6 7 8, … */
static void explore1_scatter_param(const int rank, const int size)
{
    const int per_proc = 3;                 /* doğru sendcount (toplam değil) */
    const int total_elements = per_proc * size;
    int big_array[MAX_PROCS * 3];
    int local_array[3];

    if (rank == 0)
    {
        for (int i = 0; i < total_elements; i++)
        {
            big_array[i] = i;
        }
    }
    MPI_Scatter(big_array, per_proc, MPI_INT, local_array, per_proc, MPI_INT, 0, MPI_COMM_WORLD);
    printf("rank %d aldi: %d %d %d\n", rank, local_array[0], local_array[1], local_array[2]);
    fflush(stdout);
}

/* Keşif 2: Deadlock tuzağı. Hatalı kod Bcast'ı 'if (rank != 0)' içine alıyordu;
   rank 0 hiç çağırmadığı için diğerleri sonsuza dek beklerdi. Doğrusu: TÜM
   süreçler kolektifi çağırmalı ("herkes ya da hiç kimse").
   Çıktı: tüm ranklarda value=999 (deadlock yok). */
static void explore2_no_deadlock(const int rank, const int size)
{
    int value = 0;

    if (rank == 0)
    {
        value = 999;
    }
    MPI_Bcast(&value, 1, MPI_INT, 0, MPI_COMM_WORLD);   /* tüm ranklar çağırır */
    printf("rank %d, deadlock'suz Bcast value=%d\n", rank, value);
    fflush(stdout);
}

/* Lab teslimatı: Scatter ile dağıtılan verinin karesini al, Gather ile kökte
   topla. (4 ve 8 süreçle test edilir.)
   Örn. {1,2,3,4} → kareler {1,4,9,16}. */
static void lab1_scatter_square_gather(const int rank, const int size)
{
    int send_data[MAX_PROCS];
    int recv_value = 0;
    int squared = 0;
    int gathered[MAX_PROCS];

    if (rank == 0)
    {
        for (int i = 0; i < size; i++)
        {
            send_data[i] = i + 1;   /* 1, 2, ..., size */
        }
    }
    MPI_Scatter(send_data, 1, MPI_INT, &recv_value, 1, MPI_INT, 0, MPI_COMM_WORLD);
    squared = recv_value * recv_value;
    MPI_Gather(&squared, 1, MPI_INT, gathered, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0)
    {
        printf("kareler: ");
        for (int i = 0; i < size; i++)
        {
            printf("%d ", gathered[i]);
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

    print_header(world_rank, "Bcast");
    demo_bcast(world_rank, world_size);

    print_header(world_rank, "Scatter");
    demo_scatter(world_rank, world_size);

    print_header(world_rank, "Gather");
    demo_gather(world_rank, world_size);

    print_header(world_rank, "Allgather");
    demo_allgather(world_rank, world_size);

    print_header(world_rank, "Alltoall");
    demo_alltoall(world_rank, world_size);

    print_header(world_rank, "Reduce (SUM/MAX/MIN/PROD)");
    demo_reduce(world_rank, world_size);

    print_header(world_rank, "Scan (onek toplami)");
    demo_scan(world_rank, world_size);

    print_header(world_rank, "Vektor toplama (Bcast + Reduce)");
    vector_sum(world_rank, world_size);

    print_header(world_rank, "Scatter + Reduce kombinasyonu");
    scatter_reduce_combo(world_rank, world_size);

    print_header(world_rank, "Kesif 3: MAXLOC istatistik");
    explore3_stats_maxloc(world_rank, world_size);

    print_header(world_rank, "Kesif 1: Scatter parametre tuzagi");
    explore1_scatter_param(world_rank, world_size);

    print_header(world_rank, "Kesif 2: deadlock'suz Bcast");
    explore2_no_deadlock(world_rank, world_size);

    print_header(world_rank, "Lab: Scatter -> kare -> Gather");
    lab1_scatter_square_gather(world_rank, world_size);

    MPI_Finalize();
    return 0;
}
