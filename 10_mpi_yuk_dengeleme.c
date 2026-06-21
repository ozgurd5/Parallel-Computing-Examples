/*
 * 10_mpi_yuk_dengeleme.c — Yük Dengeleme ve Sonlandırma Tespiti
 * Kaynaklar: 13-MPI_ile_Yuk_Dengeleme.ipynb, 14-08.yuk.dengeleme.ppt.pdf
 *
 * --- TEORİ ---
 * Yük dengeleme: işlemcileri meşgul tutup en yüksek hızı elde etmek. Toplam süre en
 * geç bitirene bağlı olduğundan dengesizlik kötüdür.
 *   - Statik (süreç çalışmadan): round robin, rastgele atama, öz-yineli ikiye bölme,
 *     simulated annealing, genetik algoritma. Kusuru: süreleri önceden tahmin zor.
 *   - Dinamik (çalışırken): merkezi (patron iş havuzu) / merkezi olmayan / dağıtık.
 *     İş transferi: alıcı-başlatan (yüksek yükte iyi) vs gönderici-başlatan (düşük
 *     yükte iyi). Çizgi ve ağaç yapısında dengeleme de mümkündür.
 *
 * Sonlandırma tespiti: dağıtık hesabın ne zaman bittiğini anlamak. Koşullar: tüm
 * süreçlerde yerel sonlanma + yolda mesaj kalmaması. Algoritmalar: ack tabanlı,
 * zincir (tek/çift geçişli siyah-beyaz jeton), ağaç, sabit enerji.
 *
 * Bu dosya: MERKEZİ İŞ HAVUZU (notebook 13). Patron (rank 0) iş havuzunu tutar;
 * işçiler iş ister, patron iş yollar. İşçiler büyük işleri SHORT_TASK'a böler ve
 * kalanı havuza geri gönderir (SPLIT_TAG) -> dinamik dengeleme. Havuz boşalınca
 * patron EXIT_TAG yollar (basit sonlandırma). do_task gerçek işi MPI_Wtime ile
 * meşgul-bekleme olarak simüle eder (WORK_SCALE ile ölçeklenir).
 * NOT (basit sonlandırma sınırı): havuz boşalınca patron hemen çıkar; tam o an yoldaki son
 * SPLIT kalanı alınmayıp düşebilir. Sağlam çözüm sonlandırma tespiti (ack/jeton) ister;
 * burada sadelik için basit tutuldu.
 *
 * Çalıştırma: mpiexec -n 8 mpi_yuk_dengeleme.exe   (en az 2 süreç)
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#define REQUEST_TAG 0
#define TASK_TAG    1
#define SPLIT_TAG   2
#define EXIT_TAG    3
#define SHORT_TASK  5
#define WORK_SCALE  0.01
#define POOL_MAX    512

/* Verilen birim kadar meşgul bekleyerek işi simüle eder. */
static void do_task(const double units)
{
    double start = MPI_Wtime();
    while (MPI_Wtime() - start < units * WORK_SCALE)
    {
        /* meşgul bekleme */
    }
}

/* NE YAPAR: Patron (rank 0) iş havuzunu tutar; REQUEST_TAG gelince havuzdan iş yollar,
   SPLIT_TAG gelince bölünen kalanı havuza geri alır. Havuz boşalınca herkese EXIT_TAG.
   Çıktı: "rank K <- N birim" akışı, sonunda "bitti, sure = ... sn". */
static void run_master(const int size)
{
    double pool[POOL_MAX];
    int pool_count = 0;
    double total = 0.0;
    double start = MPI_Wtime();
    MPI_Status status;

    srand((unsigned int)time(NULL));
    for (int i = 0; i < 2 * size; i++)
    {
        double units = 2 + (rand() % 19);   /* 2..20 birim */
        total += units;
        pool[pool_count++] = units;
    }
    printf("toplam is yuku = %.0f birim\n", total);
    fflush(stdout);

    while (pool_count > 0)
    {
        double number = 0.0;
        MPI_Recv(&number, 1, MPI_DOUBLE, MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
        int src = status.MPI_SOURCE;
        int tag = status.MPI_TAG;

        if (tag == REQUEST_TAG)
        {
            double task = pool[--pool_count];   /* havuzdan iş çek */
            MPI_Send(&task, 1, MPI_DOUBLE, src, TASK_TAG, MPI_COMM_WORLD);
            printf("rank %d <- %.0f birim\n", src, task);
            fflush(stdout);
        }
        else if (tag == SPLIT_TAG)
        {
            pool[pool_count++] = number;        /* bölünen işi geri al */
            printf("rank %d -> %.0f birim geri verdi\n", src, number);
            fflush(stdout);
        }
    }

    double term = -1.0;
    for (int i = 1; i < size; i++)
    {
        MPI_Send(&term, 1, MPI_DOUBLE, i, EXIT_TAG, MPI_COMM_WORLD);
    }
    printf("bitti, sure = %.3f sn\n", MPI_Wtime() - start);
    fflush(stdout);
}

/* NE YAPAR: İşçi sürekli iş ister; gelen iş SHORT_TASK'tan büyükse fazlasını havuza geri
   yollar (dinamik dengeleme), kalanı do_task ile yapar. EXIT_TAG gelince durur.
   Örn. 18 birimlik iş → 5'er parça yapılır, kalan 13 havuza döner. */
static void run_worker(const int rank)
{
    MPI_Status status;

    while (1)
    {
        double number = 0.0;
        MPI_Send(&number, 1, MPI_DOUBLE, 0, REQUEST_TAG, MPI_COMM_WORLD);   /* iş iste */
        MPI_Recv(&number, 1, MPI_DOUBLE, 0, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
        if (status.MPI_TAG == EXIT_TAG)
        {
            break;
        }
        while (number > SHORT_TASK)            /* büyük işi böl, kalanı havuza geri ver */
        {
            double remainder = number - SHORT_TASK;
            number = SHORT_TASK;
            MPI_Send(&remainder, 1, MPI_DOUBLE, 0, SPLIT_TAG, MPI_COMM_WORLD);
        }
        if (number > 0.0)
        {
            do_task(number);
        }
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
            printf("en az 2 surec gerekir\n");
            fflush(stdout);
        }
        MPI_Finalize();
        return 0;
    }

    if (world_rank == 0)
    {
        run_master(world_size);
    }
    else
    {
        run_worker(world_rank);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
