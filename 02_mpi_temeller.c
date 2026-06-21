/*
 * 02_mpi_temeller.c — MPI Temelleri (Noktadan Noktaya Haberleşme)
 * Kaynaklar: 3-Hafta_2_2_mpi_giris.pdf, 5-MPI_Ornek...ipynb, vize S5 (8-Cevap-Anahtari)
 *
 * --- TEORİ ---
 * Mesaj geçmeli (message passing) modelde her süreç kendi belleğine sahiptir ve
 * veriyi açıkça mesajlarla paylaşır. MPI bu modelin standart kütüphanesidir.
 *
 * 6 temel fonksiyon:
 *   MPI_Init / MPI_Finalize  : MPI ortamını açar / kapatır.
 *   MPI_Comm_size            : iletişimcideki toplam süreç sayısı.
 *   MPI_Comm_rank            : sürecin kendi sıra numarası (rank), 0..size-1.
 *   MPI_Send / MPI_Recv      : noktadan-noktaya veri gönderme / alma.
 *
 * SPMD: tüm süreçler AYNI programı çalıştırır; ne yapacaklarını "rank" belirler.
 * Master-slave (sahip-köle): rank 0 işi yönetir, diğerleri parça işler.
 *
 * Bloklanma (blocking): MPI_Send mesaj güvenle yola çıkana, MPI_Recv mesaj tümüyle
 *   gelene kadar bekler. Etiket (tag) mesajları ayırır; MPI_Status alınan mesajın
 *   kaynağını/etiketini/boyutunu taşır. MPI_COMM_WORLD varsayılan iletişimcidir.
 *
 * Bloklanmayan (non-blocking): MPI_Isend/MPI_Irecv hemen döner; tamamlanma
 *   MPI_Wait/MPI_Test ile kontrol edilir. Senkron: MPI_Ssend ancak alıcı almaya
 *   başlayınca döner (hem taşır hem senkronize eder).
 *
 * Çıktı notu: süreçler ortak stdout tamponuna yazdığı için sıra karışabilir; her
 * printf'ten sonra fflush(stdout) çağırarak tamponu hemen boşaltıyoruz.
 * Çalıştırma: mpiexec -n 4 mpi_temeller.exe
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

/* Demo 1: her süreç kendi rank'ini ve toplam süreç sayısını yazar.
   Çıktı (8 süreç): "rank 0 / 8" … "rank 7 / 8" (satır sırası karışık olabilir). */
static void demo_hello(const int rank, const int size)
{
    printf("rank %d / %d\n", rank, size);
    fflush(stdout);
}

/* Demo 2: patron (rank 0) "Hello, world"u Send ile her işçiye yollar; her işçi Recv edip yazar.
   Çıktı: "rank 0 mesaji 7 isciye gonderdi" + her işçi "rank k aldi: Hello, world". */
static void demo_master_to_all(const int rank, const int size)
{
    const int tag = 99;
    char message[32];
    MPI_Status status;

    if (rank == 0)
    {
        strcpy(message, "Hello, world");

        for (int dest = 1; dest < size; dest++)
        {
            MPI_Send(message, (int)strlen(message) + 1, MPI_CHAR, dest, tag, MPI_COMM_WORLD);
        }

        printf("rank 0 mesaji %d isciye gonderdi\n", size - 1);
        fflush(stdout);
    }

    else
    {
        MPI_Recv(message, 32, MPI_CHAR, 0, tag, MPI_COMM_WORLD, &status);
        printf("rank %d aldi: %s\n", rank, message);
        fflush(stdout);
    }
}

/* Demo 3: üretici (rank 0) 5 mesajı sırayla rank 1'e yollar; tüketici (rank 1) sırayla alıp yazar.
   Çıktı: "Selam," / "bu mesaj" / "tekrar" / "ve tekrar" / "yollanacaktir." (en az 2 süreç gerekir). */
static void demo_producer_consumer(const int rank, const int size)
{
    const int tag = 99;
    const int item_count = 5;
    char message[32];
    MPI_Status status;

    if (size < 2)
    {
        if (rank == 0)
        {
            printf("atlandi (en az 2 surec gerekir)\n");
            fflush(stdout);
        }

        return;
    }

    if (rank == 0)
    {
        for (int i = 0; i < item_count; i++)
        {
            switch (i % 5)
            {
                case 0: strcpy(message, "Selam,"); break;
                case 1: strcpy(message, "bu mesaj"); break;
                case 2: strcpy(message, "tekrar"); break;
                case 3: strcpy(message, "ve tekrar"); break;
                case 4: strcpy(message, "yollanacaktir."); break;
            }
            MPI_Send(message, (int)strlen(message) + 1, MPI_CHAR, 1, tag, MPI_COMM_WORLD);
        }
    }

    else if (rank == 1)
    {
        for (int i = 0; i < item_count; i++)
        {
            MPI_Recv(message, 32, MPI_CHAR, 0, tag, MPI_COMM_WORLD, &status);
            printf("tuketici (rank 1) aldi: %s\n", message);
            fflush(stdout);
        }
    }
}

/* Demo 4: rank 0, 1234'ü tag=7 ile rank 1'e yollar; rank 1 alır, status'tan kaynağı/etiketi okur.
   Çıktı: "rank 1 deger=1234 aldi (kaynak=0, tag=7)". */
static void demo_tag_and_status(const int rank, const int size)
{
    const int tag = 7;
    MPI_Status status;

    if (size < 2)
    {
        if (rank == 0)
        {
            printf("atlandi (en az 2 surec gerekir)\n");
            fflush(stdout);
        }
        return;
    }

    if (rank == 0)
    {
        int value = 1234;
        MPI_Send(&value, 1, MPI_INT, 1, tag, MPI_COMM_WORLD);
    }
    else if (rank == 1)
    {
        int value = 0;

        MPI_Recv(&value, 1, MPI_INT, 0, tag, MPI_COMM_WORLD, &status);
        printf("rank 1 deger=%d aldi (kaynak=%d, tag=%d)\n",
               value, status.MPI_SOURCE, status.MPI_TAG);
        fflush(stdout);
    }
}

/* Demo 5: rank 0 hemen dönen MPI_Isend ile 42 yollar (arada hesap yapabilir), MPI_Wait ile
   tamamlar; rank 1 MPI_Irecv + Wait ile alır. Çıktı: "rank 1, bloklanmayan recv ile 42 aldi". */
static void demo_nonblocking(const int rank, const int size)
{
    const int tag = 5;
    MPI_Request request;
    MPI_Status status;

    if (size < 2)
    {
        if (rank == 0)
        {
            printf("atlandi (en az 2 surec gerekir)\n");
            fflush(stdout);
        }
        return;
    }

    if (rank == 0)
    {
        int value = 42;
        MPI_Isend(&value, 1, MPI_INT, 1, tag, MPI_COMM_WORLD, &request);
        /* mesaj yoldayken burada faydalı hesap yapılabilir (örtüşme) */
        MPI_Wait(&request, &status);
    }
    else if (rank == 1)
    {
        int value = 0;
        MPI_Irecv(&value, 1, MPI_INT, 0, tag, MPI_COMM_WORLD, &request);
        MPI_Wait(&request, &status);
        printf("rank 1, bloklanmayan recv ile %d aldi\n", value);
        fflush(stdout);
    }
}

/* Demo 6: rank 0 MPI_Ssend ile 777 yollar — Ssend ancak alıcı (rank 1) almaya başlayınca döner
   (hem veri taşır hem senkronize eder). Çıktı: "rank 1, Ssend ile 777 aldi". */
static void demo_synchronous(const int rank, const int size)
{
    const int tag = 3;
    MPI_Status status;

    if (size < 2)
    {
        if (rank == 0)
        {
            printf("atlandi (en az 2 surec gerekir)\n");
            fflush(stdout);
        }
        return;
    }

    if (rank == 0)
    {
        int value = 777;
        MPI_Ssend(&value, 1, MPI_INT, 1, tag, MPI_COMM_WORLD);
    }
    else if (rank == 1)
    {
        int value = 0;
        MPI_Recv(&value, 1, MPI_INT, 0, tag, MPI_COMM_WORLD, &status);
        printf("rank 1, Ssend ile %d aldi\n", value);
        fflush(stdout);
    }
}

/*
 * Vize S5: her süreç rastgele bir tamsayı üretir. rank 0 dışındakiler değerini
 * rank 0'a gönderir; rank 0 tüm değerleri (kendisininki dahil) toplar ve yazar.
 * (Saf Send/Recv; master-slave toplama elle yapılır.)
 * Çıktı: her rank "rank k uretti: X", sonunda rank 0 tüm sayıların toplamını yazar.
 */
static void exam_q5_random_sum(const int rank, const int size)
{
    MPI_Status status;
    int my_value;

    srand((unsigned int)(time(NULL) + rank));   /* zaman + rank: her calistirmada farkli, ranklar cakismaz */
    my_value = rand() % 100;
    printf("rank %d uretti: %d\n", rank, my_value);
    fflush(stdout);
    MPI_Barrier(MPI_COMM_WORLD);

    if (rank != 0)
    {
        MPI_Send(&my_value, 1, MPI_INT, 0, 0, MPI_COMM_WORLD);
    }
    else
    {
        int total = my_value;
        for (int src = 1; src < size; src++)
        {
            int incoming = 0;
            MPI_Recv(&incoming, 1, MPI_INT, src, 0, MPI_COMM_WORLD, &status);
            total += incoming;
        }
        printf("rank 0, tum rastgele sayilarin toplami = %d\n", total);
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

    print_header(world_rank, "Demo 1: hello (rank / size)");
    demo_hello(world_rank, world_size);

    print_header(world_rank, "Demo 2: patron herkese gonderir (Send/Recv)");
    demo_master_to_all(world_rank, world_size);

    print_header(world_rank, "Demo 3: uretici / tuketici");
    demo_producer_consumer(world_rank, world_size);

    print_header(world_rank, "Demo 4: tag ve status");
    demo_tag_and_status(world_rank, world_size);

    print_header(world_rank, "Demo 5: bloklanmayan (Isend / Irecv / Wait)");
    demo_nonblocking(world_rank, world_size);

    print_header(world_rank, "Demo 6: senkron gonderme (Ssend)");
    demo_synchronous(world_rank, world_size);

    print_header(world_rank, "Vize S5: rastgele sayilar rank 0'da toplanir");
    exam_q5_random_sum(world_rank, world_size);

    MPI_Finalize();
    return 0;
}
