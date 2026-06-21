/*
 * 11_mpi_moore.c — En Kısa Yol: Moore Algoritması
 * Kaynaklar: 14-08.yuk.dengeleme.ppt.pdf, 15-Is_havuzu...Moore_Algoritmasi.ipynb
 *
 * --- TEORİ ---
 * Tek kaynaklı en kısa yol. Moore (1957), Dijkstra'ya benzer ama daha fazla iş yapsa
 * da paralelleştirmeye daha uygundur (ağırlıklar pozitif olmalı). Temel güncelleme:
 *     dj = min(dj, di + w[i][j])
 * Bir köşenin mesafesi iyileşirse köşe (kuyrukta yoksa) yeniden değerlendirilmek üzere
 * FIFO köşe kuyruğuna eklenir.
 *
 * Çizge gösterimi: komşuluk matrisi (yoğun çizge için) veya komşuluk listesi (seyrek).
 * Burada komşuluk matrisi w[i][j] kullanılır; INF bağlantı yok demektir.
 *
 * Paralel (master-slave iş havuzu): patron mesafe dizisini ve köşe kuyruğunu tutar;
 * işçilere bir köşe + güncel mesafe dizisi yollar. İşçi köşenin komşularını tarar,
 * iyileşen mesafeleri patrona bildirir (TAG_UPDATE); bitince TAG_DONE yollar. Patron
 * güncellemeleri işler, iyileşen köşeleri kuyruğa ekler. Kuyruk boş + işçi yoksa
 * TAG_TERMINATE yollar. (Seri sürüm de karşılaştırma için aynı çizge üzerinde.)
 *
 * Çalıştırma: mpiexec -n 8 mpi_moore.exe   (paralel için en az 2 süreç)
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define N            10        /* düğüm sayısı */
#define INF          999       /* bağlantı yok */
#define QCAP         2048
#define TAG_TASK     1
#define TAG_UPDATE   2
#define TAG_DONE     3
#define TAG_TERMINATE 4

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

/* Sabit tohumla aynı çizgeyi üretir (tüm süreçlerde özdeş). %80 kenar, ağırlık 1-15. */
static void build_graph(int w[N][N])
{
    srand(12345);
    for (int i = 0; i < N; i++)
    {
        for (int j = 0; j < N; j++)
        {
            if (i == j)
            {
                w[i][j] = 0;
            }
            else if (rand() % 10 < 8)
            {
                w[i][j] = (rand() % 15) + 1;
            }
            else
            {
                w[i][j] = INF;
            }
        }
    }
}

/* Rotayı kökten hedefe doğru yazdırır (parent[] üzerinden geri takip). */
static void print_path(const int target, const int* parent)
{
    int path[N];
    int len = 0;

    for (int v = target; v != -1; v = parent[v])
    {
        path[len++] = v;
    }
    for (int k = len - 1; k >= 0; k--)
    {
        printf("%d%s", path[k], (k > 0) ? " -> " : "");
    }
}

/* Sonuçları yazdırır (mesafe + rota). */
static void print_results(const int* dist, const int* parent)
{
    printf("Hedef\tMesafe\tRota\n");
    for (int i = 0; i < N; i++)
    {
        printf("%d\t", i);
        if (dist[i] == INF)
        {
            printf("INF\tyol yok\n");
        }
        else
        {
            printf("%d\t", dist[i]);
            print_path(i, parent);
            printf("\n");
        }
    }
    fflush(stdout);
}

/* NE YAPAR: Tek süreçte Moore en-kisa-yol — 0 düğümünden tüm düğümlere mesafe. FIFO kuyruktan
   köşe çek, komşularını dj=min(dj, di+w) ile güncelle, iyileşen köşeyi (kuyrukta yoksa) ekle.
   Çıktı: her hedef için Mesafe + Rota (0 -> ... -> hedef). */
static void serial_moore(void)
{
    int w[N][N];
    int dist[N];
    int parent[N];
    int in_queue[N];
    int queue[QCAP];
    int q_head = 0;
    int q_tail = 0;

    build_graph(w);
    for (int i = 0; i < N; i++)
    {
        dist[i] = INF;
        parent[i] = -1;
        in_queue[i] = 0;
    }
    dist[0] = 0;
    queue[q_tail++] = 0;
    in_queue[0] = 1;

    while (q_head < q_tail)
    {
        int i = queue[q_head++];
        in_queue[i] = 0;
        for (int j = 0; j < N; j++)
        {
            if (w[i][j] != INF && i != j)
            {
                int new_dist = dist[i] + w[i][j];
                if (new_dist < dist[j])
                {
                    dist[j] = new_dist;
                    parent[j] = i;
                    if (!in_queue[j])
                    {
                        queue[q_tail++] = j;
                        in_queue[j] = 1;
                    }
                }
            }
        }
    }
    print_results(dist, parent);
}

/* NE YAPAR: Patron mesafe dizisi + FIFO köşe kuyruğunu tutar; boştaki işçilere (köşe + güncel
   dist) yollar, TAG_UPDATE ile gelen iyileşmeleri işler, iyileşen köşeyi kuyruğa ekler.
   Kuyruk boş + aktif işçi kalmayınca TAG_TERMINATE. Mesafeler seri sürümle birebir aynı
   (eşit-maliyetli yollarda rota/parent farklı olabilir; mesafe değeri tektir). */
static void run_master(const int size)
{
    int dist[N];
    int parent[N];
    int in_queue[N];
    int queue[QCAP];
    int q_head = 0;
    int q_tail = 0;
    int worker_busy[N + 64];
    int active = 0;
    MPI_Status status;

    for (int i = 0; i < N; i++)
    {
        dist[i] = INF;
        parent[i] = -1;
        in_queue[i] = 0;
    }
    for (int i = 0; i < size; i++)
    {
        worker_busy[i] = 0;
    }
    dist[0] = 0;
    queue[q_tail++] = 0;
    in_queue[0] = 1;

    while ((q_tail - q_head) > 0 || active > 0)
    {
        /* boştaki işçilere iş dağıt */
        for (int i = 1; i < size && (q_tail - q_head) > 0; i++)
        {
            if (!worker_busy[i])
            {
                int v = queue[q_head++];
                in_queue[v] = 0;
                MPI_Send(&v, 1, MPI_INT, i, TAG_TASK, MPI_COMM_WORLD);
                MPI_Send(dist, N, MPI_INT, i, TAG_TASK, MPI_COMM_WORLD);
                worker_busy[i] = 1;
                active++;
            }
        }

        if (active == 0)
        {
            break;
        }

        /* gelen mesajı işle */
        int buf[3] = {0, 0, 0};
        MPI_Recv(buf, 3, MPI_INT, MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
        int src = status.MPI_SOURCE;
        int tag = status.MPI_TAG;

        if (tag == TAG_UPDATE)
        {
            int target = buf[0];
            int new_dist = buf[1];
            int from = buf[2];
            if (new_dist < dist[target])
            {
                dist[target] = new_dist;
                parent[target] = from;
                if (!in_queue[target])
                {
                    queue[q_tail++] = target;
                    in_queue[target] = 1;
                }
            }
        }
        else if (tag == TAG_DONE)
        {
            worker_busy[src] = 0;
            active--;
        }
    }

    int dummy = -1;
    for (int i = 1; i < size; i++)
    {
        MPI_Send(&dummy, 1, MPI_INT, i, TAG_TERMINATE, MPI_COMM_WORLD);
    }
    print_results(dist, parent);
}

/* NE YAPAR: İşçi bir köşe v + güncel dist alır, v'nin komşularını tarar; dist[v]+w[v][j] < dist[j]
   olan her j için patrona TAG_UPDATE (j, yeni mesafe, v) yollar, bitince TAG_DONE. */
static void run_slave(const int rank, const int size)
{
    int w[N][N];
    MPI_Status status;

    build_graph(w);
    while (1)
    {
        int v = 0;
        MPI_Recv(&v, 1, MPI_INT, 0, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
        if (status.MPI_TAG == TAG_TERMINATE)
        {
            break;
        }

        int current_dist[N];
        MPI_Recv(current_dist, N, MPI_INT, 0, TAG_TASK, MPI_COMM_WORLD, &status);

        for (int j = 0; j < N; j++)
        {
            if (w[v][j] != INF && v != j)
            {
                int new_dist = current_dist[v] + w[v][j];
                if (new_dist < current_dist[j])
                {
                    int pack[3] = {j, new_dist, v};
                    MPI_Send(pack, 3, MPI_INT, 0, TAG_UPDATE, MPI_COMM_WORLD);
                }
            }
        }

        int done = 0;
        MPI_Send(&done, 1, MPI_INT, 0, TAG_DONE, MPI_COMM_WORLD);
    }
}

int main(int argc, char** argv)
{
    int world_rank = 0;
    int world_size = 0;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    print_header(world_rank, "Seri Moore (rank 0)");
    if (world_rank == 0)
    {
        serial_moore();
    }

    print_header(world_rank, "Paralel Moore (master-slave)");
    if (world_size < 2)
    {
        if (world_rank == 0)
        {
            printf("paralel surum icin en az 2 surec gerekir\n");
            fflush(stdout);
        }
    }
    else if (world_rank == 0)
    {
        run_master(world_size);
    }
    else
    {
        run_slave(world_rank, world_size);
    }

    MPI_Finalize();
    return 0;
}
