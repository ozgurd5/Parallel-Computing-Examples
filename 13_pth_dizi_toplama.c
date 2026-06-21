/*
 * 13_pth_dizi_toplama.c — Pthreads: Kilitli Dizi Toplama
 * Kaynaklar: 17-Pthread_lock_dizi_toplama_ornegi.ipynb, 16-09.paylasimli.ppt.pdf
 *
 * --- TEORİ ---
 * a[1000] dizisinin elemanlarını NUM_THREADS thread paralel toplar. Paylaşılan
 * global_index sıradaki elemanı belirler; her thread bunu KİLİT (mutex) altında
 * okuyup arttırır (kritik bölge) ki iki thread aynı elemanı işlemesin. Her thread
 * kendi yerel toplamını (partial_sum) biriktirir; sonunda yine kritik bölgede ortak
 * total_sum'a ekler. (Hızlı bir thread çoğu elemanı kapabilir; sonuç yine doğrudur.)
 *
 * Çalıştırma: doğrudan çalıştırılır (MPI/mpiexec yok). Hedef: pth_dizi_toplama.
 */

#include <stdio.h>
#include <pthread.h>

#define ARRAY_SIZE  1000
#define NUM_THREADS 10

static int a[ARRAY_SIZE];
static int global_index = 0;          /* paylaşılan: işlenecek sıradaki indeks */
static int total_sum = 0;             /* paylaşılan: genel toplam */
static pthread_mutex_t mutex1;

/* NE YAPAR: Her thread global_index'ten sıradaki indeksi kilit altında çeker, yerel toplamını
   biriktirir, sonunda kritik bölgede total_sum'a ekler.
   Örn. a=1..1000 → thread'ler değişken sayıda eleman kapar; ortak toplam = 500500. */
static void* slave(void* arg)
{
    int thread_id = *((int*)arg);
    int local_index = 0;
    int partial_sum = 0;
    int count = 0;

    do
    {
        pthread_mutex_lock(&mutex1);
        local_index = global_index;   /* sıradaki indeksi al */
        global_index++;               /* sonrakini başkası alsın */
        pthread_mutex_unlock(&mutex1);

        if (local_index < ARRAY_SIZE)
        {
            partial_sum += a[local_index];
            count++;
        }
    } while (local_index < ARRAY_SIZE);

    pthread_mutex_lock(&mutex1);
    total_sum += partial_sum;         /* kritik bölge: ortak toplama ekle */
    printf("thread %d, %d eleman topladi, katki = %d\n", thread_id, count, partial_sum);
    fflush(stdout);
    pthread_mutex_unlock(&mutex1);

    return NULL;
}

int main(void)
{
    pthread_t thread[NUM_THREADS];
    int thread_ids[NUM_THREADS];

    pthread_mutex_init(&mutex1, NULL);
    for (int i = 0; i < ARRAY_SIZE; i++)
    {
        a[i] = i + 1;                 /* 1..1000  ->  toplam 500500 */
    }
    for (int i = 0; i < NUM_THREADS; i++)
    {
        thread_ids[i] = i;
        pthread_create(&thread[i], NULL, slave, &thread_ids[i]);
    }
    for (int i = 0; i < NUM_THREADS; i++)
    {
        pthread_join(thread[i], NULL);
    }
    pthread_mutex_destroy(&mutex1);

    printf("\n1..%d toplami = %d (beklenen 500500)\n", ARRAY_SIZE, total_sum);
    fflush(stdout);
    return 0;
}
