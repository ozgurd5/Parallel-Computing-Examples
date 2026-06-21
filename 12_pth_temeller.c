/*
 * 12_pth_temeller.c — Paylaşımlı Bellek: Pthreads Temelleri
 * Kaynak: 16-09.paylasimli.ppt.pdf
 *
 * --- TEORİ ---
 * Paylaşımlı bellekli (çok çekirdekli) sistemde thread'ler AYNI bellek uzayını ve
 * ortak değişkenleri paylaşır (süreçler ise ayrı belleğe sahiptir). UNIX fork-join:
 * fork() ana programın kopyasını çıkarır; join yerine exit()/wait() kullanılır.
 *
 * Tehlikeler: komutlar karışık sırada (interleaved) çalışabilir; derleyici/işlemci
 * kodu yeniden sıralayabilir (out-of-order). Paylaşılan veriye dikkatsiz erişim
 * "yarış durumu" (race condition) yaratır: iki thread x'i artırırken (oku-hesapla-yaz)
 * güncellemeler kaybolur.
 *
 * Çözümler:
 *   - Kritik bölge + kilit (mutex): bir anda tek thread kaynağa erişir (mutual exclusion).
 *     pthread_mutex_lock/unlock. Kritik bölgeler kodu serileştirir, az olmalı.
 *   - Koşul değişkeni: bir koşul sağlanınca çalışma (signal/wait); meşgul beklemeyi önler.
 *     Sinyaller hatırlanmaz; while-döngüsüyle beklenir.
 *   - Semafor (Dijkstra): P (bekle, azalt) ve V (artır, serbest bırak). İkili semafor =
 *     kilit; sayaç semaforu = kaynak sayısı. (Wilkinson'a göre Pthreads'te hazır sayaç
 *     semaforu yoktur; bu yüzden burada kodlanmadı.)
 *   - Monitör: kaynağa prosedürle erişim, bir anda tek thread (Java thread'leri kullanır).
 *   - Deadlock: her thread diğerinin kaynağını beklerse. trylock bloklamadan dener.
 *   - Ayrılan (detached) thread: join gerektirmez, bitince kaynakları serbest bırakılır.
 *
 * Çalıştırma: doğrudan çalıştırılır (MPI/mpiexec yok). Hedef: pth_temeller.
 */

#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <errno.h>

#define NUM_THREADS 8
#define ITER        1000000

static void header(const char* title)
{
    printf("\n===== %s =====\n", title);
    fflush(stdout);
}

/* ---- create / join ---- */
/* arg = ana thread'teki ids[i] adresi; (void*)i gibi tamsayı->pointer cast'ı 64-bit'te boyut uyarısı verir. */
static void* hello_thread(void* arg)
{
    int id = *((int*)arg);
    printf("merhaba, ben thread %d\n", id);
    fflush(stdout);
    return NULL;
}

/* NE YAPAR: NUM_THREADS thread oluşturur (her biri kendi id'sini yazar), hepsini join eder.
   Çıktı: "merhaba, ben thread i" satırları (sıra karışık olabilir — eşzamanlı çalışırlar). */
static void demo_create_join(void)
{
    pthread_t threads[NUM_THREADS];
    int ids[NUM_THREADS];

    for (int i = 0; i < NUM_THREADS; i++)
    {
        ids[i] = i;
        pthread_create(&threads[i], NULL, hello_thread, &ids[i]);
    }
    for (int i = 0; i < NUM_THREADS; i++)
    {
        pthread_join(threads[i], NULL);
    }
}

/* ---- yarış durumu (kilitsiz) ---- */
static long race_counter = 0;

static void* race_worker(void* arg)
{
    (void)arg;
    for (int i = 0; i < ITER; i++)
    {
        long t = race_counter;   /* oku */
        t = t + 1;               /* hesapla */
        race_counter = t;        /* yaz -> yarış durumu */
    }
    return NULL;
}

/* NE YAPAR: 8 thread ortak race_counter'ı KİLİTSİZ olarak ITER kez artırır → yarış durumu.
   Çıktı: sonuç < 8.000.000 (oku-hesapla-yaz arasında güncellemeler kaybolur).
   NOT: yarışın görünmesi Debug/-O0 derlemeye bağlıdır; -O2'de optimizer oku-yaz'ı sıkıştırıp
   yarışı gizleyebilir (sonuç 8.000.000 çıkar). CLion Debug profili -O0 olduğundan sorun olmaz. */
static void demo_race_condition(void)
{
    pthread_t threads[NUM_THREADS];

    race_counter = 0;
    for (int i = 0; i < NUM_THREADS; i++)
    {
        pthread_create(&threads[i], NULL, race_worker, NULL);
    }
    for (int i = 0; i < NUM_THREADS; i++)
    {
        pthread_join(threads[i], NULL);
    }
    printf("kilitsiz sonuc = %ld (beklenen %ld) -> kayip guncellemeler\n",
           race_counter, (long)NUM_THREADS * ITER);
    fflush(stdout);
}

/* ---- mutex (kritik bölge) ---- */
static long mutex_counter = 0;
static pthread_mutex_t counter_mutex;

static void* mutex_worker(void* arg)
{
    (void)arg;
    for (int i = 0; i < ITER; i++)
    {
        pthread_mutex_lock(&counter_mutex);
        mutex_counter = mutex_counter + 1;   /* kritik bölge */
        pthread_mutex_unlock(&counter_mutex);
    }
    return NULL;
}

/* NE YAPAR: aynı sayaç senaryosu ama her artış mutex (kritik bölge) altında → kayıp yok.
   Çıktı: sonuç tam olarak 8.000.000 (= NUM_THREADS × ITER). */
static void demo_mutex(void)
{
    pthread_t threads[NUM_THREADS];

    mutex_counter = 0;
    pthread_mutex_init(&counter_mutex, NULL);
    for (int i = 0; i < NUM_THREADS; i++)
    {
        pthread_create(&threads[i], NULL, mutex_worker, NULL);
    }
    for (int i = 0; i < NUM_THREADS; i++)
    {
        pthread_join(threads[i], NULL);
    }
    pthread_mutex_destroy(&counter_mutex);
    printf("mutex'li sonuc = %ld (beklenen %ld)\n",
           mutex_counter, (long)NUM_THREADS * ITER);
    fflush(stdout);
}

/* ---- koşul değişkeni (signal / wait) ---- */
static pthread_mutex_t cv_mutex;
static pthread_cond_t cv_cond;
static int data_ready = 0;

static void* producer_thread(void* arg)
{
    (void)arg;
    pthread_mutex_lock(&cv_mutex);
    data_ready = 1;
    pthread_cond_signal(&cv_cond);   /* bekleyen tüketiciyi uyandır */
    pthread_mutex_unlock(&cv_mutex);
    return NULL;
}

/* NE YAPAR: tüketici, üretici data_ready=1 yapıp signal atana dek while-wait ile bekler
   (meşgul bekleme yok). Çıktı: "tuketici: veri hazir sinyali alindi".
   KAPSAM: kaynak 16 kavramı + cond_wait'i gösterir; init/signal/destroy kavramı kodlamak için zorunlu asgari API. */
static void demo_condition_variable(void)
{
    pthread_t producer;

    data_ready = 0;
    pthread_mutex_init(&cv_mutex, NULL);
    pthread_cond_init(&cv_cond, NULL);
    pthread_create(&producer, NULL, producer_thread, NULL);

    pthread_mutex_lock(&cv_mutex);
    while (!data_ready)              /* sinyal kaçırmamak için while */
    {
        pthread_cond_wait(&cv_cond, &cv_mutex);
    }
    pthread_mutex_unlock(&cv_mutex);
    printf("tuketici: veri hazir sinyali alindi\n");
    fflush(stdout);

    pthread_join(producer, NULL);
    pthread_mutex_destroy(&cv_mutex);
    pthread_cond_destroy(&cv_cond);
}

/* ---- trylock (deadlock önleme) ---- */
static pthread_mutex_t try_mutex;

static void* trylock_thread(void* arg)
{
    (void)arg;
    int rc = pthread_mutex_trylock(&try_mutex);
    if (rc == EBUSY)
    {
        printf("thread: kilit mesgul (EBUSY), bloklanmadan dondum\n");
    }
    else
    {
        printf("thread: kilidi aldim\n");
        pthread_mutex_unlock(&try_mutex);
    }
    fflush(stdout);
    return NULL;
}

/* NE YAPAR: ana thread kilidi tutarken yan thread trylock dener; bloklanmadan EBUSY döner.
   Çıktı: "kilit mesgul (EBUSY), bloklanmadan dondum" (deadlock önleme). */
static void demo_trylock(void)
{
    pthread_t t;

    pthread_mutex_init(&try_mutex, NULL);
    pthread_mutex_lock(&try_mutex);          /* ana thread kilidi tutuyor */
    pthread_create(&t, NULL, trylock_thread, NULL);
    pthread_join(t, NULL);                    /* thread trylock'u EBUSY görür */
    pthread_mutex_unlock(&try_mutex);
    pthread_mutex_destroy(&try_mutex);
}

int main(void)
{
    header("create / join");
    demo_create_join();

    header("yaris durumu (kilitsiz)");
    demo_race_condition();

    header("mutex (kritik bolge)");
    demo_mutex();

    header("kosul degiskeni (signal / wait)");
    demo_condition_variable();

    header("trylock");
    demo_trylock();

    return 0;
}
