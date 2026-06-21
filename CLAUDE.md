# CLAUDE.md — Proje Kuralları

"Paralel Hesaplama" dersi için örnek/alıştırma çözme projesi. Aşağıdaki kurallar
bağlayıcıdır; her dosyada hatırlatma beklemeden uygulanır.

## Dil
- Sohbet ve açıklama (.md) dosyaları: **Türkçe**. (İSTİSNA: `README.md` İngilizcedir — halka açık
  GitHub yüzü olduğu için; içeriğin/dersin Türkçe olduğunu en başta belirtir.)
- Kod dosyalarında **yorumlar ve çıktı (printf) metinleri Türkçe**; SADECE değişken ve
  fonksiyon adları İngilizce. (MPI/CUDA API adları doğal hâliyle.)
- Türkçe çıktı metinlerinde özel karakter (ı, ş, ç, ğ, ö, ü) yerine ASCII kullan
  (Windows konsolu bozabilir). Yorumlarda tam Türkçe serbest.

## Kod stili
- **Allman brace** — açılış `{` kendi satırında.
- **snake_case** — tüm değişken ve fonksiyon adları.
- **Pointer `*` tip tarafında** — `void* arg`, `const float* a`, `char** argv` (değişken tarafında DEĞİL: `void *arg` yanlış).
- **`const`** — değiştirilmeyen tüm parametreler `const` yapılır.
- **Her `printf`/çıktı sonrası `fflush(stdout)`** — MPI'da süreçler ortak stdout'a
  yazınca satırlar karışır; flush bunu önler.
- Rastgelelik gerekince `srand((unsigned)(time(NULL) + rank))` (rank ofseti ile).

## Kapsam kuralı (ÖNEMLİ)
- **Sadece ders materyallerinde (resources/) geçen yapı/fonksiyonlar kullanılır.**
  Derste olmayan MPI/CUDA çağrısı eklenmez. Bir fonksiyonu kullanmadan önce hangi
  kaynakta geçtiği doğrulanır; geçmiyorsa kullanılmaz.
  (Örnek hata: `MPI_Get_processor_name`, `MPI_Get_count`, `sprintf` — derste yok, kaldırıldı.)

## Dosya yapısı
- **Düz/klasörsüz**, dosyalar **numara önekli** (`00_`, `01_`, …), **konu başına tek dosya**.
- Kod dosyalarında teori **dosya başı yorum bloğunda** (Türkçe), altında demo/problem
  fonksiyonları `main`'den sırayla çağrılır.
- `00_calisma_plani.md`: SADECE plan (konu anlatımı yok) + kaynak/alıştırma kapsama haritası.
- `01_temel_kavramlar.md`: pür-teori (kodu olmayan konular: Flynn, Amdahl, ölçeklenebilirlik).
- Sıra: MPI → Pthreads → CUDA.

## Derleme ve çalıştırma
- **Her şey CLion üzerinden** (CLion'ın CMake + MinGW toolchain'i). Elle `gcc`/`cmake`
  çağrılmaz (çıplak kabukta MinGW DLL'leri PATH'te olmadığı için sessizce başarısız olur).
- MinGW profili → MPI + Pthread; **CUDA → ayrı Visual Studio profili** (nvcc MSVC ister).
- MPI çalıştırma: Run config'te Executable = `mpiexec.exe`, args = `-n N hedef.exe`,
  working dir = `cmake-build-debug`.
- Yeni `.c/.cu` ekleyince CMake'i **Reload** et; CLion'ın "Add to CMake" diyaloğuna OK deme.

## Ortam
- Colab kullanılmaz; yerel Windows + CLion. MS-MPI kurulu; GPU: RTX 4050 (CUDA için
  Toolkit + VS toolchain gerekir).
