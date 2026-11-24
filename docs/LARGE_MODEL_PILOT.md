# Büyük model pilotu: deney sırası ve indirme bütçesi

2026-11-24 — **Öneri, indirme onayı değil.** Ubuntu 24.04.4 / RTX 4090;
çalışma bölümünde kontrolde yaklaşık 1,2 TiB boş yer vardı. Aşağıdaki disk
sınırları ölçüm değil, kaynak, paket, geçici çıktı ve yerel indirme önbelleği
birlikte düşünülerek seçilmiş deney başına üst sınırlardır.

| Deney | Sabit Hugging Face revizyonu | Kaynak ağırlıklar (ondalık GB) | Geçici dosyalar dahil yerel üst sınır |
|---|---|---:|---:|
| TinyLlama-1.1B, mevcut pilot | Mevcut B1 kaynağı / SHA envanteri | Yeni indirme yok | Mevcut dosyaları değiştirme |
| [Mistral-7B-v0.1, dense](https://huggingface.co/mistralai/Mistral-7B-v0.1/tree/27d67f1b5f57dc0953326b2601d68371d40ea8da) | `27d67f1b5f57dc0953326b2601d68371d40ea8da` | 2 safetensors parçası; ≈14,48 GB | 50 GiB |
| [Mixtral-8x7B-v0.1, MoE](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/tree/fc7ac94680e38d7348cfa806e51218e6273104b0) | `fc7ac94680e38d7348cfa806e51218e6273104b0` | 19 safetensors parçası; ≈93,41 GB | 250 GiB |

Her iki Mistral model kartında lisans **Apache-2.0**. [Dense indeksinin](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/27d67f1b5f57dc0953326b2601d68371d40ea8da/model.safetensors.index.json)
tensor payload toplamı 14.483.464.192 bayt; [MoE indeksinin](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/fc7ac94680e38d7348cfa806e51218e6273104b0/model.safetensors.index.json)
93.405.585.408 bayt. Dosya başlıkları, tokenizer ve metadata buna eklenir;
bu rakamlar protokol/retry dahil ağ trafiği veya gerekli VRAM değildir.

**İndirme kuralı.** Her model ayrı onaya tabidir. Önce revizyon, indeks,
tam shard adları ve boyutlarını uzaktan metadata ile doğrula; yalnız indekste
geçen safetensors dosyaları, config/tokenizer/generation metadata'sı ve lisans
metadatasını al. Mantıksal indirme tavanı dense için 15 GB, MoE için 95 GB.
Sınır aşılırsa dur. `.bin`, `.pt`, kopya format, üçüncü taraf kodu ve tüm
repo clone yok. Ubuntu'da repo dışında özel deney dizini, tek fiziksel kaynak
kopyası; mevcut B1 dosyaları değişmez. Var olan dosyayı boyut/SHA-256 ile
doğrulamadan atlama. Ağırlık, kimlik bilgisi ve tensor dökümleri Git'e girmez.
Herkese açık dosyada önce anonim erişim; kimlik gerekirse kullanıcı Linux
host'ta kendisi yapılandırır. Yer açmak için kullanıcı dosyaları silinmez.

**Deney kapıları:**

1. TinyLlama: dört cache bütçesinde native eşdeğerlik, bağımsız kopya/bellek
   ölçümü, donmuş gerçek q/down matrisleri, ardından modeli bütünüyle GPU'ya
   kurmadan katman katman çalışan model adaptörü. İlk gerçek forward, greedy
   kısa decode, referans logits ve aynı paketlerde statik prefix karşılaştırması.
2. Mistral: önce bir katman ve sabit giriş, sonra kısa model çalışması.
   Checkpoint'i hazırlarken shard/tensor bazında oku; inferansta ağırlıkları
   sadece v2 paket yolundan getir. Bir referans sürecinin tam ağırlıkları
   kullanması ayrı, ölçülen HARP-Q sürecinin kullanması başarısızlıktır.
   Başlangıç SHA taramasını decode kaynaklı SSD baytlarından ayır.
3. Mixtral: ancak dense uçtan uca doğrulanırsa ve ayrıca onaylanırsa.
   Önce router/top-k ve bir MoE blok çıktısının referansla eşleşmesi.
   Seçilmemiş uzmanların ağırlık paketi talebini token başına denetle; model
   ağırlıklarının diskte bulunması, tüm uzmanların VRAM'e girmesi demek değildir.
4. Aynı prompt/tokenlar, sabit seed, batch=1. İki sabit bellek bütçesinde
   kalitenin yanında ilk-token gecikmesi, sonraki-token p50/p95, tepe GPU/RAM,
   fiziksel SSD ve ağırlık H2D bayt/token. Başlatma / prefill / decode ayrı;
   KV GPU'da. Kısa smoke çalışma makale veya Pareto üstünlüğü kanıtı değildir.
