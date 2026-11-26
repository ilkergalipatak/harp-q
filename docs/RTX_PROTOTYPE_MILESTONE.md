# HARP-Q: Ubuntu / RTX 4090'da çalışan prototip

26 Kasım 2026. **İki gerçek modelde** ağırlık projeksiyonlarının tamamını
aynı anda GPU'ya yüklemeden metin üretiyoruz. İhtiyaç anında hangi byte'ın
okunduğu ve bunun doğruluğu denetlenebiliyor. Bu, bir araştırma prototipi
teslimidir; bir rakibi geçtiğimiz veya tüm model bileşenlerinin yalnızca
SSD'de durduğu iddiası değildir.

## Bugün aynı derlemede tekrarlanan tam model kontrolü

Ubuntu 24.04.4, RTX 4090, tek istek, aynı `The sky is` girdisi, W4
(base + bir residual), sıfır isteğe bağlı GPU/RAM ağırlık önbelleği.
Her süreç kendi tahminini bir sonraki giriş yaptı. Daha önce ayrı bir yoğun
süreçte **aynı kuantize paketlerden** üretilmiş 7×32.000 logiti yeniden
okuduk. Son dört pozisyonun argmax'ini bağımsız hesapladık.

| Tam model | Yeni dört token ID'si | Referans | Üç decode adımında hizalı ağırlık okuması |
|---|---|---|---:|
| TinyLlama-1.1B, 22 blok | 278, 4046, 29889, 13 | 4/4 aynı | 1.613.365.248 B |
| Mistral-7B-v0.1, 32 blok | 272, 3607, 354, 272 | 4/4 aynı | 11.387.535.360 B |

İlk yeni token prefill'den gelir; son sütunda prompt ve açılış **yoktur**.
Bu üç decode adımında ağırlık H2D sırasıyla 1.544.528.832 ve
11.124.707.328 B; iki modelde de cache isabeti ve prefix düşmesi sıfır.
Aktivasyonlar ve aktif KV GPU'da kaldı. Bu profilde embedding, normlar ve
çıkış başlığı yerleşiktir; JIT yüklenen kısım projeksiyon paketleridir.
Bu koşu hız ölçümü değil. Ayrıntılı önceki tam-logit karşılaştırmaları:
[TinyLlama](STREAMED_TINYLLAMA_PILOT.md), [Mistral](MISTRAL_STREAMING_PILOT.md).

## Uzman seçildiği zaman ne oluyor?

[Ayrı bir kontrollü MoE deneyinde](EXPERT_PACKET_AUTH.md) gerçek Mistral
FFN'lerini sekiz uzman halinde kullandık. İki router çağrısında yalnız üç
uzmana ihtiyaç oldu. Kullanılmayan beş uzmanın dosyaları açılmadı; seçilenlerde
de W6 için gerekmeyen W8 paketi okunmadı. Aynı çıktıda açılış taraması
574.095.360 B'den sıfıra indi; yerini 110.724 B doğrulama tablosu aldı.
Gereken hesap okumaları ve GPU aktarımları değişmedi. İzleme kapalıyken
iki çağrının medyan toplamı 1.047,77 → 862,92 ms oldu; zaten GPU'da hazır
uzmanlarda fark yoktu. **Bunlar eğitilmiş Mixtral veya tam model token süreleri değil.**

## Ne gösterilmedi?

- HARP-Q'nun genel olarak llama.cpp'den daha hızlı veya daha kaliteli olduğu.
  [Kör Mistral kıyasında](BLIND_DENSE.md) Q4_K_M iki bellek bütçesinde de
  daha hızlı ve daha doğruydu. Sayısal referans eşitliği kuantizasyonun
  özgün BF16 kalitesini koruduğu anlamına gelmez.
- Eğitilmiş Mixtral-8x7B'nin yerel uçtan uca kalitesi ve gecikmesi. Bir
  sonraki bağımsız MoE kapısı [sabitlenmiş ilk shard ile gerçek decoder
  bloğu](MIXTRAL_CHECKPOINT_BLOCK.md); başka bir sentetik tekrar bunun
  yerine geçmez. İkinci donanım ve dergi düzeyinde sonuç da açık.

## Ubuntu'da yeniden çalıştırma

Ağırlık veya ağ bağlantısı gerektiren yeni kurulum yok; aşağıdaki komutlar
bu makinedeki mevcut paketleri kullanır. Önceki çıktıları değiştirmez.

```bash
R=/home/ilkergalipatak/harpq-expert-packet-auth.a5Vzzl
PY=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
LIB="$R/bridge/build/fast/native/cuda/libharpq_torch_projection.so"
cd "$R/handoff"
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
args=(--library "$LIB" --prompt 'The sky is' --prefix 2 --prompt-rows 1 --budget zero --max-new-tokens 4)
"$PY" scripts/generate_packed.py --model tiny --assets /home/ilkergalipatak/harpq-st.gKCN4t "${args[@]}"
"$PY" scripts/generate_packed.py --model mistral --assets /home/ilkergalipatak/harpq-mistral.1EkKjY "${args[@]}"
```

Çalıştırılan kaynak `7871a31`, native `d0c0562`. Sonuçlar Ubuntu'da
`$R/full-smoke/{tiny,mistral}.json`. SHA-256 sırasıyla
`c19823dbd4eeee6f387b75a1b3c057929af9e32d3c21c13bc3c85c79b658521e`,
`e653ce7057cae9373765b3bc81a8febda91619f45941a09e89473cfa37c84a5d`.
Yoğun referans dosyaları önceki köklerde `oracle/1-2-reference.npy`
(`bb6cef145cb0f21d9964d6622cea303caa485d285adb155febe9435ae2a4d8e5`)
ve `model-ref/logits.npy`
(`1be855967387f9c7db62c23afa856c776bf700cfda4da6667996f6915f5b952b`).
Ubuntu'da 566 Python ve CUDA/io_uring açık 33/33 native test geçti.
