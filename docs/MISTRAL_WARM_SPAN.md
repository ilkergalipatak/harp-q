# Mistral: sıcak tokenda GPU ne zaman çalışıyor?

**Karar:** 4 GiB istemcide beklenen büyük boşluk GPU çekirdeklerinin içinde
değil, CPU'da FFN hesaplanırken. Ancak bu zamanı tümüyle geri kazanabilecekmiş
gibi bütçe yapmak yanlış: aynı GPU ağırlık alanına sığan tam temel paketlerin
sayısı sınırlı. Attention yerleşimi sabitken yalnız FFN tabanlarını yaymak,
iki ayrı seride iyimser hesapla bile birincil hız hedefine yetmedi.

## Ölçüm: tek saat çizgisi

WSL2 Ubuntu/ext4, Threadripper PRO 9955WX, fiziksel RTX 4090 GPU 0, Windows
610.88, Torch 2.7.1+cu126, TF32 kapalı, ggml b6000. Mistral-7B-v0.1'in
doğrulanmış tam HQKA öneği; 4 GiB host cgroup, swap 0. İki geliştirme istemi
(satır 1 kendi geçmişi, 3 ortak geçmiş), 16 giriş/8 seçim, batch 1. İz açık
ve kapalı, her ikisinde iki ters sıra: 8 taze istemci. Ek ısınma yok.
Sıfırdan sayımla 2. adımda CUPTI açıldı; 3, 4 ve 5. adımlar ölçüldü.
Açma/kapatma hedef aralıkların dışında; toplam yedi aralıklı saatle karıştırma.

Tüketici saati, iz kapalı/açık **107,78/113,93 ms/token**; artış %5,71.
Senkronize ileri geçiş **106,63/112,66 ms/token**; artış %5,66.
Önceden belirlenen sınır: ortalamada en çok ±%10, dört eşleşmenin her birinde
en çok ±%20. İkisi de geçti; iz bedava değil. Dört izde toplam 12 tokenın
her birinde çıktı, KV, trafik, bellek ve sıralı paket kabulü dondurulmuş
istemciyle eşleşti. Tam model skor dosyaları bit bit aynı. Üst bellek
sınırına ulaşıldı, OOM/kill yok. WSL'de katı toplam istemci VRAM'i kanıtlanmadı.

| Aynı 112,66 ms içinde host tarafında | Duvar ms/token | Bunun içinde GPU etkinliği görünmeyen ms |
|---|---:|---:|
| 80 RAM çarpımı | 68,12 | 68,11 |
| CPU çarpımı için girdinin gelmesi | 7,38 | 5,36 |
| Çarpım sonucunun GPU'ya dönmesi | 6,89 | 6,60 |
| Diğer 144 projeksiyon çağrısı | 7,80 | 5,03 |
| Bu aralıkların dışı | 22,47 | 16,96 |

Aynı duvar süresine **GPU tarafından** bakarsak: 9,93 ms çekirdek,
0,66 ms kopya, 102,07 ms bu istemci için bu türde etkinlik yok. Bunlar üstteki
tabloya **eklenmez**. CPU süreleri bir iş parçacığının duvar saati, toplam
CPU kullanım sayacı değil. GPU etkinliği yok demek bütün fiziksel kart boş
veya bu sürenin tamamı bir optimizasyonla silinebilir demek değil.

Her örnekte 1.763 çekirdek, 166 kopya: H2D 10.600.456 B
(7.077.888 ağırlık + 3.522.560 sonuç aktivasyonu + 8 girdi), D2H
2.375.688 B, D2D 16.384 B. Yön ve boyut çoklukları gerçek çağrı fişleriyle
eşleşti. Örneklerde sıcak ağırlık dosyası okuması sıfır. Bir kontrolün ilk
sıcak tüketici aralığında ayrıca 1.650.688 B süreç okuması vardı; bu yüzden
tüm süreç okumalarına sıfır denemez. Önceden denenmiş CPU/GPU satır bölme
[ek kopya maliyetiyle kaybetmişti](MISTRAL_K_STRIPE.md); burada tekrar edilmedi.

## Koşullu sınır: GPU'daki FFN alanını başka tabanlara dağıtmak

Ayrı 12 yeni izsiz istemci: HARP ve aynı iki llama.cpp Q4_K_M kontrolü
(14 veya 10/33 GPU offload); aynı iki geçmiş × iki dengeli tekrar.
[Eski 12 istemciyi](MISTRAL_K_LAYER_BUDGET.md) de aynı yöntemle yeniden
hesapladık. Her seride HARP'ın 28 sıcak token aralığı, kendi dış kontrol
aralıklarıyla eşlendi. Bu iki seri yeni metinlerden oluşan istatistiksel
doğrulama değil; aynı girdilerde ayrı zaman ölçümleri.

16 mevcut GPU FFN ağırlığı toplam **589.037.568 B**. Her token için bu alanı
80 RAM FFN projeksiyonunun istediğin tam temel paketlerine ver. Her seçilen
pakete, residual hesap ve transferi dahil bütün host çağrısını silme kredisi ver.
Donörlerin taşınma maliyeti sıfır; her token için geleceği bilen ayrı seçim
serbest. Tam sayı sırt çantası hesabı maksimum krediyi buluyor. Gerçekte
yapılmış bir yerleşim değil; diğer süreler sabitken adayın lehine bir sınır.

| Seri | HARP ms/token | En fazla silinebilen | Kalan | Birincil hedef (kontrol × 0,90) |
|---|---:|---:|---:|---:|
| Önceki | 125,81 | 37,74 | 88,07 | 51,28 |
| Taze | 130,70 | 39,39 | 91,31 | 53,01 |

Taze seride dört eşleşmenin dördünde sınır hedefin üstünde. İyimser modelde
bile birincil ortalamaya ulaşmak için gereken en az temel paket kapasitesi
1.289.093.120 B; 10-katman kontrolüne karşı 1.123.942.400 B. Bu, genel bir
GPU bellek alt sınırı değildir. Alt-matris şeritleri, farklı kodlama, değişen
attention yerleşimi veya daha az çalışma yapan bir model bu varsayımların
dışındadır. Bu yüzden sıradaki mekanizma [şerit düzeyinde kaliteyi](MISTRAL_GATE_STRIPES.md)
ayrı ölçtü; kazanç birleştirilmedi.

## Tekrar

WSL çalışma alanları: `$r/kwarmspan.wH1d9u` ve `$r/kprefixbound.4bP08m`.
Kaynak temel sürümü `7ca5a79`. Önceki deneyin dondurulmuş model ve wire
girdileri kullanılır; yeni shard yok. İz bağdaştırıcısı yerel NVIDIA CUPTI
12.6 başlığı, libcupti.so.12 ve C++17 ile derlenir (RPATH paket içindeki lib);
özetler `scripts/k_warm_capture.py` içindedir. İzci ancak `--warm-span` ile açılır.

```sh
sp="$r/model-venv/lib/python3.12/site-packages/nvidia"; cu="$sp/cuda_cupti"
g++ -std=c++17 -O2 -Wall -Wextra -Werror -shared -fPIC -pthread \
  -I"$cu/include" -I"$sp/cuda_runtime/include" -I"$sp/../triton/backends/nvidia/include" \
  native/benchmarks/k_warm_cupti.cpp -L"$cu/lib" -Wl,-rpath,"$cu/lib" \
  -l:libcupti.so.12 -o "$warm/span.so"
python scripts/launch_k_prompt.py "$warm" "$att" "$b/llama-build/bin" --warm-span "$warm/span.so"
python scripts/launch_k_prompt.py "$bound" "$att" "$b/llama-build/bin" \
  --layer-budget "$x/wire-weights/packet/manifest.json" > "$bound/runs.log"
PYTHONPATH=src:scripts python scripts/audit_k_prompt.py "$warm" "$att" "$x" \
  "$x/wire-weights/packet/manifest.json" --warm-span
PYTHONPATH=src:scripts python scripts/k_base_budget_bound.py "$bound" "$att" "$x" \
  "$x/wire-weights/packet/manifest.json"
```

Mac/WSL aynı denetim SHA-256: zaman çizgisi
`0b12baaafd6c85a3ece95a9772559d67976e8bcabfcdc69c1d1b706bf96fd27e`;
taze sınır `6dfd8579f799faf060b014411bba8fb23f9dc73d8a06523e8154ebae588596fa`;
eski sınır `b1cc880f4e13133a26eeb05429f6082873b21708965f81966e6d5d3937cf9eda`.
