# Mistral-7B: K paketinden doğrudan tek-token çarpımı

Geliştirme deneyi; [önceki ölçümdeki](MISTRAL_K_CACHE.md) yoğun FP32
projeksiyon açılımını kaldır. Kaynak HQKA0001; bu, özgün 2+2+2+2
kuantizerin yerini alan yeni bir varsayılan değil. Q4_K iki, Q6_K üç
sıralı önek destekliyor. Eksik kuyrukta son mevcut önekle çalış; bir
paketi değiştirerek veya bütünlük denetimini atlayarak hız kazanma.

Ölçüm öncesi kabul: CUDA kernelinde tüm beş önek, birden fazla 256'lık
sütun bloğu, işaretli ölçekler ve varsayılan dışı stream. Tam modelde
her iki RAM bütçesinde 16 token prefill eski yoldan, sonraki üç ortak
geçmiş adımında 224/224 projeksiyon doğrudan paketlerden. Embedding,
head, KV, kuantize kodlar, dosya/H2D baytları ve GPU/RAM yuvaları aynı.
İki geliştirme girdisi, iki sıra tekrarı, büyük GPU önbelleği ve ek RAM
yok; iki yöntem her eşleştirmede taze istemci. Aynı argmax, her
32.000 skor için atol=rtol=0,002. Eski sonuç yalnız arşiv doğrulaması,
süre kontrolü için eşzamanlı deney serisinde yeniden ölçüm. Sekiz
eşleştirmede de sıcak ortalamanın düşmesi ve iki bütçede ayrı ayrı
en az %10 düşüş geliştirme hız eşiği. Başarısızlık da raporlanır.
Karşılaştırma farklı motorlarla veya eşit toplam VRAM ile değil.

**Ayrı uzunluk kontrolü (ilk kısa koşular başladıktan sonra, uzun sonuç
görülmeden):** Kısa doğrulama ve iki bütçedeki önceden belirlenmiş hız
eşiği geçerse, büyük GPU yerleşimine daha önce sınanmış ≤512 MiB son RAM
yuvalarını ekle. Aynı kalibrasyon satırı 0'da, 16 giriş + 31 tek-token
adımı. Üç taze süreç: 4 GiB yoğun referans, 2 GiB fused, 4 GiB fused.
32 × 32.000 skoru yoğun kuantize referansla toleransta ve tüm
argmax'ları aynı bekle. Her sıcak adımda eşit H2D ve önceki yerleşim
deneyindeki gerçek dosya baytları (4 GiB: sıfır) aranır. Ayrı olarak
aynı geçmişte gerçek llama.cpp Q4_K_M'nin hangi seçimlerinin uyuştuğunu
raporla; farklı hesap hassasiyetleri yüzünden birebir skor beklenmez.
Bu tek geliştirme metninde uzunluk tanısıdır, yeni dil kalitesi paneli
veya dış motora karşı hız sıralaması değildir.

## Eşleştirilmiş kısa koşu sonucu

Tam Mistral-7B-v0.1, 32 blok, aynı doğrulanmış tam K kodları, paketli
sözlükler, iki kalibrasyon girdisi. Fiziksel RTX 4090 GPU 0, WSL2
Ubuntu 26.04, ext4, çekirdek 6.6.87.2, sürücü 610.88, Torch 2.7.1+cu126,
TF32 kapalı, FP32 aktivasyon/KV, batch 1. CUDA 12.9.86, GCC/G++ 12.4,
Release, sm_89, açık CUDA derlemesi. Yeni model indirilmedi.
Her kolda ek ısınma yok, 16-token ilk forward hariç tutuldu. Saat,
girdi tensörünün oluşturulmasından GPU'da hesaplanan argmax'ın hazır
olmasına kadar senkron duvar süresidir; skor kopyalama ve denetleme hariç.

| Host sınırı | Ortalama (s/token), yoğun → doğrudan | p50 (s/token) | p95 (s/token) | Dosya / H2D (B/sıcak token; iki kolda aynı) |
|---|---:|---:|---:|---:|
| 2 GiB | 6,221 → 3,775 (−%39,3) | 6,145 → 3,941 | 6,813 → 4,018 | 2.444.836.864 / 2.839.019.520 |
| 4 GiB | 3,597 → 1,010 (−%71,9) | 3,568 → 0,880 | 3,743 → 1,350 | 429.498.368 / 2.831.155.200 |

Her bütçe/kol için 12 sıcak adım, sekiz eşleştirmenin sekizinde de
iyileşme. Çiftler bazında düşüş 2 GiB'de %37,9–40,7; 4 GiB'de
%71,3–72,6. İlk forward ortalamaları ise 8,462 → 8,484 ve
9,323 → 9,367 s: bu çalışma açılışı hızlandırmadı. İki kolda
da ilk projeksiyon dosya / H2D faturası 4.187.357.184 / 4.185.391.104 B.
48 sıcak adımda `/proc/self/io:read_bytes` farkı beklenen doğrudan
dosya baytına tam eşit. Bunlar host dosya sistemi ve uygulama
aktarım sayaçlarıdır, fiziksel SSD veya PCIe donanım sayacı değil.

Fused kolda her sıcak adımda 224 gerçek çağrı ve sıfır yoğun projeksiyon
açılımı; kontrolde tam tersi. Manifestteki matris şekillerinin toplamı,
önlenen yoğun ara matris üretiminin token başına 27.917.287.424 B
olduğunu gösteriyor. Bu miktar **eşzamanlı** bellek kazancı veya ölçülmüş
DRAM trafiği değil. İlk forward'da yoğun yol hâlâ kullanılıyor.
Her iki bütçede gerçek cgroup sınırlarına uyuldu; swap/OOM/limit olayı yok.

Skor denetimi: yoğun yola karşı en büyük mutlak fark 0,00000573;
bağımsız KV'siz tam-geçmiş hesabına karşı 0,00001336'dan küçük. Her
istekte 4 × 32.000 skor tolerans içinde; bütün seçimler aynı. Aynı
girdide fused skorları bütçe ve sıradan bağımsız, bit düzeyinde aynı.
Eksik son dosya, sonradan tamamlanan önek, yerleşik GPU isabeti ve Q
satır düzeni ayrıca gerçek GPU'da sınandı. Kaynağından ayrılan beş K
öneğinde sonuç NumPy orijinal-blok referansıyla karşılaştırıldı.

## 32 seçim: ek RAM yuvalarıyla ayrı doğrulama

İki bütçede de 224 projeksiyon ilk istendiğinde dosyadan okundu. Sonraki
31 adımda aynı tam K kodlarıyla, aynı gerçek geçmiş üzerinde sonuç:

| Uzun geliştirme koşusu | Dosya B/sıcak token | H2D B/sıcak token | 31 adımın ortalaması | p50 / p95 |
|---|---:|---:|---:|---:|
| 4 GiB, yoğun referans | 0 | 2.831.155.200 | 3,090 s | 3,079 / 3,184 s |
| 2 GiB, doğrudan paket | 1.916.223.488 | 2.839.019.520 | 3,016 s | 3,007 / 3,216 s |
| 4 GiB, doğrudan paket | 0 | 2.831.155.200 | 0,404 s | 0,389 / 0,419 s |

4 GiB'de her iki süreçte de **31/31** sıcak adımda Linux süreç
okuması sıfır; 2 GiB'de 31/31 adımda dosya faturasına tam eşit.
Diskten sıfır okuma, H2D'den sıfır aktarım veya bütün modelin GPU'da
kalması demek değil. Fused iki süreçte skor dosyası birebir aynı;
yoğun referansla 32 × 32.000 skorun en büyük mutlak farkı
0,00001622'den küçük, argmax farkı yok. Üçünde de 32/32 seçim,
arşivlenmiş dış llama.cpp Q4_K_M'nin **aynı girişlerdeki** seçimleriyle
eşleşti. Dış skorların eşitliği, serbest üretim veya kör dil kalitesi
deneyi değil. Son aktif KV 12.320.768 B, cihazda. Fused host zirveleri
1.997.123.584 ve 3.873.886.208 B; swap/OOM/limit olayı yok.
Tek uzun girdi ve koşul başına bir süreç: bu tablodaki zamanlar betimsel,
ana tablodaki gibi sekiz eşleştirme veya dış hız kıyası değildir.

## Tekrar denetleme

WSL kökü `$r/kgemv.r0GxGD`, Mac kayıtları `build/kgemv-r0GxGD`.
Çekirdek: CMake hedefi `harpq_k_fused`, `HARPQ_ENABLE_CUDA=ON`,
CUDA host derleyicisi g++-12 ve mimari 89. Kısa çalıştırıcı:
`scripts/launch_k_cache.py --kernel PATH` (zorunlu konumsal argümanlar
için `--help`); yalnız kaynak/paketleri okuyan ayrı Linux süreçleri
ve hard cgroup'lar kullanır. Ağırlıklar, ikili dosyalar ve ham
skorlar Git'e eklenmez. İlk istemci bir Python içe aktarma hatasıyla
model yüklemeden durdu; kaydı `failed-start/` içinde korundu.
Onarımdan sonra bütün 16 istek baştan, taze süreçlerde çalıştırıldı.

```sh
export PYTHONPATH=src:scripts
study=build/kgemv-r0GxGD
kernel=6294e9bbaae622c31e648987d9a19cc131fea5ea603d05989adeb65abc979cd9
python scripts/audit_k_fused.py "$study" build/kcache-lMHFcC \
  build/kanchor-Zb7skB/out/decode "$kernel"
python scripts/audit_k_fused_long.py "$study" build/kcache-lMHFcC \
  build/anchor-wire-61eSaJ/long build/anchor-allocate-LRK8uR/panels/cal.npy \
  5eb7d1686a1279494ccee648843bf400b7d7e297d991b93accb773a044ac91fe
```

Ana denetim iki makinede aynı SHA-256'yı verdi:
`5eb7d1686a1279494ccee648843bf400b7d7e297d991b93accb773a044ac91fe`.
Uzun denetim de bayt bayt eşleşti:
`c981dd9644c6b3f0678156adc8f180b275f3c1b99871660bd73a06f2bac0951b`.
716 Python testi WSL'de geçti. Mac'te 707 geçti, 9 cihaz/platform testi
gerekçeli atlandı; native CPU tarafında 13 geçti, 20 platform testi atlandı.
Ölçümler K-blok **mekanizma kontrolüne** aittir, bağımsız HARP kuantizeri
veya llama.cpp karşısında kanıtlanmış hız üstünlüğü değildir.
Sıradaki ayrım: özellikle 2 GiB'de kalan doğrudan dosya okuması,
gövde kopyası/CRC/SHA ve H2D maliyetini **yeni yolda** ölç; sıralı
ve örtüşen işlemleri aynı trafik, koruma ve gerçek bellek sınırında
karşılaştır. [Resmî dış motor kapısı](CROSS_FAMILY_DECISION.md) için
yerel Linux'ta toplam istemci VRAM tanığı hâlâ gerekli.
