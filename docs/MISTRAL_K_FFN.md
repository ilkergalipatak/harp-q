# Mistral-7B: 4 GiB'de RAM'deki iki FFN matrisine aynı girdiyi vermek

**Karar: aktarım azaldı, ancak ortak FFN yolu hız eşiğini geçmedi.**
[Önceki dış karşılaştırmanın](MISTRAL_K_COLD.md) 28 sıcak adımında 80
RAM çarpımı/token vardı. Bunların 54'ü, aynı tokenın aynı normalize
aktivasyonunu kullanan 27 gate/up çiftidir. Bunlardan 26 blokta down
projeksiyonu da RAM'de. Bu ikisi farklı sayılardır.

Tüm kollarda aktivasyon ve KV GPU'da; RAM'de gerçekten yerleşik FFN
ağırlıkları için geçici aktivasyon kopyası kullanılır. İlk 16-token
girdide değişiklik yok: aynı anda yalnız istenen projeksiyonu açan
CUDA yolu. Sıcak tek-token hesabında:

- **Kontrol:** gate ve up için ayrı GPU→RAM girişi, ayrı iki-terimli
  Q8 dönüşümü ve dot, ayrı RAM→GPU sonuçları.
- **Ortak aktarım:** bir GPU→RAM girişi, iki eski dot, sonuçlar tek
  RAM→GPU aktarımında. Aktivasyon, GPU'da eski SiLU ve çarpımdan geçer.
- **Native çift (birincil):** aynı aktarım; bir native çağrı, bir iki-terimli
  Q8 dönüşümü ve sekiz iş parçacıklı tek ekip. Her sonuç satırı hâlâ
  orijinal ağırlığa karşı iki dot toplar. Yeni ağırlık cache'i yok.

Kapsam aynı gerçek Mistral-7B-v0.1 HQKA0001 kontrolü, batch 1, iki
geliştirme metni (bir kendi geçmişi, bir ortak geçmiş), başlangıçta 16
girdi, sekiz seçim; her metinde ters sıralı iki tekrar. 12 taze istemci;
her birinden bir TTFT ve yedi sıcak tüketici aralığı. RTX 4090 fiziksel
GPU 0, WSL2 Ubuntu 26.04/ext4, Windows 610.88, Torch 2.7.1+cu126.
Threadripper PRO 9955WX, 16 fiziksel çekirdek / 32 mantıksal CPU.
4 GiB tüm istemci grubu host RAM, sıfır swap; guest dosya sayfaları
başta gerçekten soğuk. Ek ısınma yok. Toplam GPU istemci belleği
eşitlenmedi; yayın veya tüm model ailelerine genelleme deneyi değildir.

| Çalışma yolu | Sıcak ort. / p50 / p95 (ms) | İlk token (s) | FFN gidiş dönüşü/token | FFN aktivasyonu D2H / H2D (B/token) |
|---|---:|---:|---:|---:|
| Kontrol | 155,47 / 131,50 / 239,79 | 10,16 | 80 | 2.375.680 / 3.522.560 |
| Ortak aktarım | 158,69 / 148,20 / 250,97 | 10,12 | 53 | 1.933.312 / 3.522.560 |
| Native çift | 146,69 / 127,64 / 230,89 | 9,97 | 53 | 1.933.312 / 3.522.560 |

Birincil eşik: aynı skor ve trafik semantiğiyle dört çiftin hepsinde
sıcak kazanç, ortalamada en az %10, p95 ve TTFT oranları en fazla 1,05.
Native çift %5,64 kazandı; tek tek çiftler **+%10,85, +%17,08, −%1,90,
−%4,45**. Yalnız ortak aktarımın ortalaması %2,08 daha yavaş. İkisinde de
442.368 B daha az D2H; H2D çıkış boyutu değişmedi. Kontrol/ortak/native
host hesap bölümleri 64,60 / 65,90 / 66,09 ms/token; ölçülen CPU bölümü
öngörüldüğü gibi ucuzlamadı. Bunlar senkron host duvar süreleri, saf
PCIe ya da yalnız aritmetik süreleri değildir.

Her istekte tam sözlük skor dosyası aynı bütçe ve geçmişteki [dondurulmuş
kontrolle](MISTRAL_K_COLD.md) bit bit aynı. 224 prefill projeksiyonu,
paket seçimi, sırası, katman yerleşimi, KV, 7.077.888 B sıcak ağırlık
H2D/token ve sıfır sıcak süreç okuması korundu. 12/12 normal bitiş,
OOM yok. Gate/up eşleşmesi, aynı girdi tensörü ve o anki RAM üyeliği
olmadan uygulanmaz; tamamlanmayan öbek sonraki tokena taşınmaz.

## Yeniden denetleme

WSL `$r/kffn.eBCKRw` (kaynaklar `src`, çıktılar `out`); Mac kopyası
`build/kffn-eBCKRw`. Mevcut b6000 ggml CPU ve base kütüphaneleri ve
[host derleme komutu](MISTRAL_K_HOST.md), G++ 15.2, ek seçenek
`-DHARPQ_ENABLE_HOST_PAIR`, çıktı `pair.so`. Ayrı ve mühürlü eski
host ikilisi kontrolde ve gruba girmeyen projeksiyonlarda değişmedi.
Q4_K ve Q6_K karışımları, 25 sıralı önek çifti, 128×768 matris ve
sabit aktivasyonla eski iki bağımsız dot ile bit bit karşılaştırıldı.

```sh
export PYTHONPATH=src:scripts
pair=c283b9ac75905dc9561cd7d5af56fd65923810722a5c8ca6a632026923cceb1e
python scripts/audit_k_gate.py build/kffn-eBCKRw build/kexpand-8uVLIW \
  build/ktransfer-RIqH5J build/kanchor-Zb7skB/packs/manifest.json "$pair"
```

WSL ve Mac denetim SHA-256:
`ade54d5bf943326071ae93e22022956ae64ede44d70ad84674e46af3821124e5`.
Deney çalıştırıcısı: `launch_k_host.py --expand-lib … --expand-sha … --pair-lib … --pair-sha …`.
779 WSL testi geçti; Mac'te 761 geçti, 18 platform atlaması. Sonuç
tekrarlanabilsin diye deney yolu açık seçimle erişilebilir; varsayılan değil.
