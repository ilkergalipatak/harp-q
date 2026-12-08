# G37 · Fisher-duyarlı tam-bütçe tahsisi: kör 32-belge Mistral-7B ön kaydı

7 Aralık 2026. Bu ön kayıt, hiçbir kör belge çekilmeden ve puanlanmadan önce mühürlenmiştir.

## Arka plan (yalnız eski kalibrasyon, G35–G36)

G35, tek-token düzeyinde `down_proj` yön/büyüklük sinyallerinin `ΔNLL` işaretini ham SSE'den
iyi ayırmadığını (AUROC ≈ 0,50) gösterdi; buna karşılık 32 katmanlık gradyan taramasında G03 sabit
maskesinin erken tek katmanları (`L03–L11`, 2-bit) aç bırakıp bütçenin 84 paketini düşük duyarlılıklı
geç çift katmanlara (`L20–L30`, 3,06 → 4 bit) harcadığı ortaya çıktı.

G36'da yalnız eski kalibrasyonda (`block-fit-inputs.i64`, 16×63 = 1.008 hedef) aynı
`≤ 229.462.016 B/token` tavanında 9 kol karşılaştırıldı:
- `g03_fixed` (`84E + 133O = 229.462.016 B`, 217 ek okuma): PPL **14,3565** (`+3,81%` vs tam `Q4_K_M`)
- `opt_fisher` (`8E + 201O = 229.363.712 B`, **−98.304 B**, 209 ek okuma): PPL **14,1068** (**−1,74%**, `Q4_K_M` açığının **%47**'sini kapattı)
- `opt_gnorm_down` (`2E + 206O = 228.950.016 B`, **−512.000 B**, 208 ek okuma): PPL **14,1334** (**−1,55%**)
- `full_q4km` (tam GGUF `Q4_K_M`, 448/448 grup): PPL **13,8296**

## Dondurulmuş adaylar ve kontrol kolları (sıfır yeni kalibrasyon)

Bütün maskeler G35'in eski kalibrasyon çıktılarından (`grad_second_448.npy` SHA-256
`73ffa3f43322ca232170b0819fd15a76704a16dd51bb45c2593ed90f100ebc1e` ve `grad_norm_down_448.npy`
SHA-256 `2e41d04867028889cbee1e8f76a9efe253cbaa21ad4070fbc5d831eb7792b0a2`) iki-fiyatlı
kesin sırt çantası (`allocate_exact_two_price`, tavan `229.462.016 B`) ile deterministik olarak
üretilir. Kör panelden hiçbir istatistik, eşik veya yeniden sıralama alınmaz:

1. **`g03_fixed`** (mevcut sabit kontrol): `84E + 133O = 229.462.016 B` (217 ek paket).
2. **`opt_fisher`** (**birincil aday**): `8E + 201O = 229.363.712 B` (209 ek paket, −98.304 B/token).
3. **`opt_gnorm_down`** (yön-bağımsız izotropik Fisher-iz kontrolü): `2E + 206O = 228.950.016 B` (208 ek paket, −512.000 B/token).
4. **`full_q4km`** (harici tam-4-bit GGUF `Q4_K_M` tavanı): tüm 448 grup tam `Q4_K_M`.

## Kör 32-belge paneli ve çakışmasızlık

- Eski tüm dışlamalardan kalan 94 uygun WikiText makalesinden G30 (16), G32 (16) ve G33 (16)
  panelleri eksiksiz ve SHA-256 doğrulanarak çıkarılır (geriye 46 dokunulmamış makale kalır).
- `next_panel(TRAIN, candidates, [G30, G32, G33], count=32)` ile deterministik olarak ilk **32**
  dokunulmamış makale çekilir (`32 × 64` kimlik, belge başına 63 nedensel sonraki-token hedefi =
  **2.016 hedef**; 14 makale gelecek yedek olarak kapalı kalır).
- Eski `wiki_test`, `wiki_validation`, `shakespeare`, `historical_screen` ve önceki 3 panel ile
  **0 çakışma** zorunludur; aksi halde çalışma durur, yeniden çekiliş yapılmaz.

## Ön kayıtlı kabul ölçütü

Birincil aday `opt_fisher` (ve ayrı olarak `opt_gnorm_down`), `g03_fixed` kontrolüne karşı
32 belgelik eşleştirilmiş 10.000 bootstrap (tohum `620437`) analizinde **ikisini birden**
sağlarsa geçer:

1. `ΔNLL = NLL(aday) − NLL(g03_fixed)` için %95 güven aralığının **üst ucu `< 0`** (`ci95[1] < 0`);
2. İlk 16 ve son 16 belgenin **her iki yarısında da `ΔNLL < 0`** (`max(halves) < 0`);
3. Marjinal bütçe `≤ 229.462.016 B/token`, tüm 32 katmanda çift-katman `Q4_K` bit eşitliği ve
   `max |logsumexp_nll − cross_entropy| < 1e-10` sağlanır.

Ayrıca `full_q4km` harici kontrolüne karşı kalan göreli PPL farkı ve %95 güven aralığı eksiksiz
raporlanır. Bu bir hız/gecikme iddiası değil, eşit/daha düşük marjinal bayt bütçesinde tam-model
dil kalitesi doğrulamasıdır.
