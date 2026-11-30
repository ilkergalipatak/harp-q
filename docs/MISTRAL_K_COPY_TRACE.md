# Mistral ilk token: ikinci host kopyası mı, GPU yüklemesi mi?

**Karar: tek başına ikinci host kopyasını kaldıran yeni bir aktarım yolu
yazma.** Bu işlem ilk token duvar süresinin 2 GiB'de %5,52'sini,
4 GiB'de %8,18'ini aldı. İkisi de önceden koyduğumuz %10 araştırma
eşiğinin altında. Daha büyük maliyet okuma bittikten sonra gövdeyi
oluşturmak ve paketi doğrulamak: ilk token başına 2,53–2,56 s.

## Ölçüm öncesi karar

Ölçüm öncesi protokol: mevcut tek-çerçeve okuması, paralel gövde/çerçeve
SHA ve aynı native açılım. Yalnız teşhis kolunda CPU monoton saatiyle
(1) aç/doğrudan oku/kapat, (2) değişmez gövdeyi oluştur/doğrula ve
varsa sonraki okumalar için parça özetlerini kur, (3) bu gövdeden
NumPy kopyası ve CPU tensörü oluştur, (4) bloklayan CUDA yüklemesi ve
reshape çağrısını ölç. Sonuncu GPU'daki önceki işin beklemesini ve
hedef tahsisini içerebilir; saf PCIe süresi değildir. Yeni eşitleme yok.
İlk decoder geçişinden sonra sayaçları çıkar. Norm, embedding ve LM head
bu bileşenlerin dışında ama uçtan uca sürede. Ağırlık indirme yok.

Mistral-7B-v0.1 tam HQKA0001, RTX 4090 GPU 0, batch 1, 16 giriş + 8
seçim. 2/4 GiB, swap yok, soğuk guest dosyaları, ek ısınma yok. Önceki
sabit iki metin/geçmiş, düz ve ölçümlü yol, ters sıralı iki tekrar:
16 yeni süreç. Sayısal eşlik, 224 projeksiyon/480 çerçeve, her aşamanın
okuma ve H2D baytları, doğrulaması, GPU KV/belleği denetlenecek.
Her bütçede dört eşleşme tam olmalı. Ölçümlü/düz ortalama TTFT oranı
0,95–1,05 dışındaysa süreleri o bütçedeki düz yola genelleme.
İkinci CPU kopyasına tek başına yatırım için iyimser tarama eşiği:
dört istekte ortalama kopya süresi / ortalama TTFT ≥%10. Aksi halde
sadece kopya kaldıran yeni bir GPU backend'i yazma. Bu bir hızlanma
ölçümü değil; pozitif çıkarsa ancak gerçek eşlenik A/B'ye izin verir.

## RTX 4090 sonucu

| İstek başına ortalama (s) | 2 GiB host | 4 GiB host |
|---|---:|---:|
| İlk token: sayaçsız / ölçümlü | 7,513 / 7,634 | 7,962 / 7,929 |
| Ölçümlü ilk forward | 4,484 | 4,767 |
| Aç / doğrudan oku / kapat | 0,788 | 0,794 |
| Doğrulanmış gövdeyi hazırla (ilk kopya, SHA, CRC, bağımlılık ve varsa tekrar kanıtı) | 2,532 | 2,558 |
| İkinci CPU kopyası ve tensöre sarma | 0,421 | 0,649 |
| Bloklayan CPU → GPU çağrısı ve reshape | 0,294 | 0,296 |
| İlk forward'daki diğer süre | 0,448 | 0,470 |

Son beş kalem **ayrık**; toplamları ilk forward süresi. Kalem içindeki
paralel çalışan SHA işçileri ayrı ayrı toplanmadı. İkinci CPU kopyası
istekler arasında sırasıyla 390–469 / 540–738 ms. Bloklayan CUDA
çağrısından uzun olmasına rağmen bütün isteği tek başına açıklamıyor.
Sayaçlı/sayaçsız TTFT oranı 1,0162 / 0,9958: iki bütçede de ölçüm
geçerlilik aralığında. Dört örnekten genel hız dağılımı çıkarılmıyor.

Mistral-7B-v0.1, aynı HQKA0001 tam K öneği, RTX 4090 GPU 0,
Threadripper PRO 9955WX, WSL2 Ubuntu/ext4, Windows 610.88,
Torch 2.7.1+cu126, CUDA toolkit 12.9/SM89. Tüm süreç grubu
zirvesi en çok 2.048 / 4.024,84 MiB, swap/erken EOS/OOM yok.
16/16 süreç normal bitti. Her süreçte 8 × 32.000 skor dosyası sabit
referansla bayt bayt aynı; seçilen token, etkin KV, GPU bellek
sayaçları, paket yerleşimi, 4.187.357.184 B soğuk decoder dosya ve
4.185.391.104 B projeksiyon H2D faturası değişmedi. Sıcak ortalama/p95
ölçümlü kolda 765,08/796,13 ve 124,37/193,44 ms; sayaçsızda
762,38/791,86 ve 122,62/196,12 ms. Sıcakta kopya ölçeri yok.
Bu WSL deneyi eşit toplam VRAM veya fiziksel NAND trafiği kanıtı değil.

### Önceden seçilen residual paketlerin süre payı

Keşifsel, zamanlama sonrasında yapılan ayrı hesap:
[önceki kalite deneyinde](MISTRAL_K_TAIL_SELECTION.md) seçilen 16 Q6
son aşamanın dosya/işe yarayan baytları 125.894.656 / 125.829.120 B.
Tam öneği gerçekten işlerken yalnız bu aşamalara bağlı okuma,
doğrulama, host hazırlığı ve bloklayan yükleme çağrıları toplamı
**105,43 / 138,77 ms**, ölçümlü TTFT'nin **%1,38 / %1,75**'i.
Bu dosyaları atlayarak yeniden üretim yapılmadı. Sayılar kısaltılmış
önekle kazanılacak süre değil; değişen GEMM, KV, sonraki okuma ve
dil kalitesini tahmin etmez. Eski iki-panelli olumsuz kalite kararı değişmedi.

### Sonraki deney için gerekçe

Doğrulama/hazırlık kalemi TTFT'nin %33,17 / %32,27'si. Başka hiçbir
şey değişmezse %10 TTFT hedefi için bu kalemde yaklaşık %30 / %31
azalma gerekir. Sıradaki mekanizma testi: **tek bir talep edilmiş
çerçevede**, kurulum sırasında tam doğrulanmış ve manifest kimliğine
güvenilir biçimde bağlanan 1 MiB parça özetleriyle ilk erişim
maliyetini karşılaştır. Mevcut 480 çerçeve toplam 4.400 parça:
yalnız özetler 140.800 B; başlık, bağlar ve çalışma alanı buna dahil değil.
Önce aynı baytlarla kontrol, bozuk son parça, yanlış üst aşama,
değişmiş başlık ve eski/başka paketin kanıtı için red testleri.
İlk deneme yalnız mekanizma taraması: eksiksiz çevrimdışı doğrulamayı
hazırlama süresi ve yer ihtiyacıyla ayrıca raporla; tedariği doğrulanmamış
bir özet tablosunu güven kaynağı olarak kabul etme. CRC ve bağımlılık
kontrollerini koru. Ancak yeterli sinyal çıkarsa soğuk süreçte kanıtı
okuma/kontrol bedelini ve host zirvesini içeren GPU A/B yap.

## Yeniden denetleme

Kaynak `73ade45`. WSL `$r/kcopyscope.SzVBAK`; önceki
[tek çerçeve deneyindeki](MISTRAL_K_SLAB.md) aynı launcher ve
ikili yollarına `--copy-study` eklenir. Sadece kayıtlarla:

```sh
export PYTHONPATH=src:scripts
run=build/kcopyscope-SzVBAK
python scripts/audit_k_slab.py "$run" build/kshaexpand-YLA3z1 \
  build/ktransfer-RIqH5J build/kanchor-Zb7skB/packs/manifest.json --copy-study
python scripts/attribute_k_tail.py "$run" \
  9a227021541e9ebbff59a3c4bb15833d3b3d379994392f38a45b732968a06d63 \
  build/ktail-q0eNje/audit.json
```

Ana denetim yukarıdaki SHA-256'yı, son aşama hesabı
`aef29fb12cee5220dd6741665076f5382e9ca98d40c78e8e5004c226f763d2a8`
özetini verdi; ikisi de Mac ve WSL'de birebir aynı. WSL 828/828 test
geçti. Mac Python 806 geçti, 22 platform atlaması; native CTest 13
geçti, 20 platform atlaması. Önceki dilim denetimi aynı eski özeti verdi.
Yeni model/shard, varsayılan değişikliği veya aile geçişi yok.
