# Mixtral: blok 0 uzman 6 müdahalesi yeni tokenlarda genelleniyor mu?

**Sonuç:** Önceden mühürlenmiş 24 yeni metindeki 768 decode konumunda,
özgün BF16 uzman 6 (E6) çıktısını kullanmak iki politikada da blok 1'in
doğru uzman kümesini seçme oranını artırdı. Düzelme uzman 6'nın devrede
olduğu bir alt kümeyle sınırlı; doğru seçimlerin ikişer tanesi de bozuldu.
Burada doğru, **o tokenın kendi BF16 top-2 kümesi** demektir; [2,0] sabit
hedef değildir.

| Sıra önemsiz top-2 ölçütü | Sürekli V/O-W6 | V/O W6→W4 |
|---|---:|---:|
| Uzman 6 seçilen / tüm tokenlar | 127/768 (%16,54) | 148/768 (%19,27) |
| Düzeltilen / başlangıçtaki tüm yanlışlar | 19/212 (%8,96) | 13/238 (%5,46) |
| Bu onarım oranının %95 pencere-bootstrap aralığı | %5,76–12,43 | %3,27–7,83 |
| Düzeltilen / uzman 6 seçiliyken başlangıç yanlışları | 19/41 (%46,34) | 13/51 (%25,49) |
| Bozulan / başlangıçtaki tüm doğrular | 2/556 (%0,36) | 2/530 (%0,38) |
| Önce → sonra doğru uzman kümesi | 556→573/768 (%72,40→74,61) | 530→541/768 (%69,01→70,44) |
| Net değişim; %95 pencere-bootstrap aralığı | +2,21 yüzde puan [+1,30; +3,26] | +1,43 yüzde puan [+0,65; +2,21] |

W6'da 641, geçişte 620 konumda E6 seçilmedi; hepsinde rota aynı kaldı.
Sıralı top-2'nin de tam eşleşmesi istenirse W6'da **20 düzelen / 3 bozulan**
(498→515 doğru), geçişte **14 / 4** (462→472 doğru) görüldü.

### Kazanç nereden geliyor?

| Blok 0'da uzman 6'nın durumu | Sürekli W6: konum; düzeltilen/yanlış; bozulan | W6→W4: konum; düzeltilen/yanlış; bozulan |
|---|---:|---:|
| Kuantize ve BF16 yolda da seçilmiş | 115; 18/40; 2 | 116; 12/45; 2 |
| Yalnız kuantize yolda seçilmiş | 12; 1/1; 0 | 32; 1/6; 0 |
| Kuantize yolda seçilmemiş (müdahalesiz) | 641; 0/171; 0 | 620; 0/187; 0 |

Ek oracle çağrısı gerektiren ikinci gruba bağlı olmayan bir etki var:
iyileşmelerin 18/19'u ve 12/13'ü E6'nın her iki yolda doğal olarak
seçildiği konumlardaydı. Yine de o grupta dahi **özgün BF16 upstream
aktivasyonu** kullanıldı; yalnız E6 ağırlıklarını daha yüksek hassasiyette
tutmanın aynı sonucu vereceği gösterilmedi.

Net uzman-kümesi doğruluğu sürekli W6'da 24 pencerenin 12'sinde arttı,
12'sinde değişmedi, hiçbirinde düşmedi. Geçişte 11 pencere iyileşti, 12'si
değişmedi, 1'i kötüleşti. Geçişin net kazanımı eksi sürekli W6'nın net
kazanımı −0,78 yüzde puan; eşlenmiş %95 aralık [−1,56; +0,13].
Dolayısıyla **politikalar arasındaki kazanım farkının** yönü bu panelde
kesin değil. Bu aralıklar yeni bir veri kümesi veya donanım için garanti değil.

Keşif sonrası açıklayıcı kontrol: eski 29. tokendaki özgül hata
(BF16 kümesi {0,2}, kuantize küme {0,3}) **iki kolda da 0/768** görüldü.
Yeni paneldeki onarımlar başka uzman çiftlerindeydi. Ölçüm genel rota
sadakatinde kısmi aktarımı gösterir; aynı aykırı olayın veya dil-modeli
kalitesindeki bir kazanımın tekrarlandığını göstermez.

## GPU sonuçlarına bakılmadan sabitlenen protokol

- Tek veri kaynağı: yerel WikiText-2 raw test ve önceki tokenizer. Test dizisini
  24 eşit konum aralığına ayır. Sabit NumPy PCG64 tohumu 620291 ile her aralıktan
  38 tokenlık bir pencere seç. Önceki 64 Mixtral penceresi, sonraki dokuz pencere
  (keşif tokenı dahil) ve yeni pencerelerle 64 token tampon veya 12-gram tekrarı
  varsa sıradaki adayı dene. Kararda model, router veya hata çıktısı kullanılmaz.
  Koordinatları ve token dosyasının SHA-256'sını GPU çalışmadan önce mühürle.
- Pencere başına 6 prefill + 32 teacher-forced decode. **24 × 32 = 768**
  decode konumunun tamamı iki politikada eşlenir. Hiçbir konum router sonucuna
  göre örnekleme alınmaz/çıkarılmaz. Sonuç görüldükten sonra örneklem büyütülmez.
- Orijinal BF16 blok 0→1 referansı. Paketli sürekli V/O-W6 ve prefill W6 →
  decode W4; Q/K ile uzman ağırlıkları W4. Her konumda doğal kuantize blok 0
  rotasını, katsayıları, diğer uzmanı ve attention residual'ını sabit tut. E6
  seçildiyse yalnız **ağırlıklandırılmamış E6 vektörünü**, BF16 blok 0'ın aynı
  konumdaki özgün normalize girdisi üzerinde çalışan BF16 E6 çıktısıyla değiştir.
  BF16 gate de E6'yı seçmişse doğal referans; seçmemişse bu ek oracle çağrısıdır.
  İkisini ayrı raporla. Kuantize gate E6'yı seçmemişse açıkça müdahalesiz say.
- Her müdahale tek konumluk: o politikanın doğal blok 1 geçmiş K/V'si aynı;
  geçerli tokenın attention ve router'ı yeniden hesaplanır. Müdahale edilmiş
  K/V sonraki tokenlara taşınmaz. Model ağırlıklarını BF16 saklama deneyi,
  serbest üretim, perplexity veya hız ölçümü değildir.
- Birincil: sıra önemsiz tam top-2 **kümesi** BF16 ile eşleşiyor mu?
  (i) düzeltilen / başlangıçtaki tüm hatalar, (ii) düzeltilen / E6 aktifken
  başlangıç hataları, (iii) bozulan / başlangıçta doğrular ve (iv) net doğruluk
  farkı = (düzelen − bozulan)/768. İkincil: sıralı tam top-2, iki router'da
  E6'nın birlikte seçildiği alt grup ve politika başına kapsama. Belirsizlik:
  24 pencereyi geri koyarak 10.000 kez yeniden örnekle (tohum 620292), net
  değişim ve onarım oranı için %95 yüzdelik aralık. İki politika arasında aynı
  pencere çekilişlerini kullan; aynı metnin tokenlarını bağımsız kabul etme.

## Tekrar çalıştırma

İlk protokol kaydı `2c663cf`; koordinatlar ve girdiler herhangi bir yeni
model sonucu alınmadan ayrı bir dizinde mühürlendi. Mühür SHA-256:
`88de50f757e301fc029001e7eeceacb193eea58a2bee87f2a456236ce7a8132a`;
token dosyası SHA-256: `ac3f559eab85e0e5dba9a321aedd854f9a8472b3eddcaa35e113442a953181aa`.
Modelden bağımsız denetleyici bu kimliği ve bütün token koordinatlarını
kontrol eder, geçişleri ham rota çiftlerinden tekrar sayar ve güven
aralıklarını bağımsız hesaplar.

WSL2, fiziksel GPU 0 / RTX 4090, Windows sürücü 610.88, PyTorch
2.7.1+cu126, Transformers 4.51.3, batch 1. Yeni shard indirilmedi; yerel
ilk iki shardın resmî SHA-256'sı doğrulandı. BF16 referans iki blok,
paketli yol gerçek talep üzerine blok 0 uzmanları ve blok 1 attention/router
ile çalıştı; blok 1 uzmanları açılmadı. Yeni panel öncesi ayrık teknik
kontrolde eski 29. tokenın iki koldaki temel ve müdahaleli sekiz logiti
önceki GPU kanıtıyla birebir eşleşti. Bu kontrol 768 sayısına dahil değil.
Deney hız veya SSD bant genişliği ölçümü değildir.

WSL'deki tek GPU deneyinin iki kolu eksiksiz: `~/harpq-wsl-preflight.LPsJWC/e6-heldout.cn7F3D/`.
Ham rota kopyaları: `build/e6-heldout-cn7F3D/run1/`.
Sonuç SHA-256: `446eb5d019e04d1db086a6b0c056f8e55677e364396c452fb509e727e41b633c`.
1.536 kaydın (768 eşlenmiş konum) bağımsız CPU sayımı ve bootstrap
denetimi WSL ve Mac'te byte düzeyinde aynı raporu verdi; SHA-256
`997068a607efec970710f056532c161120b6de7a3ece9b43c84b0a3b0cf638b9`.
Mac ve WSL'de 615'er taşınabilir test geçti. GPU'da ikinci bağımsız
tam koşu yapılmadı; iki cihazdaki doğrulama saklanan rotaların yeniden sayımıdır.

WSL proje kökünde, [önceki offline ortam değişkenleriyle](MIXTRAL_TOKEN29.md#kanıt-ve-yeniden-üretim):

```sh
dest=$(mktemp -d "$r/e6-holdout-repro.XXXXXX")
py="$r/model-venv/bin/python"
"$py" scripts/freeze_mixtral_e6_holdout.py "$r/input-recovery.Jcxe4w" \
  "$r/assets/inputs" "$d/new-ids.npy" "$dest/panel"
"$py" scripts/run_mixtral_e6_holdout.py --lib "$r/build/native/cuda/libharpq_torch_projection.so" \
  --meta "$r/first-shard-rebuild.KTswJZ/meta" --first "$r/assets/model-00001-of-00019.safetensors" \
  --second "$r/depth-012.umUm6K/model-00002-of-00019.safetensors" \
  --base-package "$r/assets/package" --packs "$d/packs" --depth-panel "$d/new-ids.npy" \
  --anchor "$r/experts62.EiGbxh/run1" --panel "$dest/panel" --out "$dest/run"
"$py" scripts/audit_mixtral_e6_holdout.py "$dest/run" "$dest/panel"
```
