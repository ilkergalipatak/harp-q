# Yalnız boş kompakt RAM'de ikinci aşama: canlı deney

[Önceden hesaplanan tahmin](COMPACT_RAM.md#sonraki-deney-boş-kalmış-ayrılmış-ram)
aynı Mistral paketinde 2 GiB süreçte sıfır, 4 GiB'de 1.360 paket ve
345.419.776 B sıcak hizalı SSD okuması. İkinci aşama hiç GPU'da tutulmaz;
H2D'de kazanç beklenmez. Yeni ağırlık, veri veya hassasiyet politikası yok.

Anahtar aynı açık ve değişmez okuyucudaki (chunk, aşama); hangi GPU/RAM
tabanlarının seçildiği değişmez. Ek yer başlangıçta boştur. Sadece ihtiyaç
üzerine okunan, doğrulanan ve bütün matris aşaması biten paket yerleşiktir.
W2 sorgusu ek paketler için kredi alamaz. Cache temizleme her iki aşamayı
boşaltır. Bozuk optional SSD aşaması daha düşük prefix'e döner; bozuk
yerleşik RAM veya değiştirilmiş kaynak geçerli paket gibi kullanılmaz.
Normal ve eski native açılışlar aynı kalır; yeni seçenek isteğe bağlıdır.

**Ölçümden önce sabitlenen kabul:** [önceki canlı MLP deneyi](MISTRAL_MLP_STREAM.md)
ile aynı tutulan panelin ilk 10 girdi konumu, aynı GPU KV ve 8+1+1 adım.
Sadece `gate4/up6/down8` adayı ile standart W4 kabulünü kullanan yol.
İki düzen (temel ve temel+ikinci), aynı yeni kanonik .so, her RAM tavanında
AB/BA ayrı soğuk süreçler. Aynı kuantize ağırlıkların bağımsız yoğun hesabıyla doğrulanmış eski
native skor dosyasına **bit düzeyinde eşlik**; her matriste aynı prefix,
hassasiyet düşüşü olmamalı. Gerçek GPU H2D ve paket istek sayısı aynı.
2 GiB'de tüm adımlarda I/O aynı; 4 GiB'de ilk adım aynı, sonraki
adımlarda tam 345.419.776 B düşüş. Ayrılmış cache veya host/GPU tavanları
artırılmaz; cgroup bellek zirvesi (`memory.peak`, yalnız süreç RSS'i değil) ayrı raporlanır. Sürelerin karşılaştırması ikincil:
bu giriş dışında genel hızlanma iddiası yok.

İlk taşıyıcı `ec11ac0` ilk kontrol skorunu yazdıktan sonra durduruldu
(`study/h2-0-base/run.json`: `d0f0af1e5a9e59040ee28111d1692b8c9348d52cb0be81d8e145445c0315a605`).
MPS sunucu kaydı iki etkin istemci bildirirken CUDA bağlamının sahibi
Python, kendi MPS kapanış komutunu bekliyordu. Bu bir model ölçümü sayılmadı;
çıktısı korundu. Düzeltilmiş taşıyıcıda CUDA istemcisi ayrı alt süreçtir;
başarı veya hata durumunda süreç tamamen çıktıktan sonra özel MPS kapatılır.
Yeni AB/BA örnekleri farklı bir dizinde baştan alınır.

**Ayrı serbest metin ölçümü:** Doğrulanmış iki bütçeli yerleşim için üretim
komutuna `--second-stage-ram` açıkça eklenir; önceki
`--redistribute-mlp-w6` profilini, kompakt RAM'i, kapalı ağ modunu ve
doğrulanmış extent kaynağını gerektirir. Bayrak yoksa eski yol değişmez.
`The sky is` girdisiyle aynı modele gerçek CLI'dan dört greedy token;
her iki bellek sınırında AB/BA, her defasında yeni süreç ve soğuk dosyalar.
Dış saat CLI süreç açılışından başlar, seri NDJSON satırının gözlemciye
varışıyla ölçülür; cgroup/MPS kurulumu, dosyaları soğutma ve denetim hariç.
İlk token, üç token aralığının koşu içi medyanı ve dördüncü token ayrı.
Özgün model değil, daha önce sabitlenmiş aynı kuantize yoğun referansın
tüm dört seçimi ve standart CLI'nin hassasiyet geçmişi doğrulanır.

## RTX 4090 sonucu

Ubuntu 24.04, RTX 4090 (SM89, sürücü 580.178.04), GCC/G++ 12, Torch
2.7.1+cu126, Samsung 980 PRO/ext4. Batch 1, ısınma yok. İki kolda da
aynı native kütüphane, aynı paket ve aynı prefix politikası. Host cgroup
2 veya 4 GiB, swap kapalı; özel MPS tavanı 2.560 MiB. GPU paket cache'i
1.152 MiB; host paket cache'i sırasıyla 256 / 1.280 MiB. Aktif KV GPU'da.
Bu ölçüler kartın fiziksel VRAM kapasitesi değil, deneyin uyguladığı sınırlardır.

**Sabit girdi (8 bağımsız koşu):** Her koşudaki 10 × 32.000 skor, önceki
yoğun-doğrulamalı native dosyasıyla bit düzeyinde aynı; 224 projeksiyonun
prefix geçmişi değişmedi, eksik aşamaya dönüş olmadı. Aşağıda tek sıcak
ileri geçiş var. Birleşik okuma, bu çalıştırmalardaki süreç blok-okuma
sayacına da eşit; NAND içindeki fiziksel hareketi ölçmüyor.

| Ölçü | 2 GiB: iki kol | 4 GiB: yalnız taban | 4 GiB: taban + ikinci aşama |
|---|---:|---:|---:|
| Projeksiyon SSD okuması (B) | 2.649.415.680 | 3.785.359.360 | 3.439.939.584 |
| Girdi satırı ve çıkış dahil okuma (B) | 2.911.580.160 | 4.047.523.840 | 3.702.104.064 |
| Projeksiyon H2D (B) | 2.852.505.600 | 4.706.592.768 | 4.706.592.768 |
| RAM isabeti / paket isteği | 1.926 / 23.552 | 7.168 / 33.792 | 8.528 / 33.792 |
| Dolu host paket cache'i (B) | 268.345.728 | 998.703.104 | 1.342.128.128 |

Geniş bütçede ek 327,52 MiB dolu RAM, her sıcak geçişte 329,42 MiB SSD
okumasını kaldırdı (projeksiyonda %9,13, birleşik okumada %8,53).
Host cgroup zirvesi kontrol koşularında 1.950.437.376–1.950.949.376 B,
adayda 2.294.579.200–2.294.976.512 B. Genişte ilk geçiş iki kolda da
4.058.148.864 B: ilk okumayı kaldırmadık. Senkronize native sıcak geçiş
4,379–4,402 s yerine 4,325–4,343 s; bu saat CLI açılışını içermez.

**Serbest üretim (ayrı 8 koşu):** Her koşuda `The sky is` → `the limit for the`;
dört ID `[272, 3607, 354, 272]` bağımsız kuantize yoğun referansla aynı.
Aşağıdaki sayılar iki tekrarın aralığıdır (saniye); her koşunun sıcak
değeri, kullanıcıya ulaşan üç token aralığının medyanıdır.

| Host / düzen | İlk token | Sıcak token aralığı | Dördüncü token |
|---|---:|---:|---:|
| 2 GiB / taban | 6,321–6,355 | 3,139–3,147 | 15,762–15,772 |
| 2 GiB / taban + ikinci | 6,342–6,349 | 3,140–3,143 | 15,773–15,774 |
| 4 GiB / taban | 6,564–6,581 | 4,381–4,385 | 19,717–19,730 |
| 4 GiB / taban + ikinci | 6,674–6,683 | 4,327–4,329 | 19,657–19,672 |

Genişte iki eşleşmenin ikisinde de ilk token %1,54–1,68 daha geç,
sıcak aralık %1,17–1,32 kısa, dört tokenın bitişi yalnız %0,23–0,37 erken.
Darda trafik değişmedi, süre farkları küçük ve yönleri ölçüye göre değişiyor.
Bu yüzden seçenek varsayılan değil. Bu bir doğruluk ve trafik sonucu;
tek istemle sürekli servis hızlanması veya özgün model kalitesi kanıtlanmadı.

**Sıradaki araştırma kararı.** Genişte her sıcak tokenda kalan
3.702.104.064 B okuma ve satır/başlık dahil 4.968.753.152 B H2D için,
[aynı makinenin iyimser ham bağlantı tavanlarında](DENSE_LINK_FLOOR.md)
8 ve 32 GB/s ile süreler sırasıyla ≥462,76 ve ≥155,27 ms. Tam örtüşmede
alt sınır toplam değil ≥462,76 ms. Bu bir süre ölçümü değil. Daha önceki
**başka bir istemdeki** Q4_K_M 43,21–43,38 ms aralığıyla karşılaştırma
yalnız tasarım hedefi içindir: bu baytları her tokenda taşımaya devam eden
bir seri yol için kernel hızlandırması tek başına yeterli olamaz. Eğitilmiş
bir MoE'de yalnız yönlendirilen uzmanları taşımak veya bir ağırlık geçişinden
birden çok doğrulanmış token elde etmek bu varsayımı değiştirir.
İkinci olasılık artık [aynı paket, aynı RAM ve aynı hassasiyetle](JOINT_HISTORY.md)
ayrı olarak sınandı; tekrarlı istem ile tekrarsız kontrolün sonucu farklıdır.

### Kanıt ve yeniden üretim

Ubuntu kökü `/home/ilkergalipatak/harpq-second-ram.FS0bDq`.
Native kaynak `5195370`, 33/33 CTest geçti (atlama yok); .so SHA-256
`2ebc2c20a7afa251c9ed3a1784da852d86e1541375c60f6b93451efda991fe60`.
Sabit girdi `eb964bf`, `isolated/audit.json`:
`6b48ab0ff5e0980653dd7313148c3c9ca842375f6f2395b7b55be0ba08619ebd`.
CLI `2392e07`, `text/audit.json`:
`96c400c2a52e1c5d4e273d75580fa1f15380fe4e90e3cf4f529153b9b1647f9c`.
Tam raporlar, token zamanları ve skorlar Git dışında bu kökte.

Korunan deneyde aşağıdaki komutlar **modeli yeniden çalıştırmadan** iki
özeti koşu çıktılarından tekrar üretir (`$PY`: mevcut Linux araştırma ortamı).
`nativeRoot/src` belirtilen native kaynak, `nativeRoot/native` derleme
dizinidir. Yeni ölçüm için önce farklı özel kökte aynı native yapıyı kur;
`audit` yerine `panel`, `text-audit` yerine `text` kullan; çıktı dizinleri
yeni olmalı ve metin denetimine *yeni* sabit-girdi özetinin hash'i verilmeli.

```sh
cd /home/ilkergalipatak
nativeRoot="$PWD/harpq-second-ram.FS0bDq"
args=( "$PWD/harpq-mlp-stream.bm5eL6" "$PWD/harpq-mlp-confirm.X9PiWh"
       "$PWD/harpq-packet-kernel.Tj09tB/study" "$PWD/harpq-row-input.wKQkSs/rows.idx"
       "$PWD/harpq-row-clock.psnrkq/head-exact-7989b39" )
cd "$nativeRoot/text-src"
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1
# Audit çıktısı yeni olmalı; eski skor ve koşu dosyaları salt okunur girdi.
replay=$(mktemp -d)
for kind in isolated text; do
  mkdir "$replay/$kind"
  for caseDir in "$nativeRoot/$kind"/h[24]-[0-3]-*; do ln -s "$caseDir" "$replay/$kind/"; done
done
"$PY" scripts/second_ram_study.py audit "$nativeRoot" "$replay/isolated" "${args[@]}"
"$PY" scripts/second_ram_study.py text-audit "$nativeRoot" "$replay/text" "${args[@]}" \
  --traffic-proof 6b48ab0ff5e0980653dd7313148c3c9ca842375f6f2395b7b55be0ba08619ebd
sha256sum "$replay"/{isolated,text}/audit.json
```

Tek bir üretim isteği için [çalışan CLI örneğinde](MISTRAL_MLP_STREAM.md)
`--library "$nativeRoot/native/native/cuda/libharpq_torch_projection.so"`
kullan ve `--redistribute-mlp-w6` yanına `--second-stage-ram` ekle.
Önceki ikili yeni yerleşimi desteklemez. Ağırlık indirilmez.
