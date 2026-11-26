# Mistral-7B: bir ağırlık geçişinde birkaç token doğrulama

Önceden belirlenen test: [ikinci aşama RAM](SECOND_STAGE_RAM.md) ve
gate4/up6/down8 seçimi iki kolda da aynı. Değişen tek seçenek
`--history-verify`. Ek model kullanılmaz. En fazla üç aday önceki
metinden gelir; hedef Mistral bir ile dört konumu birlikte değerlendirir.
Uymayan adaylar kullanıcıya gönderilmez ve KV'den kesilir. KV GPU'da kalır.
İzin ancak son tamamlanmış projeksiyon teklifleri hâlâ geçerliyse ve
sıfır ila 81.920 B embedding rezervasyonunun **tamamında** aynı hassasiyet
sığıyorsa verilir. 81.920 B, dört ayrı 16 KiB satırın 4 KiB hizalı en
kötü durumudur; 250 MiB başlık ayrıca ve yalnız bir kez sayılır. Gerçek
çalıştırma üst sınırı değil, gerçek satır aralıklarını öder. Sınırda
tek-token yoluna dönülür.

**Kapı:** Aynı RTX 4090, 2/4 GiB swap'sız host, 2.560 MiB MPS, tek istek,
ek ısınma yok, her koşuda yeni süreç ve soğuk dosyalar. Eski işlevsel
pozitif kontrol `one two three, one two three, one two` (8 yeni token)
ve doğal negatif kontrol `The sky is` (4 yeni token); ikisi de daha önce
kullanılmıştır, kör kalite testi değildir. Her istem/bütçe için bir seri
ve bir doğrulamalı istek; sıra dengelenir. Gerçek yayımlanan ID'ler aynı
olmalı; her adımda istenen prefix, üç kaynağın gerçek hizalı okumaları,
GPU'ya taşınan ağırlık ve çıktı sayısı denetlenir. Geçiş/eliminasyon
yoksa kazanç sayma. Süreler açıklayıcıdır; aynı hücrede tek tekrar
genel hız veya rakip üstünlüğü göstermez.

## İki işlevsel kontrolün sonucu

Ubuntu 24.04, RTX 4090 SM89, sürücü 580.178.04, PyTorch 2.7.1+cu126,
Samsung 980 PRO/ext4. GPU paket rezervasyonu 1.152 MiB, host paketleri
256 veya 1.280 MiB. Her koşuda program açılışından son token satırına
kadar dış saat kullanıldı; dosya soğutma, cgroup ve MPS kurulumu hariç.
Tabloda baytlar **yalnız decode** içindir; hem SSD hem H2D sütunlarında
projeksiyon, embedding ve çıkış başlığı birlikte sayılmıştır. GB ondalıktır.

| İstem / host | Decode geçişi (seri → grup) | Hizalı SSD (GB) | Ağırlık H2D (GB) | Son token (s) |
|---|---:|---:|---:|---:|
| Tekrarlı / 2 GiB | 7 → 3 | 20,381 → 8,735 | 21,803 → 9,344 | 31,49 → 18,95 |
| Tekrarlı / 4 GiB | 7 → 3 | 25,915 → 11,106 | 34,781 → 14,906 | 41,42 → 24,03 |
| The sky is / 2 GiB | 3 → 3 | 8,735 → 8,735 | 9,344 → 9,344 | 15,74 → 15,76 |
| The sky is / 4 GiB | 3 → 3 | 11,106 → 11,106 | 14,906 → 14,906 | 19,65 → 20,32 |

Tekrarlı istemde gruplar 2, 4 ve 1 girdi sütunu içerdi; iki bütçede
4/4 öneri kabul edildi. Sekiz çıktı ID'si
`[1712,28725,624,989,1712,28725,624,989]`. Doğal kısa kontrolde öneri yok,
çıktılar `[272,3607,354,272]`. İki bütçede de seri ve doğrulamalı
üretimin **her ID'si** bağımsız, aynı kuantize ağırlıkların yoğun FP32
hesabıyla eşleşti. Tekrarlı istem için 18×32.000 skor bütçe başına ayrı,
paket kerneli ve KV kullanmadan yeniden hesaplandı; kısa kontrol için önceki
sabit 7×32.000 yoğun skor korundu. Bu, özgün BF16 modele göre kalite veya
tüm native logitlerin bit-düzeyinde eşliği değildir. Negatif kontrolün 4 GiB
koşusu %3,41 daha geç bitti; tek çiftle farkın nedenini atfetmiyoruz.

**Sınır:** [ölçülmüş sıcak 4 GiB baytları ve iyimser bağlantı hesabına](SECOND_STAGE_RAM.md#rtx-4090-sonucu)
göre bir geçiş en az 462,76 ms taşımaya ihtiyaç duyar. Her seferinde
**dört** doğru çıktı bile verse bu en az 115,69 ms/çıktıdır; başka bir
istemdeki tarihsel 43,21–43,38 ms Q4_K_M seviyesine yetmez. Bu yalnızca
mevcut seri istek, aygıt, precision ve en fazla üç önerili politika için
analitik bir sınırdır; GGUF ile yeni bir karşılaşma değildir.

Özel Ubuntu kökü `/home/ilkergalipatak/harpq-second-ram.FS0bDq`;
CLI/taşıyıcı `a1574c5`, denetim `a1891a9`. Sekiz koşunun
`joint/audit.json` özeti `e217ac7b523289cdfdc83ff81c5e18794a627dfce43e36281971bdb34bd2ae16`.
İlk bağımsız yoğun süreç cuBLAS ayarı olmadan hata verdi; oradan hiçbir
skor kullanılmadı. Ayar eklenerek yalnızca bağımsız hesap yeni dizinde
çalıştırıldı: `joint-dense-replay/proof.json`,
`68194001c5f8810cdd9b2384f842d0e5c3442c06d104b2f22d2715c401d4b8f0`.
Kaynak `0fca968` ve sonrasında ayar eksikse ağırlık açmadan durur.

## Doğal istemler için ayrı karar kapısı

Ön kontrolleri gördükten sonra, fakat aşağıdaki iki metni veya çıktısını
incelemeden önce: mühürlü 64×65 WikiText panelinin sıfır tabanlı 15. ve
47. satırlarının ilk 16 korpus ID'si, sırasıyla. Başka satır arama.
Metne çevir ve gerçek CLI'nin BOS dahil yeniden tokenladığı ID'leri mühürle.
Bu iki pencere önceki öğretmen-zorlamalı kalite ölçümünde kullanılmıştır;
yeni olan, üretilen serbest devamların bu iki yolda sınanmasıdır.
Yalnız 2 GiB no-swap host, aynı 2.560 MiB MPS ve aynı paket; her isteme
en fazla 16 yeni greedy token (EOS'ta dur). Satır 15 seri/doğrulamalı,
47 doğrulamalı/seri; her koşu yeni ve soğuk. ID, hassasiyet ve gerçek
trafik kapıları aynıdır. İki isteğin decode hizalı baytları toplamında
en az %10 azalma yoksa bu panel daha büyük bir **dar-bütçeli hız
deneyine** gerekçe değildir; eşiği sonradan ayarlama. Tek tekrarın saatleri
betimleyicidir. Geniş bütçe bu karara dahil değildir.

**Sonuç: %10 devam eşiği geçilmedi.** Her iki istem 17 gerçek girdi
tokenı (BOS dahil) ve 16 çıktı verdi. Her istemin prompt'u 8+8+1 konumluk
üç geçişte işlendi; ardından iki yolda da 15 tek-konumlu decode geçişi
gerekti. Önerilen/kabul edilen adaylar iki istemde de 0/0.
İki isteğin toplam decode trafiği seri ve doğrulamalı için birebir aynı:
**87.347.404.800 B SSD, 93.439.979.520 B ağırlık H2D**. İlk kullanım ve
prefill bu toplamda yoktur. Son token (seri / doğrulamalı):
satır 15 için 60,01 / 59,94 s; satır 47 için 59,99 / 60,16 s.
Yeni zamanlama koşuları ekleyerek bu negatif kararı değiştirmiyoruz.
Öneri kuralı iki geçmişte de uygun bir tekrar bulamadı; yanlış tahmin
ürettiği için değil, **aday üretemediği** için kazanç olmadı.

Kaynak `6751498`, `natural-prompts.json` SHA-256
`d61f85811844042e26196f5d5702d55053cd85c22e3d06cb974e7307d053d785`.
İlk servis kabuk değişkenindeki hash'i doğrulayıcıya ulaştıramadı ve
hiçbir GPU koşusu başlamadan durdu. Aynı dosya, literal hash ve yeni
servisle dört koşu tamamlandı. `joint-natural/audit.json`:
`9db8ea48a7a1170d5a18bd04fa885209812bd5d22ad79f0a437d1f9fa1731728`.

**Bağımsız yoğun kontrol:** `df0b568` iki girdi ve gerçekleşen öneklerini
tek doğrulama batch'inde, KV kullanmadan 224 yoğun W4 projeksiyonuyla
yeniden hesapladı. Yalnız gerçek hedef konumları puanlandı; her istem için
16×32.000 sonlu skor doğrulandı. **32/32** argmax hem seri hem doğrulamalı
gerçek çıktıyla aynı. Referans süreci 2 GiB ölçümüne veya sürelere dahil değil.
`joint-natural-dense/proof.json` SHA-256
`431526ef6b2dd645928b503c709025f0740e53b82006ef59133a6470b39a9bae`.
Bu kaynakta Mac ve Ubuntu'da 543 Python testi, smoke ve iki golden kontrolü
geçti. Native kütüphane önceki [33/33 RTX doğrulamasındaki](SECOND_STAGE_RAM.md#kanıt-ve-yeniden-üretim)
aynı ikilidir.

## Tekrar

Ubuntu bash; `$PY` mevcut araştırma ortamıdır. Daima **yeni** çıktı
dizini kullan. Üretim için [mevcut seri komuta](SECOND_STAGE_RAM.md)
`--history-verify` eklemek yeterlidir; sınırlar için aşağıdaki taşıyıcıyı kullan.

```sh
cd /home/ilkergalipatak
r="$PWD/harpq-second-ram.FS0bDq"
hold="$PWD/harpq-mlp-confirm.X9PiWh"
prior="$PWD/harpq-mlp-stream.bm5eL6"
pack="$PWD/harpq-packet-kernel.Tj09tB/study"
index="$PWD/harpq-row-input.wKQkSs/rows.idx"
head="$PWD/harpq-row-clock.psnrkq/head-exact-7989b39"
PY="$PWD/harpq-model-pilot.XXprIs/venv/bin/python"
cd "$r/joint-final-src"
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
replay=$(mktemp -d)
# Mevcut sekiz kontrolü yeni bir dosyaya doğrula; GPU zamanlaması yinelenmez.
"$PY" scripts/audit_joint_history.py "$r" "$r/joint" "$index" "$replay/audit.json"
# Yeni soğuk koşular: çıktı önceden var olmamalı.
"$PY" scripts/joint_history_trial.py run "$r" "$replay/control" "$pack" "$index" "$head"
"$PY" scripts/audit_joint_history.py "$r" "$replay/control" "$index" "$replay/control/audit.json"
"$PY" scripts/joint_history_dense.py "$r" "$replay/control" "$index" "$replay/control/audit.json" \
  "$prior" "$pack" "$replay/dense"
# Ayrı WikiText deneyi. Sabit dosya özeti referans koşuda önceden kaydedildi.
"$PY" scripts/joint_history_inputs.py "$hold" "$replay/inputs.json"
pin=d61f85811844042e26196f5d5702d55053cd85c22e3d06cb974e7307d053d785
"$PY" scripts/joint_history_trial.py run "$r" "$replay/natural" "$pack" "$index" "$head" \
  --natural "$replay/inputs.json" "$pin"
"$PY" scripts/audit_joint_history.py "$r" "$replay/natural" "$index" "$replay/natural/audit.json" \
  --natural "$replay/inputs.json" "$pin"
"$PY" scripts/joint_history_dense.py "$r" "$replay/natural" "$index" "$replay/natural/audit.json" \
  "$prior" "$pack" "$replay/natural-dense" --natural "$replay/inputs.json" "$pin"
```
