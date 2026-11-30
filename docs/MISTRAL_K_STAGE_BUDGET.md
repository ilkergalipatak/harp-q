# Mistral-7B: yalnız kullanılan ağırlıklar için aktarım tamponu

**İki farklı sonuç:** tamponu küçültmek bellek eşiğini geçti; ilk gerçek
istekte üç attention matrisini GPU'da tutmak sıcak hız eşiğini geçti.
İkinci yol **tepe bellek** eşiğini geçmedi. İkisini tek bir Pareto
iyileşmesi olarak sunmuyoruz.

Eski bütçe iki GPU ve iki pinned-RAM tamponunu en büyük RAM matrisine
göre boyutlandırıyordu: yuva başına 45,94 MiB. O büyük FFN matrisinin
sıcak çarpımı aslında CPU'da yapılıyor. Bu tam yerleşimli grafikte
GPU'ya tekrar yüklenenler yalnız blok 8 K/V ile blok 9 K: her biri
2,25 MiB. `size` yalnız erişilebilir attention matrisine göre boyutlandırır.
`keep` ayrıca ilk **tam önek talebinde** doğrulanmış RAM kopyasını
GPU'ya taşır; gelecekteki matrisleri okumaz. Eksik residual ile yürütme
ve depolamayı terfi olmadan sürdürme RTX birim testinde kontrol edildi.
Terfi ve yedek iki küçük yuva birlikte eski payload bütçesini aşamaz;
bu kural CUDA ayırıcısının rezervasyonlarını sınırlamaz.

GPU 0, iki gerçek Mistral-7B-v0.1 geliştirme metni (satır 1 kendi
geçmişi, satır 3 ortak geçmiş), ters sıra tekrarı, kol başına dört
bağımsız soğuk başlangıç. İstek başına 16 girdi ve 8 seçim, batch 1;
ilk tokendan sonraki 7 aralık (kol başına 28). [Ortak donanım ve
yazılım](MISTRAL_K_FFN.md), WSL2/ext4, 4 GiB host cgroup, swap 0,
ek ısınma yok. Prefill'de her seferinde yalnız talep edilen projeksiyon
açılıyor; 224 projeksiyon doğrulandı. HQKA0001 bir GGML K-kodu kontrolü;
bu deney orijinal HARP-Q kuantizerinin rakiplerden daha doğru olduğunu
göstermez.

| Politika | Sıcak ort. / p50 / p95 (ms) | İlk token (s) | Kontrole göre canlı GPU tasarrufu | Tepe ayrılmış / rezerve (MiB) |
|---|---:|---:|---:|---:|
| Eski tampon | 151,52 / 128,24 / 251,34 | 9,97 | — | 1.779,85 / 1.954 |
| Yalnız küçült | 138,85 / 130,11 / 169,17 | 9,72 | 87,375 MiB | 1.779,85 / 1.954 |
| Küçült ve ilk kullanımda tut | 125,57 / 123,59 / 136,16 | 9,81 | 85,125 MiB | 1.779,85 / 1.956 |

Bunlar PyTorch GPU ayırıcısının ölçümleri, toplam VRAM değil. Bellek
kriteri her eşlenmiş sıcak adımda ≥64 MiB daha az canlı tahsis, hem
tahsis hem rezervasyon tepesinde artış olmaması ve ortalama/p95/TTFT'de
en çok %5 kötüleşme. Yalnız küçültme bu kriteri sağladı; hız için %8,36
kazanç ve 3/4 iyi çift yetersiz. İlk kullanımda tutma ayrı hız kriterini
geçti: ortalama −%17,12; dört çiftte %27,63 / %11,09 / %19,43 / %7,65
kazanç. Yalnız küçültmeye karşı ek hız kazancı %9,57, %10 eşiğinin altında.
Tepe rezervasyon 2 MiB büyüdüğünden tutma koluna bellek zaferi yazılmadı.

12/12 istek normal sonlandı, OOM yok. Bütün sözcük dağarcığı skorları
dondurulmuş kayda bit bit eşit. Her sıcak adımın 80 RAM hesabı,
2.375.680 B aktivasyon D2H ve 3.522.560 B sonuç H2D korundu. Bunlardan
**ayrı** ağırlık H2D: eski/küçült her adım 7.077.888 B; tutma ilk
adımda 7.077.888 B, sonraki altı adımda sıfır. Sıcak guest süreç
okuması üç kolda da sıfır; yeni SSD tasarrufu iddiası yok. KV GPU'da.

WSL `$r/kringreuse.Nkmfqr`, Mac `build/kringreuse-Nkmfqr`. Çalıştırıcı
`launch_k_host.py --stage-study --expand-lib … --expand-sha …`.

```sh
PYTHONPATH=src:scripts python scripts/audit_k_gate.py build/kringreuse-Nkmfqr \
  build/kexpand-8uVLIW build/ktransfer-RIqH5J build/kanchor-Zb7skB/packs/manifest.json --staging
```

Her iki makinede SHA-256: `c1ab0e966ad37693f7676d0edccfbf27e7a24baae20972d170537902c2d7d2b3`.
WSL: 784/784 Python testi; Mac: 765 geçti, 19 platform atlaması.

## Dış karşılaştırma: hızlanan sürüm rakibi yakaladı mı?

**Hayır.** Hız kriterini geçen `keep` sürümü ve aynı b6000
llama.cpp Q4_K_M kontrolü (14/33 GPU offload) ile sekiz **yeni** istemci.
Aynı iki geliştirme girdisi ve tersine çevrilen sıra, 4 GiB sert host
sınırı, swap 0; varsayılan işçi bekleme politikası her iki çalışan
süreçte doğrulandı. Kol başına dört soğuk TTFT, 28 sıcak aralık.

| Kol | Sıcak ort. / p50 / p95 (ms) | İlk token (s) | Sıcak guest süreç okuması (B/token) |
|---|---:|---:|---:|
| HARP, ilk kullanımda tut | 138,11 / 125,27 / 171,57 | 10,02 | 0 |
| llama.cpp Q4_K_M | 58,20 / 58,63 / 66,38 | 5,03 | 59.392 |

HARP dört eşleşmede de kaybetti; ortalama 2,37 kat zaman. HARP'ın
skorları kendi dondurulmuş kaydıyla bit bit aynı; rakiple skor eşitliği
iddiası yok. Hiçbir süreç host sınırını aşmadı veya OOM olmadı. Host
sınırı ortak, **toplam VRAM eşitliği belgelenmedi**. Zamanlamalar tam
Mistral'e ait; yalnız iki metinle kalite veya yayın kararı verilemez.

Sıradaki deneyi daraltan bulgu: HARP sıcak adımında 80 RAM projeksiyonu
için aktivasyonu CPU'ya alma, native dot çağrısı ve sonucu GPU'ya
aktarma bölümleri sırasıyla ortalama 25,06 / **66,77** / 15,07 ms.
Her istekte yalnız ortalama dot bölümü bile rakibin *tüm* ortalama token
süresinden uzundu (62,40 vs 56,01; 66,10 vs 60,16; 64,64 vs 55,02;
73,93 vs 61,60 ms). Hesap: her sıcak adımın `scope.transfer.host`
listesindeki 3., 4., 5. sıfır tabanlı alanları topla, ardından 28 adımın
ortalamasını al. Bunlar senkron çağrı duvar süreleri; salt CPU çevrimi,
PCIe servis zamanı veya farklı yerleşimin garantili kazancı değiller.
Sırf SSD okumasını azaltmak bu farkı açıklamıyor. Yeni adayda önce
RAM'deki FFN hesabını ve CPU–GPU geçişlerini **birlikte** azaltmak
gerek; ilk-token açılış maliyeti ayrı bir sorun. Yol varsayılan yapılmadı.

```sh
primary=c1ab0e966ad37693f7676d0edccfbf27e7a24baae20972d170537902c2d7d2b3
seal=7572e1200a3be69524115590d4f57ac2048ef7f51ac44ba8d1ab43cfb4a09e57
expand=a9a211ee34d62278c3911ea9cb9f327226fd79d1697466fc71dd698eb0e6bc17
PYTHONPATH=src:scripts python scripts/audit_k_wire.py build/kringreuse-Nkmfqr \
  build/krequests-qsSTeu build/kanchor-Zb7skB/packs/manifest.json "$primary" "$seal" \
  --head-fixture build/ktransfer-RIqH5J --expand-sha "$expand" --keep
```

Kaynak WSL `$r/kringreuse.Nkmfqr/wire-src`, kanıt aynı kökte `wire/`,
`wire.log`, `external.json`; Mac'te de aynı yapı.
İki makinede dış denetim SHA-256: `5a66806bcfa70727247c5129b3410cb715d89748d24bf42a14af9ee65d892631`.
Son sürüm WSL: 785/785 Python testi; Mac: 766 geçti, 19 açık platform
atlaması, CTest 13 geçti / 20 atlandı. Tam aile geçişi yapılmadı.
