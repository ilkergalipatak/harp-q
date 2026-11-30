# Mistral-7B: soğuk başlangıcın bedeli 48 tokenda geri kazanılıyor mu?

**Evet, bu iki metin ve bu 2 GiB host sınırında.** HARP ilk tokenı geç
verdi, fakat sekiz çiftte de 30.–32. tokenda öne geçti ve 48'e kadar
önde kaldı. 48. token ortalamada **45,138 vs 47,878 s**: bekleme
2,740 s (**%5,72**) azaldı. Bu bir uçtan uca **uzun istek** kazanımı;
kısa isteklerde, 4 GiB'de veya başka modellerde üstünlük anlamına gelmez.

| Tüketiciye ulaşan token | HARP (s) | llama.cpp (s) | HARP daha erken |
|---|---:|---:|---:|
| 1 | 9,432 | 5,021 | 0/8 |
| 8 | 14,816 | 11,306 | 0/8 |
| 16 | 20,888 | 18,648 | 0/8 |
| 32 | 33,010 | 33,257 | 8/8 |
| 48 | 45,138 | 47,878 | 8/8 |

Her hücre süreç başlangıcından o tokenın **gerçek varışına** kadar süredir.
16 süreçte erken EOS yok. Aşağıdaki sayılar hem ilk hem sonuna kadar
korunan geçiş: bu seride geçişten sonra öne geçen taraf yeniden değişmedi.

| Metin / geçmiş | Tekrar 1 | Ters tekrar | 48. token |
|---|---:|---:|---|
| WikiText / ortak | 30 | 31 | ikisinde HARP |
| WikiText / kendi | 32 | 30 | ikisinde HARP |
| Shakespeare / ortak | 32 | 31 | ikisinde HARP |
| Shakespeare / kendi | 31 | 31 | ikisinde HARP |

Ortak geçmişte son varış 45,158 vs 47,933 s (4/4); serbest üretimde
45,117 vs 47,823 s (4/4). Kol başına 376 gerçek sıcak aralıkta HARP /
kontrol **ortalama 759,68 / 911,85 ms**, p50 755,17 / 909,68 ms, p95
792,51 / 948,00 ms. Sıcak ortalama %16,69 daha düşük; sekiz çiftte
%16,12–17,38. İlk tokenın 4,411 s dezavantajı nedeniyle **TTFT kapısı
geçilmedi**. 30–32, bu iki metindeki gözlem; tüm istekler için eşik değil.

Sıcak guest süreç okuması 1.916.223.488 vs 2.436.684.549 B/token
(−%21,36). HARP'ın talep defterinde her sıcak adım 1.916.223.488 dosya
ve 2.310.537.216 ağırlık H2D baytı; prefill 4.187.357.184 /
4.185.391.104 B. Her adımın kaynak ve GPU'da büyüyen KV kaydı kontrol
edildi. En yüksek host ölçümü 2.147.483.648 B, OOM yok.

**Doğruluk.** İlk sekiz HARP skor satırı eski koşuyla, iki tekrarın
48 satırı da birbiriyle bit bit aynı. Dört ayrı geçmiş × 48 konum ×
32.000 sözlük skorunda bağımsız, GPU'da yoğun FP32 hesaplayan KV'siz
paket referansına karşı en büyük mutlak fark 0,000432'den az; tolerans
dışı skor ve değişen HARP seçimi sıfır. llama.cpp'nin ayrı skor
çalıştırmasında da dört geçmişte 192/192 seçim kendi zamanlı çıktısı
ile eşleşti. Bu, **iki motorun birbirine eşit** olduğu demek değil:
ortak girişte WikiText 48/48, Shakespeare 47/48 aynı seçim (fark 11.
konum). Shakespeare kendi geçmişinde ilk fark 25. konum; sonraki dağılımlar
artık aynı geçmişi koşullamıyor. Gerçek sonraki token ortalama NLL'si
(HARP / kontrol, nat/token) WikiText 2,46408 / 2,46965; Shakespeare
2,53720 / 2,54162. Her biri yalnız 48 hedef: kalite üstünlüğü testi değil.

**Karar:** Uzun istek sinyalini koru; yeni aileye geçme. Sıradaki en
ayırt edici deney, GPU'da aynı tek projeksiyon açılımını sabit tutup
ilk okumada gövde ve çerçeve SHA doğrulamasını eşzamanlı yapmanın TTFT'yi
azaltıp azaltmadığı. Yeni soğuk önden okuma ekleme (2 GiB'de önceki
deneyde OOM oldu), bütünlük kontrolü atlama. [4 GiB sıcak RAM
hesabı](MISTRAL_K_ISLAND.md) ve doğrulanabilir toplam istemci VRAM'i
ayrı engeller. [Aile geçiş ölçütü](CROSS_FAMILY_DECISION.md) değişmedi.

## Önceden belirlenen karşılaştırma

[Sekiz seçimlik pilotun](MISTRAL_K_REPLICATION_2G.md) ardından karar kuralı:
aynı iki metin, aynı iki geçmiş, aynı donanım ve 2 GiB host sınırıyla sadece
istek ufkunu değiştir. Yeni shard veya bir ısınma isteği kullanma. İkinci
turda istemcilerin sırasını ters çevir. Bu bir uzunluk deneyi; yeni metinler
veya bağımsız bir kalite paneli değildir.

Tüketicinin monoton saatinde başlangıca göre 1., 8., 16., 32., 48.
token varışlarını karşılaştır. Her çift için HARP'ın **ilk** öne geçtiği
token ile ortak gözlemin sonuna kadar **önde kaldığı** ilk tokenı ayrı ver.
Eşit süre kazanım değildir. Erken EOS'u doldurma; erişilen token ve çift
sayısını ver. Kendi geçmişinde modeller ayrışabilir; ortak geçmişte her
adımda aynı gerçek giriş verilir. Sekiz çift de 48'e ulaşır ve 48. token
hepsinde erken gelirse bu panelde uzun istek kazanımı vardır. Daha önceki
TTFT/p95 sınırları ve geniş yayın kapısı bundan bağımsızdır.

Önceki sekiz tokenla uyumu, tekrarları ve HARP skorlarının tamamını
aynı giriş geçmişini baştan işleyen KV'siz bir referansla denetle.
Referans süreleri karşılaştırmaya dahil değildir.

## Ölçümün sınırları ve yeniden çalıştırma

Tam Mistral-7B-v0.1, GGML **b6000 Q4_K_M** kontrolü ve aynı K kodlarının
kayıpsız kademeli paketleri (**HQKA0001**, tam önek). Bu, özgün HARP-Q
2+2+2+2 kuantizerinin daha kaliteli olduğunu sınamaz. Fiziksel GPU 0 RTX
4090, WSL2/ext4, Windows 610.88, Threadripper PRO 9955WX, PyTorch
2.7.1+cu126, TF32 kapalı, batch 1, 16 girdi, ek ısınma yok. Her süreçte
ayrı 2 GiB host cgroup ve sıfır swap; her başlatmada model dosyalarının
guest sayfa cache'i soğuk. Tüm istemci için 2.560 MiB VRAM tavanı WSL
üzerinde kanıtlanmış değil. Guest süreç okuması fiziksel NAND ölçümü değil.

Denetim araçları ve sabit girdiler depoda. WSL'de çalışma alanları:
`kcurve.EhTvcV` (bu çalışma), `krep2.X6fmsK` (8 seçim),
`kexpand.8uVLIW` (CUDA çekirdeği), `ktransfer.RIqH5J` (özel dosya
kopyaları ve giriş ID'leri), `kanchor.Zb7skB` (doğrulanmış paketler).
Yeniden ölçmek için **yeni ve boş** bir çalışma dizini kullan:

1. `scripts/llama_prefix_control.cpp` dosyasını sabit b6000 başlıkları
   ve kitaplıklarıyla C++17, `-O2` ile derle. Normal ikili 8-token
   kontrolünün SHA-256'sını aynen vermeli. Zamanlı 48-token varyantına
   yalnız `-DHARPQ_WIRE48` eklenir; model aritmetiği değişmez.
2. Önceki [16 süreçlik çalıştırıcıdaki](MISTRAL_K_REPLICATION_2G.md)
   seçeneklere `--curve-from <krep2>` ekle ve yeni ikiliyi ver.
   Başlangıç komutu eski denetimi, paketler için çekirdeği, GGUF'u ve
   kontrol ikilisini özetleriyle doğrular. Ölçümle GPU testlerini çakıştırma.
3. Tüm START/DONE çiftlerinden sonra, GPU 0'da `reference_k_curve.py` ile
   dört gerçek HARP geçmişini bağımsız hesapla. Orijinal checkpoint ve GGUF
   dizinlerini gizleyen `bwrap` alanında yalnız paketler ve sertifikaları
   görünür kıl. Sonra ayrı süreçte `audit_k_curve_control.py generate`
   ile normal ve zamanlı ikililer bayt bayt yeniden üretilebiliyorsa
   `-DHARPQ_VERIFY48` derlemesini kullanarak kontrol skorlarını çıkar.
   Sonraki gerçek kelime NLL'si yalnız **ortak geçmişte** anlamlıdır;
   aynı metnin iki tekrarı iki yeni kalite örneği sayılmaz.

Mac'te yalnız kaydedilmiş GPU kanıtının denetimi yapılır; zaman ölçülmez:

```sh
export PYTHONPATH=src:scripts
python scripts/audit_k_curve.py build/kcurve-EhTvcV build/krep2-X6fmsK \
  build/ktransfer-RIqH5J build/kanchor-Zb7skB/packs/manifest.json
python scripts/audit_k_curve_control.py audit build/kcurve-EhTvcV \
  build/ktransfer-RIqH5J/panel/ids.npy
```

Mac ve WSL denetim SHA-256'ları birebir aynı: ana denetim
`e3c6a16aeeed16d8f8fca45381898a643a1522b253294ee576d89f804e9dfb07`,
kontrol skoru denetimi
`5948906bef2440066661f0089f1b0f42713ff7da5927ff9e7ee2ad1b1207dab6`.
İlk denetim eski sekiz seçimlik gömme açılım sayısını (23) uzun istek
için de beklediğinden reddetti; her uzun istekte doğru sayaç 16+47=63.
Sayaç atlanmadı: test ve denetçi gerçek seçim sayısıyla hesaplıyor.
Ham saat ve skorlar değiştirilmedi, hiçbir zamanlı süreç tekrarlanmadı.
WSL GPU 0: 800/800 Python testi geçti. Mac: 779 geçti, 21 açık platform
atlaması; native CTest 13 geçti, 20 açık platform atlaması. Özgün iki
safetensors dosyası da WSL'de yeniden okunup sabit revizyondaki iki
SHA-256 ile doğrulandı. Yeni model indirilmedi.
