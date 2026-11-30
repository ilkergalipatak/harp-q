# Mistral: aynı FFN girdisinde paket kabulü ile hesap maliyeti

**Karar:** İlk talepte okuyup saklama çalıştı. İki çarpımlı ggml grafiği, aynı
doğrulukta mevcut split hesabından yavaş kaldı; tam modele taşınmayacak.

## Aynı girdi, aynı ağırlık

[Önceki 4 GiB istemcide](MISTRAL_K_LAYER_BUDGET.md) gate/up/down ağırlıklarının
üçü de RAM'de olan ilk blok seçildi: sıfırdan sayımla blok 2. Fiziksel GPU 0'da
iki taze tam Mistral-7B-v0.1 istemcisi: batch 1, 16 giriş/8 seçim; geliştirme
satırı 1 kendi geçmişinde, satır 3 ortak geçmişte. Her birinde 7 gerçek decode
girdisi, gate, up, SiLU×up ve down çıkışı alındı. Prefill hariç. Logit dosyaları,
tokenlar, KV, yerleşim, trafik ve adım bellek sayaçları önceki koşularla eşleşti.
Yakalama süreleri hız kanıtı değil.

Ardından blok tek başına **CPU'da** çalıştı: WSL2 Ubuntu/ext4, Threadripper PRO
9955WX, ggml b6000, sekiz işçi. Yakalama: RTX 4090 GPU 0, Windows sürücüsü
610.88, Torch 2.7.1+cu126. Her blok istemcisi 4 GiB cgroup, sıfır swap;
en yüksek gözlenen tepe 405 MiB. Ağırlık olarak yalnızca iki Q4_K ve bir Q6_K
projeksiyonuna ait yedi dosya göründü. Girdiler her adımda tam modelden alındı;
tek bloğun çıkışı sonraki tokenın girdisi yapılmadı.

Split kontrolü mevcut iki terimli satır çarpımını kullanır. Üç ggml kolu aynı
yerel alt grafikleri çalıştırır: her ağırlık ile hem x hem Q8 aktivasyon hatası
çarpılır ve sonuçlar toplanır. SiLU×up dört kolda ortaktır. Talep yolunda
operatör, sırası geldiğinde doğrulanmış satırlara bağlanır; sonra işaretçisi
temizlenir. Alt grafikler arası çağrı Python'dadır; llama.cpp tam model
çizelgeleyicisini ölçmüyoruz. Bu lossless HQKA yolu özgün 2+2+2+2
kuantizerin kalite üstünlüğünü sınamaz.

## 32 taze blok istemcisi

İki geçmiş × dört dengeli sıra × dört kol = 224 blok yürütümü. Ek ısınma
yok; ilk kullanım ayrı, sıcak sütunu sonraki altı kullanımın ortalaması.
Tablo ms/blok, son süre sütunu bir istemcinin ağırlık kurulumuyla yedi
kullanımının toplamıdır. Grafik planı ve doğrulama tablosu önceden hazırdır.

| Yol | Ağırlık kurulumu | İlk kullanım | Sıcak ort. | Toplam | Doğrulanmış dosya baytı/istemci |
|---|---:|---:|---:|---:|---:|
| Hazır split, mevcut çekirdek | 79,43 | 4,06 | 2,49 | 98,45 | 114.257.920 |
| Hazır satır, ggml grafiği | 76,85 | 5,11 | 4,08 | 106,44 | 114.257.920 |
| İlk kullanımda al ve sakla, aynı grafik | 0,06 | 77,57 | 4,17 | 102,67 | 114.257.920 |
| Her kullanımda yeniden al, aynı grafik | 0,06 | 80,90 | 72,66 | 516,90 | 799.805.440 |

Talep/sakla ilk kullanımda gate→up→down sırasında yedi çerçeveyi kabul etti;
sonraki altı adımda sıfır ek okuma. Yeniden oku kolunda her seferinde aynı
yedi çerçeve O_DIRECT ile okunup doğrulandı. Bunlar fiziksel NAND sayacı değil.
Tüm sıcak konuk süreç okumaları paket hesabıyla aynı. Bir split sürecinin ilk
hesap çağrısında 397.312 B ek süreç okuması vardı; kaynağı bilinmiyor. Bunu
ağırlık okumasına eklemedik.

Üç ggml kabul biçiminde ara ve son vektörler bayt bayt aynı. Tam model
referansına göre en büyük mutlak çıkış farkı **8,29×10⁻⁸** (tolerans
0,002 mutlak + 0,002 göreli). Hazır ggml sıcak ortalamada split'ten %63,65
yavaş; hiçbir eşleşmede hazır veya talep/sakla yolu önceden belirlenen ≥%10
sıcak hızlanmaya ulaşmadı. Yedi kullanımın kurulum dahil toplamında talep/sakla
split'i yalnız 1/8 eşleşmede geçti. Sonuç tüm ggml veya SSD yollarına genellenemez.

## Tek başına CPU çarpımını hızlandırmak yeter mi?

Önceki dört **tam istemcinin** 28 sıcak token aralığında, 80 seri RAM çarpımının
süresini her aralığın kendi duvar saatinden çıkardık. Diğer sürelerin değişmediği
varsayımıyla:

- 125,81 − 71,32 = **54,49 ms/token** kalıyor. Birincil 14-katman kontrolünden
  %10 hızlı olma hedefi **51,28 ms/token**. Yalnız çarpımlarda maliyetin %104,49'unu
  silmek gerekirdi. 10-katman tanısal kontrolüne göre bile %94,65 gerekiyor.
- Giriş/çıkış kopyaları dahil ölçülen bileşen 84,08 ms. Bu kez teorik kalan
  41,73 ms ve birincil hedef için bileşenin %88,63'ü silinmeli. Bunlar
  koşullu hesaplar, ölçülmüş yeni hız değil.

**Sonraki deney:** tam istemcide sıcak bir tokenın GPU işlemlerini, aktivasyon
geçişlerini ve çağrılar arası beklemelerini ortak zaman çizgisinde ayır.
Ölçüm açık/kapalı eşleniği kullan; örtüşen CPU/GPU sürelerini kazanç diye
toplama. 4 GiB için yalnız çarpım çekirdeği taraması yapma. İki bütçe, iki dil
paneli, sert toplam VRAM ve [aile geçiş kapısı](CROSS_FAMILY_DECISION.md) açık.

## Yeniden doğrulama

WSL: `$r/kffngraph.j5ccCk`; önceki `$r/koffload.retZgy`. Mevcut iki
shard yeniden SHA-256 ile doğrulandı, 14.483.498.040 B; yeni indirme yok.
[Revizyon ve iki özet](../src/harpq/mistral_spec.py). Yeni bir çıktı dizini kullan:

```sh
g++ -std=c++17 -O3 -march=native -Wall -Wextra -Werror -fPIC -shared \
  -I"$b/llama/ggml/include" -I"$b/llama/ggml/src" native/benchmarks/k_ffn_graph.cpp \
  -L"$b/llama-build/bin" -lggml-cpu -lggml-base -o "$study/graph.so"
python scripts/launch_k_prompt.py "$study" "$att" "$b/llama-build/bin" --capture-block2
python scripts/launch_k_ffn_graph.py "$study" "$last" "$x/wire-weights/packet" "$lib" \
  "$HARPQ_K_ROWS_LIB" "$att/fixture.hqat" "$b/llama-build/bin"
PYTHONPATH=src:scripts python scripts/audit_k_ffn_graph.py build/kffngraph-j5ccCk \
  build/koffload-retZgy build/kanchor-Zb7skB/packs/manifest.json
```

İlk WSL başlatma denemesi CRC kütüphanesi bağımlılığı görünmediği için ölçümden
önce durdu; boş kayıt ayrı tutuldu. Nihai Mac ve WSL denetim SHA-256:
`a08a49cf5c056512e141100eb1cd1215ae09ec6e14a7eba210844b87824a8db7`.
WSL 850/850 test geçti. Mac 826 geçti, 24 açık platform atlaması; CTest
13 geçti, 20 platform atlaması. Ağırlık veya ham aktivasyon Git'te değil.
