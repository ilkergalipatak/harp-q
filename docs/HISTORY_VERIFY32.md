# Aynı SSD okumasından birden fazla doğrulanmış token

Modelin tamamını GPU'ya yüklemeden bir cevabı daha az disk okumasıyla bitirebilir
miyiz? Burada ikinci bir model yok. İstemin ve **o ana kadar yayımlanan** metnin
son 2–4 tokenı daha önce de geçtiyse, önceki eşleşmeden sonraki en çok üç token
taslak olarak alınır. GPU asıl Mistral-7B hedefiyle son gerçek tokenı ve bu
taslağı nedensel sırada, aynı ağırlık paketini kullanarak değerlendirir. İlk
uyuşmazlıkta hedefin kararı yayımlanır; taslağın geriye kalanı yayımlanmaz.
Eşleşme yoksa olağan tek-token hesaplaması yapılır. Yöntem **kuantizeri veya
model kalitesini düzeltmez**; sabit kuantize hedefin kararlarını korumayı amaçlar.

KV önbelleği GPU'da kalır. Bir gruptan önce etkin KV uzunluğu L ise ve k token
yayımlanacaksa, deneme önbelleği yayımdan önce L+k konumuna kısaltılır. Son
yayımlanan token bir sonraki ileri geçişin girdisidir. Erken EOS'tan sonra
bonus token yoktur. Bu bir mantıksal kesmedir: kesilmiş bir GPU görünümü, eski
tahsisinin son baytlarını hemen serbest bırakmak zorunda değildir. GPU tahsis
zirvesi, etkin KV ve disk/PCIe ağırlık trafiği bu yüzden ayrı ölçülür.

## Sabit mekanizma testi

[Ölçüm öncesi kapı](GGUF_RESPONSE32.md#aynı-iki-mistral-isteğinde-harp-q-ve-llamacpp).
Mevcut iki WikiText-2 geçmişi, satır 7 ve 31. Her istem için seri A, aday A,
aday B, seri B. Yardımcılı talep doğrulaması her iki yolda aynı; her koşu soğuk,
ısınmasız, ayrı süreç ve model istemcisi. 16 girdi (8+8), tek istek,
EOS/en çok 32 çıktı. Ubuntu 24.04.4, Ryzen 9 7950X, RTX 4090, sürücü
580.178.04, CUDA toolkit 12.0.140, Torch 2.7.1+cu126, Samsung 980 PRO/ext4.
2 GiB sistem belleği ve sıfır swap, 2.560 MiB GPU istemci sınırı, RAM ve GPU
ağırlık önbelleğinin her biri 256 MiB, 1 MiB sabitlenmiş aktarım alanı.
4 GiB hizalı ağırlık okuma bütçesi W4 ve W6 arasından her geçişte seçim yapar.
Deneyin geçerli olması için her seçim W4 olmalı ve hiç hassasiyet düşüşü olmamalı.

Başarı ölçütü: her çıktının ve tüm 32.000 skorun seri W4 ve bağımsız paketli
yoğun referansla uyumu (tüm konumların argmax'ı aynı; atol=rtol=0,002).
Manifestten türetilen ağırlık baytları her geçişte doğrulanır. Row 31'de her iki
eşlemede de başlangıçtan son tokena kadar en az %5 azalma; row 7'de en fazla %5
gerileme. Grup halinde çıkan tokenların arasındaki çok kısa yayım aralığı
tek-token hesaplama gecikmesi olarak yorumlanmaz. Hizalı uygulama okumaları
ve sürecin Linux blok-okuma baytları, SSD denetleyicisinin NAND trafiği değildir.

## Önceden sabitlenen genişlik kontrolü

Mekanizma örneklerindeki tasarruf miktarına bakarak yeni istem **seçme**.
Aynı sabit 64 satırlık dosyadan 3, 11, 19, 27, 35, 43, 51, 59. Her satırın ilk
16 ID'sinden aynı W4 Mistral, EOS/32'ye kadar kendi greedy devamını üretir;
korpusun devamı verilmez. Sekiz bağımsız isteğin KV'leri ayrıdır; bu taramada
ağırlıklar sekiz istek arasında paylaşılır. Bu, sekiz ayrı gecikme testi değildir.
Her gerçekleşen geçmiş üzerinde aynı öneri kuralını çevrimdışı yeniden oynat.
İlk EOS dahil tüm sonuçlar kalır. Sekiz istemin en az dördü üç veya daha fazla
geçiş kazanıyorsa **ve** toplam seri decode geçişlerinin en az %10'u kalkıyorsa,
geniş bir seri/aday gecikme deneyine geçmek için ön sinyal var. Aksi halde
seçilmiş tekrarlı metinde mekanizma göstermekle sınırlı kal; genel hız iddiası yapma.

## Yeniden çalıştırma

```bash
B=/home/ilkergalipatak/harpq-budget.Q3WGPJ
I=/home/ilkergalipatak/harpq-upper-test.IIZMMv/inputs/ids.npy
L=/home/ilkergalipatak/harpq-authclock.wDE0M9/helper/native/cuda/libharpq_torch_projection.so
P=/home/ilkergalipatak/harpq-response32.1FJege/proof
export PYTHON=/home/ilkergalipatak/harpq-model-pilot.XXprIs/venv/bin/python
export PYTHONPATH=src:scripts HF_HUB_OFFLINE=1
# Yeni zamanlama için: aynı doğrulanmış girdilere sahip boş, özel bir fixture kullan.
"$PYTHON" scripts/history_verify32.py --root "$B" --ids "$I" --library "$L"
# Var olan sekiz koşu için bağımsız, GPU gerektirmeyen rapor; çıktı önceden bulunmamalı.
"$PYTHON" scripts/audit_history_verify32.py --root "$B" --ids "$I" --proof "$P" --out YENI_SONUC.json
# Aynı denetime ek olarak gerçek GPU KV geri alma testi, normal CLI ve sekiz istem:
bash scripts/finish_history_verify32.sh "$B" "$I" "$L" "$P" YENI_KANIT_DIZINI
```

Normal kullanıcı yolu `scripts/generate_packed.py --history-verify` ile açıkça
seçilir; varsayılan yol seridir. Bu ilk sürümde yalnız `--model mistral-repaired
--prefix 2`, tek istek akışı; bir taslak grubunda artık paket eksilirse grup
iptal edilir, o gerçek token yeniden hesaplanır ve istek seri tamamlanır. Etkin
KV hiçbir durumda SSD'ye sayfalanmaz.
