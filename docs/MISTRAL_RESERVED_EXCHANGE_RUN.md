# G32 çalışma kaydı — erken paket ile gelecekteki hakkın takası

**4 Aralık 2026 · GPU 0 koşusu tamamlandı; korumalı takas seçicisi ön kayıtlı kalite eşiğini geçmedi.**
[Değiştirilmeyecek deney tanımı](MISTRAL_RESERVED_EXCHANGE_PROTOCOL.md) ve
[seçici](../src/harpq/reserved_exchange.py) WSL'de doğrulandı. 1.024 eski
kalibrasyon konumunda iki tablo bağımsız sıralama ile, her maskenin ve
verici kimliğinin tamamı ayrı skaler uygulamayla birebir eşleşti. Bu bir
kalite ölçümü değil. Sabit kural SHA-256:
`585cb2f0bd8b16af713828d79bd48e1ad85cd704b1b95ac8f032e6f5f27eb224`.

**Yeni panel:** eski dışlamalar sonunda kalan 94 makaleden G30'un 16 makalesi
tamamen çıkarıldı. Kalan 78 adaydan ön kayıtlı sıradaki ilk 16 belge × 64 konum
kabul edildi. Önceki panelle ortak makale ve ortak ilk-64 özeti sıfır;
eski kaynak çakışma denetimleri geçti. Yeni panelin SHA-256'sı:
`08f28c52e136c35b1d2d37de0644694de2e606792e36485dedc85a34d742c0c6`.
İndirme yok. Ağırlıklar, veri, belge kimlikleri ve aktivasyonlar Git'te değil.

**WSL işi:** `harpq-g32-czkrpx.service`, çalışma dizini deney kökü altındaki
`protected-rate.ssFVOD/paired-cost.CzkRpx`. İlk GPU kabul kontrolünde kart
0/1/2/3 sırasıyla 21.726 / 17.574 / 24.042 / 23.287 MiB kullanıyordu; mevcut
süreçlere dokunulmadı. İş her dakika bir kez bakar. En çok 1.440 denemede,
adı RTX 4090 olan, iki boşluk örneğini geçen ve eşik altında belleği olan
ilk kartın fiziksel UUID'sini seçer; her GPU aşaması aynı UUID'yi tekrar
doğrular. Kart bulunmazsa süresi dolunca çıkar. Bu kalıcı zamanlanmış görev
değil; tek deney için süreçtir.

Durumu kontrol etmek için WSL'de:

```sh
systemctl --user show harpq-g32-czkrpx.service -p ActiveState -p SubState -p MainPID -p ExecMainStatus
journalctl --user -u harpq-g32-czkrpx.service -n 12 --no-pager -o cat
```

**Nasıl okunur?** `active/running` tek başına GPU hesabı veya başarı anlamına
gelmez. `capture/capture.json` gerçek 32 katman ve kart, `buy.json` yüksek
hata görülmeden önce mühürlenen yeni maske, hibrit kontrol ve takas
defteri, `decision.json` son kalite kararıdır. G30 skorundan farklı olarak bu sonuç yeni panelde ölçüldü. Aynı girdilerde 84 çift
+ 133 tek ek paket ve 229.462.016 marjinal B/konum koşulunu değiştirme.
Kısmi arıza olursa günlüğü incele; ikinci iş veya yeni çekiliş başlatma.

[16 dosyalık kaynak ve ön kontrol listesi](evidence/mistral-reserved-exchange-preflight.sha256)
WSL'deki çalışma dizininden `sha256sum -c <liste>` ile doğrulanabilir.
Repo testi: `make check` (Mac CPU doğrulaması; NVIDIA zamanlaması değil).

## Sonuç: aynı bütçede iki kontrol

Etkin istek ve bağlı istemci gözlenmeyince, kullanıcının onayıyla `gemma4:31b` ve `qwen3.8:27b` Ollama API üzerinden bellekten çıkarıldı. Model listesi boşaldı, servis yanıt vermeye devam etti. Bekleyen **aynı iş** fiziksel RTX 4090 GPU 0'ı (`GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8`) aldı; öğretmen, seçim için düşük ürün ölçümü ve ayrı hata işçisinin makbuzları aynı UUID'yi taşıyor. 32 BF16 katman, 16 belge × 64 konum; WSL2, PyTorch 2.7.1+cu126, CUDA 12.6. İş başarılı sonlandı; bilimsel kabul kararı ise olumsuz.

| Sabit maskeye göre yerel SSE azalması | İlk 512 | Son 512 | Çift katmanlar | Tek katmanlar | Toplam |
|---|---:|---:|---:|---:|---:|
| Yeni korumalı takas | %1,91 | %1,87 | −%0,73 | %3,43 | %1,89 |
| Hibrit kontrol: çiftler sabit, tekler eski dinamik | %8,54 | %8,49 | %0,00 | %13,50 | %8,51 |

SSE toplamları: sabit **25.928,57**, yeni seçici **25.438,79**, hibrit **23.721,27**. Yeni seçicinin hatası hibritten ilk/son yarıda sırasıyla %7,25 / %7,23 **daha yüksek**. Tüm konumlarda üç kol da 84 çift + 133 tek paket ve 229.462.016 marjinal B harcadı; yeni seçicide çift/tek ailelerde toplam 1.031 / 1.168 takas oldu. Paket fiyatı toplam fiziksel SSD trafiği değildir.

Karar dizilerden bağımsız olarak yeniden hesaplandı: maskeler, takasların tekil ve ilerideki aynı aileden bir hakla finanse edilmesi, her konumun bütçesi, her iki yarının ve ailenin SSE'si doğrulandı. Yeni seçici iki yarıda da ≥%5 azalma sağlayamadı ve çiftleri kötüleştirdi. Bu adayı ilerletme. Hibritin yerel eşiği geçmesi, tam modelde dil doğruluğu, üretim hızı veya harici motor üstünlüğü değildir.

[11 sonuç dosyasının SHA-256 listesi](evidence/mistral-reserved-exchange-result.sha256) aynı çalışma dizininden denetlenebilir. Karar dosyasının SHA-256'sı: `3b238e26f39d92cc153bd6bda58f3a14dd2c593b445e82f25f57a4501d07ea7c`.
