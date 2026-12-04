# G32 çalışma kaydı — erken paket ile gelecekteki hakkın takası

**4 Aralık 2026 · Hazırlık geçti; yeni belgelerde kalite skoru henüz yok.**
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
defteri, `decision.json` son kalite kararıdır. Son dosya oluşmadan bu yöntemin
avantajı bilinmiyor. Daha önceki G30 skorunu kullanma. Aynı girdilerde 84 çift
+ 133 tek ek paket ve 229.462.016 marjinal B/konum koşulunu değiştirme.
Kısmi arıza olursa günlüğü incele; ikinci iş veya yeni çekiliş başlatma.

[16 dosyalık kaynak ve ön kontrol listesi](evidence/mistral-reserved-exchange-preflight.sha256)
WSL'deki çalışma dizininden `sha256sum -c <liste>` ile doğrulanabilir.
Repo testi: `make check` (Mac CPU doğrulaması; NVIDIA zamanlaması değil).
