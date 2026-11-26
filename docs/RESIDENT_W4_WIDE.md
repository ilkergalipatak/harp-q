# Yerleşik W4: dört aktivasyonu tek seferde okuyan CUDA adayı

**Ön kayıt.** Bu deney [gerçek statik W4 ölçümündeki](RESIDENT_W4.md)
%85 hedefine yöneliktir. SSD'den gelen tek aşamalı paket çekirdeğiyle
karıştırılmamalı: bu kez iki sıkıştırılmış aşama GPU'da zaten hazırdır.
Tam modeli GPU'ya yüklemek bir seçenek veya önkoşul değildir.

Yalnız üç tam Mistral şekli, batch=1, 128×128 tile, grup 128, prefix=2
ve 16 bayta hizalanmış FP32 girdi. Thread başına bir bayttaki dört
int2 kodu (her iki aşamadan) ve dört FP32 aktivasyon. Dört bağımsız
akümülatör, genel çekirdeğin 256 mantıksal thread'inin FMA sırasını korur.
Fiziksel olarak satır başına 64 thread; blok başına dört satır.
Hizalanmayan görünüm, diğer prefix, geometri ve çok tokenlı yollar
genel çekirdekte kalır. Format, hassasiyet, önbellek ve JIT politikası değişmez.

Daha önce dondurulan üç şekil, veri SHA'ları, ggml b6000 Q4_0 ve Q4_1,
altı dengeli sıra, sıcak ve L2'yi aşan dönüşümlü bankalar **aynı**.
Her bankada tüm satırlar bağımsız tamsayı referansına tam eşit olmalı.
Ayrı bir CUDA testi kesirli aktivasyonlar, bağımsız FP16 ölçekleri ve
opsiyonel bias ile hizalı ve hizasız girdileri üç şeklin **her satırında
bit düzeyinde** karşılaştırır. İzde her HARP aralığında beklenen geometride
tam 256 yeni kernel çağrısı ve sıfır kopya şart. Statik kollarda aktivasyon
hazırlığı ayrıca ölçülür. Her şekil × çalışma biçimi için, iki statik
çarpmadan hızlı olanının cihaz süresi / HARP süresi altı sıranın
her birinde ≥0,85 ve saat kontrolleri geçmeden o hücre başarılı değildir.
Tüm metrikler raporlanır; eski genel ölçüm tarihsel bağlamdır, taze eş değil.

Deney anahtarı varsayılan olarak kapalıdır. Ölçülen çekirdek hakkında
uçtan uca token hızı, dil kalitesi veya GGUF'a genel üstünlük iddiası yapılmaz.

Ön kayıt ve negatif iz testi: `5a71300`. Yeni, boş bir hedef yoluyla Ubuntu'da:

```sh
bash scripts/run_resident_w4.sh /home/ilkergalipatak/harpq-scaling.jt8xOD "$PY" "$NEW_STUDY" --wide
PYTHONPATH=src:scripts "$PY" scripts/audit_resident_w4.py "$NEW_STUDY" "$NEW_AUDIT" --wide
```

İlk komut testleri açık Release/SM89 ile derler. Herhangi bir CUDA testinin
atlanması yürütmeyi durdurur; bir iz dosyasının dışa aktarılması başarısız
olursa ölçümün üstüne yazılmaz. Ana model paneli ve yoğun referans
çalışırken bu komutu çalıştırma.
