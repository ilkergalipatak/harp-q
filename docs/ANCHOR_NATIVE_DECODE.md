# HQRA0001: tam Mistral native decode sınaması

Ön kayıt: [kaliteyi geçen](ANCHOR_BLOCK_SIGNAL.md) 224 B tablo ve aynı
manifest değiştirilmez. Aktif KV cihazda, batch 1. İlk adım eşlik; hız
ve toplam bellek karşılaştırması ayrı, [değişmeyen kapı](CROSS_FAMILY_DECISION.md).

- Yalnız gereken ayrı aşama dosyaları, WSL ext4 üzerinde gerçek O_DIRECT;
  eksik isteğe bağlı aşamada son mevcut **ardışık** önek, bozuk veride hata.
  Tam model doğrulamasında herhangi bir eksik aşama ölçümü geçersiz kılar.
  GPU'ya başlık/dolgu veya yoğun ağırlık değil yalnız sıkıştırılmış gövde gider.
- CUDA'da gruplu FP16 ölçeği ve 2-bit kodları çözerken FP32 dot product.
  Sentetik iki stripe, çoklu 128'lik sütun grubu, her dört önek ve hem
  tek-token hem çoklu-token girdi; NumPy yoğun referansla
  `atol=2e-4, rtol=1e-4`.
- Sabit Mistral promptu `[1,415,7212,349]`. Canlı native KV ile en çok
  dört greedy token (EOS'ta dur). Bağımsız referans, her adımda aynı tam
  geçmişi sıfır KV ile baştan hesaplarken önceki doğrulanmış PyTorch HQRA
  çözücüsünü kullanır. Her konumda 32.000 logit için `atol=rtol=0.002`,
  aynı argmax; 32 blokta KV cihazı ve uzunluğu, 224 projeksiyon sırası ve
  seçilmiş doğrudan okuma/H2D baytları doğrulanır.
- Bu ilk uygulamada GPU/ağırlık RAM önbelleği, hesap-I/O örtüşmesi veya
  p95 testi yok. İşletim sistemi sayacıyla görülen dosya blok okuması dahi
  fiziksel NAND ölçümü değildir. WSL'de toplam VRAM tavanı tanıksızsa
  sistem karşılaştırması yapılamaz.
