# Mistral-7B: soğuk başlangıcın bedeli 48 tokenda geri kazanılıyor mu?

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
