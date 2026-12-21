# BXD Muse · Windows build

Local C++20/CUDA inference for Muse Glimmer 1.5 30B on a 16 GB Blackwell GPU. This tag contains the Windows source snapshot and its benchmark data. [Latest source](https://github.com/spgsroot/bxd-muse) · [Windows setup](docs/windows.md) · [Pi Muse Lite client](https://github.com/spgsroot/pi-muse-lite).

Неофициальная сборка [BlackwellXceed-Dense v0.1.1](https://github.com/wjsghk7664/BlackwellXceed-Dense/tree/v0.1.1). Локальный API для одной модели, Q8 KV, DFlash 2 и режим `--no-relax`. По умолчанию слушает только `127.0.0.1:8080`. Веса загружаются отдельно.

## С чего начать

1. Скачайте Windows ZIP и сверяйте SHA-256 в [релизе](https://github.com/spgsroot/bxd-muse/releases/tag/windows-v1.0.0).
2. Положите два GGUF из [карточки весов](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) в `models/`. Точные имена и хеши — в [MODELS.sha256](deploy/MODELS.sha256).
3. Запустите `Start-BXD.cmd`, дождитесь [health](http://127.0.0.1:8080/health) и откройте новый чат в клиенте.

## Измерения

На RTX 5070 Ti в одном процессе, 30 пар синтетических запросов с одинаковым объёмом повторно используемого KV. Хеши всех 30 пар ответов совпали. В окне 258,6K медиана генерации выросла **40,92 → 46,16 ток/с** с включённым индексом N-грамм и кешем BPE. Это не скорость первого чтения 258K. См. [методику, ограничения и команды](benchmarks/README.md).

## Изменения

- Специализированное Q8-внимание для Muse, хранение части весов в пока свободных строках глобального KV.
- Снимки префиксов основной модели и DFlash в оперативной памяти для возврата к длинным чатам.
- Точный поиск последовательностей по индексу триграмм, кеш повторных BPE-фрагментов в пределах одного запроса.
- Компактные схемы инструментов Pi при `bxd_pi_compact: true`.

Код основан на Apache-2.0; см. [LICENSE](LICENSE), [NOTICE](NOTICE) и [сторонние компоненты](THIRD_PARTY.md). Права на веса и CUDA регулируются отдельно.
