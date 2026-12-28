# BXD Muse · Linux 300K · RTX 5070 Ti 16 GB

Local C++20/CUDA inference for Muse Glimmer 1.5 30B Uncensored on Blackwell. This branch ports dynamic FFN residency from the Windows 1.1 snapshot to Linux and optimizes top-p sampling and JSON Schema verification. [Linux build and benchmarks](docs/linux-300k.md) · [Main branch](https://github.com/spgsroot/bxd-muse/tree/main) · [Windows 1.1](https://github.com/spgsroot/bxd-muse/tree/windows) · [Pi Muse Lite client](https://github.com/spgsroot/pi-muse-lite).

Неофициальная сборка [BlackwellXceed-Dense v0.1.1](https://github.com/wjsghk7664/BlackwellXceed-Dense/tree/v0.1.1). Локальный API для одной модели, Q8 KV, DFlash 2 и режим `--no-relax`. По умолчанию слушает только `127.0.0.1:8080`. Веса загружаются отдельно.

## Linux: контекст 300 000 токенов

[Сборка, запуск и воспроизведение замеров](docs/linux-300k.md) · [Профиль reserve](deploy/reserve.conf) · [Данные A/B](benchmarks/decode-results.json)

На RTX 5070 Ti 16 ГБ после оптимизации декодирования медиана на русском тексте выросла с 43,33 до 76,84 ток/с, на переводе в JSON с сэмплированием — с 48,65 до 82,17 ток/с. Это короткие синтетические запросы, не скорость на заполненном окне 300K. Измерения Windows ниже относятся к ранее выпущенным сборкам без этих изменений.

## Windows: готовый релиз 1.1

1. Скачайте Windows ZIP и сверьте SHA-256 в [релизе](https://github.com/spgsroot/bxd-muse/releases/tag/windows-v1.1.0).
2. Положите два GGUF из [карточки весов](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) в `models/`. Точные имена и хеши — в [MODELS.sha256](deploy/MODELS.sha256).
3. Запустите `Start-BXD.cmd`, дождитесь [health](http://127.0.0.1:8080/health) и откройте новый чат в клиенте.

## Терминальный дашборд

[Скачать только дашборд](https://github.com/spgsroot/bxd-muse/releases/download/windows-v1.1.0/BXD-Muse-Dashboard.zip) · [Инструкция](docs/dashboard.md)

Запуск: [Dashboard.cmd](Dashboard.cmd) или `python -B benchmarks/dashboard.py`. Нужен только Python 3.11+, без CUDA, весов и установки зависимостей. Данные уже в архиве. `1–0` — разделы, `M` — метрика, `B` — база, `T` — цель, `D` — проценты, `?` — помощь. [Команды, примеры и воспроизведение](docs/dashboard.md).

Медиана генерации на RTX 5070 Ti 16 ГБ, ток/с. Окно 260 000, одинаковые синтетические запросы, Q8, DFlash 2 × 16, без relax. «BXD» — оригинальный бинарник 0.1.1 с этими же весами и окном. «1.0» — предыдущая сборка после перезапуска на освобождённой карте.

| Ввод | BXD 0.1.1 | GQA + RAM KV | + FFN и CUDA Graph | Muse 1.0 | Muse 1.1 |
|---|---:|---:|---:|---:|---:|
| 178 | 221,81 | 243,90 | 352,60 | 352,98 | 371,80 |
| 8,6K | 119,95 | 139,72 | 167,92 | 170,38 | 184,91 |
| 30,7K | 74,46 | 99,12 | 119,55 | 124,96 | 131,77 |
| 118,6K | 34,25 | 67,07 | 70,42 | 77,20 | 87,42 |
| 258,6K | 17,93 | 40,46 | 40,89 | 46,62 | 53,11 |

Первое чтение 258 602 токенов: 228,74 с у BXD против 194,25 с у 1.1. На 24 прогретых запроса ушло 154,01 и 63,93 с. Все прошли функциональную проверку, но только 10/24 ответов совпали дословно. Разные длины ответов, раскладки FFN и батчи влияют на время. [Методика и ограничения](benchmarks/README.md).

Переносимый [Pi Muse Lite](https://github.com/spgsroot/pi-muse-lite/tree/main/benchmarks): на опубликованном профиле с 1.0 и 1.1 пройдено 13/13 файловых задач, по 38 вызовов инструментов. Время с запуском CLI — 45,234 → 38,640 с за серию. По одному прогону, не TTFT.

## Изменения

- Специализированное Q8-внимание, очередь DMA на две передачи, распределение FFN по свободным строкам KV и временные копии весов при освобождении VRAM.
- Инкрементальные снимки KV основной модели и состояния DFlash в RAM, кеш токенизированного префикса, выбор батча при запуске. [Настройка, безопасная очистка приложений и откат](docs/windows.md).
- Точный поиск последовательностей по индексу триграмм, кеш повторных BPE-фрагментов в пределах одного запроса.
- Компактные схемы инструментов Pi при `bxd_pi_compact: true`.

Код основан на Apache-2.0; см. [LICENSE](LICENSE), [NOTICE](NOTICE) и [сторонние компоненты](THIRD_PARTY.md). Права на веса и CUDA регулируются отдельно.
