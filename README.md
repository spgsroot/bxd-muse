# BXD Muse

**C++20 / CUDA inference for Muse Glimmer 1.5 30B on a 16 GB Blackwell GPU.** Local OpenAI-compatible API, DFlash 2, reusable RAM KV snapshots, Windows and Ubuntu packages. Independent downstream build of [BlackwellXceed-Dense 0.1.1](https://github.com/wjsghk7664/BlackwellXceed-Dense/tree/v0.1.1), not an official model release.

[Ubuntu release](https://github.com/spgsroot/bxd-muse/releases/tag/v1.0.0) · [Windows release](https://github.com/spgsroot/bxd-muse/releases/tag/windows-v1.0.0) · [English guide](docs/english.md) · [Pi Muse Lite](https://github.com/spgsroot/pi-muse-lite)

## Какую версию скачать

| Платформа | Сборка | Документация |
|---|---|---|
| Ubuntu Server 24.04 x86-64 | [TAR.GZ и SHA-256](https://github.com/spgsroot/bxd-muse/releases/tag/v1.0.0) · `main` | [Сборка, systemd, автотюнинг, SSH](START-RU.md) |
| Windows x64 | [ZIP и SHA-256](https://github.com/spgsroot/bxd-muse/releases/tag/windows-v1.0.0) · [точный тег исходников](https://github.com/spgsroot/bxd-muse/tree/windows-v1.0.0) | [Лаунчер и сборка](docs/windows.md) |

Проверено на RTX 5070 Ti 16 ГБ, Ryzen 7 9700X, 32 ГБ RAM. Бинарники собраны для `sm_120a` с CUDA 13.0.2. Нужен совместимый драйвер. В самом Git только исходники и тестовые данные: скачивайте приложенные файлы релиза, не автоматически созданный архив **Source code**, если не хотите компилировать.

Веса **не включены**. Из [репозитория Win16G](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) нужны основная модель и DFlash, а не все варианты:

```text
muse_glimmer_1_5_30b_uncensored_blackwell_win16g.gguf
muse_glimmer_1_5_30b_dflash2_vtq_t3.gguf
```

Сверьте [контрольные суммы](deploy/MODELS.sha256) и условия использования модели. Название Win16G — вариант весов, подходящий и для Linux. Держите их вне Git.

## Быстрый запуск

После распаковки Linux-релиза, из его каталога, с двумя файлами в `models/`:

```bash
sha256sum -c MANIFEST.sha256
(cd models && sha256sum -c ../deploy/MODELS.sha256)
python3 -Bu deploy/muse.py serve --engine build/bxd --models ./models --ctx 260000 --no-tuning
```

Для Windows из каталога Windows-релиза: `./Start-BXD.cmd`. В другом терминале проверьте `/health`, затем отправьте запрос:

```bash
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-uncensored","messages":[{"role":"user","content":"Сколько будет 23 + 19?"}],"temperature":0,"reasoning_effort":"low","max_tokens":128}'
```

Базовый режим — 260000 токенов на ввод и ответ вместе, KV Q8, DFlash 2, окно 16, без relax. Если памяти мало, попробуйте `224000` или `200000`. Для агента с браузером и контролем повторов используйте [Pi Muse Lite](https://github.com/spgsroot/pi-muse-lite). Для удалённой работы используйте SSH-туннель. **Не публикуйте незащищённый порт 8080 в сети.** API рассчитан на доверенную машину, не на изолированные сессии нескольких пользователей.

## Измерения на 258,6K токенов

Сборка Ubuntu, запуск через **WSL2** на реальной видеокарте. Не прогноз для нативного Linux. Первое чтение и скорость генерации измерялись отдельно.

| Профиль | KV по плану | Первое чтение | Медиана генерации, 3 задачи |
|---|---:|---:|---:|
| Q8, batch 512 | 1753 МиБ | 228,02 с | 43,76 ток/с |
| Q8, batch 1024 | 1763 МиБ | 196,16 с | 42,18 ток/с |
| Q4 вдали, Q8 на последних 8192 | 1014 МиБ | 236,42 с | 25,96 ток/с |

**Возврат к длинному чату из RAM занял 3,07 с** до полного короткого ответа, повторно использовано 258 570 токенов. Это не время холодного старта. Q4 экономит память, но здесь снижает скорость и может изменить ответ, поэтому выключен по умолчанию. Батч 1024 ускорял первое чтение, но не всегда генерацию. В 12 контрольных задачах стандартный режим сохранил публичные ответы Linux-эталона.

[Все результаты и ограничения](RESULTS-RU.md) · [Исходные измерения, A/B на Windows и воспроизведение](benchmarks/README.md)

## Что изменено относительно upstream

- **Декодирование:** специализированное Q8 GQA, точный индекс N-грамм для трёх этапов DFlash, повторное использование буфера черновика.
- **Память:** снимки основной модели и DFlash в RAM, временное размещение копий FFN в ещё свободных строках глобального KV. В Linux-версии добавлены инкрементальная запись снимков и кеш совпавшей части токенизированного префикса.
- **Профилирование:** отдельные счётчики токенизации, поиска, принятия черновиков и попаданий KV. `python3 deploy/muse.py monitor --interval 3` для работающего Linux-сервера.
- **Эксперименты:** размер батча, упреждающая загрузка FlashAttention, адаптивное окно проверки, CUDA Graph с DMA, гибридный KV. Доступность опции не означает выигрыш на каждом GPU.

## Сборка и происхождение

Из исходников на Ubuntu: установите CMake 3.24+, Ninja, GCC 13, Python 3 и CUDA Toolkit с `nvcc` для SM120a, затем `./build-linux.sh`. На свободной GPU `GPU_TEST=1 ./build-linux.sh` запускает дополнительные тесты. Для Windows используйте соответствующий тег и `build-windows.cmd`. Сборки релиза не подписаны: сверяйте SHA-256 и при необходимости собирайте из исходников.

[Исходная ревизия](https://github.com/wjsghk7664/BlackwellXceed-Dense/commit/d4b968cfe79579dccb01cc4e939cc65b18d88a4d) · [Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [Сторонние компоненты](THIRD_PARTY.md). Права на веса, CUDA и драйверы регулируются отдельно.
