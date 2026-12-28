# BXD Muse quick start

Independent downstream of [BlackwellXceed-Dense v0.1.1](https://github.com/wjsghk7664/BlackwellXceed-Dense/tree/v0.1.1). Target: NVIDIA SM120a, 16 GB VRAM, x86-64. The prebuilt binaries require a CUDA 13 compatible driver. Models are **not included**. Obtain the two exact [GGUF files](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) listed in [MODELS.sha256](../deploy/MODELS.sha256) and review their terms.

## Linux 300K from source

Build `main` and follow the [300K setup and benchmark instructions](linux-300k.md). The `reserve` profile targets a dedicated 16 GB RTX 5070 Ti and uses up to 12 GiB of system RAM for KV snapshots. The 300K window includes the prompt, history and completion. The published decode measurements used short prompts. Neither prebuilt release below includes the new sampling and JSON Schema optimizations.

## Ubuntu 24.04 release

Download the [Linux release](https://github.com/spgsroot/bxd-muse/releases/tag/v1.0.0) and its checksum. From the extracted `muse-linux` directory with both files in `models/`:

```sh
sha256sum -c MANIFEST.sha256
(cd models && sha256sum -c ../deploy/MODELS.sha256)
./build/bxd-host-tests
./build/bxd-muse-gpu-tests
python3 -Bu deploy/muse.py serve --engine build/bxd --models ./models --ctx 260000 --no-tuning
```

To build from source instead, run `./build-linux.sh` with CMake, GCC 13, Ninja and CUDA Toolkit 12.8+ (tested with 13.0.2). For systemd, run `sudo ./install.sh`, put the weights in `/srv/bxd/models` readable by `bxd-muse`, review `/etc/bxd-muse.conf`, and run `sudo systemctl enable --now bxd-muse`. The installer does not change the NVIDIA driver or start the service. First-run `quick` calibration can take minutes. Use `MUSE_TUNE=off` to skip calibration; delete or move a saved tuning file to discard it. [Full Russian guide](../START-RU.md).

## Windows

Use the [Windows release](https://github.com/spgsroot/bxd-muse/releases/tag/windows-v1.1.0). Extract the ZIP, put the GGUFs under `models/` and run `Start-BXD.cmd`. For a smaller window, run `Start-BXD.cmd 200000`. For the exact Windows release source, check out `windows-v1.1.0`. The Windows 260K launcher enables incremental KV, prompt checkpoints and opportunistic FFN replicas. RAM KV is capped at 16 GiB on demand, not preallocated. `Inference-Mode.ps1` only previews potential application closures unless you pass `-Apply`.

## Terminal dashboard

Run `python3 -B benchmarks/dashboard.py` in the repository or extract the [standalone ZIP](https://github.com/spgsroot/bxd-muse/releases/download/windows-v1.1.0/BXD-Muse-Dashboard.zip). Windows users can open `Dashboard.cmd`. Python 3.11+, no packages, no GPU or server required. Labels are in Russian. Press 1–9 or 0 to switch pages, M for metric, B for baseline, T for target, D for percentage changes, L for optional local health, Q to quit. Use `--plain`, `--all`, `--json` or `--check` for non-interactive use. The main Windows series compares the upstream binary, GQA/RAM KV, FFN/graphs, 1.0 and 1.1 on the same 260K synthetic workloads. Median decode at 258.6K: 17.93 → 53.11 tokens/s. First read: 228.74 → 194.25 seconds. Only 10/24 warm answers matched verbatim despite both profiles passing all 24 content checks. Different output lengths and device layouts matter.

## Client and privacy

Check `http://127.0.0.1:8080/health` before connecting an OpenAI-compatible chat-completions client to `http://127.0.0.1:8080/v1`, model `muse-glimmer-uncensored`. For a remote server: `ssh -N -L 127.0.0.1:8080:127.0.0.1:8080 user@server`. The loopback service is for one trusted user, not a public multi-tenant API. RAM KV snapshots retain token data across requests until eviction or exit. [Pi Muse Lite](https://github.com/spgsroot/pi-muse-lite) supplies the Windows agent, not the model.

## Evidence

The default Linux build matched the reference on all 12 comparable synthetic answers. Under WSL2 an RTX 5070 Ti processed 258,588 prompt tokens in 228.02 s at batch 512 and 196.16 s at batch 1024. The latter was not universally faster. A RAM-cache return took 3.07 s including a short completion. Hybrid Q4 saved 739 MiB in the plan but reduced median generation speed to 25.96 versus 43.76 tokens/s. It is not enabled by default. These are **not native Ubuntu Server benchmarks**. Run `python3 benchmarks/report.py` for the data, `python3 deploy/bench.py my-test.jsonl` for the live tests.
