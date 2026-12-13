# Qwen4 on a 12 GB RTX 4080 Laptop GPU

This directory keeps the Windows launch configuration, checks and previous measurements together. It does not change the upstream engine defaults. The release used for measurements runs CUDA 13, engine 0.1.77 (84b1e8307f54) and Control 0.1.78 (d0974216df54).

## Run the tuned setup

Use PowerShell in this directory. This is an overlay for an existing local deployment. By default it reads the sibling Qwen4_35B_A3B directory. Set Q4_HOME to choose a different root with the same layout. The deployment supplies runtime/control, runtime/components, models/ud-q4_k_m (shards, trunk, expert pack, tokenizer, profile, MTP, mmproj), and downloads/vision-smoke.png. Model weights and binaries are external. Generated configs, benchmark outputs and logs stay in the ignored work directory.

To store weights separately, put the absolute path of the directory containing the GGUF files, pack and MTP data in data/ud-q4_k_m/model-dir.txt under the deployment root. Q4_MODEL_DIR overrides this file. Without either setting, the launcher uses models/ud-q4_k_m under the deployment root. The runtime and downloads stay under the deployment root.

~~~powershell
.\start.cmd --prepare
.\start.cmd
~~~

Only start one instance. In another console, run the following commands from this same directory. The API listens on loopback port 8084. The stop command matches this launcher's absolute path and leaves the original installation alone.

~~~powershell
.\run.cmd verify.py
.\stop.cmd
~~~

The default is the release engine and Control, even when you edit the source tree. For engine A/B testing, change only Q4_ENGINE to the absolute path of your new executable. Keep compatible DLLs next to the executable. Q4_CONTROL optionally points to a compatible terminal source directory. Q4_VISION overrides the vision binary. In a fresh shell the defaults apply again.

~~~powershell
.\run.cmd bench.py --smoke
.\run.cmd bench.py --tuned
# Set Q4_ENGINE to an existing test build before the next two commands.
.\start.cmd --prepare
.\run.cmd bench.py --tuned
~~~

Run benchmarks with the service stopped. They launch an isolated server on 18084. Use --compare for the historical untuned versus tuned settings with the same engine, or --tuned on each engine to compare source changes. The short smoke run is for integration only. Compare prompt and decode rates separately in work/logs/tuning. For performance claims run multiple alternating trials, track RAM, thermals and clock rates, and check output quality.

## Reproduce the capacity checks

With the server running, select any of these tests. The full sequence can take tens of minutes.

~~~powershell
.\run.cmd capacity.py recall output full decode
~~~

The context is 524,288 tokens including the prompt and generated output. The server reserves 8 positions. A 131,072-token output budget leaves 393,208 input tokens, including templates and history. The launcher disables automatic budget reduction. Reduce max_tokens explicitly when the input is longer. The output test encourages alternating letters and measures capacity only. The decode test generates a normal 512-token report. A successful synthetic retrieval does not establish general long-context quality.

## Model preparation

The installed model already has the required files. If rebuilding on a compatible deployment, run **run.cmd pack_mtp.py** only when the sidecar is absent. It reads layer 40 of the SC117 UD-Q4_K_M first shard, keeps native Q5_K expert blocks and refuses to overwrite an existing sidecar. **run.cmd fetch_ple.py** uses the deployment's downloads/sc117-ud-gguf.json, fetches the 21.76 GB Q8_0 second shard if missing and verifies its SHA-256. It uses the environment's HTTPS proxy when configured. Neither command is part of normal startup.

## Historical reference

The SC117 UD-Q4_K_M runs with Q8_0 PLE in direct mode, int8 KV and 32,768 KV cells resident on the GPU. The native MTP window is 4 with a threshold of 0.5. The calibrated expert profile, asynchronous swaps, automatic prefill chunk, 1,024 MiB VRAM reserve and three live prompt checkpoints are in launch.py. Idle conversation parking is disabled. Paged experts, available RAM and thermal throttling can change the timing.

These are individual release runs on an i9-13980HX, RTX 4080 Laptop 12 GB and 32 GB DDR5. Both configurations use a 512K context and identical prompts with no reused tokens. Rates are tokens per second. See [all trials](reference/benchmarks.json) for the other configurations and the short-prompt prefill trade-off.

| Trials | Input tokens | Baseline prefill | Tuned prefill | Baseline decode | Tuned decode |
|---|---:|---:|---:|---:|---:|
| ref32 / fast32b | 32,834 | 1871.2 | 2276.8 | 40.5 | 50.2 |
| ref96 / best96 | 98,985 | 2186.7 | 2567.5 | 40.9 | 42.3 |
| ref96 / best96, Chinese | 43 | 123.1 | 98.1 | 55.8 | 71.9 |
| ref96 / best96, code | 39 | 113.9 | 84.4 | 45.8 | 61.2 |

[Acceptance](reference/acceptance.json) · [384K retrieval](reference/recall384.json) · [128K controlled output](reference/emit128.json) · [512K retrieval](reference/recall512.json) · [Near-limit decode](reference/decode512.json)
