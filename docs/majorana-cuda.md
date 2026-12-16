# Majorana-1 on CUDA

Build for your GPU's native architecture so the backend can select the packed
kernels. Use `86-real` for RTX 30 cards, `89-real` for RTX 40 cards, L4 or L40,
`80-real` for A100, `90-real` for H100 or H200, and `100-real` for B200. RTX 30
and RTX 40 cards run the same kernels as A100. A default CUDA build already
includes `86-real` and `89-real`. This example targets B200 with CUDA 12.8.

```sh
cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=100-real
cmake --build build --config Release --target llama-cli llama-bench -j
./build/bin/llama-cli -hf SyzygyResearch/Majorana-1-GGUF -ngl 99 -fa on
```

The backend selects the kernels automatically. For a build that targets all
four GPUs, see the [CUDA build instructions](build.md#cuda).

## Single-sequence generation

These results compare [Majorana-1](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF/tree/7da69d7a02d071572d62d180af196205fa15861b)
with [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c)
converted with `--outtype auto`. Each row used one GPU, full offload, Flash
Attention and CUDA 12.8. No run used a draft model or a decoded weight cache.

| GPU | Stock Inkling-2-Mini (tokens/s) | Stock Majorana-1 (tokens/s) | Tuned Majorana-1 (tokens/s) | Tuned vs. Inkling |
| --- | ---: | ---: | ---: | ---: |
| H100 | 148.28 | 160.71 | 229.72 | 1.55× |
| H200 | 152.02 | 163.21 | 234.36 | 1.54× |
| B200 | 136.36 | 156.91 | 241.92 | 1.77× |

Both stock columns use [1973ce5](https://github.com/SyzygyResearch/llama.cpp-mach/commit/1973ce52845b01bedf0d21e7c077dba7580daeba).
The tuned column uses [5194611](https://github.com/SyzygyResearch/llama.cpp-mach/commit/519461149d9eaf6819a836395b04e2e5c435fb57).
Each rate averages twelve 128-token generation runs, six in the order shown
and six in reverse. Ratios use unrounded means. These are generation rates
after loading. Prompt processing and sampling are excluded.

The CUDA model buffer measured 5,432.93 MiB for both Majorana builds and
20,967.28 MiB for Inkling. Across the replay and greedy tests on each GPU,
the two Majorana builds matched on 256,474,356 finite FP32 logits, including
512 greedy token choices. The comparison between checkpoints measures speed
only.

## Run the benchmark

Use the corresponding binary and local GGUF for each column. Check the
startup log for full GPU offload and the CUDA model buffer size.

```sh
GGML_CUDA_TRELLIS_CACHE=0 ./build/bin/llama-bench -m Majorana-1.gguf \
    -ngl 99 -fa 1 -p 512 -n 128 -t 4 -r 6 -o jsonl -v
```

Use the row with `n_gen` equal to 128. Compute each repetition's rate as
`128e9 / samples_ns[i]`, then average the rates across both orders.
