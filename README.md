# llama.cpp-mach1

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) that runs **Mach-1**, **Mach-2** and **Majorana-1** models.
Get the model from [SyzygyResearch/Mach-1-Additive-35B-GGUF](https://huggingface.co/SyzygyResearch/Mach-1-Additive-35B-GGUF), or see [Mach-2-Additive-Medium](#mach-2-additive-medium) and [Majorana-1](#majorana-1).

## Quick start

Download a build from [Releases](https://github.com/SyzygyResearch/llama.cpp-mach1/releases) — pick the archive for your hardware (**NVIDIA → cuda, AMD/Intel → vulkan**), unpack it, and run from inside:

```sh
./llama-cli -hf SyzygyResearch/Mach-1-Additive-35B-GGUF
```

The archive carries the binaries and their libraries, and the model downloads on first run.

## Build from source

Pick the backend for your hardware:

```sh
git clone https://github.com/SyzygyResearch/llama.cpp-mach1
cd llama.cpp-mach1

# NVIDIA (requires the CUDA toolkit)
cmake -B build -DGGML_CUDA=ON
# AMD / Intel / Apple Silicon (requires the Vulkan SDK, incl. glslc)
cmake -B build -DGGML_VULKAN=ON

cmake --build build --config Release -j
```

## Run

```sh
# straight from Hugging Face
./build/bin/llama-cli -hf SyzygyResearch/Mach-1-Additive-35B-GGUF

# interactive chat with a local file
./build/bin/llama-cli -m Mach-1-Additive-35B.mach1.gguf

# single-turn / scripted use
./build/bin/llama-cli -m Mach-1-Additive-35B.mach1.gguf -st -p "your prompt"

# OpenAI-compatible server
./build/bin/llama-server -m Mach-1-Additive-35B.mach1.gguf
```

GPU offload is automatic in GPU builds (no `-ngl` flag needed).

### Windows x64 CPUs without AVX2

Keep the `ggml-cpu-*.dll` files next to `llama-server.exe` and `llama-cli.exe`.
The Windows builds select a compatible CPU backend at startup. If an older
archive fails to start on a CPU without AVX2, use a build that includes
`ggml-cpu-x64.dll`, or build from an x64 Native Tools Command Prompt with
the backend flag for your GPU.

```bat
cmake -B build -DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON
cmake --build build --config Release -j
```

## Vision

The multimodal variant pairs the same language GGUF with a projector file — get both from [SyzygyResearch/Mach-1-Additive-35B-Multimodal-GGUF](https://huggingface.co/SyzygyResearch/Mach-1-Additive-35B-Multimodal-GGUF):

```sh
./build/bin/llama-mtmd-cli \
  -m Mach-1-Additive-35B.mach1.gguf \
  --mmproj mmproj-Mach-1-Additive-35B-f16.gguf \
  --image photo.jpg -p "Describe this image."
```

`llama-server` takes the same `--mmproj` flag and accepts images through the OpenAI-compatible `image_url` content part.

## Mach-2-Additive-Medium

[SyzygyResearch/Mach-2-Additive-Medium-GGUF](https://huggingface.co/SyzygyResearch/Mach-2-Additive-Medium-GGUF) is Qwen3.8-Flash-Next at 1.7 bits per weight: one 130 GB file holding 26.7 GB of weights and the model's 102 GB n-gram embedding table. Build with CUDA, then:

```sh
# interactive chat
./build/bin/llama-cli -hf SyzygyResearch/Mach-2-Additive-Medium-GGUF -ngl 99 -fa on --mlock \
  --temp 1.0 --top-p 0.95 --top-k 20

# OpenAI-compatible server
./build/bin/llama-server -hf SyzygyResearch/Mach-2-Additive-Medium-GGUF -ngl 99 -fa on --mlock -c 32768 --jinja \
  --temp 1.0 --top-p 0.95 --top-k 20
```

- The weights go to the GPU, so it needs 32 GB of VRAM or more.
- The n-gram table stays in host RAM and is read a few rows per token, so the machine needs about 105 GB of free RAM.
- `--mlock` keeps the table resident. Without it the table is memory-mapped, and pages the OS drops are read back from disk during generation. Locking needs `ulimit -l unlimited` (or root).
- Sample at temperature 1.0, top_p 0.95, top_k 20, or the model can loop.
- The fast decode path is CUDA. AMD builds with HIP run the codec ops on the CPU.

## Majorana-1

[SyzygyResearch/Majorana-1-GGUF](https://huggingface.co/SyzygyResearch/Majorana-1-GGUF) is Inkling-2-Mini at 1.716 bits per weight: one 5.71 GB file. Build with CUDA or Vulkan, or use the default Metal backend on a Mac.

```sh
# interactive chat
./build/bin/llama-cli -hf SyzygyResearch/Majorana-1-GGUF -ngl 99 -fa on -c 32768 --temp 1.0

# OpenAI-compatible server
./build/bin/llama-server -hf SyzygyResearch/Majorana-1-GGUF -ngl 99 -fa on -c 32768 --jinja --temp 1.0
```

- For NVIDIA GPUs, see the [Majorana-1 CUDA build and benchmarks](docs/majorana-cuda.md). Metal supports Apple silicon.
- Vulkan decodes the packed weights on the GPU using 16-bit storage and 32-bit arithmetic. On an 8 GB card, start with `-c 4096 -fa auto`. Check `llama-server --list-devices` and the model buffer sizes in the startup log. Large expert tensors can use two storage buffer ranges. Tensors that exceed the device limits fall back to the CPU.
- Speculative decoding works with Inkling-2-Mini's DSpark drafter: export it as in [docs/speculative.md](docs/speculative.md#dspark-draft-dspark), then add `-md Inkling-2-Mini-DSpark.gguf --spec-type draft-dspark --spec-draft-n-max 3`.
- Sample at temperature 1.0. The chat template is stored in the GGUF.

## Multi-GPU placement

Use `-sm layer` to split packed models across GPUs. For example, `-ts 3,1`
assigns about three quarters of the offloaded layers to the first device.
Omit `-ts` to split by available device memory. Check each device's
`model buffer size` at startup. Layers can have different sizes.

The CLI and server warn and use layer splitting if you request `-sm tensor`
with Mach-1, Mach-2 or Majorana-1. They keep your `-ts` proportions. With
the library or `llama-bench`, select layer splitting explicitly.

For a fully offloaded Majorana-1 model, the split counts 24 distinct layers
and the output. Each pass keeps its own KV cache on the device holding the
layer's weights. The weights stay packed. Each device that runs
packed projections loads one 2,544-byte lookup table.
Partial offload still counts logical layers for `-ngl`.

## Notes

- Mach-1, Mach-2 and Majorana-1 checkpoints need these builds — stock llama.cpp cannot load them, and `llama-quantize` refuses them by design (the weights are already packed code streams).
- Codec details and the backend support matrix are in [docs/mach1.md](docs/mach1.md).
- Everything else works as in [upstream llama.cpp](https://github.com/ggml-org/llama.cpp); see its README for the full tool and server documentation.

## License

MIT, same as upstream llama.cpp.
