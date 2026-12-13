# 00.3 Run Your First Inference and Diagnose Problems

The tokenizer converts input text into token IDs. The model uses the existing sequence to compute scores for the next token, called **logits**. A sampler chooses a token and appends it to the sequence so generation can continue. Greedy sampling chooses the highest-scoring candidate at each step.

![Text-to-token generation and the implementation stages in Chapters 01, 04, 05, and 06](../../../source/assets/diagrams/en/chapter00-real-inference-chain.svg)

## Run the CPU Baseline

Run from the repository root:

```bash
bash code/chapter00_quickstart/run_real_inference.sh
```

The script loads the TinyLlama GGUF and uses `llama.cpp/build-cpu/bin/llama-simple` to process `Hello, world`. It generates up to 8 new tokens and prints the generated text and timings.

To change the prompt and maximum output length:

```bash
bash code/chapter00_quickstart/run_real_inference.sh "Hello TinyLlama" 4
```

## Read the Output

| Output | Meaning |
| --- | --- |
| `model:` | The GGUF file actually loaded |
| Generated text | Output tokens decoded into text by the tokenizer |
| `decoded_tokens=N` | The number of tokens generated; a successful run produces more than zero |
| `prompt eval` / `eval` | Time or speed for processing the prompt and subsequent decoding |

`real inference passed` confirms that the model generated tokens. When comparing results, keep the model file, source revision, prompt, and sampling method fixed.

## Optional GPU Run

After the [CUDA build in 00.1](./01_environment_and_build.md#optional-cuda-build), select the CUDA build directory and the number of model layers to offload to the GPU:

```bash
LLAMA_CPP_BUILD_DIR="$PWD/llama.cpp/build-cuda" \
CHAPTER00_GPU_LAYERS=99 \
bash code/chapter00_quickstart/run_real_inference.sh "Hello TinyLlama" 4
```

`99` exceeds TinyLlama's layer count and requests offloading all available layers. Set it to `0` for CPU execution. GPU memory must hold weights, historical key/value (K/V) data, and temporary computation buffers. Reduce this value to keep some layers on CPU when GPU memory is insufficient.

## Troubleshooting

| Symptom | Check or action |
| --- | --- |
| `run.sh` fails to build | Check the C++17 compiler, CMake version, and reported error line |
| `llama.cpp` exists without `.git` | Rename the mistakenly created directory, then clone the source repository |
| `llama-simple` is missing | Complete the build in 00.1, or point `LLAMA_CPP_BUILD_DIR` to an existing build |
| GGUF is missing | Complete the download in 00.2, or set `CPP_LLM_ENGINE_MODEL_PATH` to the model file |
| SHA256 does not match | Check that the resumed download is complete; download a corrupted file again |
| Model execution fails | Set `CHAPTER00_VERBOSE=1` before the run command to show the full log |
| CUDA configuration or execution fails | Check the driver, Toolkit, and device visibility; the CPU build remains in `build-cpu` |
| GPU memory is insufficient | Reduce `CHAPTER00_GPU_LAYERS` to keep some layers on CPU |
