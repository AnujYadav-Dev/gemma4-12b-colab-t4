# Gemma 4 12B on a free Colab T4

Run Google's **Gemma 4 12B** in full 8-bit quality (Q8_0 GGUF) on the free **Tesla T4** GPU in Google Colab,
check that it really runs on the GPU, test it, and chat with it in a black-and-white web page. The page has
thinking mode, tool calling and JSON replies held to a schema.

![Chat page with thinking mode](docs/screenshots/chat.png)

> **Screenshots:** the pictures here come from the real chat page, running against a test stand-in for the model.
> The replies and the GPU numbers in them are examples. They are not measurements from a T4. See
> [Status](#status) for what has and hasn't been run on real hardware.

## Highlights

- **A 12B model in 8 bits on a 16 GB GPU.** The 12.67 GB model and a 32K context fit in the T4's ~15 GiB. If the
  memory runs short, the notebook steps down to a 16K or 8K context and says so.
- **GPU use is checked, not assumed.** The notebook reads llama.cpp's load log to confirm all layers are on the
  GPU, reads NVML for memory and load, and measures speed. If anything ends up on the CPU, it stops.
- **Slow setup runs on a free CPU runtime.** Notebook 00 compiles the CUDA engine and downloads the model to
  Google Drive without using any GPU time. Notebook 01 then starts in minutes.
- **The model download is checked.** It is pinned to one Hugging Face commit and its SHA-256 is verified.
- **An NL-to-SQL evaluation.** 100 questions are run against PostgreSQL and scored on execution accuracy.
- **A full chat page (Gradio)**, described below.

## The chat page

| | |
|---|---|
| ![Tool calling](docs/screenshots/tools.png) | ![Reply in JSON](docs/screenshots/json.png) |
| **Tools** (off by default): the model can call a calculator, a date and time lookup, and read-only SQL. Each call shows its input and result. | **Reply in JSON** (off by default): every reply follows a JSON Schema, enforced by a llama.cpp grammar and then checked. |
| ![Thinking on vs off](docs/screenshots/compare.png) | ![Dark mode](docs/screenshots/dark.png) |
| **Thinking on vs off:** the same question is answered both ways with the same seed. The page shows the extra tokens and time, and saves the result. | **Dark mode**, with code shown in black and white like the rest of the page. |

The page also has:

- **Conversations:** saved chats, regenerate, edit and resend, and like or dislike for each reply.
- **Exports:** downloads as Markdown or JSON.
- **Settings:** presets for the system prompt, and the reply settings (temperature, top-p, top-k, min-p, repeat
  penalty, seed).
- **Live readouts:** a context meter, and the GPU's memory, load, temperature and power.
- **Keyboard shortcuts.**

## How it works

```
 Colab CPU runtime (free)                Colab T4 GPU runtime
 ┌──────────────────────────┐            ┌────────────────────────────────────────┐
 │ 00_prepare_on_cpu.ipynb  │            │ 01_model_loading.ipynb                 │
 │ • build llama-cpp-python │  Google    │ • install the CUDA wheel from Drive    │
 │   with CUDA (sm_75)      │──Drive────▶│ • load every layer onto the GPU        │
 │ • download and verify    │            │ • verify: load log, NVML, speed        │
 │   the GGUF model         │            │ • smoke tests, chat, NL2SQL evaluation │
 └──────────────────────────┘            │ • Gradio chat page                     │
                                         └────────────────────────────────────────┘
```

| Part | Choice |
|---|---|
| Model | [`unsloth/gemma-4-12b-it-GGUF`](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF), file `gemma-4-12b-it-Q8_0.gguf`, pinned at commit `fc034cf` |
| File check | 12,669,647,680 bytes, SHA-256 `f20e7ff1…d12afa72` |
| Engine | `llama-cpp-python 0.3.38` built with CUDA for the T4 (compute capability 7.5) |
| UI | Gradio 6 |
| Evaluation | PostgreSQL, 100 natural-language questions, scored on execution accuracy |

## Quick start

1. In Google Drive, create the folder **`MyDrive/Gemma 4 12B 8Bit/`** and upload the two files from
   [`notebooks/`](notebooks/) into it.
2. Open **`00_prepare_on_cpu.ipynb`** in Colab. Choose **Runtime → Change runtime type → CPU**, then
   **Run all**. This builds the engine and saves the model to Drive. It needs about 13 GB free on Drive; with
   less, notebook 01 downloads the model each session instead.
3. Open **`01_model_loading.ipynb`** on a **T4 GPU** runtime and run the sections in order. Section 11 starts
   the chat page, which appears inside the notebook under the cell. For a separate browser tab or a phone, set
   `CHAT_UI["public_link"] = True` in Section 11 to get a password-protected `gradio.live` link.

There are no secrets to set: the model is public (Apache-2.0, not gated), so no Hugging Face token is needed,
and none is stored anywhere in the code.

## Project layout

```
.
├── notebooks/
│   ├── 00_prepare_on_cpu.ipynb    step 0: engine build and model download (CPU runtime)
│   └── 01_model_loading.ipynb     load, verify, test, evaluate, chat (T4 runtime)
├── tools/
│   ├── build_nb.py                generates notebook 01
│   └── build_nb0.py               generates notebook 00 (shares code with 01)
└── docs/screenshots/              pictures used in this README
```

The notebooks are **generated** files. To change them, edit the scripts in `tools/` and rebuild:

```bash
pip install nbformat
python tools/build_nb.py notebooks/01_model_loading.ipynb
python tools/build_nb0.py notebooks/01_model_loading.ipynb notebooks/00_prepare_on_cpu.ipynb
```

When the notebooks run, they keep everything in the one Drive folder:

```
Gemma 4 12B 8Bit/
├── engine/        CUDA build of llama-cpp-python
├── model/         gemma-4-12b-it-Q8_0.gguf
├── runs/          load, speed and smoke-test results
├── nl2sql/        dataset, predictions and scoring reports
└── chat/          saved chats, exports, feedback, comparisons, presets.json, json_formats.json
```

## Status

| | |
|---|---|
| ✅ Done | Notebooks generated and checked as valid; code parses and passes a static check (pyflakes) |
| ✅ Done | Chat page tested end to end in a browser against a test stand-in for the model, including the SQL tool on a real PostgreSQL |
| ✅ Done | Model file, commit, size, SHA-256 and the `gemma4` architecture checked against Hugging Face |
| ⏳ Not yet run | A full run on a real Colab T4. Speed (about 12–20 tokens/s expected) and memory use (about 13.7–14.1 GiB at 32K expected) are estimates until then |
| ⏳ Not yet run | llama.cpp's conversion from JSON Schema to grammar for the built-in formats (the notebook lists which formats it accepts when it starts) |

## Troubleshooting

Notebook 01 ends with a table of common errors and their fixes. The usual ones are running out of memory at
load time, a CUDA wheel that no longer matches Colab's Python or CUDA version, and a runtime with no GPU
attached.

## Credits and licence

- Gemma 4 by Google DeepMind ([developer guide](https://developers.googleblog.com/gemma-4-12b-the-developer-guide/)),
  GGUF conversion by [Unsloth](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF).
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and
  [llama-cpp-python](https://github.com/abetlen/llama-cpp-python).
- [Gradio](https://www.gradio.app/).

The code in this repository is released under the [MIT licence](LICENSE). The model is not included. It is
downloaded at run time under its own licence (Apache-2.0).
