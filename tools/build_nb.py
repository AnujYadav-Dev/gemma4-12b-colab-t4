"""Generates 01_model_loading.ipynb for Gemma 4 12B (Q8_0) on a Colab T4. Run with a venv that has nbformat."""
import sys
import nbformat as nbf

OUT = sys.argv[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ---------------------------------------------------------------- Title
md(r"""
# Gemma 4 12B (Q8_0, 8-bit GGUF) on a Google Colab T4 GPU

**Goal of this notebook:** download, load and run **Gemma 4 12B, 8-bit (Q8_0)** entirely on the **NVIDIA T4** GPU, *prove* that it runs there, then chat with it, run the same NL2SQL test set as Qwen3.5-9B, and open a web chat page. It mirrors `qwen35-t4-eval/notebooks/01_model_loading.ipynb`, so the results are directly comparable.

| Item | Value (verified 2026-12-14 on the Hugging Face API and in the source code) |
|---|---|
| Base model | `google/gemma-4-12B-it` ("Gemma 4 12B Unified", released 2026-06-02), Apache-2.0, not gated. Dense decoder, 48 layers, hidden size 3840, vocabulary 262,144 |
| Attention | Hybrid: 40 sliding-window layers (window 1,024 tokens, 8 KV heads × 256) + 8 global layers (1 KV head × 512). This keeps the KV cache small |
| Quantized file | `unsloth/gemma-4-12b-it-GGUF` → `gemma-4-12b-it-Q8_0.gguf` (12,669,647,680 bytes, arch `gemma4`), pinned to commit `fc034cf` |
| Inference engine | `llama-cpp-python 0.3.38` (bundles llama.cpp `f5e6915`, which has `LLM_ARCH_GEMMA4`) with CUDA for the T4 (sm_75). **Same wheel as the Qwen project**, reused from Drive |
| Context length | 32,768 tokens (model maximum: 262,144) |
| Thinking mode | Off by default; switched on per request (`<|think|>` in the system turn, via `enable_thinking=True`) |
| Sampling | Google's recommended values: temperature 1.0, top_p 0.95, top_k 64 |

### Will 8-bit fit on a T4? (estimate, checked at run time in Sections 5 and 6)
The T4 has 15,360 MiB, of which about 15,000 MiB is usable. *Estimated* need at 32K context:
* weights on the GPU: about 12,080 MiB (the file is 12,083 MiB)
* KV cache: about 1,000 MiB (40 × 1.5K window tokens × 8 KiB + 8 × 32K tokens × 2 KiB)
* working buffers: about 600–1,000 MiB

That is about **13.7–14.1 GiB**, which fits with roughly 1 GiB to spare. If it does not, Section 5 falls back to 16K, then 8K context, and says so loudly.
* **Speed:** 8-bit weights are 2.2× larger than Qwen's 4-bit file, and every generated token reads all of them. *Expect* roughly 12–20 tokens/s (Qwen3.5-9B Q4_K_M measured about 31 tokens/s).
* **Host RAM:** the file is memory-mapped (`use_mmap=True`), so Colab's ~12.7 GB of RAM is not a limit. Only the 1 GB token-embedding table stays in CPU RAM, as llama.cpp always does for the input lookup.

### How to run (two steps, so the slow work never uses GPU time)
1. **Once, on a CPU runtime:** run `00_prepare_on_cpu.ipynb` (**Runtime → Change runtime type → CPU**, then **Run all**). It checks the CUDA engine you already built for Qwen (and builds it only if it is missing), then downloads and verifies the 12.7 GB model and saves it to Google Drive *if there is room*. No GPU time is used.
2. **On the GPU:** open this notebook, choose **Runtime → Change runtime type → T4 GPU**, then **Run all** and allow the Drive mount. Section 2 only installs the cached engine (seconds). Section 4 copies the model from Drive (*est.* 2-5 min), or downloads it from Hugging Face if it is not on Drive (*est.* 2-6 min).

**Google Drive space:** the model needs 12.7 GB. A free Google account has 15 GB in total, and the Qwen project already uses about 6 GB. If Drive is too full, the notebook **does not** cache the model there; it says so and downloads it from Hugging Face each session instead. Nothing on Drive is ever deleted by these notebooks.

### Where everything is saved: one project folder
Put both notebooks in **one Google Drive folder**, for example `MyDrive/Gemma 4 12B 8Bit/`. If you pick a different
name, change `INSTALL_CFG["project_root"]` in cell 2.1 (and in cell 1.1 of notebook 00). Everything the notebooks write goes
into that folder, one job per sub-folder:

```
Gemma 4 12B 8Bit/
├── 00_prepare_on_cpu.ipynb
├── 01_model_loading.ipynb
├── FOLDERS.md            what each folder holds (written on the first run)
├── engine/               compiled CUDA engine, one sub-folder per Python/CUDA/GPU
├── model/                gemma-4-12b-it-Q8_0.gguf (only when Drive has room)
├── runs/                 run records and model load logs
├── nl2sql/               dataset and scoring scripts
│   ├── predictions/      the model's SQL answers
│   └── reports/          scores
└── chat/                 presets.json (your system-prompt presets)
    ├── history/          saved conversations
    ├── exports/          Markdown and JSON downloads
    ├── feedback/         likes and dislikes
    ├── compare/          thinking on vs off comparisons
    └── json_formats.json formats for Reply in JSON
```

From the Qwen project, the CUDA engine and the NL2SQL dataset are **copied** in once if they are found in
`MyDrive/qwen35_t4_eval/`. Nothing is moved or deleted there.

If the cached engine is missing, Section 2 **stops** with instructions instead of starting a 15-35 min build on the GPU. You can override this with `INSTALL_CFG["build_on_gpu_if_missing"] = True`.

### Sections
1. Environment information
2. Install dependencies
3. Model configuration
4. Download the model
5. Load the model into the GPU
6. Model loading verification
7. First inference test
8. Save and reuse
9. Chat with the model
10. NL2SQL evaluation set (same 100 questions as Qwen)
11. Web chat page

> **Honesty rule for this project:** every number printed by this notebook is *measured at run time*. Nothing is pre-filled. Estimates appear only in markdown and are labelled as estimates.
""")

# ---------------------------------------------------------------- Section 1
md(r"""
---
## Section 1: Environment information

This section checks the Python version, the GPU (model, VRAM, driver, CUDA), system RAM and free disk space. It **stops the notebook** if no NVIDIA GPU is attached, because CPU-only inference is not allowed in this project.

**Expected output (Colab T4, Dec 2026):** Python 3.13.x, `Tesla T4`, about 15,360 MiB total VRAM (about 15,000 MiB free), CUDA toolkit 13.0 (`nvcc`), about 12-13 GB RAM, more than 60 GB free disk.
""")
code(r'''
# 1.1  Collect environment information
import os, sys, json, time, shutil, platform, subprocess, importlib.util
from pathlib import Path

IN_COLAB = importlib.util.find_spec("google.colab") is not None


def run_cmd(cmd: str) -> str:
    """Run a shell command and return its stdout (or the error text). Never raises."""
    try:
        out = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
        return (out.stdout or out.stderr).strip()
    except Exception as exc:  # noqa: BLE001
        return f"<failed: {exc}>"


def get_gpu_info() -> dict:
    """Read GPU facts through NVML (nvidia-ml-py, preinstalled on Colab)."""
    import pynvml  # provided by the 'nvidia-ml-py' package
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
    name = pynvml.nvmlDeviceGetName(handle)
    cuda_drv = pynvml.nvmlSystemGetCudaDriverVersion()  # e.g. 13000 -> 13.0
    major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
    return {
        "gpu_count": pynvml.nvmlDeviceGetCount(),
        "gpu_name": name.decode() if isinstance(name, bytes) else name,
        "compute_capability": f"{major}.{minor}",
        "vram_total_mib": round(mem.total / 2**20),
        "vram_free_mib": round(mem.free / 2**20),
        "vram_used_mib": round(mem.used / 2**20),
        "driver_version": pynvml.nvmlSystemGetDriverVersion(),
        "driver_max_cuda": f"{cuda_drv // 1000}.{(cuda_drv % 1000) // 10}",
    }


def find_nvcc() -> str | None:
    """Locate the CUDA compiler (needed to build llama-cpp-python with GPU support)."""
    for cand in [shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc"]:
        if cand and Path(cand).exists():
            return cand
    return None


ENV_INFO = {
    "in_colab": IN_COLAB,
    "python_version": platform.python_version(),
    "python_tag": f"cp{sys.version_info.major}{sys.version_info.minor}",
    "os": run_cmd("lsb_release -ds") or platform.platform(),
    "cpu_count": os.cpu_count(),
}

# --- GPU (hard requirement) ---
if not shutil.which("nvidia-smi"):
    raise RuntimeError(
        "No NVIDIA GPU detected. In Colab choose Runtime -> Change runtime type -> T4 GPU, "
        "then re-run the notebook. CPU-only inference is not allowed for this project."
    )
ENV_INFO.update(get_gpu_info())

# --- CUDA toolkit (compiler) ---
NVCC_PATH = find_nvcc()
ENV_INFO["nvcc_path"] = NVCC_PATH
ENV_INFO["nvcc_version"] = (
    run_cmd(f"{NVCC_PATH} --version | grep -o 'release [0-9.]*' | cut -d' ' -f2") if NVCC_PATH else None
)

# --- System RAM and disk ---
import psutil
vm = psutil.virtual_memory()
WORK_DIR = Path("/content") if Path("/content").exists() else Path.cwd()
disk = shutil.disk_usage(WORK_DIR)
ENV_INFO.update({
    "ram_total_gb": round(vm.total / 1e9, 2),
    "ram_available_gb": round(vm.available / 1e9, 2),
    "disk_path": str(WORK_DIR),
    "disk_total_gb": round(disk.total / 1e9, 1),
    "disk_free_gb": round(disk.free / 1e9, 1),
})

for k, v in ENV_INFO.items():
    print(f"{k:22s}: {v}")

# --- Sanity checks (warnings, not silent assumptions) ---
if "T4" not in ENV_INFO["gpu_name"]:
    print(f"\nWARNING: expected a Tesla T4 but found '{ENV_INFO['gpu_name']}'. "
          "The notebook still works, but results will not be T4 results.")
if NVCC_PATH is None:
    print("\nWARNING: nvcc not found. A cached wheel can still be installed, but a fresh CUDA build will fail.")
if ENV_INFO["disk_free_gb"] < 30:
    print("\nWARNING: less than 30 GB free disk; the model (12.7 GB) plus a temporary copy may not fit.")
if ENV_INFO["vram_free_mib"] < 14_000:
    print(f"\nWARNING: only {ENV_INFO['vram_free_mib']} MiB of VRAM is free. The 8-bit model needs about 13,700-14,100 MiB "
          "at 32K context. Another process may be using the GPU (Runtime -> Restart session frees it).")
''')
code(r'''
# 1.2  Raw nvidia-smi output (for the log / screenshots)
print(run_cmd("nvidia-smi"))
''')

# ---------------------------------------------------------------- Section 2
md(r"""
---
## Section 2: Install dependencies

| Package | Why we need it | Source |
|---|---|---|
| `llama-cpp-python==0.3.38` | Python bindings for **llama.cpp**, the engine that runs GGUF files. It bundles llama.cpp commit `f5e6915` (2026-11-23). Its `src/llama-arch.cpp` maps `LLM_ARCH_GEMMA4` to `"gemma4"`, the architecture written in this GGUF file (Gemma 4 support arrived in llama.cpp PR #21309, April 2026). | The **same wheel** you built for the Qwen project, read from its Drive folder |
| `huggingface_hub` | Resumable, cached download of the GGUF file | Preinstalled on Colab |
| `nvidia-ml-py` (`pynvml`) | Reads VRAM and GPU utilisation | Preinstalled on Colab |
| `psutil` | RAM and disk readings | Preinstalled on Colab |

**Why compile?** The prebuilt CUDA wheels for llama-cpp-python stop at version 0.3.19, which is too old for Gemma 4. PyPI ships 0.3.38 only as source code, and the ready-made 0.3.38 wheels on GitHub are **CPU-only**. So we build 0.3.38 from source with:

* `-DGGML_CUDA=on`: GPU support
* `-DCMAKE_CUDA_ARCHITECTURES=75`: compile only for the T4 (Turing, sm_75). This is much faster than building for every GPU.
* `-DGGML_NATIVE=OFF`: don't tie the CPU code to this machine's CPU, so the cached wheel also works on the different Colab host you get next session.
* `pip --no-binary llama-cpp-python`: a safeguard. pip must compile from source with the flags above and never pick up a ready-made (CPU-only) wheel from a cache or another package index.

**Saving GPU time:** the wheel lives in `engine/<python>-cuda<version>-sm75/` inside the project folder. `00_prepare_on_cpu.ipynb` puts it there: it copies the one the Qwen project already compiled (from `MyDrive/qwen35_t4_eval/wheels/`) or, if there is none, compiles it on a free CPU runtime. Cell 2.3 also copies the Qwen wheel itself if `engine/` is still empty. Here we only install it (seconds). The cache folder name includes the Python and CUDA versions. If Colab upgrades either, the folder won't match, and this cell stops and asks you to re-run `00_prepare_on_cpu.ipynb`.

**Expected output:** `Installing cached wheel: ...`, then `"gpu_offload_supported": true`.
""")
code(r'''
# 2.1  Install settings (kept separate from the model config: needed before llama_cpp can be imported)
INSTALL_CFG = {
    "package": "llama-cpp-python",
    "version": "0.3.38",
    "cuda_arch": "75",                      # T4 = Turing = sm_75
    "use_drive_cache": True,                # cache the built wheel (and the model) on Google Drive
    "build_on_gpu_if_missing": False,       # False = never spend GPU time compiling; run 00_prepare_on_cpu.ipynb instead
    "project_root": "/content/drive/MyDrive/Gemma 4 12B 8Bit",  # the Drive folder that holds these notebooks
    "legacy_root": "/content/drive/MyDrive/qwen35_t4_eval",       # Qwen project: engine and dataset copied from here once
    "local_project_dir": str(WORK_DIR / "gemma4_t4_eval"),        # fast local disk for the model while it runs
}
INSTALL_CFG["cmake_args"] = " ".join([
    "-DGGML_CUDA=on",
    f"-DCMAKE_CUDA_ARCHITECTURES={INSTALL_CFG['cuda_arch']}",
    "-DGGML_NATIVE=OFF",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF",
])
print(json.dumps(INSTALL_CFG, indent=2))
''')
code(r'''
# 2.2  Mount Google Drive and create the project folders
DRIVE_OK = False
if INSTALL_CFG["use_drive_cache"] and IN_COLAB:
    try:
        from google.colab import drive
        drive.mount("/content/drive")
        Path(INSTALL_CFG["project_root"]).mkdir(parents=True, exist_ok=True)
        DRIVE_OK = True
    except Exception as exc:  # noqa: BLE001  (user may decline the permission prompt)
        print(f"Drive not mounted ({exc}). Continuing WITHOUT the cache: everything is rebuilt each session.")
elif not IN_COLAB:
    print("Not running in Colab: Drive cache disabled.")

LOCAL_DIR = Path(INSTALL_CFG["local_project_dir"]); LOCAL_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_DIR = Path(INSTALL_CFG["project_root"]) if DRIVE_OK else None

# --- project folders (the same block runs in 00_prepare_on_cpu.ipynb) ---
FOLDERS = {   # name: (sub-folder under the project root, what is kept there)
    "engine":      ("engine",             "compiled CUDA engine (llama-cpp-python wheel), one sub-folder per Python/CUDA/GPU"),
    "model":       ("model",              "the verified gemma-4-12b-it-Q8_0.gguf (only when Drive has room for 12.7 GB)"),
    "runs":        ("runs",               "run records, model load logs and the CPU-preparation record"),
    "nl2sql":      ("nl2sql",             "NL2SQL dataset and scoring scripts"),
    "predictions": ("nl2sql/predictions", "the model's SQL answers, one JSONL file per mode"),
    "reports":     ("nl2sql/reports",     "scores from evaluate.py"),
    "chat":        ("chat",               "presets.json: system-prompt presets for the chat page (edit freely)"),
    "chats":       ("chat/history",       "saved chat conversations, one JSON file per chat"),
    "exports":     ("chat/exports",       "chats exported as Markdown and JSON"),
    "feedback":    ("chat/feedback",      "likes and dislikes given in the chat page"),
    "compare":     ("chat/compare",       "thinking on vs off comparisons, one JSON file per question"),
}
ROOT = DRIVE_DIR if DRIVE_DIR is not None else LOCAL_DIR
P = {name: ROOT / sub for name, (sub, _) in FOLDERS.items()}
for _d in P.values():
    _d.mkdir(parents=True, exist_ok=True)
_guide = ROOT / "FOLDERS.md"
if not _guide.exists():
    _guide.write_text("# What is in this folder\n\nCreated by the Gemma 4 12B notebooks. Nothing here is deleted by them.\n\n"
                      + "\n".join(f"* `{sub}/`: {note}" for sub, note in FOLDERS.values()) + "\n", encoding="utf-8")
LEGACY = {   # older locations from the Qwen project: copied in once if found, never moved or deleted
    "engine": Path(INSTALL_CFG["legacy_root"]) / "wheels",
    "nl2sql": Path(INSTALL_CFG["legacy_root"]) / "nl2sql",
}


def adopt_legacy_wheel(cache: Path) -> list:
    """If the engine for this Python/CUDA/GPU key was built by the Qwen project, copy it into engine/ (a copy)."""
    old_dir = LEGACY["engine"] / cache.name
    old = sorted(old_dir.glob(f"llama_cpp_python-{INSTALL_CFG['version']}-*.whl")) if DRIVE_OK and old_dir.exists() else []
    if not old:
        return []
    cache.mkdir(parents=True, exist_ok=True)
    shutil.copy2(old[-1], cache / old[-1].name)
    print(f"Copied the engine built for the Qwen project: {old[-1]} -> {cache}")
    return [cache / old[-1].name]


def adopt_legacy_nl2sql() -> bool:
    """Copy the Qwen project's nl2sql dataset and scripts into nl2sql/ once, if this project has none yet."""
    if (P["nl2sql"] / "dataset" / "prompts_full.jsonl").exists():
        return True
    src = LEGACY["nl2sql"]
    if not (DRIVE_OK and (src / "dataset" / "prompts_full.jsonl").exists()):
        return False
    shutil.copytree(src, P["nl2sql"], dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("predictions", "reports", "__pycache__"))
    print(f"Copied the NL2SQL dataset and scripts from the Qwen project: {src} -> {P['nl2sql']}")
    return True
# --- end project folders ---

print("Project folder:", ROOT, "(Google Drive)" if DRIVE_OK else "(local disk only: lost when the runtime ends)")
for name, (sub, note) in FOLDERS.items():
    print(f"  {sub + '/':22s} {note}")
if DRIVE_OK and not any(ROOT.glob("*.ipynb")):
    print(f"\nNote: no notebooks found in {ROOT}. If you saved them in another Drive folder, set "
          "INSTALL_CFG['project_root'] to that folder so everything stays together.")
''')
code(r'''
# 2.3  Install llama-cpp-python with CUDA: cached wheel if available, otherwise build it once
import re

def wheel_cache_dir() -> Path | None:
    """Wheels are only valid for the same Python + CUDA + GPU arch, so all three go in the folder name."""
    if DRIVE_DIR is None:
        return None
    key = f"{ENV_INFO['python_tag']}-cuda{ENV_INFO['nvcc_version']}-sm{INSTALL_CFG['cuda_arch']}"
    return P["engine"] / key


def installed_llama_cpp_ok() -> bool:
    """True if the right llama_cpp version is installed AND it was built with GPU offload."""
    try:
        out = subprocess.run(
            [sys.executable, "-c",
             "import llama_cpp; print(llama_cpp.__version__, llama_cpp.llama_supports_gpu_offload())"],
            capture_output=True, text=True, timeout=120)
        version, gpu = out.stdout.strip().split()[-2:]
        return version == INSTALL_CFG["version"] and gpu == "True"
    except Exception:  # noqa: BLE001
        return False


BUILD_TOOLS = {
    "apt": ["cmake", "ninja-build", "build-essential"],        # system build engines + C/C++ compiler
    "pip": ["scikit-build-core[pyproject]>=0.9.2", "cmake>=3.21", "ninja"],  # llama-cpp-python's build backend
}


def ensure_build_tools():
    """Install the native build toolchain. Without it, the build backend can exit with code 1 and no output
    before compilation even starts (the error seen on Colab)."""
    t0 = time.time()
    out = subprocess.run("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
                         + " ".join(BUILD_TOOLS["apt"]), shell=True, capture_output=True, text=True)
    if out.returncode:
        print("apt output:", (out.stdout + out.stderr)[-1500:])
        raise RuntimeError("apt-get install of the build tools failed.")
    out = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade", *BUILD_TOOLS["pip"]],
                         capture_output=True, text=True)
    if out.returncode:
        print("pip output:", (out.stdout + out.stderr)[-1500:])
        raise RuntimeError("pip install of the build tools failed.")
    print(f"Build tools ready ({time.time() - t0:.0f}s):")
    for c in ["cmake --version | head -1", "ninja --version", "gcc --version | head -1",
              f"{sys.executable} -m pip show scikit-build-core | grep -i ^version"]:
        print("  ", c.split()[0] if "pip" not in c else "scikit-build-core", "->", run_cmd(c))


def build_wheel(dest: Path) -> Path:
    """Compile llama-cpp-python with CUDA. Streams a compact progress line and keeps the full log."""
    ensure_build_tools()
    dest.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["CMAKE_ARGS"] = INSTALL_CFG["cmake_args"]
    env["CMAKE_BUILD_PARALLEL_LEVEL"] = str(os.cpu_count() or 2)
    if NVCC_PATH:
        env["CUDACXX"] = NVCC_PATH
        env["PATH"] = str(Path(NVCC_PATH).parent) + os.pathsep + env["PATH"]
    log_path = LOCAL_DIR / "llama_cpp_build.log"
    cmd = [sys.executable, "-m", "pip", "wheel", "-v",  # -v: without it pip hides CMake/compiler output
           "--no-deps", "--no-cache-dir",
           "--no-build-isolation",                  # use the build tools installed above, not a temporary env
           "--no-binary", INSTALL_CFG["package"],   # always compile from source with CMAKE_ARGS
           "-w", str(dest), f"{INSTALL_CFG['package']}=={INSTALL_CFG['version']}"]
    print("Building (one-time). Full log:", log_path)
    print("Settings: CMAKE_ARGS =", env["CMAKE_ARGS"], "| CUDACXX =", env.get("CUDACXX"))
    t0, n_lines, pct = time.time(), 0, "configuring"
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            log.write(line); log.flush(); n_lines += 1
            m = re.search(r"\[\s*(\d+)%\]", line)
            if m:
                pct = m.group(1) + "%"
            if m or n_lines % 100 == 0:
                print(f"\r  {time.time() - t0:6.0f}s elapsed | progress {pct:>11s} | {n_lines} log lines",
                      end="", flush=True)
        proc.wait()
    print()
    if proc.returncode != 0:
        lines = log_path.read_text(errors="replace").splitlines()
        pattern = re.compile(r"CMake Error|error:|Error \d|fatal|not found|Could NOT find|No CMAKE_CUDA_COMPILER",
                             re.IGNORECASE)
        hits = [i for i, l in enumerate(lines) if pattern.search(l)]
        print("=" * 30, "FIRST ERRORS IN THE BUILD LOG", "=" * 30)
        shown = set()
        for i in hits[:6]:
            for j in range(max(0, i - 3), min(len(lines), i + 8)):
                if j not in shown:
                    print(lines[j]); shown.add(j)
            print("-" * 90)
        print("=" * 30, "LAST 25 LINES", "=" * 30)
        print("\n".join(lines[-25:]))
        raise RuntimeError(f"Build failed (exit {proc.returncode}). Copy the 'FIRST ERRORS' block above. "
                           f"Full log: {log_path}")
    wheels = sorted(dest.glob("llama_cpp_python-*.whl"))
    if not wheels:
        raise RuntimeError("Build finished but no wheel was produced.")
    print(f"Build finished in {(time.time() - t0) / 60:.1f} min -> {wheels[-1].name}")
    return wheels[-1]


INSTALL_REPORT = {"method": None, "seconds": None}
t_install = time.time()
if installed_llama_cpp_ok():
    INSTALL_REPORT["method"] = "already installed in this runtime"
else:
    cache = wheel_cache_dir()
    cached = sorted(cache.glob(f"llama_cpp_python-{INSTALL_CFG['version']}-*.whl")) if cache and cache.exists() else []
    if not cached and cache is not None:
        cached = adopt_legacy_wheel(cache)
    if cached:
        wheel = cached[-1]
        INSTALL_REPORT["method"] = f"cached wheel from Drive ({wheel.name})"
        print("Installing cached wheel:", wheel)
    else:
        if not INSTALL_CFG["build_on_gpu_if_missing"]:
            raise RuntimeError(
                f"No cached CUDA wheel found in {cache}.\n"
                "To avoid spending GPU time on a 15-35 min compile, this notebook stops here.\n"
                "  1) Run 00_prepare_on_cpu.ipynb (this project's, or the Qwen project's) on a CPU runtime.\n"
                "  2) Come back to this GPU runtime and run all cells again.\n"
                f"Key used: Python {ENV_INFO['python_tag']}, CUDA {ENV_INFO['nvcc_version']}, sm_{INSTALL_CFG['cuda_arch']}. "
                "The CPU notebook must print the same key.\n"
                "(Or set INSTALL_CFG['build_on_gpu_if_missing'] = True to build here anyway.)")
        if NVCC_PATH is None:
            raise RuntimeError("No cached wheel and no nvcc: cannot build a CUDA-enabled llama-cpp-python.")
        wheel = build_wheel(LOCAL_DIR / "wheels")
        INSTALL_REPORT["method"] = "built from source"
        if cache is not None:
            cache.mkdir(parents=True, exist_ok=True)
            shutil.copy2(wheel, cache / wheel.name)
            print("Wheel cached to Drive:", cache / wheel.name)
    # Install the wheel; pip resolves its small deps (numpy, jinja2, diskcache, typing-extensions).
    res = subprocess.run([sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", "-q", str(wheel)],
                         capture_output=True, text=True)
    res2 = subprocess.run([sys.executable, "-m", "pip", "install", "-q", str(wheel)], capture_output=True, text=True)
    if res.returncode or res2.returncode:
        print(res.stderr[-2000:], res2.stderr[-2000:])
        raise RuntimeError("pip install of the llama-cpp-python wheel failed.")
INSTALL_REPORT["seconds"] = round(time.time() - t_install, 1)

# Verify in a fresh subprocess first (this kernel may hold an older import)
if not installed_llama_cpp_ok():
    raise RuntimeError("llama-cpp-python is installed but GPU offload is NOT supported: refusing CPU-only inference.")

if "llama_cpp" in sys.modules:
    print("NOTE: llama_cpp was already imported in this kernel. If the version below is wrong, "
          "use Runtime -> Restart session and run all cells again.")
import llama_cpp
from llama_cpp import Llama

INSTALL_REPORT.update({
    "llama_cpp_python": llama_cpp.__version__,
    "gpu_offload_supported": bool(llama_cpp.llama_supports_gpu_offload()),
})
print(json.dumps(INSTALL_REPORT, indent=2))
print("llama.cpp system info:", llama_cpp.llama_print_system_info().decode(errors="replace"))
''')

# ---------------------------------------------------------------- Section 3
md(r"""
---
## Section 3: Model configuration

Every setting lives in **one dictionary, `CONFIG`**, and later cells read only from it. To try another setting (for example a smaller context), change it here and re-run from Section 4.

Notes on the chosen values:
* **Quantization: Q8_0 (8-bit), as requested.** It is the largest 8-bit file that fits a T4. (Unsloth's `UD-Q8_K_XL` is 13.64 GB and would leave no room for the KV cache and buffers, so it is not used.)
* `n_gpu_layers = -1` puts **all** 48 layers on the GPU. No CPU offload is planned: if the model does not fit, the notebook stops and explains instead of silently running layers on the CPU.
* **KV cache stays f16** (`type_k`/`type_v = None`). The sliding-window design already keeps it near 1 GB at 32K context, so there is no need to quantize it.
* **`swa_full = False` is required.** llama.cpp's built-in default is `swa_full = true`, which gives the 40 sliding-window layers a cache as long as the whole context. That makes the KV cache about **10.5 GiB at 32K** (5.3 GiB at 16K, 2.6 GiB at 8K), which can't fit next to the 11.8 GiB of weights. With `False`, those layers keep only their 1,024-token window, so the cache is about **1.1 GiB at 32K**. Answers are the same either way. A window-sized cache can't be cut back to an earlier point in a conversation, but this notebook never does that: `stream_generate()` (6.2) empties the cache before every reply.
* `min_free_vram_mib` is checked **before** loading, so a GPU that is already partly used fails fast with a clear message instead of an out-of-memory error.
* Sampling is Google's recommendation for Gemma 4 (`generation_config.json` of `google/gemma-4-12B-it`): temperature 1.0, top_p 0.95, top_k 64, for both modes. `min_p` is set to 0 explicitly (llama-cpp-python's default would be 0.05).
* `revision` pins the exact repo commit, so the file can never silently change under us.
""")
code(r'''
# 3.1  Central configuration
CONFIG = {
    # --- Model source (verified on the Hugging Face API, 2026-12-14) ---
    "model_repo": "unsloth/gemma-4-12b-it-GGUF",
    "model_revision": "fc034cfff751157913579611efad8462ac1be606",
    "model_filename": "gemma-4-12b-it-Q8_0.gguf",
    "quantization": "Q8_0",
    "expected_size_bytes": 12_669_647_680,
    "expected_sha256": "f20e7ff1be28c283eeeb18fc895733791c56a5851d5cd3fe9691b7f7d12afa72",
    "expected_architecture": "gemma4",
    "expected_gguf_file_type": 7,            # llama.cpp ftype 7 == MOSTLY_Q8_0
    "verify_sha256": True,                   # ~1-2 min of hashing; the result is cached in a marker file

    # --- Storage ---
    "local_model_dir": str(LOCAL_DIR / "models"),
    "drive_model_dir": str(P["model"]) if DRIVE_DIR else None,
    "cache_model_on_drive": True,
    "results_dir": str(P["runs"]),

    # --- Inference engine (llama.cpp) ---
    "n_ctx": 32_768,                         # agreed context length
    "n_ctx_fallbacks": [16_384, 8_192],      # tried ONLY if 32K fails to allocate; reported loudly
    "n_gpu_layers": -1,                      # -1 = all layers on the GPU
    "min_free_vram_mib": 13_000,             # weights alone need ~12,080 MiB; below this, stop before loading
    "n_batch": 512,                          # logical prompt batch
    "n_ubatch": 512,                         # physical batch sent to the GPU
    "flash_attn": True,                      # retried with False if the context cannot be created
    "type_k": None, "type_v": None,          # None = f16 KV cache
    "swa_full": False,                       # window-sized cache for the 40 sliding-window layers (see the note above)
    "use_mmap": True,
    "seed": 42,
    "verbose_load_log": True,                # capture llama.cpp's load log to verify GPU offload

    # --- Generation ---
    "enable_thinking_default": False,        # agreed: non-thinking by default
    "max_tokens": {"non_thinking": 1024, "thinking": 4096},
    "sampling": {                            # Google's recommended values (google/gemma-4-12B-it generation_config.json)
        "non_thinking": {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0, "repeat_penalty": 1.0},
        "thinking":     {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "min_p": 0.0, "repeat_penalty": 1.0},
    },
    "system_prompt": "You are a helpful, accurate and concise assistant.",
}
CONFIG["install"] = INSTALL_CFG
Path(CONFIG["local_model_dir"]).mkdir(parents=True, exist_ok=True)
Path(CONFIG["results_dir"]).mkdir(parents=True, exist_ok=True)
MODEL_PATH = Path(CONFIG["local_model_dir"]) / CONFIG["model_filename"]
print(json.dumps({k: v for k, v in CONFIG.items() if k != "install"}, indent=2))
''')

# ---------------------------------------------------------------- Section 4
md(r"""
---
## Section 4: Download the model

What happens, in order:
1. **Already on the local disk and verified?** Use it (no download).
2. **On Google Drive?** Copy it to the local disk (fast, and memory-mapping from local disk beats reading through the Drive FUSE mount).
3. **Otherwise** download it with `hf_hub_download` at the pinned revision. An interrupted download **resumes** when you re-run the cell. Up to 3 attempts with back-off.
4. **Verify:** exact byte size, GGUF magic header, architecture `gemma4`, file type Q8_0, and **SHA-256** against the value published on Hugging Face. A file that fails is deleted, never loaded.
5. Copy the verified file to Drive for the next session, **only if Drive has room** (12.7 GB). If not, it prints why and skips the copy; the notebook still works.

**Expected output:** `Model ready: ... (12.67 GB) | source: ...` followed by a verification table where every row is `True`.
""")
code(r'''
# 4.1  Helpers: GGUF header reader, SHA-256, verification
import hashlib, struct

GGUF_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_gguf_metadata(path: Path, wanted=("general.architecture", "general.file_type", "general.name",
                                           "general.quantized_by", "gemma4.block_count",
                                           "gemma4.context_length")) -> dict:
    """Minimal GGUF v3 header parser (no extra dependency). Returns only small, selected keys."""
    meta = {}
    with open(path, "rb") as f:
        rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
        rs = lambda: f.read(rd("Q")).decode("utf-8", "replace")
        magic = f.read(4)
        meta["magic"] = magic.decode(errors="replace")
        if magic != b"GGUF":
            return meta
        meta["gguf_version"], meta["n_tensors"], n_kv = rd("I"), rd("Q"), rd("Q")

        def value(t):
            if t == 8:
                return rs()
            if t == 9:  # array: read every element (needed to advance), keep only a summary
                at, n = rd("I"), rd("Q")
                items = [rs() for _ in range(n)] if at == 8 else [rd(GGUF_SCALAR[at]) for _ in range(n)]
                return items if n <= 16 else f"<array of {n}>"
            return rd(GGUF_SCALAR[t])

        for _ in range(n_kv):
            key, t = rs(), rd("I")
            val = value(t)
            if key in wanted:
                meta[key] = val
            if all(w in meta for w in wanted):
                break
    return meta


def sha256_of(path: Path, chunk=16 * 2**20) -> str:
    h, done, size, t0 = hashlib.sha256(), 0, path.stat().st_size, time.time()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block); done += len(block)
            print(f"\r  SHA-256: {done / size:6.1%}", end="", flush=True)
    print(f"  ({time.time() - t0:.0f}s)")
    return h.hexdigest()


def verify_model_file(path: Path, cfg: dict) -> dict:
    """Run every check; cache a successful SHA-256 in a marker file keyed on size + mtime."""
    st = path.stat()
    checks = {"exists": path.exists(), "size_matches": st.st_size == cfg["expected_size_bytes"]}
    meta = read_gguf_metadata(path)
    checks["gguf_magic"] = meta.get("magic") == "GGUF"
    checks["architecture_gemma4"] = meta.get("general.architecture") == cfg["expected_architecture"]
    checks["file_type_q8_0"] = meta.get("general.file_type") == cfg["expected_gguf_file_type"]
    marker = path.with_suffix(path.suffix + ".verified.json")
    if cfg["verify_sha256"]:
        cached = json.loads(marker.read_text()) if marker.exists() else {}
        if cached.get("size") == st.st_size and cached.get("mtime") == st.st_mtime and \
                cached.get("sha256") == cfg["expected_sha256"]:
            checks["sha256_matches"] = True  # verified earlier, file unchanged since
            checks["sha256_source"] = "cached marker"
        else:
            digest = sha256_of(path)
            checks["sha256_matches"] = digest == cfg["expected_sha256"]
            checks["sha256_source"] = "computed now"
            if checks["sha256_matches"]:
                marker.write_text(json.dumps({"size": st.st_size, "mtime": st.st_mtime, "sha256": digest}))
    checks["metadata"] = meta
    checks["all_ok"] = all(v for k, v in checks.items() if isinstance(v, bool))
    return checks
''')
code(r'''
# 4.2  Get the model: local -> Drive -> Hugging Face, then verify
from huggingface_hub import hf_hub_download


def copy_with_progress(src: Path, dst: Path, chunk=64 * 2**20):
    """Copy to a temp name and rename at the end, so an interrupted copy never looks complete."""
    tmp, size, done, t0 = dst.with_suffix(dst.suffix + ".part"), src.stat().st_size, 0, time.time()
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        while block := fi.read(chunk):
            fo.write(block); done += len(block)
            print(f"\r  copy {done / size:6.1%}  {done / 1e6 / max(time.time() - t0, 1e-6):6.0f} MB/s", end="", flush=True)
    print()
    tmp.replace(dst)


def download_from_hub(cfg: dict, attempts=3) -> Path:
    if shutil.disk_usage(cfg["local_model_dir"]).free < cfg["expected_size_bytes"] * 1.1:
        raise RuntimeError("Not enough free disk space for the model download.")
    for i in range(1, attempts + 1):
        try:
            print(f"Downloading {cfg['model_repo']}/{cfg['model_filename']} (attempt {i}/{attempts}) ...")
            p = hf_hub_download(repo_id=cfg["model_repo"], filename=cfg["model_filename"],
                                revision=cfg["model_revision"], local_dir=cfg["local_model_dir"])
            return Path(p)
        except Exception as exc:  # noqa: BLE001  network errors: partial data is kept and resumed
            print(f"  attempt {i} failed: {type(exc).__name__}: {exc}")
            if i == attempts:
                raise
            time.sleep(10 * i)


def ensure_model(cfg: dict) -> tuple[Path, str, dict]:
    local = MODEL_PATH
    drive = Path(cfg["drive_model_dir"]) / cfg["model_filename"] if cfg["drive_model_dir"] else None

    if local.exists():
        checks = verify_model_file(local, cfg)
        if checks["all_ok"]:
            return local, "local disk (already present)", checks
        print("Local file failed verification -> deleting it:", {k: v for k, v in checks.items() if v is False})
        local.unlink()

    source = None
    if drive is not None and drive.exists() and drive.stat().st_size == cfg["expected_size_bytes"]:
        print("Copying model from Drive cache ...")
        copy_with_progress(drive, local)
        source = "Google Drive cache"
    else:
        local = download_from_hub(cfg)
        source = "Hugging Face download"

    checks = verify_model_file(local, cfg)
    if not checks["all_ok"]:
        bad = {k: v for k, v in checks.items() if v is False}
        local.unlink(missing_ok=True)
        raise RuntimeError(f"Model file failed verification {bad}; deleted. Re-run this cell to download again.")

    if drive is not None and cfg["cache_model_on_drive"] and not (drive.exists() and
                                                                  drive.stat().st_size == cfg["expected_size_bytes"]):
        drive.parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(drive.parent).free
        need = cfg["expected_size_bytes"] * 1.02
        if free < need:
            print(f"NOT caching the model on Drive: Drive reports {free / 1e9:.1f} GB free, the file needs "
                  f"{cfg['expected_size_bytes'] / 1e9:.1f} GB. Next session will download it from Hugging Face again.\n"
                  "To cache it, free space on Google Drive yourself (this notebook never deletes anything) and re-run this cell.")
        else:
            print("Caching verified model on Drive (one-time) ...")
            try:
                copy_with_progress(local, drive)
            except OSError as exc:  # Drive quota reached mid-copy: caching is optional, the local file is fine
                drive.with_suffix(drive.suffix + ".part").unlink(missing_ok=True)
                print(f"Drive copy failed ({exc}); the partial copy was removed. Continuing with the local file.")
    return local, source, checks


t0 = time.time()
MODEL_PATH, MODEL_SOURCE, MODEL_CHECKS = ensure_model(CONFIG)
DOWNLOAD_SECONDS = round(time.time() - t0, 1)
print(f"\nModel ready: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e9:.2f} GB) | source: {MODEL_SOURCE} "
      f"| {DOWNLOAD_SECONDS}s")
for k, v in MODEL_CHECKS.items():
    print(f"  {k:22s}: {v}")
''')

# ---------------------------------------------------------------- Section 5
md(r"""
---
## Section 5: Load the model into the GPU

* All layers go to the GPU (`n_gpu_layers=-1`), with flash attention on and an f16 KV cache.
* llama.cpp's own load log is **captured** so Section 6 can prove where the weights went (for example `offloaded 33/33 layers to GPU`, `CUDA0 model buffer size`).
* **Memory errors:** if the 32K context cannot be allocated, the cell retries with flash attention off and then with the fallback context sizes from `CONFIG`. **Any fallback is printed in red-flag form and recorded.** It is never silent.
* VRAM is read through NVML before and after loading. **Before** loading, the cell stops if less than `CONFIG["min_free_vram_mib"]` is free.
* The model is never split between GPU and CPU: `n_gpu_layers` stays -1 in every attempt.

**Expected output:** a load time (*estimated* 20-90 s), `n_ctx = 32768`, and a VRAM increase of *roughly* 13,000-14,000 MiB.
""")
code(r'''
# 5.1  GPU memory helpers (NVML)
import gc, io, threading, contextlib
import pynvml

pynvml.nvmlInit()
GPU_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)


def gpu_memory_mib() -> dict:
    m = pynvml.nvmlDeviceGetMemoryInfo(GPU_HANDLE)
    proc_used = 0
    try:
        for p in pynvml.nvmlDeviceGetComputeRunningProcesses(GPU_HANDLE):
            if p.pid == os.getpid() and p.usedGpuMemory:
                proc_used = p.usedGpuMemory
    except pynvml.NVMLError:
        pass  # per-process accounting is not always available in containers
    return {"total": round(m.total / 2**20), "used": round(m.used / 2**20),
            "free": round(m.free / 2**20), "this_process": round(proc_used / 2**20)}


class GpuUtilSampler:
    """Samples GPU utilisation (%) and memory in a background thread, e.g. during generation."""

    def __init__(self, interval=0.2):
        self.interval, self.samples, self._stop = interval, [], threading.Event()

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True); self._t.start(); return self

    def _run(self):
        while not self._stop.is_set():
            u = pynvml.nvmlDeviceGetUtilizationRates(GPU_HANDLE)
            self.samples.append(u.gpu); time.sleep(self.interval)

    def __exit__(self, *exc):
        self._stop.set(); self._t.join()

    @property
    def summary(self):
        s = self.samples or [0]
        return {"gpu_util_mean_pct": round(sum(s) / len(s), 1), "gpu_util_max_pct": max(s), "n_samples": len(s)}


print("GPU memory now (MiB):", gpu_memory_mib())
''')
code(r'''
# 5.2  Load the model
def free_model():
    """Release a previously loaded model (safe to call any time)."""
    global llm
    if "llm" in globals() and llm is not None:
        try:
            llm.close()
        except Exception:  # noqa: BLE001
            pass
    llm = None
    gc.collect()


LOG_KEYS = ("error", "fail", "out of memory", "cudamalloc", "alloc", "kv", "cache", "compute buffer",
            "buffer size", "n_ctx", "swa", "offloaded")


def why_it_failed(log: str, last=25) -> str:
    """The lines of llama.cpp's load log that explain a failure (memory sizes, allocation errors)."""
    lines = [l for l in log.splitlines() if any(k in l.lower() for k in LOG_KEYS)]
    return "\n".join("    | " + l.strip() for l in lines[-last:]) or "    | (llama.cpp printed nothing useful)"


def try_load(cfg: dict, n_ctx: int, flash_attn: bool):
    log_buf = io.StringIO()
    t0 = time.time()
    try:
        with contextlib.redirect_stderr(log_buf):   # llama-cpp-python prints llama.cpp logs to sys.stderr
            model = _new_llama(cfg, n_ctx, flash_attn)
    except Exception as exc:
        exc.load_log = log_buf.getvalue()           # keep the reason; it is printed by the loop below
        raise
    return model, round(time.time() - t0, 2), log_buf.getvalue()


def _new_llama(cfg: dict, n_ctx: int, flash_attn: bool):
    return Llama(
        model_path=str(MODEL_PATH),
        n_gpu_layers=cfg["n_gpu_layers"],
        n_ctx=n_ctx,
        n_batch=cfg["n_batch"],
        n_ubatch=cfg["n_ubatch"],
        flash_attn=flash_attn,
        type_k=cfg["type_k"], type_v=cfg["type_v"],
        swa_full=cfg["swa_full"],
        use_mmap=cfg["use_mmap"],
        seed=cfg["seed"],
        verbose=cfg["verbose_load_log"],
    )


free_model()
VRAM_BEFORE = gpu_memory_mib()
if VRAM_BEFORE["free"] < CONFIG["min_free_vram_mib"]:
    raise RuntimeError(
        f"Only {VRAM_BEFORE['free']} MiB of VRAM is free; Gemma 4 12B Q8_0 needs about 12,080 MiB for the weights alone "
        f"plus KV cache and buffers (threshold {CONFIG['min_free_vram_mib']} MiB). Another model or process is using the "
        "GPU: run free_model(), or Runtime -> Restart session, then run all cells again. "
        "Partial CPU offload is NOT used, by design.")
# Prefer keeping flash attention (smaller buffers) and shrink the context first; without flash attention the
# attention scratch buffer grows with n_ctx, so those attempts come last.
attempts = [(CONFIG["n_ctx"], CONFIG["flash_attn"])] + [(c, CONFIG["flash_attn"]) for c in CONFIG["n_ctx_fallbacks"]]
if CONFIG["flash_attn"]:
    attempts += [(c, False) for c in [CONFIG["n_ctx"], *CONFIG["n_ctx_fallbacks"]]]

LOAD_REPORT, LOAD_LOG, llm = {"attempts": []}, "", None
for n_ctx, fa in attempts:
    try:
        print(f"Loading with n_ctx={n_ctx}, flash_attn={fa} ...")
        llm, secs, LOAD_LOG = try_load(CONFIG, n_ctx, fa)
        LOAD_REPORT["attempts"].append({"n_ctx": n_ctx, "flash_attn": fa, "ok": True})
        LOAD_REPORT.update({"load_seconds": secs, "n_ctx": llm.n_ctx(), "flash_attn": fa})
        break
    except Exception as exc:  # noqa: BLE001  CUDA OOM shows up as "Failed to create llama_context" etc.
        LOAD_REPORT["attempts"].append({"n_ctx": n_ctx, "flash_attn": fa, "ok": False,
                                        "error": f"{type(exc).__name__}: {exc}"})
        print(f"  FAILED: {type(exc).__name__}: {exc}")
        print("  llama.cpp says:\n" + why_it_failed(getattr(exc, "load_log", "")))
        free_model()

if llm is None:
    raise RuntimeError("Model could not be loaded with any setting. Check the load log and the "
                       "Troubleshooting section at the end. Attempts: " + json.dumps(LOAD_REPORT["attempts"], indent=1))

if (LOAD_REPORT["n_ctx"], LOAD_REPORT["flash_attn"]) != (CONFIG["n_ctx"], CONFIG["flash_attn"]):
    print("\n" + "!" * 80 + f"\n!! FALLBACK USED: loaded with n_ctx={LOAD_REPORT['n_ctx']}, "
          f"flash_attn={LOAD_REPORT['flash_attn']} instead of the configured values.\n" + "!" * 80)

VRAM_AFTER = gpu_memory_mib()
LOAD_REPORT.update({"vram_before_mib": VRAM_BEFORE, "vram_after_mib": VRAM_AFTER,
                    "vram_delta_mib": VRAM_AFTER["used"] - VRAM_BEFORE["used"]})
print(json.dumps(LOAD_REPORT, indent=2))
''')

# ---------------------------------------------------------------- Section 6
md(r"""
---
## Section 6: Model loading verification

Automatic checks, each printed as PASS or FAIL:

| Check | How |
|---|---|
| Built with GPU support | `llama_supports_gpu_offload()` |
| All layers on the GPU | load log: `offloaded N/N layers to GPU` |
| Weights live in VRAM | load log: `CUDA0 model buffer size` larger than 11,000 MiB, plus the NVML VRAM increase |
| No layer weights on the CPU | load log: CPU model buffer under 1,300 MiB. That is the 1 GB token-embedding lookup table, which llama.cpp always keeps in RAM; no transformer layer runs on the CPU |
| Not running on the CPU | GPU utilisation sampled *during* a generation, plus generation speed |
| Context as configured | `llm.n_ctx()` |
| Inference works | A short prompt returns non-empty text |

It also reports the load time, the latency of the very first inference (which includes one-time GPU warm-up) and the VRAM left over.
""")
code(r'''
# 6.1  Parse llama.cpp's load log
def parse_load_log(log: str) -> dict:
    info = {}
    m = re.search(r"offloaded (\d+)/(\d+) layers to GPU", log)
    if m:
        info["layers_offloaded"], info["layers_total"] = int(m.group(1)), int(m.group(2))
    for name, pat in {"model_buffer_cuda_mib": r"CUDA0 model buffer size\s*=\s*([\d.]+) MiB",
                      "model_buffer_cpu_mib": r"CPU(?:_Mapped)? model buffer size\s*=\s*([\d.]+) MiB",
                      "kv_buffer_cuda_mib": r"CUDA0 KV buffer size\s*=\s*([\d.]+) MiB",
                      "recurrent_state_cuda_mib": r"CUDA0 RS buffer size\s*=\s*([\d.]+) MiB",
                      "compute_buffer_cuda_mib": r"CUDA0 compute buffer size\s*=\s*([\d.]+) MiB"}.items():
        vals = [float(x) for x in re.findall(pat, log)]
        if vals:
            info[name] = round(sum(vals), 1)
    m = re.search(r"using device CUDA0 \(([^)]+)\)", log) or re.search(r"Device 0: ([^,\n]+)", log)
    if m:
        info["cuda_device"] = m.group(1).strip()
    return info


LOG_INFO = parse_load_log(LOAD_LOG)
(LOCAL_DIR / "llama_load.log").write_text(LOAD_LOG)
print(json.dumps(LOG_INFO, indent=2))
print("\nRelevant load-log lines:")
for line in LOAD_LOG.splitlines():
    if re.search(r"offload|buffer size|CUDA0|flash_attn|n_ctx|general.architecture|file type", line):
        print("  ", line.strip()[:160])
''')
code(r'''
# 6.2  Chat helper used by every later test (Gemma 4 prompt format + token-level streaming)
import codecs
from jinja2.sandbox import ImmutableSandboxedEnvironment

CHAT_TEMPLATE = llm.metadata.get("tokenizer.chat_template")
assert CHAT_TEMPLATE and "enable_thinking" in CHAT_TEMPLATE and "<|channel>" in CHAT_TEMPLATE, \
    "Chat template missing, or it is not the Gemma 4 template with a thinking switch."
_jinja = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
_jinja.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
_jinja.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
TEMPLATE = _jinja.from_string(CHAT_TEMPLATE)
BOS_TEXT = llm.detokenize([llm.token_bos()], special=True).decode("utf-8")
THINK_OPEN, THINK_CLOSE = "<|channel>", "<channel|>"   # Gemma 4 wraps reasoning as <|channel>thought\n...<channel|>


def single_token(text: str):
    ids = llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)
    return ids[0] if len(ids) == 1 else None


for _t in ("<turn|>", THINK_OPEN, THINK_CLOSE, "<|think|>"):
    assert single_token(_t) is not None, f"{_t} is not a single special token: wrong tokenizer for Gemma 4?"
EOG_IDS = {t for t in (llm.token_eos(), single_token("<turn|>"), single_token("<eos>")) if t is not None and t >= 0}


def build_prompt(messages: list[dict], enable_thinking: bool, tools: list | None = None) -> str:
    """Render the GGUF's embedded Gemma 4 template. Thinking off -> an empty thought block is pre-filled.
    tools: optional function declarations (Section 11.2); the template lists them in the system turn."""
    return TEMPLATE.render(messages=messages, add_generation_prompt=True, bos_token=BOS_TEXT,
                           enable_thinking=enable_thinking, tools=tools or None)


def _drop_label(reasoning: str) -> str:
    r = reasoning.lstrip()
    return (r[len("thought"):] if r.startswith("thought") else r).strip()


def split_thinking(text: str, enable_thinking: bool) -> tuple[str, str, bool]:
    """Return (reasoning, answer, finished_thinking). Output starts with <|channel> only when the model thinks."""
    t = text.lstrip()
    if t.startswith(THINK_OPEN):
        body = t[len(THINK_OPEN):]
        if THINK_CLOSE not in body:
            return _drop_label(body), "", False          # ran out of tokens while still thinking
        reasoning, answer = body.split(THINK_CLOSE, 1)
        return _drop_label(reasoning), answer.replace(THINK_OPEN, "").replace(THINK_CLOSE, "").strip(), True
    return "", t.replace(THINK_OPEN, "").replace(THINK_CLOSE, "").strip(), True


def stream_generate(messages: list[dict], enable_thinking: bool, max_tokens: int, seed: int | None = None,
                    info: dict | None = None, sampling: dict | None = None, tools: list | None = None,
                    grammar=None):
    """Yield the text of one reply piece by piece.
    Why not create_completion(): it decodes with special=False, which deletes Gemma's <|channel>/<channel|>
    markers, so reasoning and answer could not be told apart. Here every token is decoded with special=True,
    and a UTF-8 incremental decoder joins characters that span several tokens."""
    mode = "thinking" if enable_thinking else "non_thinking"
    s = {**CONFIG["sampling"][mode], **(sampling or {})}        # the chat page can override sampling per request
    prompt_ids = llm.tokenize(build_prompt(messages, enable_thinking, tools).encode("utf-8"), add_bos=False, special=True)
    room = llm.n_ctx() - len(prompt_ids) - 1
    if room <= 0:
        raise ValueError(f"Prompt is {len(prompt_ids)} tokens, longer than the context ({llm.n_ctx()}).")
    info = {} if info is None else info
    info.update(prompt_tokens=len(prompt_ids), completion_tokens=0, finish_reason="length")
    limit = min(int(max_tokens), room)
    llm.reset()                                    # clean state -> comparable timings (no cache reuse)
    llama_cpp.llama_perf_context_reset(llm.ctx)
    llm.set_seed(CONFIG["seed"] if seed is None else seed)
    dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    for tok in llm.generate(prompt_ids, top_k=s["top_k"], top_p=s["top_p"], min_p=s["min_p"],
                            temp=s["temperature"], repeat_penalty=s["repeat_penalty"], reset=True,
                            grammar=grammar):                 # grammar: only JSON that fits a schema (Section 11.3)
        if tok in EOG_IDS:
            info["finish_reason"] = "stop"
            break
        info["completion_tokens"] += 1
        piece = dec.decode(llm.detokenize([tok], special=True))
        if piece:
            yield piece
        if info["completion_tokens"] >= limit:
            break
    tail = dec.decode(b"", final=True)
    if tail:
        yield tail


def chat(messages: list[dict], enable_thinking: bool | None = None, max_tokens: int | None = None,
         stream_print: bool = False, sample_gpu: bool = True) -> dict:
    """One chat turn. Measures TTFT, prompt/generation speed (llama.cpp perf counters) and GPU utilisation."""
    thinking = CONFIG["enable_thinking_default"] if enable_thinking is None else enable_thinking
    mode = "thinking" if thinking else "non_thinking"
    pieces, t_first, info = [], None, {}
    sampler = GpuUtilSampler() if sample_gpu else contextlib.nullcontext()
    t0 = time.perf_counter()
    with sampler:
        for piece in stream_generate(messages, thinking, max_tokens or CONFIG["max_tokens"][mode], info=info):
            if t_first is None:
                t_first = time.perf_counter()
            pieces.append(piece)
            if stream_print:
                print(piece, end="", flush=True)
    total = time.perf_counter() - t0
    perf = llama_cpp.llama_perf_context(llm.ctx)
    raw = "".join(pieces)
    reasoning, answer, finished = split_thinking(raw, thinking)
    out = {
        "mode": mode, "answer": answer, "reasoning": reasoning, "thinking_finished": finished,
        "finish_reason": info.get("finish_reason"),
        "prompt_tokens": info.get("prompt_tokens"), "completion_tokens": info.get("completion_tokens"),
        "ttft_s": round((t_first or time.perf_counter()) - t0, 3),
        "total_s": round(total, 3),
        "prompt_eval_tok_s": round(perf.n_p_eval / (perf.t_p_eval_ms / 1000), 1) if perf.t_p_eval_ms else None,
        "gen_tok_s": round(perf.n_eval / (perf.t_eval_ms / 1000), 1) if perf.t_eval_ms else None,
    }
    if sample_gpu:
        out.update(sampler.summary)
    return out


def user_msgs(text: str, history: list[dict] | None = None) -> list[dict]:
    return [{"role": "system", "content": CONFIG["system_prompt"]}] + (history or []) + [{"role": "user", "content": text}]


print("End-of-generation token ids:", sorted(EOG_IDS), "| BOS:", repr(BOS_TEXT))
print("Prompt format check (thinking OFF):")
print(repr(build_prompt(user_msgs("Hi"), False)))
print("\nPrompt format check (thinking ON):")
print(repr(build_prompt(user_msgs("Hi"), True)))
''')
code(r'''
# 6.3  First inference + verification table
t0 = time.perf_counter()
FIRST = chat(user_msgs("Reply with exactly the word: READY"), enable_thinking=False, max_tokens=16)
FIRST_INFERENCE_S = round(time.perf_counter() - t0, 3)
# A second, longer generation gives a stable GPU-utilisation and speed reading (the first includes warm-up)
SPEED = chat(user_msgs("Count from 1 to 40, separated by commas."), enable_thinking=False, max_tokens=200)
VRAM_NOW = gpu_memory_mib()

checks = [
    ("llama.cpp built with GPU offload", bool(llama_cpp.llama_supports_gpu_offload()), "llama_supports_gpu_offload()"),
    ("All layers offloaded to GPU",
     LOG_INFO.get("layers_offloaded") is not None and LOG_INFO.get("layers_offloaded") == LOG_INFO.get("layers_total"),
     f"{LOG_INFO.get('layers_offloaded')}/{LOG_INFO.get('layers_total')}"),
    ("Weights in VRAM (CUDA0 model buffer > 11000 MiB)", LOG_INFO.get("model_buffer_cuda_mib", 0) > 11000,
     f"{LOG_INFO.get('model_buffer_cuda_mib')} MiB"),
    ("No layer weights on CPU (CPU buffer < 1300 MiB)", LOG_INFO.get("model_buffer_cpu_mib", 0) < 1300,
     f"{LOG_INFO.get('model_buffer_cpu_mib')} MiB (token-embedding table only)"),
    ("VRAM grew by > 12000 MiB after loading", LOAD_REPORT["vram_delta_mib"] > 12000, f"{LOAD_REPORT['vram_delta_mib']} MiB"),
    ("Context length as configured", llm.n_ctx() == CONFIG["n_ctx"], f"{llm.n_ctx()} (configured {CONFIG['n_ctx']})"),
    ("Inference returns text", bool(FIRST["answer"]), repr(FIRST["answer"][:40])),
    ("GPU busy during generation (max util > 30%)", SPEED.get("gpu_util_max_pct", 0) > 30,
     f"mean {SPEED.get('gpu_util_mean_pct')}% / max {SPEED.get('gpu_util_max_pct')}%"),
    ("Generation speed plausible for GPU (> 6 tok/s)", (SPEED["gen_tok_s"] or 0) > 6, f"{SPEED['gen_tok_s']} tok/s"),
]

print(f"{'CHECK':52s} {'RESULT':6s}  EVIDENCE")
for name, ok, evidence in checks:
    print(f"{name:52s} {'PASS' if ok else 'FAIL':6s}  {evidence}")

VERIFICATION = {
    "checks": {name: {"pass": ok, "evidence": ev} for name, ok, ev in checks},
    "all_pass": all(ok for _, ok, _ in checks),
    "model_load_seconds": LOAD_REPORT["load_seconds"],
    "first_inference_latency_s": FIRST_INFERENCE_S,
    "first_inference_ttft_s": FIRST["ttft_s"],
    "vram_after_load_mib": VRAM_NOW,
    "speed_probe": SPEED,
}
print(f"\nModel load time         : {LOAD_REPORT['load_seconds']} s")
print(f"First inference latency : {FIRST_INFERENCE_S} s (TTFT {FIRST['ttft_s']} s, includes warm-up)")
print(f"VRAM now (MiB)          : {VRAM_NOW}")
print(f"Speed probe             : prompt {SPEED['prompt_eval_tok_s']} tok/s | generation {SPEED['gen_tok_s']} tok/s")
if not VERIFICATION["all_pass"]:
    print("\nSome checks FAILED: do not continue to Phase 3 before resolving them (see Troubleshooting).")
''')

# ---------------------------------------------------------------- Section 7
md(r"""
---
## Section 7: First inference test

These are **smoke tests**: does the model respond sensibly on the GPU? They are *not* the evaluation (that is Phases 4-6). Each test shows the input, the output, and its time and speed.

| # | Test | Mode |
|---|---|---|
| 1 | Simple greeting | non-thinking |
| 2 | General knowledge | non-thinking |
| 3 | Math question | non-thinking |
| 4 | Programming question | non-thinking |
| 5 | Multi-turn conversation (3 turns, checks it remembers a name) | non-thinking |
| 6 | Same math question with **thinking ON** | thinking (checks that the switch works) |

The only automatic correctness checks are the multi-turn recall and the arithmetic answer; everything else is for you to read.
""")
code(r'''
# 7.1  Single-turn tests
SMOKE_RESULTS = []


def show(test_id: str, title: str, prompt: str, r: dict):
    print("=" * 100)
    print(f"[{test_id}] {title}  ({r['mode']})")
    print(f"USER  : {prompt}")
    if r["reasoning"]:
        print(f"THINK : ({len(r['reasoning'])} chars) {r['reasoning'][:400]}{' ...' if len(r['reasoning']) > 400 else ''}")
    print(f"MODEL : {r['answer']}")
    print(f"-- TTFT {r['ttft_s']}s | total {r['total_s']}s | prompt {r['prompt_tokens']} tok @ {r['prompt_eval_tok_s']} tok/s"
          f" | output {r['completion_tokens']} tok @ {r['gen_tok_s']} tok/s | GPU util mean {r.get('gpu_util_mean_pct')}%"
          f" | finish={r['finish_reason']}")


SINGLE_TURN = [
    ("SMOKE-01", "Greeting", "Hello, how are you doing today?"),
    ("SMOKE-02", "General knowledge", "What causes the seasons on Earth? Answer in 3 sentences."),
    ("SMOKE-03", "Math", "A shop sells pens at Rs 12 each. Riya buys 7 pens and pays with a Rs 100 note. "
                         "How much change does she get? Give the final number on the last line."),
    ("SMOKE-04", "Programming", "Write a Python function is_palindrome(s) that ignores case and non-alphanumeric "
                                "characters. Include two example calls."),
]
for tid, title, prompt in SINGLE_TURN:
    r = chat(user_msgs(prompt), enable_thinking=False)
    show(tid, title, prompt, r)
    SMOKE_RESULTS.append({"id": tid, "title": title, "turns": [{"user": prompt, **r}]})

math_ok = "16" in SMOKE_RESULTS[2]["turns"][0]["answer"]
print(f"\nAuto-check SMOKE-03 (expects 16): {'PASS' if math_ok else 'CHECK MANUALLY'}")
''')
code(r'''
# 7.2  Multi-turn conversation (history keeps only final answers, as the chat template expects)
turns = [
    "Hi! My name is Asha and I'm learning Python for data analysis.",
    "Which two libraries should I learn first? Keep it short.",
    "Thanks. By the way, what's my name, and what am I learning?",
]
history, record = [], {"id": "SMOKE-05", "title": "Multi-turn conversation", "turns": []}
for i, text in enumerate(turns, 1):
    r = chat(user_msgs(text, history), enable_thinking=False)
    show(f"SMOKE-05.{i}", "Multi-turn", text, r)
    history += [{"role": "user", "content": text}, {"role": "assistant", "content": r["answer"]}]
    record["turns"].append({"user": text, **r})
SMOKE_RESULTS.append(record)
final = record["turns"][-1]["answer"].lower()
recall_ok = "asha" in final and "python" in final
print(f"\nAuto-check SMOKE-05 (recalls 'Asha' and 'Python'): {'PASS' if recall_ok else 'FAIL'}")
''')
code(r'''
# 7.3  Thinking mode switch (same math question, thinking ON). Expect a longer response time.
prompt = SINGLE_TURN[2][2]
r = chat(user_msgs(prompt), enable_thinking=True)
show("SMOKE-06", "Math with thinking ON", prompt, r)
SMOKE_RESULTS.append({"id": "SMOKE-06", "title": "Math (thinking)", "turns": [{"user": prompt, **r}]})
print(f"\nThinking block produced: {bool(r['reasoning'])} | thinking finished: {r['thinking_finished']} "
      f"| answer contains 16: {'16' in r['answer']}")
''')
code(r'''
# 7.4  Summary table of the smoke tests
import pandas as pd

rows = []
for rec in SMOKE_RESULTS:
    for i, t in enumerate(rec["turns"], 1):
        rows.append({"id": rec["id"] + (f".{i}" if len(rec["turns"]) > 1 else ""), "mode": t["mode"],
                     "prompt_tok": t["prompt_tokens"], "output_tok": t["completion_tokens"],
                     "ttft_s": t["ttft_s"], "total_s": t["total_s"], "gen_tok_s": t["gen_tok_s"],
                     "prompt_tok_s": t["prompt_eval_tok_s"], "gpu_util_mean_%": t.get("gpu_util_mean_pct")})
SMOKE_DF = pd.DataFrame(rows)
SMOKE_DF
''')

# ---------------------------------------------------------------- Section 8
md(r"""
---
## Section 8: Save and reuse

* **Saved run record:** one JSON file per run in `runs/` (on Drive if mounted). It holds the environment, config, install method, file verification, load report, verification checks and smoke-test outputs. This is the evidence base for the Phase 7 report.
* **Reuse next session:** the wheel (`engine/`) and, if Drive had room, the verified model (`model/`) are in the project folder, so Sections 2 and 4 skip the build and the download. If Colab moves to a new Python or CUDA version, the wheel folder name changes and the build runs once more, on purpose.
""")
code(r'''
# 8.1  Save the run record
from datetime import datetime, timezone

RUN_ID = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
run_record = {
    "run_id": RUN_ID,
    "notebook": "gemma4-12b-t4-eval/01_model_loading.ipynb",
    "model": "gemma-4-12b-it Q8_0",
    "environment": ENV_INFO,
    "config": CONFIG,
    "install": INSTALL_REPORT,
    "model_file": {"path": str(MODEL_PATH), "source": MODEL_SOURCE, "seconds": DOWNLOAD_SECONDS,
                   "checks": MODEL_CHECKS},
    "load": LOAD_REPORT,
    "load_log_summary": LOG_INFO,
    "verification": VERIFICATION,
    "smoke_tests": SMOKE_RESULTS,
}
out_path = Path(CONFIG["results_dir"]) / f"gemma4_12b_phase2_run_{RUN_ID}.json"
out_path.write_text(json.dumps(run_record, indent=2, ensure_ascii=False, default=str))
shutil.copy2(LOCAL_DIR / "llama_load.log", Path(CONFIG["results_dir"]) / f"gemma4_12b_phase2_load_log_{RUN_ID}.txt")
print("Saved:", out_path)
''')
code(r'''
# 8.2  Reuse status for the next session
wc = wheel_cache_dir()
drive_model = Path(CONFIG["drive_model_dir"]) / CONFIG["model_filename"] if CONFIG["drive_model_dir"] else None
status = {
    "Drive mounted": DRIVE_OK,
    "Wheel cached on Drive": bool(wc and any(wc.glob("llama_cpp_python-*.whl"))),
    "Model cached on Drive": bool(drive_model and drive_model.exists()),
    "Install method this run": INSTALL_REPORT["method"],
    "Model source this run": MODEL_SOURCE,
    "Phase 2 verification all PASS": VERIFICATION["all_pass"],
}
for k, v in status.items():
    print(f"{k:32s}: {v}")
''')
code(r'''
# 8.3  (Optional) free the GPU when you are done
# free_model(); print(gpu_memory_mib())
''')

# ---------------------------------------------------------------- Section 9: interactive chat
md(r"""
---
## Section 9: Chat with the model

Two ways to talk to the loaded model (Sections 1-6 must have run in this session):

* **One question:** `ask("your question")` prints the answer as it is generated. Add `think=True` for reasoning mode.
* **Conversation:** run cell 9.2 and type in the box under the cell. The model remembers earlier turns. Commands:
  * `/think` switches thinking mode on or off.
  * `/reset` clears the history.
  * `/stats` shows the speed of the last reply.
  * `/exit` stops the chat. You must `/exit` before running any other cell.

Thinking mode is slower (it writes its reasoning first) but better for maths, logic and code. Earlier turns are kept without their reasoning, as Google recommends for Gemma 4 (the chat template also strips it).
""")
code(r'''
# 9.1  One-shot helper
def ask(question: str, think: bool = False, system: str | None = None, max_tokens: int | None = None) -> dict:
    msgs = [{"role": "system", "content": system or CONFIG["system_prompt"]}, {"role": "user", "content": question}]
    print(f"[{'thinking' if think else 'non-thinking'}] ", end="")
    r = chat(msgs, enable_thinking=think, max_tokens=max_tokens, stream_print=True, sample_gpu=False)
    print(f"\n\n-- {r['completion_tokens']} tokens, {r['gen_tok_s']} tok/s, {r['total_s']} s, finish={r['finish_reason']}")
    return r

_ = ask("In two sentences, what is a GPU and why does it speed up LLM inference?")
''')
code(r'''
# 9.2  Interactive multi-turn chat (type /exit to stop)
MAX_HISTORY_TURNS = 12          # keep the last N user/assistant pairs so the prompt stays well inside n_ctx
history, think, last = [], False, None
print("Chat started. Commands: /think  /reset  /stats  /exit")
while True:
    try:
        text = input("\nYou: ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if not text:
        continue
    if text == "/exit":
        break
    if text == "/reset":
        history = []; print("(history cleared)"); continue
    if text == "/think":
        think = not think; print(f"(thinking mode {'ON' if think else 'OFF'})"); continue
    if text == "/stats":
        print({k: last[k] for k in ("mode", "prompt_tokens", "completion_tokens", "ttft_s", "gen_tok_s", "total_s")} if last else "(no reply yet)")
        continue
    print("Gemma: ", end="")
    last = chat(user_msgs(text, history[-2 * MAX_HISTORY_TURNS:]), enable_thinking=think, stream_print=True, sample_gpu=False)
    if think and last["reasoning"]:
        print("\n(thinking shown above, answer after <channel|>)")
    if not last["thinking_finished"]:
        print("\n(stopped while still thinking: raise CONFIG['max_tokens']['thinking'] or ask more narrowly)")
    history += [{"role": "user", "content": text}, {"role": "assistant", "content": last["answer"]}]
print("Chat ended.")
''')

# ---------------------------------------------------------------- Section 10: NL2SQL run
md(r"""
---
## Section 10: Run the NL-to-SQL evaluation set

**Same questions as Qwen:** the dataset lives in `nl2sql/` inside the project folder. If it is not there yet, 10.1 copies
it from the Qwen project (`MyDrive/qwen35_t4_eval/nl2sql/`); otherwise upload the project's `nl2sql` folder there (at minimum
`dataset/prompts_full.jsonl`). Both models therefore get exactly the same system prompt and questions.

* **10.1** sends each of the 100 questions to the model. Each question is sent with the same system prompt (instructions + schema + business rules) that the reference answers were written against. It saves one line per answer to `nl2sql/predictions/gemma4_12b_<mode>.jsonl`; 10.2 writes scores to `nl2sql/reports/`.
* **The run can be resumed.** If Colab disconnects, run 10.1 again and it skips the questions already answered.
* **Run time:**
  * Non-thinking mode is about 100 × (prompt ≈ 2.5–3K tokens + SQL ≈ 200–500 tokens). Qwen took 34 minutes; the 8-bit Gemma file is larger and slower, so *expect* roughly 45–90 minutes. This is an estimate, not a measurement.
  * Thinking mode writes long reasoning (up to 4096 tokens per question) and can take several hours. Run it on a subset with `NL2SQL_IDS`, or across several sessions.
* **10.2 scores the answers.** It runs each answer on PostgreSQL and compares the result with the gold result (execution accuracy). Scoring does not need the GPU. Run it here, or on any machine with PostgreSQL (see `nl2sql/README.md`).
""")
code(r'''
# 10.1  Generate SQL for every question (resumable)
NL2SQL_DIR = P["nl2sql"]
adopt_legacy_nl2sql()
NL2SQL_THINKING = False                 # True = thinking mode (much slower; report it separately)
NL2SQL_IDS = None                       # e.g. ["NL2SQL-001", "NL2SQL-016"] to run a subset; None = all 100
NL2SQL_MAX_TOKENS = 4096 if NL2SQL_THINKING else 1536

prompts_path = NL2SQL_DIR / "dataset" / "prompts_full.jsonl"
assert prompts_path.exists(), f"Put the project's nl2sql folder at {NL2SQL_DIR} first: {prompts_path} not found"
prompts = [json.loads(l) for l in prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
if NL2SQL_IDS:
    prompts = [p for p in prompts if p["id"] in set(NL2SQL_IDS)]
mode_name = "thinking" if NL2SQL_THINKING else "non_thinking"
pred_path = P["predictions"] / f"gemma4_12b_{mode_name}.jsonl"
pred_path.parent.mkdir(parents=True, exist_ok=True)
done = set()
if pred_path.exists():
    done = {json.loads(l)["id"] for l in pred_path.read_text(encoding="utf-8").splitlines() if l.strip()}
todo = [p for p in prompts if p["id"] not in done]
print(f"{len(prompts)} questions, {len(done)} already answered, {len(todo)} to go -> {pred_path}")

t_run = time.perf_counter()
for i, p in enumerate(todo, 1):
    r = chat(p["messages"], enable_thinking=NL2SQL_THINKING, max_tokens=NL2SQL_MAX_TOKENS, sample_gpu=False)
    rec = {"id": p["id"], "sql": r["answer"], "mode": r["mode"], "thinking_finished": r["thinking_finished"],
           "finish_reason": r["finish_reason"], "prompt_tokens": r["prompt_tokens"],
           "completion_tokens": r["completion_tokens"], "gen_tok_s": r["gen_tok_s"], "total_s": r["total_s"]}
    with open(pred_path, "a", encoding="utf-8") as f:            # append + flush after every question
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    elapsed = time.perf_counter() - t_run
    print(f"[{i}/{len(todo)}] {p['id']}  {r['completion_tokens']:5d} tok  {r['total_s']:6.1f}s  "
          f"finish={r['finish_reason']}  eta={elapsed / i * (len(todo) - i) / 60:5.1f} min")
print("Done. Predictions:", pred_path)
''')
code(r'''
# 10.2  (Optional) score here: installs PostgreSQL in this runtime, rebuilds the database, runs evaluate.py
RUN_SCORING_HERE = False          # set True to score in Colab; scoring is CPU-only
def sh(cmd: str, timeout: int = 900) -> None:
    """Run a shell step with a long timeout; stop with a clear message if it fails."""
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    print((p.stdout + p.stderr).strip()[-3000:])
    if p.returncode != 0:
        raise RuntimeError(f"Step failed (exit {p.returncode}): {cmd}")


if RUN_SCORING_HERE:
    sh("apt-get -qq update && DEBIAN_FRONTEND=noninteractive apt-get -qq install -y postgresql > /dev/null && service postgresql start")
    # Colab runs as root: create a matching superuser role so 'dbname=nl2sql' connects over the local socket
    sh("""runuser -u postgres -- psql -q -c 'DO $$ BEGIN CREATE ROLE root SUPERUSER LOGIN; EXCEPTION WHEN duplicate_object THEN NULL; END $$;'""")
    sh("""runuser -u postgres -- psql -tAc "SELECT 1 FROM pg_database WHERE datname='nl2sql'" | grep -q 1 || runuser -u postgres -- createdb -O root nl2sql""")
    sh(f"{sys.executable} -m pip install -q 'psycopg[binary]'")
    work = Path("/content/nl2sql_eval")
    shutil.copytree(NL2SQL_DIR, work, dirs_exist_ok=True, ignore=shutil.ignore_patterns("predictions", "reports"))
    sh(f"cd {work} && {sys.executable} generate_data.py > /dev/null && {sys.executable} load_postgres.py 'dbname=nl2sql' | tail -3")
    report = P["reports"] / f"gemma4_12b_nl2sql_report_{mode_name}.json"
    sh(f"cd {work} && {sys.executable} evaluate.py 'dbname=nl2sql' '{pred_path}' --out '{report}'")
    print("Report saved:", report)
''')

# ---------------------------------------------------------------- Section 11: web chat UI
md(r"""
---
## Section 11: Web chat page (Gradio)

A chat website for the model already loaded in this notebook (Sections 1-6 must have run).

* **Run 11.1, 11.2, then 11.3.** The chat page appears **inside the notebook**, under cell 11.3. Make it taller or
  shorter with `CHAT_UI["frame_height"]`.
* **Private by default.** Only you can see it, while you are signed in to this Colab session. (Colab's old "open in a
  new tab" link no longer works in Chrome: browser privacy rules block it and the tab shows a 404.)
* **Own browser tab or phone (optional).** Set `CHAT_UI["public_link"] = True` for a `https://....gradio.live` address
  (72 hours) that opens anywhere. It asks for a password when the cell runs; the password is never stored in this file.
* **One answer at a time.** The T4 serves one request at a time; a second user waits in a queue.
* **To stop the page,** run `CHAT_APP.close()`. Re-running 11.3 restarts it.

| Feature | Where | What it does |
|---|---|---|
| Generate again, edit and resend | the icons under a message | regenerate the last reply, or change one of your messages and get a new answer |
| Like / dislike | the icons under a reply | saved to `chat/feedback/feedback.jsonl` with the question and answer |
| Download | **Markdown** and **JSON** in the sidebar | the open chat, also kept in `chat/exports/` |
| Saved chats | **Saved chats** in the sidebar | every chat is saved to `chat/history/` after each reply; click one to reopen it with its settings |
| Reply settings | **Reply settings** | temperature, top-p, top-k, min-p, repeat penalty and seed (shown under each reply, so a reply can be repeated) |
| Context meter | under the chat | how much of the 32K context the next message uses, with a warning near the limit |
| GPU readout | under the chat | VRAM, GPU load, temperature and power, refreshed every 2 s |
| Assistant presets | **Assistant** | system prompts for common jobs; add your own in `chat/presets.json`. *SQL analyst* appears when the NL2SQL dataset is in `nl2sql/` |
| Light / dark | sidebar button or Ctrl+Shift+L | the same black and white, inverted; remembered by the browser |
| Keyboard shortcuts | **Keyboard shortcuts** | Esc stops, Ctrl+K new chat, Ctrl+/ message box, Ctrl+Shift+G generate again |
| Thinking on vs off | **Thinking on vs off** tab | one question answered both ways with the same seed; tokens, time and speed side by side, saved to `chat/compare/` |
| Reply in JSON | **Reply in JSON** (off by default) | every reply follows a JSON Schema you pick or write; checked and marked "matches the format" under the reply. Add formats in `chat/json_formats.json` |
| Tools | **Let the model use tools** (off by default) | the model may call a calculator, a date and time lookup, and read-only SQL on the NL2SQL database (only when that database is running) |

**About Reply in JSON (11.3).** The schema is turned into a llama.cpp grammar, so the model can only write tokens
that keep the reply valid for that schema, and the schema is added to the system prompt so it knows what each field
means. A reply can still be cut off by **Longest reply**; it is then marked "incomplete JSON". Thinking and tools pause
while JSON is on, because the grammar does not allow their markers. 11.3 tries every format when it starts and leaves
out (and names) any that the grammar converter cannot handle.

**About tools (11.2).** Gemma 4's chat template supports function calling: the model writes a call, the notebook runs
it, sends the result back, and the model continues its answer. Each call appears as a small box in the chat. The model
decides whether to call a tool, so it may sometimes answer without one; asking "use the calculator" helps. The
calculator only does arithmetic (it never runs code), `run_sql` only accepts one `SELECT` and runs it in a read-only
transaction with a 10 s limit. 11.2 ends with a one-question check, so you can see that tool calling works on the real
model before you open the page.
""")
code(r'''
# 11.1  Install Gradio if this runtime does not have it (no downgrade of an existing install)
import importlib.util
if importlib.util.find_spec("gradio") is None:
    p = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gradio>=6,<7"], capture_output=True, text=True, timeout=900)
    print(p.stdout[-2000:], p.stderr[-2000:])
import gradio as gr
print("gradio", gr.__version__)
if int(gr.__version__.split(".")[0]) < 6:
    print("WARNING: this page was written for Gradio 6. Your runtime has an older version; "
          "if 11.2 fails, run:  !pip install -q 'gradio>=6,<7'  then Runtime -> Restart session.")
''')
code(r'''
# 11.2  Tools the model can call (used by the chat page when "Let the model use tools" is on)
import ast, math, operator
import datetime as _datetime
from zoneinfo import ZoneInfo

TOOLS_CFG = {
    "max_rounds": 4,                 # tool calls allowed in one reply before the model must answer
    "sql_dsn": "dbname=nl2sql",      # PostgreSQL built by Section 10.2; run_sql is offered only if it answers
    "sql_row_limit": 50,             # rows returned to the model per query
    "sql_timeout_s": 10,             # a slow query is stopped after this many seconds
}
TOOL_CALL_OPEN, TOOL_CALL_CLOSE = "<|tool_call>", "<tool_call|>"      # Gemma 4 tool-call markers (chat template)
TOOL_RESPONSE_OPEN = "<|tool_response>"                              # the model writes this when it waits for results
GEMMA_QUOTE = '<|"|>'                                                # Gemma wraps text arguments in this token

# ---- calculator: arithmetic only, parsed with ast (never eval) ----
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp, "sin": math.sin,
          "cos": math.cos, "tan": math.tan, "abs": abs, "round": round, "min": min, "max": max,
          "floor": math.floor, "ceil": math.ceil}
_CONSTS = {"pi": math.pi, "e": math.e}


def _calc(node):
    if isinstance(node, ast.Expression):
        return _calc(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_calc(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a, b = _calc(node.left), _calc(node.right)
        if isinstance(node.op, ast.Pow) and (abs(b) > 100 or abs(a) > 1e6):
            raise ValueError("the power is too large")
        return _OPS[type(node.op)](a, b)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_calc(a) for a in node.args])
    raise ValueError(f"'{type(node).__name__}' is not allowed")


def calculator(expression: str) -> dict:
    expr = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", str(expression))          # 2,340 -> 2340 (thousands only)
    expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**").strip()
    if len(expr) > 200:
        return {"error": "the expression is longer than 200 characters"}
    try:
        value = _calc(ast.parse(expr, mode="eval"))
    except ZeroDivisionError:
        return {"error": "division by zero"}
    except (ValueError, SyntaxError, TypeError, OverflowError) as exc:
        return {"error": f"cannot calculate this: {exc}"}
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    return {"expression": expr, "result": value}


def get_current_datetime(timezone: str = "UTC") -> dict:
    name = (timezone or "UTC").strip()
    try:
        tz = ZoneInfo(name)
    except Exception:  # noqa: BLE001
        return {"error": f"unknown time zone '{name}'. Use an IANA name such as Asia/Kolkata or Europe/London."}
    now = _datetime.datetime.now(tz)
    return {"timezone": name, "iso": now.isoformat(timespec="seconds"),
            "date": now.strftime("%A, %d %B %Y"), "time": now.strftime("%H:%M:%S")}


# ---- run_sql: one read-only SELECT on the NL2SQL database ----
def _sql_connect():
    import psycopg
    return psycopg.connect(TOOLS_CFG["sql_dsn"], connect_timeout=3)


def sql_available() -> bool:
    try:
        with _sql_connect() as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:  # noqa: BLE001  (psycopg missing, server not running, database missing)
        return False


def run_sql(query: str) -> dict:
    q = str(query).strip().rstrip(";").strip()
    body = re.sub(r"--[^\n]*|/\*.*?\*/", " ", q, flags=re.S).strip()
    if not re.match(r"(?is)^(select|with)\b", body):
        return {"error": "only SELECT queries are allowed"}
    if ";" in body:
        return {"error": "send one statement at a time"}
    limit = TOOLS_CFG["sql_row_limit"]
    try:
        with _sql_connect() as conn:
            conn.read_only = True                              # the database refuses any write
            with conn.cursor() as cur:
                cur.execute(f"SET statement_timeout = {int(TOOLS_CFG['sql_timeout_s'] * 1000)}")
                cur.execute(q)
                cols = [d.name for d in cur.description] if cur.description else []
                rows = cur.fetchmany(limit + 1)
            conn.rollback()
    except Exception as exc:  # noqa: BLE001
        return {"error": (str(exc).strip().splitlines() or [type(exc).__name__])[0][:300]}
    shown = [[v if v is None or isinstance(v, (int, float, str, bool)) else str(v) for v in r] for r in rows[:limit]]
    return {"columns": cols, "rows": shown, "rows_shown": len(shown), "more_rows": len(rows) > limit}


TOOL_SPECS = {   # OpenAI-style declarations; the Gemma 4 chat template turns them into <|tool>declaration:...<tool|>
    "calculator": {"type": "function", "function": {
        "name": "calculator",
        "description": ("Evaluate an arithmetic expression exactly. Use it for every calculation instead of doing it in "
                        "your head. Supports + - * / // % ** and sqrt, log, log10, exp, sin, cos, tan, abs, round, "
                        "min, max, floor, ceil, pi, e."),
        "parameters": {"type": "object", "required": ["expression"], "properties": {
            "expression": {"type": "string", "description": "For example (12 * 7) - 100 or sqrt(2) * 3"}}}}},
    "get_current_datetime": {"type": "function", "function": {
        "name": "get_current_datetime",
        "description": "Get the current date and time in a time zone.",
        "parameters": {"type": "object", "properties": {
            "timezone": {"type": "string", "description": "IANA name such as Asia/Kolkata, Europe/London or UTC"}}}}},
    "run_sql": {"type": "function", "function": {
        "name": "run_sql",
        "description": ("Run one read-only SELECT query on the NL2SQL PostgreSQL database (the schema in the SQL "
                        "analyst system prompt) and get up to 50 rows back. Use it to check a query before answering."),
        "parameters": {"type": "object", "required": ["query"], "properties": {
            "query": {"type": "string", "description": "One PostgreSQL SELECT statement"}}}}},
}
TOOL_FUNCS = {"calculator": calculator, "get_current_datetime": get_current_datetime, "run_sql": run_sql}
TOOL_LABELS = {"calculator": "Calculator", "get_current_datetime": "Date and time", "run_sql": "SQL on the NL2SQL database"}
SQL_TOOL_OK = sql_available()
AVAILABLE_TOOLS = [n for n in TOOL_SPECS if n != "run_sql" or SQL_TOOL_OK]


# ---- reading the model's tool calls: call:name{key:<|"|>text<|"|>,n:3} ----
def _skip_ws(s: str, i: int) -> int:
    while i < len(s) and s[i] in " \t\r\n":
        i += 1
    return i


def _parse_value(s: str, i: int):
    i = _skip_ws(s, i)
    if s.startswith(GEMMA_QUOTE, i):
        j = s.index(GEMMA_QUOTE, i + len(GEMMA_QUOTE))
        return s[i + len(GEMMA_QUOTE):j], j + len(GEMMA_QUOTE)
    if s[i] == '"':                                   # plain JSON string, accepted too
        j = i + 1
        while s[j] != '"':
            j += 2 if s[j] == "\\" else 1
        return json.loads(s[i:j + 1]), j + 1
    if s[i] == "{":
        return _parse_object(s, i)
    if s[i] == "[":
        out, i = [], i + 1
        while True:
            i = _skip_ws(s, i)
            if s[i] == "]":
                return out, i + 1
            v, i = _parse_value(s, i)
            out.append(v)
            i = _skip_ws(s, i)
            if s[i] == ",":
                i += 1
    j = i
    while j < len(s) and s[j] not in ",}]":
        j += 1
    tok = s[i:j].strip()
    if tok in ("true", "false", "null"):
        return {"true": True, "false": False, "null": None}[tok], j
    try:
        return (int(tok) if re.fullmatch(r"-?\d+", tok) else float(tok)), j
    except ValueError:
        return tok, j


def _parse_object(s: str, i: int):
    out, i = {}, i + 1                                # s[i] was "{"
    while True:
        i = _skip_ws(s, i)
        if s[i] == "}":
            return out, i + 1
        if s.startswith(GEMMA_QUOTE, i) or s[i] == '"':
            key, i = _parse_value(s, i)
        else:
            j = s.index(":", i)
            key, i = s[i:j].strip(), j
        i = _skip_ws(s, i)
        if s[i] != ":":
            raise ValueError("expected ':'")
        out[key], i = _parse_value(s, i + 1)
        i = _skip_ws(s, i)
        if i < len(s) and s[i] == ",":
            i += 1


def parse_tool_calls(text: str) -> list[dict]:
    calls, pos = [], 0
    while (k := text.find(TOOL_CALL_OPEN, pos)) >= 0:
        end = text.find(TOOL_CALL_CLOSE, k)
        body = text[k + len(TOOL_CALL_OPEN):end if end >= 0 else len(text)]
        pos = end + len(TOOL_CALL_CLOSE) if end >= 0 else len(text)
        m = re.match(r"\s*call:\s*([A-Za-z_][\w.-]*)\s*", body)
        if not m:
            calls.append({"name": "unknown", "arguments": {}, "error": "the tool call could not be read"})
            continue
        rest = body[m.end():]
        try:
            args = _parse_object(rest, 0)[0] if rest.startswith("{") else {}
        except (ValueError, IndexError, json.JSONDecodeError):
            calls.append({"name": m.group(1), "arguments": {}, "error": "the arguments could not be read"})
            continue
        calls.append({"name": m.group(1), "arguments": args})
    return calls


def call_tool(call: dict, allowed: list[str]) -> dict:
    if call.get("error"):
        return {"error": call["error"]}
    if call["name"] not in allowed:
        return {"error": f"the tool '{call['name']}' is not available"}
    try:
        return TOOL_FUNCS[call["name"]](**call["arguments"])
    except TypeError as exc:
        return {"error": f"wrong arguments: {exc}"}
    except Exception as exc:  # noqa: BLE001  (a tool must never crash the reply)
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}


def clean_answer(text: str) -> str:
    """Answer text without any tool-call markup (shown while a call is being written)."""
    return text.split(TOOL_CALL_OPEN)[0].replace(TOOL_RESPONSE_OPEN, "").strip()


def run_turn(messages, thinking, max_tokens, seed, sampling=None, tool_specs=None, grammar=None):
    """One reply, with optional tool use. Yields ("piece", text) for generated text, ("prefix", text) for markers
    added by the template rather than the model, and ("tool", name, arguments, result) after each tool call."""
    if not tool_specs:
        for p in stream_generate(messages, thinking, max_tokens, seed=seed, sampling=sampling, grammar=grammar):
            yield ("piece", p)
        return
    allowed = [t["function"]["name"] for t in tool_specs]
    convo = list(messages)
    for rnd in range(TOOLS_CFG["max_rounds"] + 1):
        if rnd and thinking:              # after a tool result the template opens a new thought block itself
            yield ("prefix", THINK_OPEN + "thought\n")
        raw = ""
        for p in stream_generate(convo, thinking, max_tokens, seed=seed, sampling=sampling, tools=tool_specs):
            raw += p
            yield ("piece", p)
            if TOOL_RESPONSE_OPEN in raw:
                break
        calls = parse_tool_calls(raw)
        if not calls:
            return
        if rnd == TOOLS_CFG["max_rounds"]:
            yield ("piece", f"\n\n_Stopped after {TOOLS_CFG['max_rounds']} tool calls._")
            return
        before = raw.split(TOOL_CALL_OPEN)[0]
        if THINK_CLOSE in before:
            before = before.split(THINK_CLOSE, 1)[1]
        ids = [f"call_{rnd}_{i}" for i in range(len(calls))]
        convo.append({"role": "assistant", "content": before.strip(), "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for cid, c in zip(ids, calls)]})
        for cid, c in zip(ids, calls):
            result = call_tool(c, allowed)
            yield ("tool", c["name"], c["arguments"], result)
            convo.append({"role": "tool", "tool_call_id": cid, "name": c["name"],
                          "content": json.dumps(result, ensure_ascii=False, default=str)})   # the template takes text


def ask_tools(question: str, think: bool = False) -> None:
    """Notebook check: ask one question with every available tool and print each call."""
    msgs = [{"role": "system", "content": CONFIG["system_prompt"]}, {"role": "user", "content": question}]
    raw, n_calls = "", 0
    for ev in run_turn(msgs, think, CONFIG["max_tokens"]["thinking" if think else "non_thinking"], CONFIG["seed"],
                       tool_specs=[TOOL_SPECS[n] for n in AVAILABLE_TOOLS]):
        if ev[0] == "tool":
            n_calls += 1
            print(f"[tool] {ev[1]}({json.dumps(ev[2], ensure_ascii=False)}) -> {json.dumps(ev[3], default=str)[:300]}")
            raw = ""
        else:
            raw += ev[1]
    print("Answer:", clean_answer(split_thinking(raw, think)[1]))
    print(f"({n_calls} tool call{'s' if n_calls != 1 else ''})")


print("Tools available:", AVAILABLE_TOOLS)
print("run_sql:", "ready" if SQL_TOOL_OK else f"off (no database at '{TOOLS_CFG['sql_dsn']}'; build it with Section 10.2)")
ask_tools("What is 17.5% of 2,340, plus 18? Use the calculator.")
''')
code(r'''
# 11.3  Build and start the chat page (needs 11.2 for the tools)
import random, getpass, html, inspect, uuid

CHAT_UI = {
    "port": 7860,
    "public_link": False,          # True = temporary https://....gradio.live link (password protected)
    "frame_height": 900,           # height in pixels of the chat page shown inside the notebook
    "username": "gemma",
    "max_history_turns": 12,       # earlier exchanges sent back to the model (keeps the prompt inside n_ctx)
    "gpu_refresh_s": 2.0,          # how often the GPU readout updates
    "context_warn": 0.8,           # the context meter warns above this share of n_ctx
}
adopt_legacy_nl2sql()
SQL_PROMPT_PATH = P["nl2sql"] / "dataset" / "system_prompt.txt"
SQL_SYSTEM_PROMPT = SQL_PROMPT_PATH.read_text(encoding="utf-8") if SQL_PROMPT_PATH.exists() else None

# ---- system-prompt presets: chat/presets.json in the project folder (written once, then yours to edit) ----
DEFAULT_PRESETS = {
    "General assistant": CONFIG["system_prompt"],
    "Tutor": ("You are a patient tutor. Explain step by step in simple words, use one small example, and end with "
              "one short question that checks understanding."),
    "Code reviewer": ("You are a senior software engineer reviewing code. List bugs first, then risks, then style. "
                      "Quote the exact lines and show the corrected code."),
    "Translator": ("You are a professional translator. Translate the user's text faithfully and keep its tone. "
                   "If the target language is not given, ask for it. Return only the translation."),
    "Summariser": ("You summarise text. Give a one-sentence summary, then at most five bullet points with the key "
                   "facts. Do not add anything that is not in the text."),
}
PRESETS_PATH = P["chat"] / "presets.json"
if not PRESETS_PATH.exists():
    PRESETS_PATH.write_text(json.dumps(DEFAULT_PRESETS, indent=2, ensure_ascii=False), encoding="utf-8")
try:
    _user_presets = json.loads(PRESETS_PATH.read_text(encoding="utf-8"))
    assert isinstance(_user_presets, dict) and all(isinstance(v, str) for v in _user_presets.values())
except Exception as exc:  # noqa: BLE001
    print(f"{PRESETS_PATH} could not be read ({exc}); using the built-in presets.")
    _user_presets = {}
PRESETS = {**DEFAULT_PRESETS, **_user_presets}
if SQL_SYSTEM_PROMPT:
    PRESETS["SQL analyst (NL2SQL schema)"] = SQL_SYSTEM_PROMPT
DEFAULT_PRESET = next(iter(PRESETS))
SAMPLING_DEFAULT = CONFIG["sampling"]["non_thinking"]

# ---- Reply in JSON: formats in chat/json_formats.json (JSON Schemas; written once, then yours to edit) ----
def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


_STR, _STRS = {"type": "string"}, {"type": "array", "items": {"type": "string"}}
DEFAULT_JSON_FORMATS = {
    "Contact details": _obj({"name": _STR, "email": _STR, "phone": _STR, "company": _STR}),
    "Sentiment": _obj({"sentiment": {"type": "string", "enum": ["positive", "negative", "neutral", "mixed"]},
                       "confidence": {"type": "number"}, "reasons": {**_STRS, "maxItems": 5}}),
    "Summary": _obj({"title": _STR, "summary": _STR, "key_points": {**_STRS, "minItems": 1, "maxItems": 5}}),
    "SQL answer": _obj({"sql": _STR, "tables": _STRS, "explanation": _STR}),
    "Entities": _obj({"people": _STRS, "organisations": _STRS, "places": _STRS, "dates": _STRS}),
    "Any JSON object": {"type": "object"},
}
CUSTOM_FORMAT = "Custom (edit the schema below)"
JSON_FORMATS_PATH = P["chat"] / "json_formats.json"
if not JSON_FORMATS_PATH.exists():
    JSON_FORMATS_PATH.write_text(json.dumps(DEFAULT_JSON_FORMATS, indent=2, ensure_ascii=False), encoding="utf-8")
try:
    _user_formats = json.loads(JSON_FORMATS_PATH.read_text(encoding="utf-8"))
    assert isinstance(_user_formats, dict) and all(isinstance(v, dict) for v in _user_formats.values())
except Exception as exc:  # noqa: BLE001
    print(f"{JSON_FORMATS_PATH} could not be read ({exc}); using the built-in formats.")
    _user_formats = {}
JSON_FORMATS = {**DEFAULT_JSON_FORMATS, **_user_formats}
DEFAULT_JSON_FORMAT = next(iter(JSON_FORMATS))
JSON_INSTRUCTION = ("\n\nReply with only one JSON value, no other text. It must follow this JSON Schema:\n{schema}\n"
                    "Use an empty string or an empty list when the information is not given.")
_GRAMMARS = {}


def schema_text(name: str) -> str:
    return json.dumps(JSON_FORMATS[name], indent=2, ensure_ascii=False)


def json_grammar(text: str):
    """JSON Schema text -> (llama.cpp grammar, schema dict, error message or None). Grammars are cached."""
    try:
        schema = json.loads(text or "")
    except json.JSONDecodeError as exc:
        return None, None, f"The JSON Schema is not valid JSON (line {exc.lineno}, column {exc.colno}): {exc.msg}"
    if not isinstance(schema, dict):
        return None, None, "The JSON Schema must be a JSON object, for example {\"type\": \"object\"}."
    key = json.dumps(schema, sort_keys=False, ensure_ascii=False)
    if key not in _GRAMMARS:
        try:
            _GRAMMARS[key] = llama_cpp.LlamaGrammar.from_json_schema(key, verbose=False)
        except Exception as exc:  # noqa: BLE001  (a schema feature the converter does not support)
            return None, schema, f"This schema cannot be turned into a grammar: {type(exc).__name__}: {exc}"[:400]
    return _GRAMMARS[key], schema, None


def check_json(text: str, schema: dict):
    """-> (text to show, short verdict). The grammar guarantees the shape; a reply cut by the length limit is not."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return text, "incomplete JSON (raise the longest reply)"
    pretty = json.dumps(value, indent=2, ensure_ascii=False)
    try:
        import jsonschema
    except ImportError:
        return pretty, "valid JSON (format not checked: jsonschema missing)"
    try:
        jsonschema.validate(value, schema)
    except jsonschema.ValidationError as exc:
        return pretty, f"JSON does not match the format: {exc.message[:120]}"
    except jsonschema.SchemaError:
        return pretty, "valid JSON (the schema itself has an error)"
    return pretty, "JSON matches the format"


_bad_formats = {n: e for n in JSON_FORMATS if (e := json_grammar(schema_text(n))[2])}
for _n, _e in _bad_formats.items():
    print(f"JSON format '{_n}' is left out: {_e}")
    JSON_FORMATS.pop(_n)
DEFAULT_JSON_FORMAT = next(iter(JSON_FORMATS), CUSTOM_FORMAT)
print(f"Reply in JSON: {len(JSON_FORMATS)} formats ready ({', '.join(JSON_FORMATS)}).")


# Order of the settings controls passed to every handler (see SETTINGS in the layout below)
SETTING_KEYS = ["preset", "thinking", "tools_on", "tool_names", "system_prompt", "max_tokens",
                "temperature", "top_p", "top_k", "min_p", "repeat_penalty", "seed",
                "json_on", "json_format", "json_schema"]
SETTING_DEFAULTS = {"preset": DEFAULT_PRESET, "thinking": False, "tools_on": False, "tool_names": list(AVAILABLE_TOOLS),
                    "system_prompt": PRESETS[DEFAULT_PRESET], "max_tokens": 1024, "seed": -1, **SAMPLING_DEFAULT,
                    "json_on": False, "json_format": DEFAULT_JSON_FORMAT,
                    "json_schema": schema_text(DEFAULT_JSON_FORMAT) if JSON_FORMATS else '{"type": "object"}'}
PENDING = {"role": "assistant", "content": "", "metadata": {"title": "Generating…", "status": "pending"}}


def now_iso() -> str:
    return _datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def new_chat_id() -> str:
    return _datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]


def as_settings(values) -> dict:
    return dict(zip(SETTING_KEYS, values))


def sampling_from(S: dict) -> dict:
    return {"temperature": float(S["temperature"]), "top_p": float(S["top_p"]), "top_k": int(S["top_k"]),
            "min_p": float(S["min_p"]), "repeat_penalty": float(S["repeat_penalty"])}


def pick_seed(value) -> int:
    return random.randint(0, 2**31 - 1) if value is None or int(value) < 0 else int(value)


def system_of(S: dict) -> str:
    return (S.get("system_prompt") or "").strip() or CONFIG["system_prompt"]


def history_from_view(view: list) -> list:
    """What the model sees: user turns and final answers. Reasoning, tool and status bubbles are left out."""
    return [{"role": m["role"], "content": m["content"]} for m in view
            if not m.get("metadata") and isinstance(m.get("content"), str) and m["content"].strip()]


def chat_title(view: list) -> str:
    first = next((m["content"] for m in view if m["role"] == "user" and isinstance(m.get("content"), str)), "")
    first = " ".join(first.split())
    return (first[:60] + "…") if len(first) > 60 else (first or "New chat")


# ---- context meter ----
def context_used(view: list, system: str, tool_specs=None) -> tuple[int, int]:
    history = history_from_view(view)
    keep = history[-2 * CHAT_UI["max_history_turns"]:]
    msgs = [{"role": "system", "content": system}] + keep
    n = len(llm.tokenize(build_prompt(msgs, False, tools=tool_specs).encode("utf-8"), add_bos=False, special=True))
    return n, (len(history) - len(keep)) // 2


def meter_html(view: list, system: str, tool_specs=None) -> str:
    n, dropped = context_used(view, system, tool_specs)
    total = llm.n_ctx()
    share = n / total
    warn = share >= CHAT_UI["context_warn"]
    if warn:
        note = "Close to the limit. Start a new chat to keep answers accurate."
    elif dropped:
        note = f"The {dropped} oldest exchange{'s are' if dropped != 1 else ' is'} no longer sent to the model."
    else:
        note = "Sent with your next message: the system prompt and this conversation."
    return (f'<div class="meter{" warn" if warn else ""}"><div class="meter-top"><span>Context</span>'
            f'<span><b>{n:,}</b> of {total:,} tokens</span></div>'
            f'<div class="bar"><i style="width:{min(share, 1) * 100:.1f}%"></i></div><p>{note}</p></div>')


# ---- GPU readout ----
_NVML = {"handle": None, "ok": None}


def gpu_snapshot():
    if _NVML["ok"] is False:
        return None
    try:
        import pynvml
        if _NVML["handle"] is None:
            pynvml.nvmlInit()
            _NVML["handle"] = pynvml.nvmlDeviceGetHandleByIndex(0)
        h = _NVML["handle"]
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        snap = {"used": mem.used / 2**20, "total": mem.total / 2**20,
                "util": pynvml.nvmlDeviceGetUtilizationRates(h).gpu, "temp": None, "power": None}
        try:
            snap["temp"] = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
        except Exception:  # noqa: BLE001
            pass
        try:
            snap["power"] = pynvml.nvmlDeviceGetPowerUsage(h) / 1000
        except Exception:  # noqa: BLE001
            pass
        _NVML["ok"] = True
        return snap
    except Exception:  # noqa: BLE001
        _NVML["ok"] = False
        return None


def gpu_html() -> str:
    s = gpu_snapshot()
    if s is None:
        return '<div class="gpu off">GPU readings are not available here (NVML not found).</div>'
    cells = [f'<div class="g"><span>VRAM</span><b>{s["used"]:,.0f}</b> of {s["total"]:,.0f} MiB'
             f'<div class="bar"><i style="width:{s["used"] / s["total"] * 100:.1f}%"></i></div></div>',
             f'<div class="g"><span>GPU load</span><b>{s["util"]}</b> %'
             f'<div class="bar"><i style="width:{s["util"]}%"></i></div></div>']
    if s["temp"] is not None:
        cells.append(f'<div class="g"><span>Temperature</span><b>{s["temp"]}</b> °C</div>')
    if s["power"] is not None:
        cells.append(f'<div class="g"><span>Power</span><b>{s["power"]:.0f}</b> W</div>')
    return f'<div class="gpu">{"".join(cells)}</div>'


# ---- saved chats (chat/history), exports (chat/exports), feedback (chat/feedback) ----
_CHAT_INDEX = {}   # path -> (mtime, updated, title, id): avoids re-reading every file from Drive


def chat_path(cid: str) -> Path:
    return P["chats"] / f"{cid}.json"


def save_chat(cid: str, view: list, S: dict) -> None:
    if not view:
        return
    p = chat_path(cid)
    created = None
    if p.exists():
        try:
            created = json.loads(p.read_text(encoding="utf-8")).get("created")
        except Exception:  # noqa: BLE001
            pass
    rec = {"id": cid, "title": chat_title(view), "created": created or now_iso(), "updated": now_iso(),
           "model": CONFIG["model_filename"], "settings": S, "messages": view}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def list_chats() -> list:
    items = []
    for p in P["chats"].glob("*.json"):
        mtime = p.stat().st_mtime
        hit = _CHAT_INDEX.get(p)
        if hit is None or hit[0] != mtime:
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                hit = (mtime, d.get("updated", ""), d.get("title") or p.stem, d.get("id") or p.stem)
            except Exception:  # noqa: BLE001
                continue
            _CHAT_INDEX[p] = hit
        items.append(hit[1:])
    items.sort(reverse=True)
    return [(title, cid) for _, title, cid in items]


def to_markdown(view: list) -> str:
    lines = [f"# {chat_title(view)}", "", f"Model: {CONFIG['model_filename']}  ", f"Exported: {now_iso()}", ""]
    for m in view:
        meta = m.get("metadata") or {}
        if m["role"] == "user":
            lines += ["## You", "", m["content"], ""]
        elif meta:
            lines += [f"<details><summary>{meta.get('title', 'Details')}</summary>", "", m["content"], "", "</details>", ""]
        else:
            lines += ["## Gemma", "", m["content"], ""]
    return "\n".join(lines)


def export_files(cid: str, view: list):
    if not view:
        return None, None
    md_path, js_path = P["exports"] / f"{cid}.md", P["exports"] / f"{cid}.json"
    md_path.write_text(to_markdown(view), encoding="utf-8")
    js_path.write_text(json.dumps({"id": cid, "title": chat_title(view), "exported": now_iso(),
                                   "model": CONFIG["model_filename"], "messages": view}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
    return md_path, js_path


def dl_update(path):
    return gr.update(value=str(path), interactive=True) if path else gr.update(value=None, interactive=False)


# ---- one reply (chat, regenerate, edit all end here) ----
def tool_bubble(name: str, args: dict, result: dict) -> dict:
    failed = isinstance(result, dict) and "error" in result
    body = (f"**Input**\n```json\n{json.dumps(args, ensure_ascii=False, indent=2)}\n```\n"
            f"**Result**\n```json\n{json.dumps(result, ensure_ascii=False, indent=2, default=str)[:4000]}\n```")
    title = f"Tool failed: {TOOL_LABELS.get(name, name)}" if failed else f"Tool: {TOOL_LABELS.get(name, name)}"
    return {"role": "assistant", "content": body, "metadata": {"title": title, "status": "done"}}


BUSY = set()   # chat ids with a reply being written; switching away from them is refused (see busy())


def busy(cid) -> bool:
    if cid in BUSY:
        gr.Warning("A reply is still being written. Stop it first (Esc), then switch chats.")
        return True
    return False


def respond(text, view, cid, *values):
    """Generator bound to Send, examples, regenerate and edit. Outputs: chatbot, view, stats, textbox, context."""
    BUSY.add(cid)
    try:
        yield from _respond(text, view, *values)
    finally:
        BUSY.discard(cid)


def _respond(text, view, *values):
    S = as_settings(values)
    text = (text or "").strip()
    if not text:
        yield view, view, gr.update(), gr.update(), gr.update()
        return
    system = system_of(S)
    thinking = bool(S["thinking"])
    specs = [TOOL_SPECS[n] for n in (S["tool_names"] or []) if n in AVAILABLE_TOOLS] if S["tools_on"] else None
    json_on, grammar, schema = bool(S.get("json_on")), None, None
    if json_on:
        grammar, schema, err = json_grammar(S.get("json_schema"))
        if err:
            gr.Warning(err)
            yield view, view, "The JSON format needs fixing", gr.update(), gr.update()
            return
        thinking, specs = False, None            # the grammar would block thinking and tool-call markers
        system += JSON_INSTRUCTION.format(schema=json.dumps(schema, ensure_ascii=False))
    keep = history_from_view(view)[-2 * CHAT_UI["max_history_turns"]:]
    messages = [{"role": "system", "content": system}] + keep + [{"role": "user", "content": text}]
    seed = pick_seed(S["seed"])
    view = view + [{"role": "user", "content": text}]
    yield view + [PENDING], view, "Generating…", "", gr.update()       # show the question, clear the box

    think = {"role": "assistant", "content": "", "metadata": {"title": "Thinking", "status": "pending"}}
    answer = {"role": "assistant", "content": ""}
    tool_msgs, past_reasoning = [], []
    raw, n_tokens, t0, t_first = "", 0, time.perf_counter(), None
    timing = {"think_done": None}

    def shown() -> list:
        reasoning, ans, finished = split_thinking(raw, thinking)
        thinking_now = raw.lstrip().startswith(THINK_OPEN)
        all_reason = "\n\n".join(p for p in past_reasoning + ([reasoning] if thinking_now else []) if p)
        out = []
        if all_reason or thinking_now:
            done = finished or not thinking_now
            if done and (timing["think_done"] is None or think["metadata"].get("status") == "pending"):
                timing["think_done"] = time.perf_counter() - t0
            think["content"] = all_reason
            think["metadata"] = ({"title": "Thinking", "status": "done", "duration": round(timing["think_done"], 1)}
                                 if done else {"title": "Thinking", "status": "pending"})
            out.append(dict(think))
        out += tool_msgs
        if not thinking_now or finished:
            answer["content"] = clean_answer(ans)
            if json_on and answer["content"]:
                answer["content"] = f"```json\n{answer['content']}\n```"
            if answer["content"] or not out:
                out.append(dict(answer))
        return out

    for ev in run_turn(messages, thinking, int(S["max_tokens"]), seed, sampling_from(S), specs, grammar):
        if ev[0] == "tool":
            reasoning = split_thinking(raw, thinking)[0]
            if raw.lstrip().startswith(THINK_OPEN) and reasoning:
                past_reasoning.append(reasoning)
            raw = ""
            tool_msgs.append(tool_bubble(*ev[1:]))
        else:
            if ev[0] == "piece":
                n_tokens += 1
                t_first = t_first or time.perf_counter()
            raw += ev[1]
        live = view + shown()
        yield live, live, gr.update(), gr.update(), gr.update()
    final_out = shown()
    verdict = None
    if json_on and raw.strip():
        pretty, verdict = check_json(clean_answer(raw), schema)
        final_out = [m for m in final_out if m.get("metadata")] + [{"role": "assistant",
                                                                    "content": f"```json\n{pretty}\n```"}]
    if raw.lstrip().startswith(THINK_OPEN) and not split_thinking(raw, thinking)[2]:
        final_out.append({"role": "assistant",
                          "content": "_Stopped while still thinking. Raise the longest reply or ask more narrowly._"})
    secs = time.perf_counter() - t0
    gen_s = secs - ((t_first or time.perf_counter()) - t0)
    parts = [f"<b>{n_tokens}</b> tokens", f"<b>{n_tokens / gen_s if gen_s > 0 else 0:.1f}</b> tokens/s",
             f"<b>{secs:.1f}</b> s", f"seed <b>{seed}</b>"]
    if thinking:
        parts.append("<b>thinking</b>")
    if tool_msgs:
        parts.append(f"<b>{len(tool_msgs)}</b> tool call{'s' if len(tool_msgs) != 1 else ''}")
    if verdict:
        parts.append(f"<b>{html.escape(verdict)}</b>")
    stats = " ".join(f"<span>{x}</span>" for x in parts) if n_tokens else "No output"   # pairs never split
    final = view + final_out
    yield final, final, stats, gr.update(), meter_html(final, system, specs)


def regenerate(view, cid, *values):
    idx = next((i for i in range(len(view) - 1, -1, -1) if view[i]["role"] == "user"), None)
    if idx is None:
        yield view, view, "Nothing to generate again", gr.update(), gr.update()
        return
    yield from respond(view[idx]["content"], view[:idx], cid, *values)


def _text_of(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return " ".join(_text_of(v) for v in value)
    if isinstance(value, dict):
        return str(value.get("text") or value.get("content") or "")
    return str(value or "")


def remember_edit(view, evt: gr.EditData):
    i = evt.index if isinstance(evt.index, int) else (evt.index[0] if evt.index else -1)
    return {"index": i, "value": _text_of(evt.value)}


def edit_resend(edit, view, cid, *values):
    i = (edit or {}).get("index", -1)
    if not (0 <= i < len(view)) or view[i]["role"] != "user":
        yield view, view, "Only your own messages can be edited", gr.update(), gr.update()
        return
    yield from respond(edit["value"], view[:i], cid, *values)


def on_stop(view, cid, system_prompt):
    """Close any half-finished 'Thinking' or 'Generating' bubble so it does not keep spinning."""
    BUSY.discard(cid)
    fixed = []
    for m in view:
        meta = m.get("metadata") or {}
        if meta.get("status") == "pending":
            if not m.get("content"):
                continue                                   # stopped before the first token
            m = {**m, "metadata": {**meta, "title": f"{meta.get('title', 'Thinking')} (stopped)", "status": "done"}}
        fixed.append(m)
    return fixed, fixed, "Stopped", meter_html(fixed, (system_prompt or "").strip() or CONFIG["system_prompt"])


def after_turn(cid, view, *values):
    """Runs when a reply finishes or is stopped: save the chat, refresh the list and the download buttons."""
    S = as_settings(values)
    save_chat(cid, view, S)
    md_path, js_path = export_files(cid, view)
    return gr.update(choices=list_chats(), value=cid if view else None), dl_update(md_path), dl_update(js_path)


def on_like(view, cid, evt: gr.LikeData):
    i = evt.index if isinstance(evt.index, int) else (evt.index[0] if evt.index else -1)
    if not (0 <= i < len(view)):
        return
    j = i
    while j < len(view) and view[j].get("metadata"):    # a like on a thinking/tool bubble counts for the answer after it
        j += 1
    answer = view[j]["content"] if j < len(view) else view[i]["content"]
    question = next((view[k]["content"] for k in range(i, -1, -1) if view[k]["role"] == "user"), "")
    rec = {"time": now_iso(), "chat_id": cid, "message_index": i, "liked": evt.liked,
           "question": question, "answer": answer, "model": CONFIG["model_filename"]}
    with open(P["feedback"] / "feedback.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    gr.Info({True: "Saved: you liked this answer", False: "Saved: you disliked this answer"}.get(evt.liked,
            "Feedback removed"))


def blank_page(system_prompt, cid=None, view=None):
    """New chat: fresh id, empty conversation."""
    if busy(cid):
        return [view or [], view or []] + [gr.update()] * 6
    system = (system_prompt or "").strip() or CONFIG["system_prompt"]
    return ([], [], new_chat_id(), gr.update(value=None), "Ready", meter_html([], system),
            dl_update(None), dl_update(None))


def load_chat(cid, current):
    if busy(current):
        return [gr.update()] * (3 + len(SETTING_KEYS) + 4) + [gr.update(value=current)]
    p = chat_path(cid) if cid else None
    if not p or not p.exists():
        gr.Warning("That chat file is no longer there.")
        return [gr.update()] * (3 + len(SETTING_KEYS) + 4) + [gr.update(choices=list_chats(), value=None)]
    d = json.loads(p.read_text(encoding="utf-8"))
    view = d.get("messages") or []
    S = {**SETTING_DEFAULTS, **(d.get("settings") or {})}
    if S["preset"] not in PRESETS:
        S["preset"] = DEFAULT_PRESET
    S["tool_names"] = [n for n in (S["tool_names"] or []) if n in AVAILABLE_TOOLS]
    if S["json_format"] not in JSON_FORMATS:
        S["json_format"] = CUSTOM_FORMAT
    visible_when = {"tool_names": "tools_on", "json_format": "json_on", "json_schema": "json_on"}
    settings_out = [gr.update(value=S[k], visible=bool(S[visible_when[k]])) if k in visible_when else S[k]
                    for k in SETTING_KEYS]
    md_path, js_path = export_files(cid, view)
    return [view, view, cid, *settings_out, meter_html(view, system_of(S)), "Opened a saved chat",
            dl_update(md_path), dl_update(js_path), gr.update()]


def delete_chat(cid, system_prompt):
    if busy(cid):
        return [gr.update()] * 8
    for f in [chat_path(cid), P["exports"] / f"{cid}.md", P["exports"] / f"{cid}.json"]:
        if cid and f.exists():
            f.unlink()
    _CHAT_INDEX.pop(chat_path(cid), None)
    gr.Info("Chat deleted")
    out = list(blank_page(system_prompt))
    out[3] = gr.update(choices=list_chats(), value=None)
    return out


def reset_sampling():
    return [1024, SAMPLING_DEFAULT["temperature"], SAMPLING_DEFAULT["top_p"], SAMPLING_DEFAULT["top_k"],
            SAMPLING_DEFAULT["min_p"], SAMPLING_DEFAULT["repeat_penalty"], -1]


def init_page(system_prompt):
    system = (system_prompt or "").strip() or CONFIG["system_prompt"]
    return gr.update(choices=list_chats(), value=None), meter_html([], system), gpu_html(), new_chat_id()


# ---- thinking on vs off, side by side (saved to chat/compare) ----
def _cmp_stats(state: dict) -> str:
    if state["status"] == "waiting":
        return "Waiting"
    if state["status"] == "running" and not state["tokens"]:
        return "Generating…"
    tps = state["tokens"] / state["gen_s"] if state["gen_s"] > 0 else 0
    return (f"<b>{state['tokens']}</b> tokens <b>{tps:.1f}</b> tokens/s <b>{state['seconds']:.1f}</b> s"
            + (" <b>stopped while thinking</b>" if state.get("unfinished") else ""))


def compare(question, *values):
    """Answer the same question twice (thinking off, then on) with the same seed and settings."""
    S = as_settings(values)
    q = (question or "").strip()
    if not q:
        yield [gr.update()] * 5 + ["Type a question first."]
        return
    messages = [{"role": "system", "content": system_of(S)}, {"role": "user", "content": q}]
    seed, sampling = pick_seed(S["seed"]), sampling_from(S)
    limits = {False: int(S["max_tokens"]), True: max(int(S["max_tokens"]), CONFIG["max_tokens"]["thinking"])}
    st = {m: {"status": "waiting", "tokens": 0, "seconds": 0.0, "gen_s": 0.0, "answer": "", "reasoning": ""}
          for m in (False, True)}

    def render(summary=""):
        return [_cmp_stats(st[False]), st[False]["answer"], _cmp_stats(st[True]), st[True]["reasoning"],
                st[True]["answer"], summary]

    for think in (False, True):
        s = st[think]
        s["status"] = "running"
        raw, t0, t_first = "", time.perf_counter(), None
        for k, piece in enumerate(stream_generate(messages, think, limits[think], seed=seed, sampling=sampling)):
            raw += piece
            s["tokens"] += 1
            t_first = t_first or time.perf_counter()
            s["seconds"] = time.perf_counter() - t0
            s["gen_s"] = time.perf_counter() - t_first
            s["reasoning"], s["answer"], finished = split_thinking(raw, think)
            if k % 3 == 0:
                yield render("Thinking off first, then on." if not think else "Now with thinking on.")
        s["seconds"] = time.perf_counter() - t0
        s["reasoning"], s["answer"], finished = split_thinking(raw, think)
        s["unfinished"] = not finished
        s["status"] = "done"
    off, on = st[False], st[True]
    name = f"{_datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    (P["compare"] / name).write_text(json.dumps({
        "time": now_iso(), "question": q, "seed": seed, "sampling": sampling, "max_tokens": limits,
        "system_prompt": messages[0]["content"], "model": CONFIG["model_filename"],
        "thinking_off": off, "thinking_on": on}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    summary = (f"Thinking used <b>{on['tokens'] / max(off['tokens'], 1):.1f}×</b> the tokens and "
               f"<b>{on['seconds'] / max(off['seconds'], 1e-6):.1f}×</b> the time. Both ran with seed <b>{seed}</b> "
               f"and the same settings. Saved as <code>chat/compare/{name}</code>.")
    yield render(summary)


EXAMPLES = [
    {"text": "Explain how a GPU speeds up LLM inference, in simple words."},
    {"text": "Write a Python function that removes duplicates from a list but keeps the order."},
    {"text": "A shop sells pens at Rs 12 each. Riya buys 7 and pays Rs 100. How much change?"},
    {"text": "Draft a polite email asking my manager for one day of leave next Friday."},
]
SHORTCUTS_MD = """
| Keys | Action |
|---|---|
| Enter | Send |
| Shift + Enter | New line |
| Esc | Stop the reply |
| Ctrl + K | New chat |
| Ctrl + / | Jump to the message box |
| Ctrl + Shift + G | Generate the last reply again |
| Ctrl + Shift + L | Switch light / dark |

On a Mac, use ⌘ instead of Ctrl.
"""


# ---- Look: black and white, built on the golden ratio (phi = 1.618) -----------------------------
# spacing  : Fibonacci steps 5 8 13 21 34 55 89 px
# type     : 16 px base, each step x sqrt(phi) = 1.272 -> 12.6 16 20.4 25.9 32.9 41.9 px; line height 1.618
# layout   : sidebar : chat = 1 : phi^2 (27.64 % : 72.36 %); content width capped at 1597 px (a Fibonacci number)
# motion   : 233 ms and 377 ms; turned off when the system asks for reduced motion
CSS = """
:root {
  --ink:#000000; --paper:#FFFFFF; --mist:#F4F4F4; --rule:#DADADA; --muted:#6B6B6B;
  --s1:5px; --s2:8px; --s3:13px; --s4:21px; --s5:34px; --s6:55px; --s7:89px;
  --t-1:12.6px; --t0:16px; --t1:20.4px; --t2:25.9px; --t3:32.9px; --t4:41.9px;
  --r1:5px; --r2:8px; --r3:13px; --r4:21px;
  --fast:233ms; --slow:377ms; --ease:cubic-bezier(.382,0,.236,1);
  --serif:'Instrument Serif', Georgia, serif;
}
html, body, gradio-app, .gradio-container {background:var(--paper) !important; color:var(--ink);}
.gradio-container {width:100% !important; max-width:1597px !important; margin:0 auto !important;
                   padding:var(--s4) var(--s5) var(--s3) !important; line-height:1.618;}
.gradio-container > .main, .gradio-container .main.fillable, .gradio-container .wrap, .gradio-container .contain
                  {max-width:100% !important; width:100% !important;}
footer {display:none !important;}

/* ---------- scroll bars: thin black rails everywhere ---------- */
* {scrollbar-width:thin; scrollbar-color:var(--ink) transparent;}
*::-webkit-scrollbar {width:8px; height:8px;}
*::-webkit-scrollbar-track {background:transparent;}
*::-webkit-scrollbar-thumb {background:var(--rule); border-radius:var(--r3); border:2px solid var(--paper);
                            transition:background var(--fast) var(--ease);}
*:hover::-webkit-scrollbar-thumb {background:#9A9A9A;}
*::-webkit-scrollbar-thumb:hover, *::-webkit-scrollbar-thumb:active {background:var(--ink);}
*::-webkit-scrollbar-corner {background:transparent;}
*::-webkit-scrollbar-button {display:none; width:0; height:0;}
::selection {background:var(--ink); color:var(--paper);}

/* ---------- header ---------- */
#topbar {display:flex; align-items:flex-end; justify-content:space-between; gap:var(--s5);
         padding:0 0 var(--s4); margin-bottom:var(--s4); border-bottom:1px solid var(--ink);}
#topbar h1 {font-family:var(--serif); font-weight:400; font-size:var(--t4); line-height:1; letter-spacing:-.01em; margin:0;}
#topbar h1 span {display:inline-block; animation:rise var(--slow) var(--ease) both;}
#topbar h1 span:nth-child(2) {animation-delay:89ms;}
#topbar h1 span:nth-child(3) {animation-delay:144ms;}
#topbar .spec {display:flex; gap:var(--s4); margin:var(--s2) 0 0; font-size:var(--t-1); color:var(--muted);
               animation:fade var(--slow) var(--ease) 233ms both;}
#topbar .live {display:flex; align-items:center; gap:var(--s2); font-size:var(--t-1); padding:var(--s1) var(--s3);
               border:1px solid var(--ink); border-radius:var(--r4); white-space:nowrap;
               animation:fade var(--slow) var(--ease) 377ms both;}
#topbar .live i {width:8px; height:8px; background:var(--ink); border-radius:2px; animation:beat 1.618s ease-in-out infinite;}

/* ---------- layout ---------- */
#shell {gap:var(--s5) !important; align-items:flex-start !important;}
#side {position:sticky; top:var(--s4); gap:var(--s4) !important; padding:var(--s4) !important;
       background:var(--mist); border-radius:var(--r3); animation:slide-in var(--slow) var(--ease) 144ms both;}
#side .block, #side .form, #side fieldset, #side .wrap {background:transparent !important; border:none !important;
       box-shadow:none !important;}
#side > .block, #side > .form {padding:0 !important;}
#side .accordion, #side .label-wrap {background:transparent !important; overflow:hidden;}
#side input[type=number] {background:var(--paper) !important; border:1px solid var(--rule) !important;}
#side textarea {background:var(--paper) !important; border:1px solid var(--rule) !important; border-radius:var(--r2) !important;}
#side .hint {font-size:var(--t-1); color:var(--muted); margin:0;}
#side .gap-rule {border-top:1px solid var(--rule); margin:0;}
#main {gap:var(--s3) !important; animation:fade var(--slow) var(--ease) 233ms both;}
/* exact golden split: sidebar = 1 / (1 + phi^2) = 27.64 % of the row (after the gap), chat takes the rest */
#shell > #side {flex:0 0 calc((100% - var(--s5)) * .2764) !important; min-width:0 !important; max-width:none !important;}
#shell > #main {flex:1 1 0 !important; min-width:0 !important;}

/* ---------- chat column ---------- */
#chat {border:none !important; background:transparent !important; box-shadow:none !important;}
#chat .bubble-wrap, #chat .message-wrap {background:transparent !important;}
#chat .message-row {animation:rise var(--slow) var(--ease) both;}
#chat .message {font-size:var(--t0); line-height:1.618; max-width:72ch;}
#chat .message-row.user-row .message, #chat .message.user {background:var(--ink) !important; color:var(--paper) !important;
      border:none !important; border-radius:var(--r3) var(--r3) var(--r1) var(--r3) !important; padding:var(--s3) var(--s4) !important;}
#chat .message.user * {color:var(--paper) !important;}
#chat .message-row.bot-row .message, #chat .message.bot {background:transparent !important; border:none !important;
      padding:var(--s2) 0 !important; color:var(--ink) !important;}
#chat .message.bot pre, #chat .message.bot code {font-family:'Geist Mono', ui-monospace, monospace; font-size:14px;}
#chat .message.bot pre {background:var(--mist) !important; border:1px solid var(--rule); border-radius:var(--r2);
                         padding:var(--s3) var(--s4) !important;}
#chat .message.bot :not(pre) > code {background:var(--mist); padding:1px var(--s1); border-radius:var(--r1);}
#chat .message.bot table {border-collapse:collapse;}
#chat .message.bot th, #chat .message.bot td {border-bottom:1px solid var(--rule); padding:var(--s1) var(--s3);}
#chat .message.bot h1, #chat .message.bot h2, #chat .message.bot h3 {font-weight:600; letter-spacing:-.01em;}
#chat .message.bot a {color:var(--ink); text-decoration:underline; text-underline-offset:3px;}
#chat .avatar-container {display:none !important;}

/* thinking box: grey, collapsible; a black bar sweeps while the model is still thinking */
#chat .thought-group {background:var(--mist) !important; border:none !important; border-radius:var(--r2) !important;
      color:var(--muted); padding:var(--s2) var(--s3) !important;}
#chat .message.thought {background:transparent !important;}
#chat .message.bot:has(.loader), #chat .message.bot:has([class*="spinner"]) {position:relative; overflow:hidden;}
#chat .message.bot:has(.loader)::after, #chat .message.bot:has([class*="spinner"])::after {content:""; position:absolute;
      left:0; bottom:0; height:2px; width:38.2%; background:var(--ink); animation:sweep 1.618s var(--ease) infinite;}

/* empty chat */
#chat .placeholder-content h3, #chat .placeholder h3 {font-family:var(--serif); font-weight:400; font-size:var(--t4);
      line-height:1.13; letter-spacing:-.01em; margin:0 0 var(--s2);}
#chat .placeholder-content p, #chat .placeholder p {color:var(--muted); font-size:var(--t0);}
#chat .examples, #chat .example-container {gap:var(--s3) !important;}
#chat .example, #chat button.example {background:var(--paper) !important; border:1px solid var(--rule) !important;
      border-radius:var(--r3) !important; box-shadow:none !important; text-align:left; padding:var(--s3) var(--s4) !important;
      transition:background var(--fast) var(--ease), color var(--fast) var(--ease), border-color var(--fast) var(--ease),
                 transform var(--fast) var(--ease);}
#chat .example:hover {background:var(--ink) !important; color:var(--paper) !important; border-color:var(--ink) !important;
      transform:translateY(-2px);}
#chat .example:hover * {color:var(--paper) !important;}

/* composer */
#composer {border:1px solid var(--ink) !important; border-radius:var(--r3) !important; background:var(--paper) !important;
           padding:var(--s2) var(--s2) var(--s2) var(--s4) !important; box-shadow:0 var(--s2) var(--s5) calc(-1 * var(--s4)) rgba(0,0,0,.18);
           transition:box-shadow var(--fast) var(--ease);}
#composer:focus-within {box-shadow:0 0 0 3px var(--paper), 0 0 0 5px var(--ink);}
#composer textarea {font-size:var(--t0) !important; line-height:1.618 !important; background:transparent !important;
                    border:none !important; box-shadow:none !important; padding:var(--s2) 0 !important;}
#composer textarea:focus, #composer textarea:focus-visible {outline:none !important;}
#composer .input-container {gap:var(--s1);}
#composer button {background:var(--ink) !important; color:var(--paper) !important; border:1px solid var(--ink) !important;
                  border-radius:var(--r2) !important; min-width:34px; height:34px;
                  transition:transform var(--fast) var(--ease), opacity var(--fast) var(--ease);}
#composer button:hover {transform:translateY(-1px);}
#composer button:active {transform:scale(.92);}
#composer button svg, #composer button path {fill:var(--paper) !important; stroke:var(--paper) !important;}
#composer button.stop-button {background:var(--paper) !important;}
#composer button.stop-button svg, #composer button.stop-button rect {fill:var(--ink) !important; stroke:var(--ink) !important;}
#stats {font-size:var(--t-1); color:var(--muted); min-height:21px;}
#stats p {display:flex; justify-content:flex-end; gap:var(--s4); margin:0;}
#stats b {color:var(--ink); font-weight:600; font-variant-numeric:tabular-nums;}

/* controls */
.gradio-container button.lg, .gradio-container button.md {transition:background var(--fast) var(--ease),
      color var(--fast) var(--ease), transform var(--fast) var(--ease);}
#new-chat {background:var(--ink) !important; color:var(--paper) !important; border:none !important;}
#new-chat:hover {background:#2A2A2A !important;}
#new-chat:active {transform:scale(.97);}
.gradio-container input[type=range] {accent-color:var(--ink);}
.gradio-container :focus-visible {outline:2px solid var(--ink) !important; outline-offset:2px;}

/* motion */
@keyframes rise  {from {opacity:0; transform:translateY(var(--s3));} to {opacity:1; transform:none;}}
@keyframes fade  {from {opacity:0;} to {opacity:1;}}
@keyframes slide-in {from {opacity:0; transform:translateX(calc(-1 * var(--s4)));} to {opacity:1; transform:none;}}
@keyframes beat  {0%,100% {opacity:1; transform:scale(1);} 50% {opacity:.382; transform:scale(.618);}}
@keyframes sweep {from {transform:translateX(-100%);} to {transform:translateX(261.8%);}}
@media (prefers-reduced-motion: reduce) {*, *::before, *::after {animation:none !important; transition:none !important;}}
"""

_MONO = {   # one value for light and dark, so Colab's dark mode cannot turn the page grey-blue
    "body_background_fill": "#FFFFFF", "body_text_color": "#000000", "body_text_color_subdued": "#6B6B6B",
    "background_fill_primary": "#FFFFFF", "background_fill_secondary": "#F4F4F4",
    "border_color_primary": "#DADADA", "border_color_accent": "#000000", "color_accent": "#000000",
    "color_accent_soft": "#F4F4F4", "block_background_fill": "#FFFFFF", "block_border_color": "#DADADA",
    "block_label_text_color": "#6B6B6B", "block_title_text_color": "#000000",
    "block_label_background_fill": "transparent", "block_title_background_fill": "transparent",
    "input_background_fill": "#FFFFFF", "input_border_color": "#DADADA", "input_border_color_focus": "#000000",
    "input_placeholder_color": "#6B6B6B",
    "button_primary_background_fill": "#000000", "button_primary_background_fill_hover": "#2A2A2A",
    "button_primary_text_color": "#FFFFFF", "button_primary_border_color": "#000000",
    "button_secondary_background_fill": "#FFFFFF", "button_secondary_background_fill_hover": "#F4F4F4",
    "button_secondary_text_color": "#000000", "button_secondary_border_color": "#000000",
    "checkbox_background_color": "#FFFFFF", "checkbox_background_color_selected": "#000000",
    "checkbox_border_color": "#000000", "checkbox_border_color_selected": "#000000",
    "checkbox_border_color_focus": "#000000",
    "checkbox_label_background_fill": "#FFFFFF", "checkbox_label_background_fill_hover": "#FFFFFF",
    "checkbox_label_background_fill_selected": "#000000", "checkbox_label_text_color": "#000000",
    "checkbox_label_text_color_selected": "#FFFFFF", "checkbox_label_border_color": "#DADADA",
    "slider_color": "#000000", "link_text_color": "#000000", "link_text_color_hover": "#000000",
    "code_background_fill": "#F4F4F4", "loader_color": "#000000", "table_border_color": "#DADADA",
    "accordion_text_color": "#000000", "panel_background_fill": "#F4F4F4", "panel_border_color": "#DADADA",
}
_THEME_KEYS = set(inspect.signature(gr.themes.Base.set).parameters)
THEME = gr.themes.Base(primary_hue=gr.themes.colors.neutral, secondary_hue=gr.themes.colors.neutral,
                       neutral_hue=gr.themes.colors.neutral, radius_size=gr.themes.sizes.radius_md,
                       font=[gr.themes.GoogleFont("Geist"), "system-ui", "sans-serif"],
                       font_mono=[gr.themes.GoogleFont("Geist Mono"), "ui-monospace", "monospace"]).set(
    **_MONO, **{k + "_dark": v for k, v in _MONO.items() if k + "_dark" in _THEME_KEYS},
    block_shadow="none", block_shadow_dark="none", shadow_drop="none", shadow_drop_lg="none",
    block_border_width="0px", block_title_padding="0", block_title_text_weight="600",
    block_title_text_size="*text_md", button_large_radius="8px", button_medium_radius="8px",
    input_radius="8px", input_shadow="none", input_shadow_focus="none", input_shadow_focus_dark="none",
)
FONT_HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com">'
             '<link href="https://fonts.googleapis.com/css2?family=Instrument+Serif&display=swap" rel="stylesheet">')

gpu_name = ENV_INFO.get("gpu_name") or "GPU"
header_html = f"""
<header id="topbar">
  <div>
    <h1><span>Gemma</span> <span>4</span> <span>12B</span></h1>
    <p class="spec"><span>{html.escape(CONFIG['model_filename'])}</span><span>{html.escape(gpu_name)}</span>
      <span>{CONFIG['n_ctx'] // 1024}K context</span><span>llama.cpp</span></p>
  </div>
  <div class="live"><i></i>Running on {html.escape(gpu_name)}</div>
</header>"""

CSS += """
/* ---------- sidebar: scrolls on its own when the settings are open ---------- */
#side {max-height:calc(100vh - 199px); overflow-y:auto; overflow-x:clip; overscroll-behavior:contain;}   /* header 165 + bottom 34 */
#side {flex-wrap:nowrap !important;}             /* Gradio columns wrap; a capped height would push blocks */
#side > * {flex-shrink:0 !important;}            /* into a hidden 2nd column. One column, full height, scrolls */
#new-chat {flex:none;}
#chat-list .wrap {display:flex !important; flex-direction:column !important; flex-wrap:nowrap !important; gap:2px !important;
                  max-height:233px; overflow-y:auto; padding-right:var(--s1);}
#chat-list label {width:100%; margin:0 !important; justify-content:flex-start; border:none !important; box-shadow:none !important;
                  background:transparent !important; color:var(--ink) !important; border-radius:var(--r2) !important;
                  padding:var(--s1) var(--s2) !important; transition:background var(--fast) var(--ease), color var(--fast) var(--ease);}
#chat-list label:hover {background:var(--paper) !important;}
#chat-list label.selected, #chat-list label:has(input:checked) {background:var(--ink) !important; color:var(--paper) !important;}
#chat-list label span {overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-size:14px;}
#chat-list input[type=radio] {display:none;}
#chat-actions, #del-confirm {gap:var(--s2) !important; flex-wrap:nowrap !important;}
#chat-actions button, #del-confirm button {flex:1 1 0; min-width:0 !important; font-size:var(--t-1) !important;}
#del-confirm p {font-size:var(--t-1); color:var(--muted); margin:0;}
#del-yes {background:var(--ink) !important; color:var(--paper) !important; border-color:var(--ink) !important;}
#theme-btn {font-size:var(--t-1) !important;}
#json-schema {border:1px solid var(--rule) !important; border-radius:var(--r2) !important; overflow:hidden;
              background:var(--paper) !important;}
#json-schema .cm-editor, #json-schema .cm-gutters {background:var(--paper) !important; color:var(--ink) !important;
              font-size:var(--t-1);}
#json-schema .cm-gutters {border-right:1px solid var(--rule) !important; color:var(--muted) !important;}
#json-schema .cm-content, #json-schema .cm-content span {color:var(--ink) !important;}   /* no syntax colours */
/* code blocks everywhere (chat, comparison): black and white, comments grey */
.gradio-container pre, .gradio-container pre code, .gradio-container pre code span,
.gradio-container pre code .token {color:var(--ink) !important; background:transparent;}
.gradio-container pre code .token.comment, .gradio-container pre code [class*="comment"] {color:var(--muted) !important;
              font-style:italic;}
.gradio-container pre code .token.keyword, .gradio-container pre code [class*="keyword"] {font-weight:600;}
#json-schema .cm-activeLine, #json-schema .cm-activeLineGutter {background:var(--mist) !important;}
#json-schema .cm-cursor {border-left-color:var(--ink) !important;}
#side input:disabled + span, #side label:has(input:disabled) {opacity:.45;}
#side table {font-size:var(--t-1); width:100%;}
#side td, #side th {padding:3px var(--s1) !important; border-bottom:1px solid var(--rule) !important; background:transparent !important;}

/* ---------- tabs ---------- */
#tabs {gap:0 !important;}
#tabs [role=tablist] {border-bottom:1px solid var(--rule) !important; gap:var(--s4) !important;}
#tabs [role=tab] {font-size:14px !important; color:var(--muted) !important; border:none !important; background:transparent !important;
                  padding:var(--s2) 0 !important; margin:0 !important; position:relative; transition:color var(--fast) var(--ease);}
#tabs [role=tab]:hover {color:var(--ink) !important;}
#tabs [role=tab][aria-selected=true] {color:var(--ink) !important; font-weight:600;}
#tabs [role=tab][aria-selected=true]::after {content:""; position:absolute; left:0; right:0; bottom:-1px; height:2px;
                  background:var(--ink); transform-origin:left; animation:grow var(--slow) var(--ease) both;}
#tabs .tabitem {padding:var(--s3) 0 0 !important; border:none !important; background:transparent !important;}

/* ---------- status bar: context, GPU, last reply ---------- */
#statusbar {gap:var(--s5) !important; align-items:flex-start !important; flex-wrap:nowrap !important;
            padding-top:var(--s2) !important; border-top:1px solid var(--rule);}
#statusbar .block, #statusbar .prose {padding:0 !important; background:transparent !important; border:none !important;}
#ctx {flex:5 1 0 !important; min-width:0 !important;}
#gpu {flex:8 1 0 !important; min-width:0 !important;}
#stats {flex:5 1 0 !important; min-width:0 !important;}
#stats p {flex-wrap:wrap; justify-content:flex-end; gap:var(--s1) var(--s3) !important;}
#stats span {white-space:nowrap;}
.meter-top {display:flex; justify-content:space-between; font-size:var(--t-1); color:var(--muted);}
.meter-top b, .gpu b {color:var(--ink); font-weight:600; font-variant-numeric:tabular-nums;}
.bar {height:3px; background:var(--rule); border-radius:2px; overflow:hidden; margin-top:3px;}
.bar i {display:block; height:100%; background:var(--ink); transition:width var(--slow) var(--ease);}
.meter p {font-size:var(--t-1); color:var(--muted); margin:3px 0 0 !important;}
.meter.warn .bar i {animation:beat 1.618s ease-in-out infinite;}
.meter.warn p {color:var(--ink); font-weight:600;}
.gpu {display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:var(--s4); font-size:var(--t-1); color:var(--muted);}
.gpu .g span {display:block;}
.gpu .g b {margin-right:3px;}
.gpu.off {display:block;}
@media (max-width: 1280px) {           /* narrow windows, and the page shown inside a Colab notebook */
  #statusbar {gap:var(--s4) !important;}
  .meter-top {flex-wrap:wrap; gap:0 var(--s1);}
  .gpu {grid-template-columns:repeat(2, minmax(0, 1fr)); gap:var(--s1) var(--s3);}
  .gpu .g span {display:inline; margin-right:var(--s1);}
}

/* ---------- thinking on vs off ---------- */
#cmp-intro p {font-size:14px; color:var(--muted); margin:0 0 var(--s3);}
#cmp-ask {gap:var(--s3) !important; align-items:stretch !important;}
#cmp-ask textarea {border:1px solid var(--ink) !important; border-radius:var(--r3) !important; background:var(--paper) !important;
                   padding:var(--s3) var(--s4) !important; font-size:var(--t0) !important; line-height:1.618 !important;}
#cmp-ask textarea:focus {outline:none !important; box-shadow:0 0 0 3px var(--paper), 0 0 0 5px var(--ink) !important;}
#cmp-go {background:var(--ink) !important; color:var(--paper) !important; border-color:var(--ink) !important;}
#cmp-summary {min-height:34px; padding:var(--s3) 0 !important;}
#cmp-summary p {font-size:var(--t0); margin:0;}
#cmp-cols {gap:var(--s5) !important; align-items:flex-start !important;}
.cmp-col {border-top:2px solid var(--ink) !important; padding-top:var(--s3) !important; gap:var(--s2) !important;}
.cmp-col h3 {font-family:var(--serif) !important; font-weight:400 !important; font-size:var(--t2) !important; margin:0 !important;}
.cmp-stats p {font-size:var(--t-1); color:var(--muted); margin:0; display:flex; gap:var(--s3); flex-wrap:wrap;}
.cmp-stats b {color:var(--ink); font-variant-numeric:tabular-nums;}
.cmp-answer {max-height:calc(100vh - 520px); min-height:144px; overflow-y:auto; max-width:72ch;}
.cmp-answer p, .cmp-answer li {line-height:1.618;}
.cmp-reason {color:var(--muted); font-size:14px; max-height:233px; overflow-y:auto;}
.cmp-col .accordion {background:var(--mist) !important; border:none !important; border-radius:var(--r2) !important;}

/* ---------- pop-up messages and menus ---------- */
.toast-body {background:var(--ink) !important; color:var(--paper) !important; border:none !important;
             border-radius:var(--r3) !important; box-shadow:0 var(--s3) var(--s5) rgba(0,0,0,.25) !important;}
.toast-body *, .toast-title, .toast-text, .toast-close {color:var(--paper) !important;}
.toast-body .timer {background:var(--paper) !important;}
ul.options, ul.option-list {background:var(--paper) !important; border:1px solid var(--ink) !important;
             border-radius:var(--r2) !important; box-shadow:0 var(--s2) var(--s4) rgba(0,0,0,.12) !important;
             padding:var(--s1) !important; overflow:auto;}
ul.options li, ul.option-list li {color:var(--ink) !important; border-radius:var(--r1) !important;
             transition:background var(--fast) var(--ease), color var(--fast) var(--ease);}
ul.options li:hover, ul.options li.active, ul.options li.selected, ul.option-list li:hover,
ul.option-list li[aria-selected="true"], ul.option-list li.active {background:var(--ink) !important;
             color:var(--paper) !important;}
#chat button[aria-label] svg {transition:transform var(--fast) var(--ease);}
#chat button[aria-label]:active svg {transform:scale(.85);}
@keyframes grow {from {transform:scaleX(0);} to {transform:scaleX(1);}}
"""

# ---- dark mode: the same black and white, inverted (button in the sidebar, or Ctrl+Shift+L) ----
_INVERT = {"#FFFFFF": "#000000", "#000000": "#FFFFFF", "#F4F4F4": "#161616", "#DADADA": "#333333",
           "#6B6B6B": "#9A9A9A", "#2A2A2A": "#DADADA"}
_SVG = "url(\"data:image/svg+xml,%3csvg viewBox='0 0 16 16' fill='black' xmlns='http://www.w3.org/2000/svg'%3e{}%3c/svg%3e\")"
CSS += ("html.mono-dark, html.mono-dark body, html.mono-dark body.dark {--ink:#FFFFFF; --paper:#000000; --mist:#161616; --rule:#333333; --muted:#9A9A9A;"
        + "".join(f"--{k.replace('_', '-')}:{_INVERT.get(v, v)};" for k, v in _MONO.items())
        + "--checkbox-check:" + _SVG.format("%3cpath d='M12.207 4.793a1 1 0 010 1.414l-5 5a1 1 0 01-1.414 0l-2-2a1 1 0 "
                                            "011.414-1.414L6.5 9.086l4.293-4.293a1 1 0 011.414 0z'/%3e") + ";"
        + "--radio-circle:" + _SVG.format("%3ccircle cx='8' cy='8' r='3'/%3e") + ";}\n"
        + "html.mono-dark #new-chat:hover {background:#DADADA !important;}\n"
        + "html.mono-dark .toast-body {box-shadow:0 0 0 1px #333333 !important;}\n")

# ---- theme memory + keyboard shortcuts (plain JavaScript in the page head) ----
FONT_HEAD += """
<script>
(function () {
  try { if (localStorage.getItem('gemma-theme') === 'dark') document.documentElement.classList.add('mono-dark'); } catch (e) {}
  window.gemmaToggleTheme = function () {
    var on = document.documentElement.classList.toggle('mono-dark');
    try { localStorage.setItem('gemma-theme', on ? 'dark' : 'light'); } catch (e) {}
  };
  function q(s) { return document.querySelector(s); }
  function busy() { return !!q('#chat .pending, #chat .generating, #composer .generating, #chat [class*="progress"]'); }
  document.addEventListener('keydown', function (e) {
    var mod = e.ctrlKey || e.metaKey, k = (e.key || '').toLowerCase();
    if (k === 'escape') { var stop = q('#composer .stop-button'); if (stop && busy()) { e.preventDefault(); stop.click(); } return; }
    if (!mod) return;
    if (k === 'k' && !e.shiftKey) { e.preventDefault(); var n = q('#new-chat'); if (n) n.click(); }
    else if (k === '/') { e.preventDefault(); var t = q('#composer textarea'); if (t) t.focus(); }
    else if (e.shiftKey && k === 'l') { e.preventDefault(); window.gemmaToggleTheme(); }
    else if (e.shiftKey && k === 'g') {
      e.preventDefault();
      var b = document.querySelectorAll('#chat button[aria-label="Retry"], #chat button[title="Retry"]');
      if (b.length) b[b.length - 1].click();
    }
  }, true);
})();
</script>"""

_old_app = globals().get("CHAT_APP")   # re-running this cell restarts the page
if _old_app is not None:
    print("Stopping the chat page started earlier, to start a fresh one ...")
    try:
        _old_app.close()
    except Exception:  # noqa: BLE001
        pass

tool_info = ("Off by default. Tools: " + ", ".join(TOOL_LABELS[n] for n in AVAILABLE_TOOLS) + "."
             + ("" if SQL_TOOL_OK else " SQL appears when the NL2SQL database is running (Section 10.2)."))
with gr.Blocks(title="Gemma 4 12B") as CHAT_APP:
    view_state, chat_id, edit_state = gr.State([]), gr.State(""), gr.State({})
    gr.HTML(header_html)
    with gr.Row(equal_height=False, elem_id="shell"):
        with gr.Column(elem_id="side"):
            new_btn = gr.Button("New chat", elem_id="new-chat")
            chat_list = gr.Radio(choices=[], value=None, label="Saved chats", elem_id="chat-list",
                                 info="Kept in chat/history in the project folder.")
            with gr.Row(elem_id="chat-actions") as chat_actions:
                del_btn = gr.Button("Delete", size="sm")
                dl_md = gr.DownloadButton("Markdown", value=None, interactive=False, size="sm")
                dl_json = gr.DownloadButton("JSON", value=None, interactive=False, size="sm")
            with gr.Column(visible=False, elem_id="del-box") as del_box:
                gr.Markdown("Delete this chat and its exports from Drive?")
                with gr.Row(elem_id="del-confirm"):
                    del_yes = gr.Button("Delete", size="sm", elem_id="del-yes")
                    del_no = gr.Button("Keep", size="sm")
            preset = gr.Dropdown(list(PRESETS), value=DEFAULT_PRESET, label="Assistant",
                                 info="Add your own in chat/presets.json.")
            thinking = gr.Checkbox(label="Think before answering", value=False,
                                   info="Slower. Better for maths, logic and code.")
            tools_on = gr.Checkbox(label="Let the model use tools", value=False, info=tool_info)
            tool_names = gr.CheckboxGroup([(TOOL_LABELS[n], n) for n in AVAILABLE_TOOLS], value=list(AVAILABLE_TOOLS),
                                          label="Tools it may use", visible=False)
            json_on = gr.Checkbox(label="Reply in JSON", value=False,
                                  info="Off by default. Every reply follows the format below. Thinking and tools "
                                       "pause while this is on.")
            json_format = gr.Dropdown(list(JSON_FORMATS) + [CUSTOM_FORMAT], value=DEFAULT_JSON_FORMAT, label="Format",
                                      info="Add your own in chat/json_formats.json.", visible=False)
            json_schema = gr.Code(value=SETTING_DEFAULTS["json_schema"], language="json", label="JSON Schema",
                                  lines=8, max_lines=16, interactive=True, visible=False, elem_id="json-schema")
            with gr.Accordion("Reply settings", open=False):
                max_tokens = gr.Slider(256, 8192, value=1024, step=256, label="Longest reply (tokens)")
                temperature = gr.Slider(0, 2, value=SAMPLING_DEFAULT["temperature"], step=0.05, label="Temperature",
                                        info="Lower is more focused, higher is more varied.")
                top_p = gr.Slider(0.05, 1, value=SAMPLING_DEFAULT["top_p"], step=0.01, label="Top-p")
                top_k = gr.Slider(0, 200, value=SAMPLING_DEFAULT["top_k"], step=1, label="Top-k", info="0 turns it off.")
                min_p = gr.Slider(0, 1, value=SAMPLING_DEFAULT["min_p"], step=0.01, label="Min-p")
                repeat_penalty = gr.Slider(1, 1.5, value=SAMPLING_DEFAULT["repeat_penalty"], step=0.01,
                                           label="Repeat penalty")
                seed = gr.Number(value=-1, precision=0, label="Seed", info="-1 picks a new one each time.")
                reset_btn = gr.Button("Use recommended values", size="sm")
            with gr.Accordion("System prompt", open=False):
                system_prompt = gr.Textbox(value=PRESETS[DEFAULT_PRESET], lines=8, max_lines=20, show_label=False)
            with gr.Accordion("Keyboard shortcuts", open=False):
                gr.Markdown(SHORTCUTS_MD)
            theme_btn = gr.Button("Switch light / dark", size="sm", elem_id="theme-btn")
        with gr.Column(elem_id="main"):
            with gr.Tabs(elem_id="tabs"):
                with gr.Tab("Chat", id="chat-tab"):
                    chatbot = gr.Chatbot(elem_id="chat", height="calc(100vh - 446px)", min_height=377, show_label=False,
                                         layout="bubble", buttons=["copy", "copy_all"], editable="user",
                                         examples=EXAMPLES,
                                         placeholder="### What can I help with?\nAsk anything, or start from an example below.")
                    box = gr.Textbox(placeholder="Message Gemma. Enter sends, Shift+Enter adds a line.",
                                     elem_id="composer", show_label=False, lines=1, max_lines=8, autofocus=True,
                                     container=False, submit_btn=True, stop_btn=True)
                with gr.Tab("Thinking on vs off", id="compare-tab"):
                    gr.Markdown("The same question is answered twice with the same seed and settings: first with "
                                "thinking off, then on. The thinking side may write up to "
                                f"{CONFIG['max_tokens']['thinking']:,} tokens.", elem_id="cmp-intro")
                    with gr.Row(elem_id="cmp-ask"):
                        cmp_q = gr.Textbox(placeholder="A question to answer both ways", show_label=False, lines=2,
                                           max_lines=6, container=False, scale=13)
                        with gr.Column(scale=3, min_width=144):
                            cmp_go = gr.Button("Compare", elem_id="cmp-go")
                            cmp_stop = gr.Button("Stop", size="sm")
                    cmp_summary = gr.Markdown(elem_id="cmp-summary")
                    with gr.Row(elem_id="cmp-cols", equal_height=False):
                        with gr.Column(elem_classes="cmp-col"):
                            gr.Markdown("### Thinking off")
                            off_stats = gr.Markdown("Waiting", elem_classes="cmp-stats")
                            off_answer = gr.Markdown(elem_classes="cmp-answer")
                        with gr.Column(elem_classes="cmp-col"):
                            gr.Markdown("### Thinking on")
                            on_stats = gr.Markdown("Waiting", elem_classes="cmp-stats")
                            with gr.Accordion("Reasoning", open=False):
                                on_reason = gr.Markdown(elem_classes="cmp-reason")
                            on_answer = gr.Markdown(elem_classes="cmp-answer")
            with gr.Row(elem_id="statusbar", equal_height=False):
                ctx_box = gr.HTML(elem_id="ctx")
                gpu_box = gr.HTML(elem_id="gpu")
                stats = gr.Markdown("Ready", elem_id="stats")
    gpu_timer = gr.Timer(CHAT_UI["gpu_refresh_s"])

    SETTINGS = [preset, thinking, tools_on, tool_names, system_prompt, max_tokens,
                temperature, top_p, top_k, min_p, repeat_penalty, seed,
                json_on, json_format, json_schema]                                # same order as SETTING_KEYS
    GEN_OUT = [chatbot, view_state, stats, box, ctx_box]
    SAVE_IN, SAVE_OUT = [chat_id, view_state, *SETTINGS], [chat_list, dl_md, dl_json]
    PAGE_OUT = [chatbot, view_state, chat_id, chat_list, stats, ctx_box, dl_md, dl_json]
    CMP_OUT = [off_stats, off_answer, on_stats, on_reason, on_answer, cmp_summary]
    LLM = dict(concurrency_limit=1, concurrency_id="llm")              # one generation at a time on the T4

    def take_example(evt: gr.SelectData):
        return evt.value["text"]

    gen_ev = box.submit(respond, [box, view_state, chat_id, *SETTINGS], GEN_OUT, **LLM)
    gen_ev.then(after_turn, SAVE_IN, SAVE_OUT)
    ex_ev = chatbot.example_select(take_example, None, box, queue=False).then(
        respond, [box, view_state, chat_id, *SETTINGS], GEN_OUT, **LLM)
    ex_ev.then(after_turn, SAVE_IN, SAVE_OUT)
    retry_ev = chatbot.retry(regenerate, [view_state, chat_id, *SETTINGS], GEN_OUT, **LLM)
    retry_ev.then(after_turn, SAVE_IN, SAVE_OUT)
    edit_ev = chatbot.edit(remember_edit, view_state, edit_state, queue=False).then(
        edit_resend, [edit_state, view_state, chat_id, *SETTINGS], GEN_OUT, **LLM)
    edit_ev.then(after_turn, SAVE_IN, SAVE_OUT)
    RUNNING = [gen_ev, ex_ev, retry_ev, edit_ev]
    box.stop(on_stop, [view_state, chat_id, system_prompt], [chatbot, view_state, stats, ctx_box], cancels=RUNNING,
             queue=False).then(after_turn, SAVE_IN, SAVE_OUT)
    # these go through the queue (each in its own lane, so they never wait for a reply) so their pop-up messages show
    chatbot.like(on_like, [view_state, chat_id], None)

    # switching chats while a reply is being written is refused (busy()), so a reply is always saved to its own chat
    new_btn.click(blank_page, [system_prompt, chat_id, view_state], PAGE_OUT)
    chatbot.clear(blank_page, [system_prompt, chat_id, view_state], PAGE_OUT)
    chat_list.input(load_chat, [chat_list, chat_id],
                    [chatbot, view_state, chat_id, *SETTINGS, ctx_box, stats, dl_md, dl_json, chat_list])
    del_btn.click(lambda: (gr.update(visible=False), gr.update(visible=True)), None, [chat_actions, del_box], queue=False)
    del_no.click(lambda: (gr.update(visible=True), gr.update(visible=False)), None, [chat_actions, del_box], queue=False)
    del_yes.click(delete_chat, [chat_id, system_prompt], PAGE_OUT).then(
        lambda: (gr.update(visible=True), gr.update(visible=False)), None, [chat_actions, del_box], queue=False)

    preset.input(lambda name: PRESETS.get(name, ""), preset, system_prompt, queue=False)
    tools_on.change(lambda on: gr.update(visible=bool(on)), tools_on, tool_names, queue=False)

    def json_switch(on):
        on = bool(on)
        return (gr.update(visible=on), gr.update(visible=on), gr.update(interactive=not on),
                gr.update(interactive=not on))

    json_on.change(json_switch, json_on, [json_format, json_schema, thinking, tools_on], queue=False)
    json_format.input(lambda n: schema_text(n) if n in JSON_FORMATS else gr.update(), json_format, json_schema,
                      queue=False)
    json_schema.input(lambda txt, n: CUSTOM_FORMAT if n in JSON_FORMATS and txt.strip() != schema_text(n).strip()
                      else gr.update(), [json_schema, json_format], json_format, queue=False)
    reset_btn.click(reset_sampling, None, [max_tokens, temperature, top_p, top_k, min_p, repeat_penalty, seed],
                    queue=False)
    theme_btn.click(None, None, None, js="() => { if (window.gemmaToggleTheme) window.gemmaToggleTheme(); }")

    cmp_ev = cmp_go.click(compare, [cmp_q, *SETTINGS], CMP_OUT, **LLM)
    cmp_ev2 = cmp_q.submit(compare, [cmp_q, *SETTINGS], CMP_OUT, **LLM)
    cmp_stop.click(None, None, None, cancels=[cmp_ev, cmp_ev2], queue=False)

    gpu_timer.tick(gpu_html, None, gpu_box, queue=False, show_progress="hidden")
    CHAT_APP.load(init_page, system_prompt, [chat_list, ctx_box, gpu_box, chat_id], queue=False)

IN_COLAB = ENV_INFO.get("in_colab", False)
launch_kw = dict(server_name="127.0.0.1" if not CHAT_UI["public_link"] else "0.0.0.0", server_port=CHAT_UI["port"],
                 prevent_thread_lock=True, quiet=True, theme=THEME, css=CSS, head=FONT_HEAD, show_error=True,
                 inline=False, allowed_paths=[str(P["exports"])])   # only the export folder can be downloaded
if CHAT_UI["public_link"]:
    pw = getpass.getpass(f"Password for the public link (user '{CHAT_UI['username']}'): ")
    assert len(pw) >= 8, "Use a password of at least 8 characters."
    CHAT_APP.queue(default_concurrency_limit=1).launch(share=True, auth=(CHAT_UI["username"], pw), **launch_kw)
    print("Public link (valid ~72 h, while this session runs):", CHAT_APP.share_url)
else:
    if IN_COLAB:
        # Colab shows the page through its own https proxy. Gradio would otherwise work out the page's address from
        # the proxied request and can end up with an http:// or internal address, which the browser refuses inside
        # the https notebook: the frame then stays empty. So ask Colab for the exact proxy address and give it to
        # Gradio as root_path (a full URL is used as-is).
        from google.colab import output
        PROXY_URL = output.eval_js(f"google.colab.kernel.proxyPort({CHAT_UI['port']}, {{cache: false}})",
                                   timeout_sec=60)
        if not (isinstance(PROXY_URL, str) and PROXY_URL.startswith("https://")):
            raise RuntimeError(f"Colab did not return a proxy address for port {CHAT_UI['port']} (got {PROXY_URL!r}). "
                               "Set CHAT_UI['public_link'] = True and re-run this cell instead.")
        launch_kw["root_path"] = PROXY_URL.rstrip("/")
    CHAT_APP.queue(default_concurrency_limit=1).launch(share=False, **launch_kw)


def server_answers(port: int, tries: int = 20) -> str | None:
    """Ask the page's own server for its front page, so a broken page is reported here and not as a 404 later."""
    import urllib.request
    for _ in range(tries):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as r:
                return f"HTTP {r.status}"
        except Exception:  # noqa: BLE001  still starting
            time.sleep(0.5)
    return None


status = server_answers(CHAT_UI["port"])
if status is None:
    raise RuntimeError(f"The chat server did not answer on port {CHAT_UI['port']}. Re-run this cell; if it fails "
                       "again, use Runtime -> Restart session and run all cells.")
print(f"Chat server is running ({status} on port {CHAT_UI['port']}).")
if not CHAT_UI["public_link"]:
    if IN_COLAB:
        print("The chat page is shown below (only you can see it). For a full browser tab or a phone, set "
              "CHAT_UI['public_link'] = True and re-run this cell.")
        output.serve_kernel_port_as_iframe(CHAT_UI["port"], height=str(CHAT_UI["frame_height"]))
    else:
        print("Chat running at", CHAT_APP.local_url)
print("Saving to:", P["chats"].parent)
''')

# ---------------------------------------------------------------- Troubleshooting
md(r"""
---
## Troubleshooting: common errors and fixes

| Symptom | Likely cause | Fix |
|---|---|---|
| `No NVIDIA GPU detected` | Runtime has no GPU | Runtime → Change runtime type → **T4 GPU** |
| Build fails with `nvcc fatal` / `Unsupported gpu architecture` | CUDA toolkit changed on Colab | Check the `nvcc_version` in Section 1. CUDA 13.x still supports sm_75. Read `llama_cpp_build.log` |
| `No cached CUDA wheel found` | `00_prepare_on_cpu.ipynb` not run yet, or Colab's Python/CUDA version changed | Run `00_prepare_on_cpu.ipynb` on a CPU runtime. Check that it prints the same wheel key as Section 2 |
| Wheel installs but `GPU offload is NOT supported` / `libcudart.so.13` not found | The wheel was built for a different CUDA major version | Re-run `00_prepare_on_cpu.ipynb` after setting its `cuda_version` to the GPU runtime's `nvcc_version` |
| `GPU offload is NOT supported` | A CPU-only wheel got installed | Make sure `--no-binary llama-cpp-python` is in the build command, delete the cached wheel folder on Drive, then Runtime → Restart session and run all |
| Version shows old `llama_cpp` after install | The module was already imported in this kernel | Runtime → **Restart session**, then run all |
| `unknown model architecture: 'gemma4'` | llama-cpp-python is older than needed | Check that `INSTALL_CFG['version']` is `0.3.38` and that the cached wheel matches |
| `Failed to create llama_context` at every context size | The KV cache is full size (`swa_full` true, llama.cpp's default): about 10.5 GiB at 32K | Keep `CONFIG['swa_full'] = False` (3.1). The lines under each FAILED in 5.2 show the sizes llama.cpp tried |
| Chat link opens a tab with `HTTP ERROR 404` | Colab's "open in a new tab" proxy link is blocked by Chrome's privacy rules | Use the page shown under cell 11.3, or set `CHAT_UI['public_link'] = True` for a link that opens in any tab |
| Chat page area under 11.3 stays empty | The page loaded its settings from an `http://` address, which the browser blocks inside the https notebook | 11.3 now passes Colab's https proxy address to Gradio (`root_path`); if it is still empty, set `CHAT_UI['public_link'] = True` |
| `Only N MiB of VRAM is free` (stops before loading) | Another model is still loaded (for example after re-running cells) | `free_model()`, or Runtime → Restart session, then run all |
| Loads only with 16K or 8K context (red FALLBACK banner) | 8-bit weights leave little VRAM for the 32K cache and buffers | Fine for chat and NL2SQL (prompts are about 3K tokens). For 32K, a smaller file (Q6_K, 9.8 GB) would fit easily, but that changes the quantization, so discuss it first |
| `NOT caching the model on Drive` | Google Drive has less than 12.7 GB free | Optional. Free Drive space yourself, or keep downloading from Hugging Face each session |
| Reasoning text mixed into the answer | Output decoded without special tokens | Use `chat()` / `stream_generate()` from 6.2, not `llm.create_completion()` |
| The model answers without using a tool | Calling a tool is the model's choice | Ask for it ("use the calculator"); check that **Let the model use tools** is on and the tool is ticked |
| `run_sql` is missing from the tools | No PostgreSQL answering at `TOOLS_CFG["sql_dsn"]` | Run 10.2 with `RUN_SCORING_HERE = True` (builds the database in this runtime), then re-run 11.2 and 11.3 |
| `InvalidPathError` when downloading a chat | The file is outside `chat/exports/` | Downloads are limited to that folder on purpose; use the sidebar buttons |
| "This schema cannot be turned into a grammar" | The schema uses a keyword the llama.cpp converter does not support | Remove that keyword, or describe the rule in words; `type`, `properties`, `required`, `enum`, `items`, `minItems`, `maxItems` work |
| Saved chats list is empty after a restart | Drive was not mounted, so chats went to the local disk | Mount Drive in 2.2; check `ROOT` printed there |
| SHA-256 / size mismatch | Corrupt or partial download | The cell deletes the file automatically. Re-run Section 4 |
| `Failed to create llama_context` / CUDA OOM | Not enough VRAM for the context | The notebook falls back automatically (reported loudly). Or lower `CONFIG['n_ctx']` |
| `FAIL: All layers offloaded` | `n_gpu_layers` not -1, or OOM during load | Set `n_gpu_layers=-1`, free the GPU (`free_model()`), re-run Section 5 |
| Very slow generation (< 6 tok/s) | Running on CPU, or another process is using the GPU | Check `nvidia-smi` and the Section 6 checks |
| Thinking text appears in non-thinking mode | Wrong prompt format | Check the prompt-format printout in 6.2 (thinking OFF must end with an empty `<|channel>thought\n<channel|>` block) |
| Drive mount refused | Permission prompt declined | Still works. Set `use_drive_cache=False` to silence it; no caching then |
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {
    "accelerator": "GPU",
    "colab": {"gpuType": "T4", "provenance": [], "name": "gemma4_12b_01_model_loading.ipynb"},
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
nbf.validate(nb)
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
