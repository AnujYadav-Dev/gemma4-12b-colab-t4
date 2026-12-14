"""Generates 00_prepare_on_cpu.ipynb. Reuses helper code from 01_model_loading.ipynb so both stay identical.
Usage: python build_nb0.py <path to 01 notebook> <output path>"""
import sys
import nbformat as nbf

NB01, OUT = sys.argv[1], sys.argv[2]
nb01 = nbf.read(NB01, as_version=4)
get = lambda prefix: next(c.source for c in nb01.cells if c.cell_type == "code" and c.source.startswith(prefix))

cell_23 = get("# 2.3")
BUILD_WHEEL_SRC = cell_23[cell_23.index("BUILD_TOOLS = {"):cell_23.index("INSTALL_REPORT =")].rstrip()
CELL_41 = get("# 4.1")
cell_22 = get("# 2.2")
FOLDER_SRC = cell_22[cell_22.index("# --- project folders"):cell_22.index("# --- end project folders ---")]
FOLDER_SRC += "# --- end project folders ---"
cell_42 = get("# 4.2")
ENSURE_MODEL_SRC = cell_42[:cell_42.index("t0 = time.time()")].rstrip()

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Step 0 (Gemma 4 12B): prepare everything on a CPU runtime (no GPU time used)

This notebook does the slow jobs **once**, on Colab's free **CPU** runtime, and saves the results to Google Drive:

1. **The CUDA engine (`llama-cpp-python 0.3.38`, sm_75)** goes to `engine/`. It is model-independent, so if the Qwen project already built it (`MyDrive/qwen35_t4_eval/wheels/`), it is copied. It is compiled (15-35 min) **only if it is missing**.
2. **Download and verify the model:** `gemma-4-12b-it-Q8_0.gguf`, 12.67 GB, SHA-256 checked. It is copied to `model/` **only if Drive has room**.

Everything goes into **one project folder** on Drive, the folder that holds both notebooks (default
`MyDrive/Gemma 4 12B 8Bit/`; change `INSTALL_CFG["project_root"]` in cell 1.1 if yours has another name). Notebook 01
explains each sub-folder; a `FOLDERS.md` file in the folder lists them too.

Then `01_model_loading.ipynb`, on the T4, installs the cached wheel (seconds) and copies the model from Drive (or downloads it, if it could not be cached).

### How to run
1. **Runtime → Change runtime type → CPU**, then **Connect**.
2. **Runtime → Run all**, and allow the Google Drive mount.
3. *Estimated* time: under 1 min if the wheel is already on Drive (otherwise 2-4 min for the CUDA compiler plus 15-35 min compiling), then 3-8 min downloading, 1-2 min hashing and 3-10 min copying 12.7 GB to Drive.
4. **Google Drive space:** about 13 GB free is needed to cache the model. A free account has 15 GB in total and the Qwen project uses about 6 GB, so it may not fit. That is fine: notebook 01 then downloads the model from Hugging Face each session. This notebook never deletes anything on Drive.

**Why this works:** the Colab CPU and GPU runtimes use the same OS and Python (Ubuntu 24.04.5, Python 3.13.18). The wheel is compiled to native T4 code (`sm_75`) against CUDA 13.0, the version on the GPU runtime.
""")

md(r"""
---
## 1. Settings and environment check
These settings **must match** `01_model_loading.ipynb` (same version, CUDA architecture, build flags and Drive folders).
""")
code(r'''
# 1.1  Settings + environment check
import os, sys, json, time, shutil, platform, subprocess, importlib.util, zipfile, tempfile
from pathlib import Path

IN_COLAB = importlib.util.find_spec("google.colab") is not None
WORK_DIR = Path("/content") if Path("/content").exists() else Path.cwd()


def run_cmd(cmd: str, timeout: int = 1800) -> str:
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (out.stdout + out.stderr).strip()


PREP_CFG = {
    # --- must match the GPU runtime (checked 2026-12-08: Colab GPU image ships CUDA toolkit 13.0, nvcc 13.0.88) ---
    "cuda_version": "13.0",
    "cuda_apt_packages": ["cuda-nvcc-13-0", "cuda-cudart-dev-13-0", "libcublas-dev-13-0",
                          "cuda-nvml-dev-13-0",    # nvml.h: required by ggml-cuda.cu (preinstalled on the GPU image)
                          "cuda-cccl-13-0", "cuda-driver-dev-13-0",
                          "cuda-cuobjdump-13-0"],  # only used to verify the compiled GPU code (section 3.3)
    "cuda_keyring_url": "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb",
    "expected_python": "3.13",
    "expected_os": "Ubuntu 24.04",
}
INSTALL_CFG = {   # identical to 01_model_loading.ipynb, Section 2.1
    "package": "llama-cpp-python",
    "version": "0.3.38",
    "cuda_arch": "75",
    "project_root": "/content/drive/MyDrive/Gemma 4 12B 8Bit",  # the Drive folder that holds these notebooks
    "legacy_root": "/content/drive/MyDrive/qwen35_t4_eval",       # Qwen project: engine copied from here once
    "local_project_dir": str(WORK_DIR / "gemma4_t4_eval"),
}
INSTALL_CFG["cmake_args"] = " ".join([
    "-DGGML_CUDA=on",
    f"-DCMAKE_CUDA_ARCHITECTURES={INSTALL_CFG['cuda_arch']}",
    "-DGGML_NATIVE=OFF",
    "-DLLAMA_BUILD_TESTS=OFF",
    "-DLLAMA_BUILD_EXAMPLES=OFF",
])

ENV_INFO = {
    "python_version": platform.python_version(),
    "python_tag": f"cp{sys.version_info.major}{sys.version_info.minor}",
    "os": run_cmd("lsb_release -ds"),
    "cpu_count": os.cpu_count(),
    "gpu_attached": shutil.which("nvidia-smi") is not None,
    "disk_free_gb": round(shutil.disk_usage(WORK_DIR).free / 1e9, 1),
}
for k, v in ENV_INFO.items():
    print(f"{k:16s}: {v}")

if ENV_INFO["gpu_attached"]:
    print("\nNOTE: a GPU is attached. This notebook doesn't need one: switch to a CPU runtime to save GPU quota.")
if not ENV_INFO["python_version"].startswith(PREP_CFG["expected_python"]):
    print(f"\nWARNING: Python {ENV_INFO['python_version']} != expected {PREP_CFG['expected_python']}. The wheel is keyed by "
          "Python version; it will only be used if the GPU runtime has the same version.")
if PREP_CFG["expected_os"] not in ENV_INFO["os"]:
    print(f"\nWARNING: OS is '{ENV_INFO['os']}', expected {PREP_CFG['expected_os']}. Check that the CUDA apt repo URL matches.")
''')
code(r'''
# 1.2  Mount Google Drive and create the project folders (same layout as notebook 01)
if not IN_COLAB:
    raise RuntimeError("Run this notebook in Google Colab (it saves to Google Drive).")
from google.colab import drive
drive.mount("/content/drive")
DRIVE_OK = True
DRIVE_DIR = Path(INSTALL_CFG["project_root"]); DRIVE_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_DIR = Path(INSTALL_CFG["local_project_dir"]); LOCAL_DIR.mkdir(parents=True, exist_ok=True)

''' + FOLDER_SRC + r'''

drive_free_gb = shutil.disk_usage("/content/drive").free / 1e9
print(f"Project folder: {ROOT} | Drive free (as reported by the mount): {drive_free_gb:.1f} GB")
if drive_free_gb < 13:
    print(f"NOTE: only {drive_free_gb:.1f} GB free on Drive; the 12.7 GB model will NOT be cached there (checked again "
          "in Section 4). Notebook 01 will download it from Hugging Face each session instead.")
''')

md(r"""
---
## 2. Install the CUDA compiler (CUDA 13.0, from NVIDIA's official apt repository)
Only the compiler and the headers/libraries needed to *link* are installed (about 0.5 GB download). `cuda-driver-dev` provides the `libcuda` link stub. The real driver comes from the GPU runtime when the model runs.
""")
code(r'''
# 2.1  Install nvcc + CUDA dev libraries (skipped if already present, or if the wheel is already on Drive)
WHEEL_KEY = f"{ENV_INFO['python_tag']}-cuda{PREP_CFG['cuda_version']}-sm{INSTALL_CFG['cuda_arch']}"
DRIVE_WHEEL_DIR = P["engine"] / WHEEL_KEY
WHEEL_ALREADY_CACHED = bool((sorted(DRIVE_WHEEL_DIR.glob(f"llama_cpp_python-{INSTALL_CFG['version']}-*.whl"))
                             if DRIVE_WHEEL_DIR.exists() else []) or adopt_legacy_wheel(DRIVE_WHEEL_DIR))
print("Wheel key:", WHEEL_KEY, "| already on Drive:", WHEEL_ALREADY_CACHED, f"({DRIVE_WHEEL_DIR})")
CUDA_HOME = Path(f"/usr/local/cuda-{PREP_CFG['cuda_version']}")
NVCC_PATH = CUDA_HOME / "bin" / "nvcc"
def missing_packages(pkgs):
    """Packages from the list that dpkg does not report as installed."""
    return [p for p in pkgs
            if "install ok installed" not in run_cmd(f"dpkg-query -W -f='${{Status}}' {p} 2>/dev/null")]


missing = missing_packages(PREP_CFG["cuda_apt_packages"])
if WHEEL_ALREADY_CACHED:
    print("The wheel is already cached: skipping the CUDA compiler install. (cuobjdump for the check in 3.3 is still installed.)")
    missing = [p for p in missing if p == "cuda-cuobjdump-13-0"]
if missing:   # install only what is missing, so a re-run on the same runtime also picks up new packages
    t0 = time.time()
    print("Installing:", missing)
    if not Path("/etc/apt/sources.list.d/cuda-ubuntu2404-x86_64.list").exists():
        print(run_cmd(f"wget -q -O /tmp/cuda-keyring.deb {PREP_CFG['cuda_keyring_url']} && dpkg -i /tmp/cuda-keyring.deb"))
    print(run_cmd("apt-get update -qq")[-500:])
    out = run_cmd("DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends " + " ".join(missing))
    print(out[-1500:])
    print(f"CUDA install took {time.time() - t0:.0f}s")
else:
    print("All CUDA packages already installed.")
still_missing = missing_packages(["cuda-cuobjdump-13-0"] if WHEEL_ALREADY_CACHED else PREP_CFG["cuda_apt_packages"])
if still_missing:
    raise RuntimeError(f"apt could not install {still_missing}. See the apt output above.")
if WHEEL_ALREADY_CACHED:
    print("Skipping the compiler checks: nothing will be compiled.")
    nvcc_release = PREP_CFG["cuda_version"]
    ENV_INFO["nvcc_path"], ENV_INFO["nvcc_version"] = None, nvcc_release
else:
    if not NVCC_PATH.exists():
        raise RuntimeError(f"nvcc not found at {NVCC_PATH} after install. See the apt output above.")
    # Headers the llama.cpp CUDA backend includes: fail now (in seconds) instead of 10 minutes into the compile
    inc = CUDA_HOME / "targets" / "x86_64-linux" / "include"
    headers = {h: (inc / h).exists() for h in ["cuda.h", "cuda_runtime.h", "cublas_v2.h", "cublasLt.h", "nvml.h",
                                                "cuda_fp16.h", "cuda_bf16.h", "cuda_fp8.h"]}
    print("Required headers present:", headers)
    if not all(headers.values()):
        raise RuntimeError(f"Missing CUDA headers: {[h for h, ok in headers.items() if not ok]}")
    nvcc_release = run_cmd(f"{NVCC_PATH} --version | grep -o 'release [0-9.]*' | cut -d' ' -f2")
    ENV_INFO["nvcc_path"], ENV_INFO["nvcc_version"] = str(NVCC_PATH), nvcc_release
    print("nvcc:", NVCC_PATH, "| release", nvcc_release)
assert nvcc_release == PREP_CFG["cuda_version"], f"nvcc {nvcc_release} != target CUDA {PREP_CFG['cuda_version']}"
''')

md(r"""
---
## 3. Compile `llama-cpp-python` with CUDA and save the wheel to Drive
Uses exactly the same build function and flags as `01_model_loading.ipynb`. The wheel goes to `engine/<python>-cuda<version>-sm75/` in the project folder, which is where notebook 01 looks. If it is already there (or was copied from the Qwen project in 2.1), nothing is built.
""")
code(r'''
# 3.1  Build helpers: installs cmake, ninja, scikit-build-core, then compiles (same code as 01_model_loading.ipynb, Section 2.3)
NVCC_PATH = str(NVCC_PATH)
os.environ["CUDAToolkit_ROOT"] = str(CUDA_HOME)   # make CMake use this toolkit
import re

''' + BUILD_WHEEL_SRC + r'''
''')
code(r'''
# 3.2  Build (or reuse) the wheel and copy it to Drive
print("Wheel key:", WHEEL_KEY, "(notebook 01 must compute the same key on the GPU runtime)")

existing = sorted(DRIVE_WHEEL_DIR.glob(f"llama_cpp_python-{INSTALL_CFG['version']}-*.whl")) if DRIVE_WHEEL_DIR.exists() else []
if existing:
    WHEEL = existing[-1]
    print("Already cached on Drive, skipping the build:", WHEEL)
else:
    built = build_wheel(LOCAL_DIR / "wheels")
    DRIVE_WHEEL_DIR.mkdir(parents=True, exist_ok=True)
    WHEEL = DRIVE_WHEEL_DIR / built.name
    shutil.copy2(built, WHEEL)
    shutil.copy2(LOCAL_DIR / "llama_cpp_build.log", DRIVE_WHEEL_DIR / "llama_cpp_build.log")
    print("Saved to Drive:", WHEEL)
''')
code(r'''
# 3.3  Verify the wheel really contains CUDA code for the T4 (we cannot import it here: there is no GPU driver)
with tempfile.TemporaryDirectory() as tmp:
    with zipfile.ZipFile(WHEEL) as z:
        names = z.namelist()
        cuda_libs = [n for n in names if "ggml-cuda" in n and n.endswith(".so")]
        z.extractall(tmp)
    print("Files in wheel:", len(names), "| CUDA backend libs:", cuda_libs)
    if not cuda_libs:
        raise RuntimeError("Wheel has no libggml-cuda.so: it was built WITHOUT CUDA. Delete it from Drive and rebuild.")
    lib = Path(tmp) / cuda_libs[0]
    needed = run_cmd(f"readelf -d {lib} | grep NEEDED")
    archs = run_cmd(f"{CUDA_HOME}/bin/cuobjdump --list-elf {lib} | grep -o 'sm_[0-9]*' | sort -u")
    print("Linked libraries:\n" + needed)
    print("GPU code compiled for:", archs.split())
    WHEEL_CHECK = {"has_cuda_backend": True,
                   "links_cudart": "libcudart" in needed, "links_cublas": "libcublas" in needed,
                   "has_sm_75_code": "sm_75" in archs}
print(json.dumps(WHEEL_CHECK, indent=2))
assert all(WHEEL_CHECK.values()), "Wheel verification failed (see above)."
''')

md(r"""
---
## 4. Download, verify and cache the model on Drive
Same code as Section 4 of `01_model_loading.ipynb`: pinned revision, resumable download, then size, GGUF header, architecture `gemma4`, Q8_0 type and SHA-256 checks, then a copy to Drive **if Drive has room** (otherwise it says so and skips the copy).
""")
code(r'''
# 4.0  Model settings (identical values to CONFIG in 01_model_loading.ipynb)
CONFIG = {
    "model_repo": "unsloth/gemma-4-12b-it-GGUF",
    "model_revision": "fc034cfff751157913579611efad8462ac1be606",
    "model_filename": "gemma-4-12b-it-Q8_0.gguf",
    "expected_size_bytes": 12_669_647_680,
    "expected_sha256": "f20e7ff1be28c283eeeb18fc895733791c56a5851d5cd3fe9691b7f7d12afa72",
    "expected_architecture": "gemma4",
    "expected_gguf_file_type": 7,
    "verify_sha256": True,
    "local_model_dir": str(LOCAL_DIR / "models"),
    "drive_model_dir": str(P["model"]),
    "cache_model_on_drive": True,
}
Path(CONFIG["local_model_dir"]).mkdir(parents=True, exist_ok=True)
MODEL_PATH = Path(CONFIG["local_model_dir"]) / CONFIG["model_filename"]
''')
code(CELL_41)
code(ENSURE_MODEL_SRC + r'''


t0 = time.time()
MODEL_PATH, MODEL_SOURCE, MODEL_CHECKS = ensure_model(CONFIG)
print(f"\nModel verified: {MODEL_PATH} | source: {MODEL_SOURCE} | {time.time() - t0:.0f}s")
for k, v in MODEL_CHECKS.items():
    print(f"  {k:22s}: {v}")
drive_copy = Path(CONFIG["drive_model_dir"]) / CONFIG["model_filename"]
print("On Drive:", drive_copy.exists(), f"({drive_copy.stat().st_size if drive_copy.exists() else 0:,} bytes)")
''')

md(r"""
---
## 5. Summary
When the wheel and model checks say `True`, disconnect this CPU runtime and open `01_model_loading.ipynb` on a **T4 GPU** runtime. `model_on_drive: False` is fine: notebook 01 then downloads the model.
""")
code(r'''
# 5.1  Summary + save a record to Drive
from datetime import datetime, timezone
summary = {
    "wheel_key": WHEEL_KEY,
    "wheel_on_drive": str(WHEEL),
    "wheel_checks_pass": all(WHEEL_CHECK.values()),
    "model_on_drive": drive_copy.exists() and drive_copy.stat().st_size == CONFIG["expected_size_bytes"],
    "model_checks_pass": MODEL_CHECKS["all_ok"],
}
for k, v in summary.items():
    print(f"{k:20s}: {v}")
rec = {"prepared_at": datetime.now(timezone.utc).isoformat(), "environment": ENV_INFO, "prep_cfg": PREP_CFG,
       "install_cfg": INSTALL_CFG, "wheel_checks": WHEEL_CHECK, "model_checks": MODEL_CHECKS, "summary": summary}
(P["runs"] / "gemma4_12b_cpu_prepare.json").write_text(json.dumps(rec, indent=2, default=str))
print("\nNext: Runtime -> Disconnect and delete runtime, then open 01_model_loading.ipynb on a T4 GPU runtime.")
''')

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {"colab": {"provenance": [], "name": "gemma4_12b_00_prepare_on_cpu.ipynb"},
               "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
               "language_info": {"name": "python"}}
nbf.validate(nb)
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
