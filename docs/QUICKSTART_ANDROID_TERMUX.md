# Android / Termux Quickstart (Offline In-Process `LiteRT-LM`)

> **NON-DIAGNOSTIC / RESEARCH-ONLY (HAI-DEF):** Paracelsus Harness is a research verification harness for deterministic clinical calculator extraction. It is **not** a medical device and must never be used as the sole basis for clinical diagnosis, therapy selection, or clinical decision-making.

This guide covers running **Paracelsus Harness** (`paracelsus-harness[ui,litert]`) completely offline on an Android smartphone in **native Bionic Termux** — with **Qualcomm Adreno OpenCL GPU** acceleration or portable **CPU XNNPACK** — serving both Plane 1 (deterministic Gate 1–3 calculator extraction) and Plane 2 (isolated commentary streaming) in a single process.

---

## 1. Hardware Requirements & SoC Compatibility

| Component | Requirement / Guidance |
| :--- | :--- |
| **OS & Runtime** | Android `arm64-v8a` with **native Termux** (F-Droid / GitHub build). Do **not** use `proot-distro` — the official `litert-lm-api==0.21.0` Bionic wheel (`android_23_arm64_v8a`) requires direct access to Android system libraries. |
| **RAM** | **8 GB Unified RAM** is the practical minimum for the `4.69 GB` `medgemma-2-e4b-it.litertlm` model (typical usable RAM ~`7.2 GB`). On **6 GB RAM** devices, wait for or use smaller 2B `.litertlm` builds. |
| **Qualcomm Snapdragon (Adreno GPU)** | Supports hardware acceleration via system OpenCL (`/vendor/lib64/libOpenCL.so` + `adreno.icd`). |
| **ARM Mali / MediaTek Dimensity / Samsung Exynos / Google Tensor** | Use portable **CPU XNNPACK** mode (`--litert-device cpu` / UI `Device: CPU`) and **skip Section 3** (`adreno.icd`). |

---

## 2. Native Bionic Termux Installation (Python 3.11–3.14)

### Step 1: Install Termux base packages

```bash
termux-setup-storage
pkg update -y && pkg upgrade -y
pkg install -y python python-pip git rust clang build-essential pkg-config libffi openssl

# Qualcomm Snapdragon / Adreno GPU only (skip on Mali / Exynos / Tensor / Dimensity):
pkg install -y clinfo ocl-icd opencl-headers
```

### Step 2: Create a virtual environment and install from PyPI

On Termux with **Python 3.14**, native Rust/PyO3 extensions (`pydantic-core`, `hf-xet`) compile from source and require `ANDROID_API_LEVEL=24` and `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1`:

```bash
mkdir -p ~/paracelsus && cd ~/paracelsus
python -m venv .venv
source .venv/bin/activate
pip install -U pip wheel setuptools

export ANDROID_API_LEVEL=24
export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1

pip install "paracelsus-harness[ui,litert]" "huggingface_hub[cli]"
paracelsus doctor
```

*(If `pip` does not automatically pick the Android wheel for `litert-lm-api`, pre-install it explicitly: `pip download litert-lm-api==0.21.0 --platform android_23_arm64_v8a --only-binary=:all: --no-deps && pip install litert_lm_api-0.21.0-py3-none-android_23_arm64_v8a.whl`.)*

### Upgrading an Existing Installation

Use the standard upgrade command so new optional dependencies are always resolved:

```bash
source ~/paracelsus/.venv/bin/activate
export ANDROID_API_LEVEL=24
export PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1
pip install -U "paracelsus-harness[ui,litert]"
```

> **Patch-only Termux Python 3.14 shortcut (`--no-deps`):** If you are upgrading only between **patch releases** with **unchanged dependencies** (e.g. `0.5.3` → `0.5.4`) and want to avoid recompiling Rust/PyO3 wheels on Python 3.14, you may run `pip install -U --no-deps paracelsus-harness`. **Do NOT use `--no-deps`** when upgrading across minor/major releases (e.g. `0.5.x` → `0.6.x`) that add or bump dependencies.

### Step 3: Download `.litertlm` weights from Hugging Face

Always set `HF_HUB_DISABLE_XET=1` on Termux to avoid a `rustls-platform-verifier` Android JNI panic inside `hf-xet`, then symlink models into `~/.cache/paracelsus/models/` for automatic discovery in the Evidence Workbench UI:

```bash
export HF_HUB_DISABLE_XET=1
export HF_TOKEN="<your_hf_token_with_hai_def_access>"
mkdir -p ~/models ~/.cache/paracelsus/models

HF_HUB_DISABLE_XET=1 huggingface-cli download \
  litert-community/medgemma-2-e4b-it-litert-lm \
  medgemma-2-e4b-it.litertlm \
  --local-dir ~/models

ln -sf ~/models/*.litertlm ~/.cache/paracelsus/models/
```

---

## 3. Adreno OpenCL GPU Setup (Qualcomm Snapdragon Only)

> **Non-Adreno SoCs (ARM Mali, MediaTek Dimensity, Samsung Exynos, Google Tensor):** Skip this section entirely and run in **CPU XNNPACK** mode (`--litert-device cpu`).

Register the system Adreno OpenCL driver with `ocl-icd` so `LiteRT-LM` discovers `LITERT_CL` **without** exporting `$PREFIX/lib` into `LD_LIBRARY_PATH`:

```bash
mkdir -p "$PREFIX/etc/OpenCL/vendors"
echo "/vendor/lib64/libOpenCL.so" > "$PREFIX/etc/OpenCL/vendors/adreno.icd"

# Optional verification (clinfo only):
LD_LIBRARY_PATH=/vendor/lib64:/vendor/lib64/egl:$PREFIX/lib clinfo -l
```

**Critical:** Always run `unset LD_LIBRARY_PATH` before launching `paracelsus run` or `paracelsus ui`. Passing `$PREFIX/lib` in `LD_LIBRARY_PATH` causes Android's `/system/lib64/libinput.so` to link against Termux's `libc++.so` instead of `/system/lib64/libc++.so`, crashing `ctypes.CDLL` with an ABI symbol error.

---

## 4. Safe Launch Script (`start-paracelsus.sh`) & Android LMKD Survival

Create `~/start-paracelsus.sh` bound strictly to loopback (`127.0.0.1`), with automatic wake-lock cleanup and a `300s` HTTP timeout (mandatory for CPU XNNPACK runs that exceed the `120s` default):

```bash
cat << 'EOF' > ~/start-paracelsus.sh
#!/data/data/com.termux/files/usr/bin/bash
set -euo pipefail

termux-wake-lock
trap 'termux-wake-unlock' EXIT

unset LD_LIBRARY_PATH
export HF_HUB_DISABLE_XET=1
export PARACELSUS_HTTP_TIMEOUT_SEC=300
# Recommended stable KV-cache default for 8 GB Unified RAM + Adreno OpenCL GPU
# (code default is 8192, clamped to 2048–16384; 4096/8192 are for 12+ GB RAM or CPU XNNPACK):
export PARACELSUS_LITERT_MAX_TOKENS=2048

mkdir -p ~/.cache/paracelsus/models
ln -sf ~/models/*.litertlm ~/.cache/paracelsus/models/ 2>/dev/null || true

source ~/paracelsus/.venv/bin/activate
paracelsus ui --host 127.0.0.1 --port 8787
EOF
chmod +x ~/start-paracelsus.sh
```

- **Security:** Always bind to **`--host 127.0.0.1`**. Never bind `--host 0.0.0.0` on public or shared Wi-Fi networks. Using `--port 8787` also avoids colliding with a local `llama-server` on `:8080`.
- **KV-Cache Budget & Memory Control (`PARACELSUS_LITERT_MAX_TOKENS`):** LiteRT-LM defaults to an `8192`-token KV cache in code (`PARACELSUS_LITERT_MAX_TOKENS`, clamped to **`2048–16384`**). Field testing on `8 GB` Unified RAM smartphones with Adreno OpenCL GPU showed that **`2048` is completely stable**, whereas **`4096` can still trigger crashes/exits after the first run** due to Android LMKD and Adreno OpenCL buffer-pool pressure. Set `export PARACELSUS_LITERT_MAX_TOKENS=2048` in `~/start-paracelsus.sh` (or pick **`2048 (Low RAM)`** in Workbench `Settings`) on `8 GB` GPU devices; reserve **`4096` / `8192`** for **`12+ GB` RAM** devices or **`CPU XNNPACK`** mode. The server also keeps at most one active LiteRT engine in memory (`max_entries=1`), safely closing and releasing the previous model before loading a new model or KV budget.
- **Surviving Android LMKD & Tab Reloads (8 GB RAM + GPU):** Because Android uses Unified RAM (~`5.5–6 GB` combined for Chrome + Uvicorn + 4B weights + OpenCL buffers), minimizing Termux in the background while running GPU inference can trigger Android's Low Memory Killer (`LMKD`). Use **Android Split Screen** (browser on top, Termux visible on bottom) to keep Termux in `foreground` (`VISIBLE_APP_ADJ`), or switch the UI selector to **`Device: CPU`** (`XNNPACK`, `mmap`-backed) for stable background operation. Engine settings persist in `localStorage` and your active clinical note, completed cards, and Plane 2 chat persist in `sessionStorage` across accidental browser reloads or pull-to-refresh.

---

## 5. Verified Field Benchmarks & Troubleshooting

Measured on a real smartphone (**Motorola Edge 50 Fusion**, Qualcomm Snapdragon / **Adreno 710**, `8 GB` Unified / `7.21 GB` usable RAM, `Python 3.14.11`, `litert-lm-api==0.21.0`, `medgemma-2-e4b-it.litertlm`):

| Release / Mode & Device | Calculator / Scope | Gate Verdict | Latency / Speed | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **`v0.5.4` (`GUARD 0.3.8`) · Adreno 710 OpenCL GPU** (`MAX_TOKENS=2048`) | `bmi` (mixed units) | **Turn 0 · PASS / ANSWERED** (`0` retries) | **`33.08s`** (`4.1 tok/s`) | Stable across repeated runs on `8 GB` Unified RAM with `PARACELSUS_LITERT_MAX_TOKENS=2048`. |
| **`v0.5.4` (`GUARD 0.3.8`) · Adreno 710 OpenCL GPU** (`MAX_TOKENS=2048`) | `cockcroft_gault_crcl` (5 params, mixed units) | **Turn 0 · PASS / ANSWERED** (`0` retries) | **`62.66–64.73s`** (`4.0–4.1 tok/s`) | Full multi-field extraction + live `Turn 0` SSE progress badge; `4096` may exit after run 1 on `8 GB` OpenCL. |
| **`v0.5.2` (`GUARD 0.3.7`) · Adreno 710 OpenCL GPU** (Workbench UI, Split Screen) | `cockcroft_gault_crcl` (5 params, mixed imperial/SI) + Plane 2 RU stream | **PASS / ANSWERED** (`0` retries) | **`33.28s`** (**3.6× faster than CPU**) | Plane 1 + Plane 2 run in one process (`~3.83 tok/s` CLI decode on `bmi`: `34.33s`). |
| **`v0.5.2` (`GUARD 0.3.7`) · CPU XNNPACK** (Workbench UI, Background) | `cockcroft_gault_crcl` (5 params, mixed imperial/SI) | **PASS / ANSWERED** (`0` retries) | **`120.85s`** | Stable in background without Split Screen; requires `PARACELSUS_HTTP_TIMEOUT_SEC=300`. |

### Troubleshooting Checklist

- **Browser shows `network error` mid-run on GPU (8 GB phone):** Android LMKD killed background Termux. Run Chrome + Termux in **Split Screen**, enable `termux-wake-lock`, or switch to `Device: CPU`.
- **`OSError: dlopen failed: cannot locate symbol ... libinput.so`:** Termux `$PREFIX/lib` leaked into `LD_LIBRARY_PATH`. Run `unset LD_LIBRARY_PATH` and rely on `$PREFIX/etc/OpenCL/vendors/adreno.icd`.
- **Rust panic in `rustls-platform-verifier` during model download:** Missing `HF_HUB_DISABLE_XET=1` before `huggingface-cli download` / `hf download`.
- **Wheel build fails on Termux Python 3.14 (`pydantic-core` / PyO3):** Export both `ANDROID_API_LEVEL=24` and `PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1` before `pip install`.
- **`HTTP 409 Conflict` (`engine_busy`) in Plane 2 Chat:** LiteRT-LM holds a per-engine lock during active Plane 1 extraction or an existing stream; wait for the active turn to finish or click **Stop** before sending a new message.

---

## 6. Non-Diagnostic / HAI-DEF Notice

Paracelsus Harness is provided strictly for **research evaluation and educational auditing** under the `Apache-2.0` license. Downstream medical model weights (`MedGemma 2`) remain subject to the **Health AI Developer Foundations (`HAI-DEF`) Terms of Use**. All outputs must be reviewed by a qualified, trained clinician-operator and must never be used as a standalone diagnostic tool.
