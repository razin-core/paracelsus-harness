# Local Quickstart (4-bit Q4 on Consumer PCs & Laptops)

> **NON-DIAGNOSTIC / RESEARCH-ONLY (HAI-DEF):** Paracelsus Harness is a research verification harness for deterministic clinical calculator extraction. It is **not** a medical device and must never be used as the sole basis for clinical diagnosis or treatment decisions.

This guide covers running **Paracelsus Harness** locally on a standard Windows, Linux, or macOS computer with **8–16 GB RAM** (CPU-only or an entry-level consumer GPU such as GTX 1660 / RTX 2060–3060) using `llama-server` and the local Evidence Workbench UI.

---

## 1. Choosing a Quantization (`Q4` vs `Q8_0`)

| Quantization | Approx. File Size | Min Free RAM / VRAM | Recommended Hardware | Typical Speed (MedGemma 2 / Gemma 4 E4B) |
| :--- | :--- | :--- | :--- | :--- |
| **`UD-Q4_K_XL`** / **`Q4_K_M`** | **~4.5 GB** | **~6 GB RAM** (or 6 GB VRAM) | Standard PC / laptop (8–16 GB RAM), GTX 1660 / RTX 2060–3060 | CPU: ~4–12 tok/s (~10–25 s/note)<br/>GPU: ~30–60 tok/s (~2–3 s/note) |
| `Q8_0` | ~8.0 GB | ~10–12 GB RAM/VRAM | Dedicated evaluation GPU (Colab T4/L4, RTX 3060 12 GB+) | GPU: ~35–70 tok/s |

For everyday local usage on an 8–16 GB machine, use **`UD-Q4_K_XL`** or **`Q4_K_M`** (GGUF). Avoid `Q8_0` on 8 GB laptops or 6–8 GB GPUs.

---

## 2. Three-Command Setup (`llama-server` + Evidence Workbench)

### Step 1: Install Paracelsus Harness with UI extras

```bash
git clone https://github.com/razin-core/paracelsus-harness.git
cd paracelsus-harness
uv sync --extra ui
```

*(Alternatively with `pip`: `pip install -e ".[ui]"` using Python 3.11 or 3.12.)*

### Step 2: Start `llama-server` (Safe Deterministic Default — Recommended)

Use explicit `--reasoning off --reasoning-budget 0` so Plane 1 GBNF JSON extraction never wastes tokens in hidden thinking loops on CPU or GPU:

```bash
# CPU-only (use -ngl 0) or GPU offload (use -ngl 99 on NVIDIA/Metal/Vulkan)
llama-server \
  -m /path/to/your-model-UD-Q4_K_XL.gguf \
  --host 127.0.0.1 --port 8080 \
  -c 8192 -np 1 -fa on -ngl 99 \
  --jinja --reasoning off --reasoning-budget 0
```

> **Windows PowerShell tip:** Replace line-continuation `\` with `` ` `` and quote paths containing spaces. On CPU-only machines, change `-ngl 99` to `-ngl 0`.

### Step 3: Launch the Evidence Workbench UI

```bash
uv run paracelsus ui --host 127.0.0.1 --port 8787
```

Open `http://127.0.0.1:8787` in your browser, switch to **Live Mode**, and verify the local `llama-server` status indicator turns green.

> **Slow / 2-vCPU CPU-only tip (`PARACELSUS_HTTP_TIMEOUT_SEC`):** Both Plane 1 and Plane 2 HTTP clients default to a `120s` request timeout. On low-core CPU machines running 4–6 card bundles or long Cyrillic notes, raise the timeout via `PARACELSUS_HTTP_TIMEOUT_SEC=300` (clamped to **`10–600s`**; invalid values safely fall back to `120s`):
>
> ```bash
> PARACELSUS_HTTP_TIMEOUT_SEC=300 uv run paracelsus ui --host 127.0.0.1 --port 8787
> ```

---

## 3. Optional GPU Profile for Upcoming `v0.5.0` `Deep Think` Mode

When using the upcoming `v0.5.0` Two-Plane Chat (`Deep Think` toggle in Plane 2 on a fast GPU), global `--reasoning off --reasoning-budget 0` disables thinking server-wide. To allow per-request thinking control in `llama.cpp` (`b9982+`):

```bash
llama-server \
  -m /path/to/your-model-UD-Q4_K_XL.gguf \
  --host 127.0.0.1 --port 8080 \
  -c 8192 -np 1 -fa on -ngl 99 \
  --jinja --reasoning-budget -1 \
  --reasoning-budget-message $'\nEnough analysis. Provide the concise answer now.\n'
```

- **Per-request protocol:** `llama-server` reads per-request budgets from the HTTP JSON body field **`reasoning_budget_tokens`** (with fallback **`thinking_budget_tokens`**) and optional **`reasoning_budget_message`**.
- **Plane 1 protection:** Paracelsus Harness forces `enable_thinking: false` and `reasoning_budget_tokens: 0` on all Plane 1 calculator extractions so Gate 1–3 GBNF extraction stays deterministic even when the server allows reasoning for Plane 2.
- On CPU-only machines, stick with the **Safe Deterministic Default** (`--reasoning off --reasoning-budget 0`).

---

## 4. Security & Privacy Notes

- **Loopback-only by default:** Both `llama-server` (`127.0.0.1:8080`) and `paracelsus ui` (`127.0.0.1:8787`) bind strictly to localhost; SSRF guards reject non-loopback inference URLs unless explicitly overridden via `PARACELSUS_UI_ALLOW_REMOTE=1`.
- **Verify installation:** Run `uv run paracelsus doctor` to confirm `paracelsus_version`, `guard_version`, and all 39 registered calculators.
