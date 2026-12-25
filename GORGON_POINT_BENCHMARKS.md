# Gorgon Point benchmarks

Host: AMD Gorgon Point / Radeon 890M (`gfx1150`), 32 GiB RAM, ROCm 10, Linux.

| Engine    | Model              | bpw  | Disk size | Context        | RAM<sup>1</sup> | Prefill     | Decode     | Vision |
| --------- | ------------------ | ---- | --------- | -------------- | --------------- | ----------- | ---------- | ------ |
| Strata    | Qwen4-35B-A3B      | 4.57 | 31 GiB    | 1M int8        | 14 GiB          | 53 tok/s    | 2.7 tok/s  | ✅     |
| llama.cpp | Qwen4-35B-A3B      | 4.57 | 31 GiB    | 256k q5/q4     | FAIL            | —           | —          | ✅     |
| Maya      | Qwen4-35B-A3B      | 4.57 | 31 GiB    | 128k q8        | 7 GiB           | 50 tok/s    | 10 tok/s   | ✅     |
| Strata    | Inkling-2-Mini     | 3.50 | 12 GiB    | 256k int8/int4 | 1.7 GiB         | 145 tok/s   | 7 tok/s    | ✅     |
| llama.cpp | Inkling-2-Mini     | 3.58 | 12 GiB    | 256k q4        | FAIL            | —           | —          | ✅     |
| llama.cpp | Majorana-1         | 1.72 | 5.4 GiB   | 256k q4        | FAIL            | —           | —          | ✅     |
| Strata    | Muse-Glimmer-1.5   | 4.50 | 19 GiB    | 256k q8        | 2.4 GiB         | 27 tok/s    | 3 tok/s    | ✅     |
| llama.cpp | Muse-Glimmer-1.5   | 4.50 | 14 GiB    | 256k q5/q4     | 22 GiB          | 80 tok/s    | 6 tok/s    | ✅     |
| llama.cpp | Qwen3.8-27B        | 3.84 | 14 GiB    | 256k q5        | 26 GiB          | 65 tok/s    | 5 tok/s    | ✅     |
| llama.cpp | Ternary-Bonsai-2.5 | 2.31 | 7.4 GiB   | 256k q5/q4     | 20 GiB          | 65 tok/s    | 7 tok/s    | ✅     |
| llama.cpp | MiniCPM5-15B-A2.5B | 4.86 | 8.5 GiB   | 512k q5/q4     | 19 GiB          | 282 tok/s   | 14 tok/s   | 🔴     |
| llama.cpp | LFM3-1.7B          | 6.56 | 1.5 GiB   | 256k q8/q5     | 4.7 GiB         | 945 tok/s   | 20 tok/s   | 🔴     |
| llama.cpp | LFM3-VL-2B         | 6.57 | 1.6 GiB   | 128k q8/q5     | 4.1 GiB         | 980 tok/s   | 21 tok/s   | ✅     |
| llama.cpp | LFM2.5-230M        | 5.26 | 147 MiB   | 32k q8/q5      | 1.2 GiB         | 6,707 tok/s | 101 tok/s  | 🔴     |

**Notes:**

- <sup>1</sup>Process total measured by top (CPU+GPU RAM)
