#!/usr/bin/env bash
# Read-only preflight for the RTX 5090 guest. Prints JSON. Changes nothing,
# downloads nothing, starts no server.
set -uo pipefail
q() { nvidia-smi --query-gpu="$1" --format=csv,noheader 2>/dev/null | head -1; }
json_escape() { printf '%s' "$1" | tr -d '\r' | sed 's/\\/\\\\/g; s/"/\\"/g'; }
gpu_name=$(q name); gpu_mem=$(q memory.total); driver=$(q driver_version)
cc=$(q compute_cap); pcie_gen=$(q pcie.link.gen.current); pcie_w=$(q pcie.link.width.current)
power_cap=$(q power.limit); power_max=$(q power.max_limit); vbios=$(q vbios_version)
mem_total_kb=$(awk '/MemTotal/{print $2}' /proc/meminfo 2>/dev/null)
mem_avail_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo 2>/dev/null)
swap_total_kb=$(awk '/SwapTotal/{print $2}' /proc/meminfo 2>/dev/null)
cpu=$(awk -F': ' '/model name/{print $2; exit}' /proc/cpuinfo 2>/dev/null)
krel=$(uname -r)
free_disk=$(df -BG --output=avail / 2>/dev/null | tail -1 | tr -dc '0-9')
toolkit=$(command -v nvcc >/dev/null && nvcc --version | awk -F', ' '/release/{print $2}' | head -1)
pyver=$(python3 -V 2>&1)
torchver=$(python3 -c 'import torch;print(torch.__version__)' 2>/dev/null || echo "absent")
tritonver=$(python3 -c 'import triton;print(triton.version.__version__)' 2>/dev/null || echo "absent")
torch_cc=$(python3 -c 'import torch;print(".".join(str(x) for x in torch.cuda.get_device_capability(0)))' 2>/dev/null || echo "unavailable")
sm_clock=$(q clocks.sm); mem_clock=$(q clocks.mem); temp=$(q temperature.gpu)
cat <<JSON
{
  "checked_at": "$(date -Is)",
  "host": {"kernel": "$(json_escape "$krel")", "cpu": "$(json_escape "$cpu")",
           "mem_total_gib": $(awk -v k="${mem_total_kb:-0}" 'BEGIN{printf "%.1f", k/1048576}'),
           "mem_available_gib": $(awk -v k="${mem_avail_kb:-0}" 'BEGIN{printf "%.1f", k/1048576}'),
           "swap_total_gib": $(awk -v k="${swap_total_kb:-0}" 'BEGIN{printf "%.1f", k/1048576}'),
           "free_disk_gib": ${free_disk:-0}},
  "gpu": {"name": "$(json_escape "$gpu_name")", "memory_total": "$(json_escape "$gpu_mem")",
          "driver": "$(json_escape "$driver")", "compute_cap": "$(json_escape "$cc")",
          "torch_compute_cap": "$(json_escape "$torch_cc")",
          "pcie_link": "$(json_escape "$pcie_gen") x$(json_escape "$pcie_w")",
          "power_cap": "$(json_escape "$power_cap")", "power_max": "$(json_escape "$power_max")",
          "vbios": "$(json_escape "$vbios")", "sm_clock": "$(json_escape "$sm_clock")",
          "mem_clock": "$(json_escape "$mem_clock")", "temp_c": "$(json_escape "$temp")"},
  "toolchain": {"cuda_toolkit": "$(json_escape "${toolkit:-absent}")", "python": "$(json_escape "$pyver")",
                "torch": "$(json_escape "$torchver")", "triton": "$(json_escape "$tritonver")"}
}
JSON
echo
echo "gates: compute_cap must read 12.0 (SM120); torch_compute_cap should agree." >&2
echo "       swap_total_gib must stay at 0 for a fair spill measurement." >&2
echo "       pcie_link shows the negotiated generation and width, which bound host-KV read bandwidth." >&2
