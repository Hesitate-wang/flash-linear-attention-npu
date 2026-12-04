"""Reproduce long-chain nonfinite behavior without an NPU.

The chunk simulation mirrors the BF16/FP32 data path. The optional FP64
recurrence distinguishes mathematical divergence from chunking/rounding effects.
This is a deterministic diagnostic, not an accuracy gate or a device result.
"""

import argparse
import math
import runpy
from pathlib import Path

import torch


REF = runpy.run_path(str(Path(__file__).with_name("gdn_reference.py")))


def bf16(x):
    return x.to(torch.bfloat16).float()


def mm(a, b):
    return bf16(a) @ bf16(b)


def initial_state(head):
    values = torch.arange(head * 16384, (head + 1) * 16384, dtype=torch.float32)
    return ((values.remainder(257) - 128) * 1.0e-4).reshape(128, 128)


def check_finite(name, chunk, tensor, records):
    if not bool(torch.isfinite(tensor).all()):
        records.append((chunk, name, int(torch.isnan(tensor).sum()), int(torch.isinf(tensor).sum())))
        return False
    return True


def run_head(tokens, head, seed, normalize, g_range=(-1.0, 1.0), beta_range=(-1.0, 1.0)):
    torch.manual_seed(seed)
    q = (torch.rand(tokens, 128) * 0.1 - 0.05).to(torch.bfloat16).float()
    k = (torch.rand(tokens, 128) * 0.1 - 0.05).to(torch.bfloat16).float()
    v = (torch.rand(tokens, 128) * 0.1 - 0.05).to(torch.bfloat16).float()
    g = torch.rand(tokens) * (g_range[1] - g_range[0]) + g_range[0]
    beta = (torch.rand(tokens) * (beta_range[1] - beta_range[0]) + beta_range[0]).to(torch.bfloat16).float()
    if normalize:
        q = bf16(q / torch.sqrt((q * q).sum(dim=1, keepdim=True) + 1.0e-6))
        k = bf16(k / torch.sqrt((k * k).sum(dim=1, keepdim=True) + 1.0e-6))
    state = initial_state(head)
    records = []
    max_state = 0.0
    max_output = 0.0
    max_prefix = 0.0
    max_energy = 0.0
    for chunk, begin in enumerate(range(0, tokens, 64)):
        end = min(begin + 64, tokens)
        gate = REF["_chunk_gate_cumsum"](g[begin:end], False)
        energy = torch.exp(gate)
        max_prefix = max(max_prefix, float(gate.abs().max()))
        max_energy = max(max_energy, float(energy.max()))
        if not check_finite("energy", chunk, energy, records):
            break
        q_seg, k_seg, v_seg = q[begin:end], k[begin:end], v[begin:end]
        beta_seg = beta[begin:end]
        rows = end - begin
        eye = torch.eye(rows)
        lower = torch.tril(torch.ones(rows, rows, dtype=torch.bool), diagonal=-1)
        inclusive = torch.tril(torch.ones(rows, rows, dtype=torch.bool))
        kkt = mm(k_seg, k_seg.T)
        ratio = torch.exp(gate[:, None] - gate[None, :])
        raw = torch.where(lower, kkt * ratio * beta_seg[:, None], torch.zeros_like(kkt))
        try:
            inverse = torch.linalg.inv(eye + raw)
        except Exception as exc:
            records.append((chunk, f"inverse exception: {exc}", -1, -1))
            break
        t = bf16(inverse)
        state_mirror = bf16(state)
        chunk_decay = energy[-1]
        row_decay = chunk_decay / energy
        kbg = bf16(-k_seg * (beta_seg * energy)[:, None])
        vb = bf16(v_seg * beta_seg[:, None])
        w = bf16(t @ kbg)
        v_new = bf16(t @ vb + w @ state_mirror)
        if not check_finite("v_new", chunk, v_new, records):
            break
        right = bf16(v_new * row_decay[:, None])
        state = state * chunk_decay + mm(k_seg.T, right)
        max_state = max(max_state, float(state.abs().max()))
        if not check_finite("state", chunk, state, records):
            break
        qkt = mm(q_seg, k_seg.T)
        a_prime = bf16(torch.where(inclusive, qkt * ratio, torch.zeros_like(qkt)))
        q_exp = bf16(q_seg * energy[:, None])
        fused = q_exp @ state_mirror + a_prime @ v_new
        output = bf16(fused / math.sqrt(128))
        max_output = max(max_output, float(output.abs().max()))
        if not check_finite("output", chunk, output, records):
            break
    return {
        "seed": seed,
        "normalize": normalize,
        "g_range": g_range,
        "beta_range": beta_range,
        "max_prefix": max_prefix,
        "max_energy": max_energy,
        "max_state": max_state,
        "max_output": max_output,
        "first_nonfinite": records[0] if records else None,
    }


def run_recurrent(tokens, head, seed, normalize, g_range=(-1.0, 1.0), beta_range=(-1.0, 1.0)):
    torch.manual_seed(seed)
    q = (torch.rand(tokens, 128) * 0.1 - 0.05).to(torch.bfloat16).float()
    k = (torch.rand(tokens, 128) * 0.1 - 0.05).to(torch.bfloat16).float()
    v = (torch.rand(tokens, 128) * 0.1 - 0.05).to(torch.bfloat16).float()
    g = torch.rand(tokens) * (g_range[1] - g_range[0]) + g_range[0]
    beta = (torch.rand(tokens) * (beta_range[1] - beta_range[0]) + beta_range[0]).to(torch.bfloat16).float()
    if normalize:
        q = bf16(q / torch.sqrt((q * q).sum(dim=1, keepdim=True) + 1.0e-6))
        k = bf16(k / torch.sqrt((k * k).sum(dim=1, keepdim=True) + 1.0e-6))
    q, k, v, g, beta = (x.double() for x in (q, k, v, g, beta))
    state = initial_state(head).double()
    max_state = 0.0
    max_output = 0.0
    first_fp32_overflow = None
    first_nonfinite = None
    for token in range(tokens):
        state = state * torch.exp(g[token])
        delta = (v[token] - k[token] @ state) * beta[token]
        state = state + torch.outer(k[token], delta)
        output = (q[token] @ state) / math.sqrt(128)
        state_max = float(state.abs().max())
        output_max = float(output.abs().max())
        max_state = max(max_state, state_max)
        max_output = max(max_output, output_max)
        if first_fp32_overflow is None and (state_max > 3.4028235e38 or output_max > 3.4028235e38):
            first_fp32_overflow = (token, token // 64, state_max, output_max)
        if first_nonfinite is None and not bool(torch.isfinite(state).all() and torch.isfinite(output).all()):
            first_nonfinite = (token, token // 64)
            break
    return {
        "recurrent_fp64": True,
        "seed": seed,
        "normalize": normalize,
        "g_range": g_range,
        "beta_range": beta_range,
        "max_state": max_state,
        "max_output": max_output,
        "first_fp32_overflow": first_fp32_overflow,
        "first_nonfinite": first_nonfinite,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=11274)
    parser.add_argument("--head", type=int, default=28)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 20260701, 20260813])
    parser.add_argument("--g-range", type=float, nargs=2, default=(-1.0, 1.0))
    parser.add_argument("--beta-range", type=float, nargs=2, default=(-1.0, 1.0))
    parser.add_argument("--skip-raw", action="store_true")
    parser.add_argument("--recurrent", action="store_true")
    parser.add_argument("--only-recurrent", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    all_g = torch.rand(args.tokens, 32) * 2.0 - 1.0
    padded = torch.zeros(((args.tokens + 63) // 64) * 64, 32)
    padded[:args.tokens] = all_g
    prefix = padded.reshape(-1, 64, 32).cumsum(dim=1)
    energy = torch.exp(prefix)
    print({
        "gate_simulation": "all 32 heads",
        "max_abs_prefix": float(prefix.abs().max()),
        "max_energy": float(energy.max()),
        "energy_nonfinite": int((~torch.isfinite(energy)).sum()),
    })
    if not args.only_recurrent:
        for normalize in ((True,) if args.skip_raw else (False, True)):
            for seed in args.seeds:
                print(run_head(args.tokens, args.head, seed, normalize, tuple(args.g_range), tuple(args.beta_range)), flush=True)
    if args.recurrent or args.only_recurrent:
        for normalize in ((True,) if args.skip_raw else (False, True)):
            for seed in args.seeds:
                print(run_recurrent(args.tokens, args.head, seed, normalize, tuple(args.g_range), tuple(args.beta_range)), flush=True)


if __name__ == "__main__":
    main()
