"""PyTorch parity check for the TypeScript GPT (issue 404).

Re-implements the model with plain PyTorch ops, loads the weights exported by
`pnpm parity:export`, recomputes logits, loss and all gradients with PyTorch
autograd, and compares them with the TypeScript results.

    pnpm parity:export --config tiny --dtype f64
    python3 tools/parity.py data/parity

Needs: pip install torch safetensors. Exits with status 1 if any tensor differs
by more than the tolerance for its dtype.

Conventions shared with the TypeScript model (.notes/decisions.md D-6, D-10):
weights are stored [in, out] and applied as x @ W (no transposes); pre-LayerNorm
blocks; GELU with the tanh approximation; LayerNorm ε from the config (1e-5);
the output head is tied to wte (logits = h @ wteᵀ).
"""

import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file


def gpt_loss(W, cfg, ids, targets):
    B, T = ids.shape
    d, H, L, V = cfg["dModel"], cfg["nHead"], cfg["nLayer"], cfg["vocabSize"]
    D = d // H
    eps = cfg.get("lnEps", 1e-5)
    ln = lambda x, name: F.layer_norm(x, (d,), W[name + ".g"], W[name + ".b"], eps)

    x = W["wte"][ids] + W["wpe"][:T]
    causal = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    for l in range(L):
        p = f"blocks.{l}."
        qkv = ln(x, p + "ln1") @ W[p + "attn.w_qkv"] + W[p + "attn.b_qkv"]
        q, k, v = (t.view(B, T, H, D).transpose(1, 2) for t in qkv.split(d, dim=-1))
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(D)
        pattern = scores.masked_fill(causal, float("-inf")).softmax(dim=-1)
        z = (pattern @ v).transpose(1, 2).reshape(B, T, d)
        x = x + z @ W[p + "attn.w_o"] + W[p + "attn.b_o"]
        hidden = F.gelu(ln(x, p + "ln2") @ W[p + "mlp.w_in"] + W[p + "mlp.b_in"], approximate="tanh")
        x = x + hidden @ W[p + "mlp.w_out"] + W[p + "mlp.b_out"]
    logits = ln(x, "ln_f") @ W["wte"].T
    loss = F.cross_entropy(logits.view(-1, V), targets.view(-1))
    return logits, loss


def main(folder):
    folder = Path(folder)
    with safe_open(str(folder / "weights.safetensors"), framework="pt") as f:
        meta = f.metadata()
    cfg = json.loads(meta["config"])
    B, T = int(meta["B"]), int(meta["T"])
    ids = torch.tensor(json.loads(meta["ids"])).view(B, T)
    targets = torch.tensor(json.loads(meta["targets"])).view(B, T)

    W = {name: t.requires_grad_(True) for name, t in load_file(str(folder / "weights.safetensors")).items()}
    expected = load_file(str(folder / "expected.safetensors"))
    dtype = W["wte"].dtype
    tolerance = {"forward": 1e-5, "grad": 1e-4} if dtype == torch.float32 else {"forward": 1e-10, "grad": 1e-9}

    logits, loss = gpt_loss(W, cfg, ids, targets)
    loss.backward()

    ours = {"logits": logits.detach(), "loss": loss.detach()}
    ours.update({f"grad.{name}": t.grad for name, t in W.items()})

    print(f"PyTorch {torch.__version__}, {dtype}, {sum(t.numel() for t in W.values()):,} parameters, "
          f"B={B} T={T}, weights x{meta.get('weightScale', '1')}")
    print(f"{'tensor':<28}{'max |diff|':>12}{'max |ref|':>12}{'relative':>12}  ok")
    failures = 0
    for name, ref in expected.items():
        mine = ours[name].to(ref.dtype).reshape(ref.shape)
        diff = (mine - ref).abs().max().item()
        scale = ref.abs().max().item()
        relative = diff / scale if scale > 0 else diff
        limit = tolerance["grad" if name.startswith("grad.") else "forward"]
        ok = relative <= limit
        failures += not ok
        print(f"{name:<28}{diff:>12.2e}{scale:>12.2e}{relative:>12.2e}  {'ok' if ok else 'FAIL'}")
    print(f"\nloss: TypeScript {expected['loss'].item():.10f}, PyTorch {loss.item():.10f}")
    print("all tensors match" if failures == 0 else f"{failures} tensor(s) outside tolerance")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "data/parity"))
