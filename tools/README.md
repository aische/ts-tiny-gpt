# Python tools

Optional helpers that check the TypeScript implementation against established
Python libraries. They aren't part of `pnpm check`.

Requirements: Python 3.10+, plus `pip install torch safetensors numpy`.

## PyTorch parity check (`parity.py`)

Re-implements the GPT in plain PyTorch, loads weights exported from
TypeScript, and compares logits, loss and every parameter gradient.

```sh
pnpm parity:export --config tiny --dtype f64 --weight-scale 5   # or --config default --dtype f32
python3 tools/parity.py data/parity
```

Tolerances (largest difference relative to the tensor's largest value):
1e-5 for logits and loss and 1e-4 for gradients in f32; 1e-10 and 1e-9 in f64.
`--weight-scale` enlarges the weights so attention and GELU are strongly nonlinear.

## safetensors fixture (`make-safetensors-fixture.py`)

Writes `tests/fixtures/python.safetensors` with Hugging Face's own library,
so the TypeScript decoder is tested against an independent writer.

```sh
python3 tools/make-safetensors-fixture.py
```
