"""Write tests/fixtures/python.safetensors with Hugging Face's own safetensors
library, so the TypeScript decoder is tested against an independent writer.

    python3 tools/make-safetensors-fixture.py

Needs: pip install safetensors numpy. The expected values are repeated in
tests/io/safetensors.test.ts; change both together.
"""

from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

tensors = {
    "weight": (np.arange(6, dtype=np.float32) / 4).reshape(2, 3),  # [[0, .25, .5], [.75, 1, 1.25]]
    "bias": np.array([1.5, -2.25, 1e-300], dtype=np.float64),
    "scalar": np.array(3.25, dtype=np.float32),
    "empty": np.zeros((0,), dtype=np.float32),
}
out = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "python.safetensors"
save_file(tensors, str(out), metadata={"source": "python safetensors", "purpose": "fixture"})
print(f"wrote {out} ({out.stat().st_size} bytes)")
