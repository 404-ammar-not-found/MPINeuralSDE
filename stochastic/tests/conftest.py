"""Pin the stochastic test suite to CPU.

The library now defaults ``device="auto"`` (cuda -> mps -> cpu) so the stack uses
the GPU by default. The deterministic float64 solver-order and fp32 parity tests
must run on CPU, so force it here (``setdefault`` lets a CUDA box override with
``MPINODE_DEVICE=cuda pytest``).
"""
import os

os.environ.setdefault("MPINODE_DEVICE", "cpu")
