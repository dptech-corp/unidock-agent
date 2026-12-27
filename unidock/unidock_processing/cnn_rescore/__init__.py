"""CNN rescoring with gnina's pose networks, using raw or blended ranking.

Runs in a separate process, optionally resident with ``--serve``. The PyTorch scorer
can use molgrid for CUDA grids and Triton for fused FP16 inference.
"""
