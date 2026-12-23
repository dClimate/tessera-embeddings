"""Local-machine provider.

Single-node fallbacks for tests, demos, and the plain runner. ``ray_cluster`` wraps
``ray.init``/``ray.shutdown`` as a context manager, so orchestration code is identical
regardless of substrate.
"""
