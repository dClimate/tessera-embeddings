"""AWS reference provider: Ray cluster lifecycle, credentials, and the sweep of leftover ECS tasks.

The orchestration layer imports its clusters as duck-typed context managers — there is no
abstract ``Provider`` base class.
"""
