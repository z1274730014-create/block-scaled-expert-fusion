"""Explicit assumptions for CPU proofs in the finite NVFP4 arithmetic model."""
from dataclasses import dataclass

ZERO_POLICY = "canonical_positive_native_zero"

class Unsupported(ValueError):
    pass

@dataclass(frozen=True)
class ZeroPolicy:
    policy: str = ZERO_POLICY

def supported_policy(policy):
    return type(policy) is ZeroPolicy and policy.policy == ZERO_POLICY
