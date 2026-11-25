"""Test specification for the judge adapter; implementation pending.

Verify binary integer parsing and explicit uncertain judgments.
Verify malformed responses and endpoint failures follow bounded retry rules.
Verify branch identity, cost and trajectories never reach the judge prompt.
Verify cache invalidation after any prompt, model or input change.
Verify judge usage remains separate from agent execution cost.
"""
