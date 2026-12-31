"""Local decision agent; no external language service is required."""

from dataclasses import dataclass

import torch

from .candidate_search import plan


@dataclass
class AgentDecision:
    action: object
    planning: object | None = None


class MusicAgent:
    def __init__(
        self,
        worlds,
        policy,
        *,
        candidates=8,
        horizon=2,
        use_bhc=False,
        evaluator=None,
        discount=0.99,
    ):
        if not worlds:
            raise ValueError("At least one world model is required")
        self.worlds = list(worlds)
        self.policy = policy
        self.candidates = int(candidates)
        self.horizon = int(horizon)
        self.use_bhc = bool(use_bhc)
        if self.candidates < 1 or self.horizon < 1 or not 0 < discount <= 1:
            raise ValueError("Invalid candidate count, horizon, or discount")
        self.evaluator = evaluator
        self.discount = float(discount)

    @torch.no_grad()
    def act(self, state, goal, *, planning=True):
        if not planning:
            return AgentDecision(self.policy.sample(state, goal, deterministic=True))
        result = plan(
            self.worlds,
            self.policy,
            state,
            goal,
            candidates=self.candidates,
            horizon=self.horizon,
            use_bhc=self.use_bhc,
            evaluator=self.evaluator,
            discount=self.discount,
        )
        return AgentDecision(result.action, result)

    @torch.no_grad()
    def advance(self, state, decision):
        return self.worlds[0].step(state, action=decision.action, use_bhc=self.use_bhc)
