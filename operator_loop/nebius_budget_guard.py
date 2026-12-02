#!/usr/bin/env python3
"""
Nebius Budget Guard — hard stop under $100 total, refuses to start if balance unknown or below $10,
logs tokens/cost per batch.

Usage:
    from nebius_budget_guard import NebiusBudgetGuard

    guard = NebiusBudgetGuard(total_budget_usd=100.0, min_balance_usd=10.0)
    guard.check_before_start()  # raises if balance < $10 or unknown
    # ... run a batch ...
    guard.log_batch(tokens=12345, cost_usd=0.05)  # records spend
    guard.check_after_batch()  # raises if total > $100

Environment:
    NEBIUS_API_KEY — required for balance checks
    NEBIUS_ORG_ID  — optional, defaults to first org
"""

from __future__ import annotations

import os
import json
import time
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import requests

logger = logging.getLogger(__name__)


@dataclass
class BatchRecord:
    """One batch's token/cost accounting."""
    timestamp: float
    step: int
    tokens: int
    cost_usd: float
    cumulative_cost_usd: float


@dataclass
class NebiusBudgetGuard:
    """
    Enforces a hard spend ceiling on Nebius Token Factory usage.

    Rules (from DECISIONS.md 2026-12-01):
    - Card on file (ending 8840) must never be charged.
    - Total spend stays under $100.
    - Refuse to start if balance unknown or below $10.
    - Log tokens/cost per batch.
    """
    total_budget_usd: float = 100.0
    min_balance_usd: float = 10.0
    state_path: Path = field(default_factory=lambda: Path("./nebius_budget_state.json"))
    api_key: str = field(default_factory=lambda: os.environ.get("NEBIUS_API_KEY", ""))
    org_id: Optional[str] = field(default_factory=lambda: os.environ.get("NEBIUS_ORG_ID"))
    base_url: str = "https://api.nebius.com/v1"

    # Runtime state
    _cumulative_cost: float = field(default=0.0, init=False)
    _step: int = field(default=0, init=False)
    _history: list[BatchRecord] = field(default_factory=list, init=False)

    def __post_init__(self):
        if not self.api_key:
            raise ValueError("NEBIUS_API_KEY not set in environment")
        self._load_state()

    # --- Persistence ---

    def _load_state(self) -> None:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text())
                self._cumulative_cost = data.get("cumulative_cost_usd", 0.0)
                self._step = data.get("step", 0)
                self._history = [BatchRecord(**r) for r in data.get("history", [])]
                logger.info(f"Loaded budget state: ${self._cumulative_cost:.4f} spent over {self._step} steps")
            except Exception as e:
                logger.warning(f"Could not load budget state: {e}")

    def _save_state(self) -> None:
        data = {
            "cumulative_cost_usd": self._cumulative_cost,
            "step": self._step,
            "history": [asdict(r) for r in self._history],
            "updated_at": time.time(),
        }
        self.state_path.write_text(json.dumps(data, indent=2))

    # --- Balance check ---

    def fetch_balance(self) -> float:
        """Query Nebius for remaining promo credit balance. Returns USD."""
        headers = {"Authorization": f"Bearer {self.api_key}"}
        url = f"{self.base_url}/billing/balance"
        if self.org_id:
            url += f"?org_id={self.org_id}"

        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        # Expected response shape (adjust if Nebius API differs):
        # {"balance_usd": 100.0, "credit_usd": 100.0, "spent_usd": 0.0, ...}
        balance = data.get("balance_usd") or data.get("credit_usd") or data.get("remaining_usd")
        if balance is None:
            raise RuntimeError(f"Unexpected balance response: {data}")
        return float(balance)

    def check_before_start(self) -> float:
        """
        Verify we can proceed. Returns the current balance.
        Raises RuntimeError if balance unknown or below min_balance_usd.
        """
        try:
            balance = self.fetch_balance()
        except Exception as e:
            raise RuntimeError(f"Cannot fetch Nebius balance (unknown): {e}") from e

        logger.info(f"Nebius balance: ${balance:.2f}")
        if balance < self.min_balance_usd:
            raise RuntimeError(
                f"Nebius balance ${balance:.2f} is below minimum ${self.min_balance_usd:.2f}. "
                "Refusing to start to protect the card on file."
            )
        if balance > self.total_budget_usd * 2:  # sanity: balance shouldn't exceed 2x budget
            logger.warning(f"Balance ${balance:.2f} unexpectedly high; verify promo credit is applied.")
        return balance

    # --- Batch accounting ---

    def log_batch(self, tokens: int, cost_usd: float) -> BatchRecord:
        """Record a batch's token usage and cost. Returns the record."""
        if cost_usd < 0:
            raise ValueError("cost_usd must be non-negative")
        self._step += 1
        self._cumulative_cost += cost_usd
        record = BatchRecord(
            timestamp=time.time(),
            step=self._step,
            tokens=tokens,
            cost_usd=cost_usd,
            cumulative_cost_usd=self._cumulative_cost,
        )
        self._history.append(record)
        self._save_state()
        logger.info(f"Step {self._step}: {tokens} tokens, ${cost_usd:.6f}, cumulative ${self._cumulative_cost:.4f}")
        return record

    def check_after_batch(self) -> None:
        """Enforce the hard ceiling after a batch. Raises if exceeded."""
        if self._cumulative_cost >= self.total_budget_usd:
            raise RuntimeError(
                f"HARD STOP: Cumulative cost ${self._cumulative_cost:.4f} >= budget ${self.total_budget_usd:.2f}. "
                "No further Nebius calls allowed."
            )
        remaining = self.total_budget_usd - self._cumulative_cost
        if remaining < self.min_balance_usd:
            logger.warning(f"Only ${remaining:.2f} remaining in budget; next batch may hit ceiling.")

    def estimate_batch_cost(self, tokens: int, model: str = "gemma-4-26b-a4b") -> float:
        """
        Rough cost estimate for a batch. Nebius Token Factory pricing varies;
        this is a conservative placeholder. Replace with real pricing when known.
        """
        # Placeholder: $0.0004 per 1k tokens (adjust to actual Nebius pricing)
        rate_per_1k = 0.0004
        return (tokens / 1000.0) * rate_per_1k

    # --- Summary ---

    def summary(self) -> dict:
        return {
            "total_budget_usd": self.total_budget_usd,
            "min_balance_usd": self.min_balance_usd,
            "cumulative_cost_usd": self._cumulative_cost,
            "remaining_budget_usd": self.total_budget_usd - self._cumulative_cost,
            "steps": self._step,
            "total_tokens": sum(r.tokens for r in self._history),
            "state_file": str(self.state_path),
        }


def main():
    """CLI for manual checks."""
    import argparse
    parser = argparse.ArgumentParser(description="Nebius Budget Guard CLI")
    parser.add_argument("--check-balance", action="store_true", help="Fetch and print balance")
    parser.add_argument("--summary", action="store_true", help="Print budget summary")
    parser.add_argument("--reset", action="store_true", help="Reset local state (DANGEROUS)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    guard = NebiusBudgetGuard()

    if args.reset:
        guard.state_path.unlink(missing_ok=True)
        print("State reset.")
        return

    if args.check_balance:
        bal = guard.fetch_balance()
        print(f"Balance: ${bal:.2f}")
        return

    if args.summary:
        print(json.dumps(guard.summary(), indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()