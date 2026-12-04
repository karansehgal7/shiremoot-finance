"""
Unit tests for `AuditSnapshot.digest()` (Commit 2, Finding 1 compliance).

SHA-256 digest of the snapshot must be:
    1. Deterministic across repeated computation (in-process)
    2. Tamper-evident (any field change → different digest)
    3. Well-formed (64 hex characters)
    4. Deterministic across process launches (cross-process)

The cross-process determinism attestation lands in Commit 9's
`tests/determinism/` suite. This file covers the single-module unit
contract.
"""
from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone

import numpy as np

from shiremoot_finance.qmdp_shielded import (
    AuditSnapshot,
    OverrideReason,
    ShieldAction,
)


def _make_fixture_snapshot() -> AuditSnapshot:
    """Build a deterministic fixture snapshot for digest-stability tests."""
    return AuditSnapshot(
        timestamp=datetime(2026, 12, 4, 0, 0, 0, tzinfo=timezone.utc),
        belief_vector=np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64),
        action_values=np.array([1.2, 3.4, 5.6, 7.8], dtype=np.float64),
        chosen_action_index=3,
        entropy=1.279854226,
        tail_risk=0.045,
        point_score=0.85,
        lower_bound=0.78,
        theta=0.75,
        shield_action=ShieldAction.COMMIT,
        override_reason=OverrideReason.NONE,
        seed=42,
        model_weights_sha="abc123",
        caller_context={"smf_holder_id": "SMF24-KS849"},
    )


class TestAuditSnapshotDigest:
    """SHA-256 digest determinism (Finding 1 audit trail requirement)."""

    # ------------------------------------------------------------------ #
    # In-process determinism                                              #
    # ------------------------------------------------------------------ #

    def test_digest_deterministic_in_process(self) -> None:
        """Two identical snapshots yield identical digests."""
        snap_a = _make_fixture_snapshot()
        snap_b = _make_fixture_snapshot()
        assert snap_a.digest() == snap_b.digest()

    def test_digest_is_64_hex_chars(self) -> None:
        """SHA-256 output is 64 lowercase hex characters."""
        snap = _make_fixture_snapshot()
        digest = snap.digest()
        assert len(digest) == 64
        assert all(c in "0123456789abcdef" for c in digest)

    # ------------------------------------------------------------------ #
    # Tamper-evidence (any field change -> different digest)              #
    # ------------------------------------------------------------------ #

    def test_digest_changes_on_seed_change(self) -> None:
        """Changing `seed` changes the digest."""
        base = _make_fixture_snapshot()
        modified = AuditSnapshot(
            timestamp=base.timestamp,
            belief_vector=base.belief_vector,
            action_values=base.action_values,
            chosen_action_index=base.chosen_action_index,
            entropy=base.entropy,
            tail_risk=base.tail_risk,
            point_score=base.point_score,
            lower_bound=base.lower_bound,
            theta=base.theta,
            shield_action=base.shield_action,
            override_reason=base.override_reason,
            seed=43,  # changed
            embedding_model_hash=base.embedding_model_hash,
            vector_index_version=base.vector_index_version,
            retrieved_chunk_ids=base.retrieved_chunk_ids,
            model_weights_sha=base.model_weights_sha,
            caller_context=base.caller_context,
        )
        assert modified.digest() != base.digest()

    def test_digest_changes_on_belief_change(self) -> None:
        """Changing `belief_vector` changes the digest."""
        base = _make_fixture_snapshot()
        modified = AuditSnapshot(
            timestamp=base.timestamp,
            belief_vector=np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64),  # reversed
            action_values=base.action_values,
            chosen_action_index=base.chosen_action_index,
            entropy=base.entropy,
            tail_risk=base.tail_risk,
            point_score=base.point_score,
            lower_bound=base.lower_bound,
            theta=base.theta,
            shield_action=base.shield_action,
            override_reason=base.override_reason,
            seed=base.seed,
            embedding_model_hash=base.embedding_model_hash,
            vector_index_version=base.vector_index_version,
            retrieved_chunk_ids=base.retrieved_chunk_ids,
            model_weights_sha=base.model_weights_sha,
            caller_context=base.caller_context,
        )
        assert modified.digest() != base.digest()

    def test_digest_changes_on_shield_action_change(self) -> None:
        """Changing `shield_action` changes the digest."""
        base = _make_fixture_snapshot()
        modified = AuditSnapshot(
            timestamp=base.timestamp,
            belief_vector=base.belief_vector,
            action_values=base.action_values,
            chosen_action_index=base.chosen_action_index,
            entropy=base.entropy,
            tail_risk=base.tail_risk,
            point_score=base.point_score,
            lower_bound=base.lower_bound,
            theta=base.theta,
            shield_action=ShieldAction.ESCALATE,  # changed
            override_reason=base.override_reason,
            seed=base.seed,
            embedding_model_hash=base.embedding_model_hash,
            vector_index_version=base.vector_index_version,
            retrieved_chunk_ids=base.retrieved_chunk_ids,
            model_weights_sha=base.model_weights_sha,
            caller_context=base.caller_context,
        )
        assert modified.digest() != base.digest()

    # ------------------------------------------------------------------ #
    # Cross-process determinism (Finding 1 reproducibility attestation)   #
    # ------------------------------------------------------------------ #

    def test_digest_deterministic_cross_process(self) -> None:
        """
        Identical snapshot built in a subprocess yields identical digest.

        This is the Commit 2 version of the cross-process determinism
        contract. Commit 9's `tests/determinism/` suite extends this to
        the full evaluation pipeline.
        """
        in_process_digest = _make_fixture_snapshot().digest()

        script = (
            "from datetime import datetime, timezone\n"
            "import numpy as np\n"
            "from shiremoot_finance.qmdp_shielded import (\n"
            "    AuditSnapshot, OverrideReason, ShieldAction,\n"
            ")\n"
            "snap = AuditSnapshot(\n"
            "    timestamp=datetime(2026, 12, 4, 0, 0, 0, tzinfo=timezone.utc),\n"
            "    belief_vector=np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float64),\n"
            "    action_values=np.array([1.2, 3.4, 5.6, 7.8], dtype=np.float64),\n"
            "    chosen_action_index=3,\n"
            "    entropy=1.279854226,\n"
            "    tail_risk=0.045,\n"
            "    point_score=0.85,\n"
            "    lower_bound=0.78,\n"
            "    theta=0.75,\n"
            "    shield_action=ShieldAction.COMMIT,\n"
            "    override_reason=OverrideReason.NONE,\n"
            "    seed=42,\n"
            "    model_weights_sha='abc123',\n"
            "    caller_context={'smf_holder_id': 'SMF24-KS849'},\n"
            ")\n"
            "print(snap.digest())\n"
        )
        result = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            check=True,
        )
        subprocess_digest = result.stdout.strip()
        assert subprocess_digest == in_process_digest, (
            f"Cross-process digest mismatch:\n"
            f"  in-process:  {in_process_digest}\n"
            f"  subprocess:  {subprocess_digest}"
        )
