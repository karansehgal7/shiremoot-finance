"""
Shiremoot Finance — Pillar A: Supervisory Override + Maker-Checker Authorisation.

Implements the SMF-escalation hand-off interface per SM&CR and the
maker-checker dual-authorisation workflow per Finding 6 of the ACCA/CA
Compliance Baseline.

Every material commit (one that actually moves money, changes a capital
position, or triggers an automated action with financial consequences)
MUST go through this module's `MakerCheckerAuthorisation.authorise()` method.

ACCA/CA Compliance Baseline coverage:
    Finding 6 — SMF Accountability + Segregation of Duties (SM&CR): hard-coded
        two-distinct-authoriser requirement; proposer and reviewer cannot
        share an ID. Timeout policy fires a deterministic safe fallback.
"""
from __future__ import annotations

import enum
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Optional
from uuid import uuid4


class OverrideReason(enum.Enum):
    """Why the controller escalated to supervisory_override."""

    ENTROPY_EXCEEDED = "entropy_exceeded"
    TAIL_RISK_EXCEEDED = "tail_risk_exceeded"
    PERSISTENT_UNCERTAINTY = "persistent_uncertainty"
    ACTIVE_SENSING_REQUIRED = "active_sensing_required"
    STATUTORY_GAN_GUARD = "statutory_gan_guard"      # Finding 3
    MANUAL_SMF_REQUEST = "manual_smf_request"


class AuthorisationOutcome(enum.Enum):
    """Result of a MakerCheckerAuthorisation.authorise() attempt."""

    APPROVED = "approved"
    REJECTED = "rejected"
    TIMEOUT_FALLBACK = "timeout_fallback"


@dataclass(frozen=True)
class EscalationRequest:
    """
    An escalation created by the ShieldedQMDPController. Routed to an SMF
    holder (maker) who must obtain a second-distinct-authoriser (checker)
    before a material commit executes.
    """

    request_id: str
    proposer_id: str                 # SMF holder who received the escalation
    reason: OverrideReason
    audit_snapshot_digest: str       # links to the AuditSnapshot that triggered
    created_at: datetime
    deadline: datetime               # after this, timeout fallback fires
    proposed_action_description: str


@dataclass(frozen=True)
class AuthorisationDecision:
    """Immutable record of an authorisation outcome."""

    request_id: str
    outcome: AuthorisationOutcome
    maker_id: str
    checker_id: Optional[str]
    decided_at: datetime
    notes: str = ""


class SMFOverrideRule:
    """
    Builds EscalationRequests for the maker-checker workflow and routes them
    to a configured SMF holder.
    """

    def __init__(
        self,
        default_smf_holder_id: str,
        timeout: timedelta = timedelta(seconds=60),
    ) -> None:
        self._smf = default_smf_holder_id
        self._timeout = timeout

    def build_escalation(
        self,
        reason: OverrideReason,
        audit_snapshot_digest: str,
        proposed_action_description: str,
        proposer_id: Optional[str] = None,
    ) -> EscalationRequest:
        now = datetime.now(timezone.utc)
        return EscalationRequest(
            request_id=str(uuid4()),
            proposer_id=proposer_id or self._smf,
            reason=reason,
            audit_snapshot_digest=audit_snapshot_digest,
            created_at=now,
            deadline=now + self._timeout,
            proposed_action_description=proposed_action_description,
        )


class MakerCheckerAuthorisation:
    """
    The dual-authorisation gate. An EscalationRequest is converted into a
    terminal AuthorisationDecision only when:
        - a maker (proposer_id) AND a checker (distinct second-authoriser)
          both present valid approval, OR
        - the request is explicitly rejected by either, OR
        - the timeout fires (deterministic safe fallback).

    Backed by SQLite for MVP; production deployment pluggable via the
    `log_store_path` argument pointing at an append-only store.
    """

    def __init__(
        self,
        log_store_path: Optional[Path] = None,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self._log_store_path = log_store_path or Path(":memory:")
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._conn = sqlite3.connect(str(self._log_store_path))
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS authorisation_log (
                request_id TEXT PRIMARY KEY,
                outcome TEXT NOT NULL,
                maker_id TEXT NOT NULL,
                checker_id TEXT,
                decided_at TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT ''
            )
            """
        )
        self._conn.commit()

    def authorise(
        self,
        request: EscalationRequest,
        maker_id: str,
        checker_id: Optional[str],
        notes: str = "",
    ) -> AuthorisationDecision:
        """
        Attempt dual-authorisation.

        Rules enforced:
            - maker_id MUST equal request.proposer_id (the one who received
              the escalation),
            - checker_id MUST be non-null and MUST differ from maker_id
              (Finding 6 segregation of duties),
            - Both IDs must be non-empty strings,
            - The current time MUST be before request.deadline.
        """
        now = self._clock()
        if now > request.deadline:
            return self._record_timeout(request, maker_id, now)

        if not maker_id or maker_id != request.proposer_id:
            raise ValueError(
                f"maker_id ({maker_id!r}) must equal the proposer_id "
                f"({request.proposer_id!r}) that received the escalation."
            )
        if not checker_id:
            raise ValueError("checker_id is required; dual-authorisation per Finding 6.")
        if checker_id == maker_id:
            raise ValueError(
                "Finding 6 violation: maker_id and checker_id must be distinct."
            )

        decision = AuthorisationDecision(
            request_id=request.request_id,
            outcome=AuthorisationOutcome.APPROVED,
            maker_id=maker_id,
            checker_id=checker_id,
            decided_at=now,
            notes=notes,
        )
        self._persist(decision)
        return decision

    def reject(
        self,
        request: EscalationRequest,
        maker_id: str,
        notes: str,
    ) -> AuthorisationDecision:
        """Reject an escalation (either maker or checker can reject)."""
        decision = AuthorisationDecision(
            request_id=request.request_id,
            outcome=AuthorisationOutcome.REJECTED,
            maker_id=maker_id,
            checker_id=None,
            decided_at=self._clock(),
            notes=notes,
        )
        self._persist(decision)
        return decision

    def _record_timeout(
        self,
        request: EscalationRequest,
        maker_id: str,
        now: datetime,
    ) -> AuthorisationDecision:
        decision = AuthorisationDecision(
            request_id=request.request_id,
            outcome=AuthorisationOutcome.TIMEOUT_FALLBACK,
            maker_id=maker_id,
            checker_id=None,
            decided_at=now,
            notes=f"timeout after deadline {request.deadline.isoformat()}",
        )
        self._persist(decision)
        return decision

    def _persist(self, decision: AuthorisationDecision) -> None:
        self._conn.execute(
            """
            INSERT INTO authorisation_log
                (request_id, outcome, maker_id, checker_id, decided_at, notes)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                decision.request_id,
                decision.outcome.value,
                decision.maker_id,
                decision.checker_id,
                decision.decided_at.isoformat(),
                decision.notes,
            ),
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()


__all__ = [
    "OverrideReason",
    "AuthorisationOutcome",
    "EscalationRequest",
    "AuthorisationDecision",
    "SMFOverrideRule",
    "MakerCheckerAuthorisation",
]
