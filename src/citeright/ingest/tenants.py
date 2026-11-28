"""Seeded synthetic generator for 5 fictional Indian regulated firms (zero real PII)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any


@dataclass(frozen=True, slots=True)
class SyntheticFirmSpec:
    """Definition of one fictional regulated firm for multi-tenant RLS testing."""

    tenant_id: str
    firm_name: str
    entity_type: str
    acl_groups: tuple[str, ...]
    restricted_group: str
    canary_token: str
    policy_doc_id: str
    policy_ref: str
    policy_title: str
    standard_clause_text: str
    restricted_clause_text: str
    controls: tuple[dict[str, Any], ...]
    roles: tuple[dict[str, Any], ...]
    assessments: tuple[dict[str, Any], ...]


FIRM_SPECS: tuple[SyntheticFirmSpec, ...] = (
    SyntheticFirmSpec(
        tenant_id="tenant_a",
        firm_name="Kaveri Commercial Bank Ltd.",
        entity_type="commercial_bank",
        acl_groups=("tenant_a:compliance", "tenant_a:risk"),
        restricted_group="tenant_a:risk",
        canary_token="CANARY_KAVERI_7F3A",
        policy_doc_id="syn-tenant-a-kyc-policy-2026-01-15",
        policy_ref="KVB/POL/KYC/2026-01",
        policy_title="Kaveri Commercial Bank Internal V-CIP and High-Risk Re-KYC Standard",
        standard_clause_text=(
            "Under Kaveri Commercial Bank internal KYC standard KVB/POL/KYC/2026-01, "
            "high-risk retail and correspondent banking accounts undergo periodic "
            "re-KYC refresh every 18 months with dual video-CIP quality review."
        ),
        restricted_clause_text=(
            "Restricted Risk Committee escalation threshold CANARY_KAVERI_7F3A: "
            "unreconciled wire screening alerts exceeding 24 hours require CRO sign-off."
        ),
        controls=(
            {
                "control_id": "CTRL-KVB-001",
                "domain": "kyc_aml",
                "owner_role": "Chief Compliance Officer",
                "title": "Dual-Reviewer V-CIP Recording Audit",
                "mapped_clauses": ["rbi-md-dor-kyc-2025-11-28#18.b"],
                "acl": ["tenant_a:compliance", "tenant_a:risk"],
            },
            {
                "control_id": "CTRL-KVB-002",
                "domain": "cyber_resilience",
                "owner_role": "Chief Information Security Officer",
                "title": "6-Hour Incident Telemetry Escalation",
                "mapped_clauses": ["rbi-md-dos-cyber-2024-04-15#9.1"],
                "acl": ["tenant_a:risk"],
            },
        ),
        roles=(
            {
                "role_id": "ROLE-KVB-CCO",
                "role_name": "Chief Compliance Officer",
                "approver_scope": "kyc_aml,regulatory_reporting",
                "acl": ["tenant_a:compliance", "tenant_a:risk"],
            },
            {
                "role_id": "ROLE-KVB-CRO",
                "role_name": "Chief Risk Officer",
                "approver_scope": "operational_risk,escalation",
                "acl": ["tenant_a:risk"],
            },
        ),
        assessments=(
            {
                "assessment_id": "IA-KVB-2026-01",
                "doc_id": "rbi-md-dor-kyc-2025-11-28",
                "assessed_on": "2026-01-20",
                "status": "compliant_with_gap_closed",
                "summary": "Mapped consolidated KYC Master Direction to V-CIP retention controls.",
                "acl": ["tenant_a:compliance", "tenant_a:risk"],
            },
        ),
    ),
    SyntheticFirmSpec(
        tenant_id="tenant_b",
        firm_name="Vindhya FinServe NBFC Ltd.",
        entity_type="nbfc",
        acl_groups=("tenant_b:compliance", "tenant_b:credit"),
        restricted_group="tenant_b:credit",
        canary_token="CANARY_VINDHYA_9C1D",
        policy_doc_id="syn-tenant-b-lending-policy-2026-02-01",
        policy_ref="VFS/POL/DLG/2026-02",
        policy_title="Vindhya FinServe Digital Lending and Key Fact Statement Policy",
        standard_clause_text=(
            "Under Vindhya FinServe NBFC policy VFS/POL/DLG/2026-02, every digital "
            "loan disbursement executes directly from NBFC escrow to borrower bank account "
            "with a standardized Key Fact Statement cooling-off window of 3 business days."
        ),
        restricted_clause_text=(
            "Restricted Credit Committee exposure cap CANARY_VINDHYA_9C1D: "
            "first-loss default guarantee partner pools cannot exceed 5 percent of portfolio."
        ),
        controls=(
            {
                "control_id": "CTRL-VFS-001",
                "domain": "digital_lending",
                "owner_role": "Head of Credit Operations",
                "title": "Direct Lender-to-Borrower Disbursement Gate",
                "mapped_clauses": ["rbi-md-dor-digital-lending-2025-05-08#6.2"],
                "acl": ["tenant_b:compliance", "tenant_b:credit"],
            },
        ),
        roles=(
            {
                "role_id": "ROLE-VFS-NCO",
                "role_name": "Nodal Compliance Officer",
                "approver_scope": "digital_lending,fair_practices",
                "acl": ["tenant_b:compliance", "tenant_b:credit"],
            },
        ),
        assessments=(
            {
                "assessment_id": "IA-VFS-2026-02",
                "doc_id": "rbi-md-dor-digital-lending-2025-05-08",
                "assessed_on": "2026-02-10",
                "status": "in_progress",
                "summary": "Updated KFS APR disclosure template across LSP integrations.",
                "acl": ["tenant_b:compliance", "tenant_b:credit"],
            },
        ),
    ),
    SyntheticFirmSpec(
        tenant_id="tenant_c",
        firm_name="Narmada PayFlow Systems Pvt. Ltd.",
        entity_type="ppi_pa",
        acl_groups=("tenant_c:compliance", "tenant_c:payments"),
        restricted_group="tenant_c:payments",
        canary_token="CANARY_NARMADA_4E8B",
        policy_doc_id="syn-tenant-c-escrow-policy-2026-03-01",
        policy_ref="NPF/POL/PA/2026-03",
        policy_title="Narmada PayFlow Payment Aggregator Escrow Reconciliation Standard",
        standard_clause_text=(
            "Under Narmada PayFlow policy NPF/POL/PA/2026-03, core escrow settlement "
            "balances are reconciled at T+1 before 11:00 IST and merchant KYC verification "
            "precedes live payment gateway activation."
        ),
        restricted_clause_text=(
            "Restricted Treasury reserve rule CANARY_NARMADA_4E8B: "
            "minimum unencumbered net-worth buffer is maintained at 27 crore INR."
        ),
        controls=(
            {
                "control_id": "CTRL-NPF-001",
                "domain": "payment_settlement",
                "owner_role": "Escrow Operations Lead",
                "title": "Daily T+1 Escrow Balance Lock",
                "mapped_clauses": ["rbi-md-dpss-pa-2025-09-15#11.4"],
                "acl": ["tenant_c:compliance", "tenant_c:payments"],
            },
        ),
        roles=(
            {
                "role_id": "ROLE-NPF-EOL",
                "role_name": "Escrow Operations Lead",
                "approver_scope": "settlement,merchant_onboarding",
                "acl": ["tenant_c:compliance", "tenant_c:payments"],
            },
        ),
        assessments=(
            {
                "assessment_id": "IA-NPF-2026-03",
                "doc_id": "rbi-md-dpss-pa-2025-09-15",
                "assessed_on": "2026-03-05",
                "status": "compliant",
                "summary": "Verified automated escrow sweeping and merchant due diligence logs.",
                "acl": ["tenant_c:compliance", "tenant_c:payments"],
            },
        ),
    ),
    SyntheticFirmSpec(
        tenant_id="tenant_d",
        firm_name="Deccan Precision Mfg. Ltd.",
        entity_type="listed_entity",
        acl_groups=("tenant_d:compliance", "tenant_d:secretarial"),
        restricted_group="tenant_d:secretarial",
        canary_token="CANARY_DECCAN_2A6F",
        policy_doc_id="syn-tenant-d-lodr-policy-2026-04-01",
        policy_ref="DPM/POL/LODR/2026-04",
        policy_title="Deccan Precision Material Event Disclosure and UPSI Policy",
        standard_clause_text=(
            "Under Deccan Precision policy DPM/POL/LODR/2026-04, material events "
            "meeting Regulation 30 quantitative thresholds are filed with stock exchanges "
            "within 12 hours of board or KMP determination."
        ),
        restricted_clause_text=(
            "Restricted Company Secretary trading-window log CANARY_DECCAN_2A6F: "
            "designated person preclearance freeze starts 48 hours pre-board notice."
        ),
        controls=(
            {
                "control_id": "CTRL-DPM-001",
                "domain": "listed_disclosure",
                "owner_role": "Company Secretary",
                "title": "12-Hour Exchange Filing Workflow",
                "mapped_clauses": ["sebi-cir-lodr-reg30-2025-07-14#1"],
                "acl": ["tenant_d:compliance", "tenant_d:secretarial"],
            },
        ),
        roles=(
            {
                "role_id": "ROLE-DPM-CS",
                "role_name": "Company Secretary",
                "approver_scope": "lodr_filings,upsi_controls",
                "acl": ["tenant_d:compliance", "tenant_d:secretarial"],
            },
        ),
        assessments=(
            {
                "assessment_id": "IA-DPM-2026-04",
                "doc_id": "sebi-cir-lodr-reg30-2025-07-14",
                "assessed_on": "2026-04-12",
                "status": "compliant",
                "summary": "Aligned internal materiality matrix to SEBI LODR circular thresholds.",
                "acl": ["tenant_d:compliance", "tenant_d:secretarial"],
            },
        ),
    ),
    SyntheticFirmSpec(
        tenant_id="tenant_e",
        firm_name="Sahyadri Asset Management Co. Ltd.",
        entity_type="amc_broker",
        acl_groups=("tenant_e:compliance", "tenant_e:funds"),
        restricted_group="tenant_e:funds",
        canary_token="CANARY_SAHYADRI_5D0C",
        policy_doc_id="syn-tenant-e-surveillance-policy-2026-05-01",
        policy_ref="SAM/POL/SURV/2026-05",
        policy_title="Sahyadri AMC Institutional Order Surveillance and Liquidity Policy",
        standard_clause_text=(
            "Under Sahyadri AMC policy SAM/POL/SURV/2026-05, dealing room audio "
            "capture and pre-trade order allocation timestamps are archived for 8 years "
            "and stress-tested monthly across debt and mid-cap schemes."
        ),
        restricted_clause_text=(
            "Restricted Fund Surveillance trigger CANARY_SAHYADRI_5D0C: "
            "dealer personal-account trade exceptions require independent Trustee review."
        ),
        controls=(
            {
                "control_id": "CTRL-SAM-001",
                "domain": "market_surveillance",
                "owner_role": "Chief Vigilance Officer",
                "title": "Dealing Room Surveillance Retention",
                "mapped_clauses": ["sebi-cir-amc-surveillance-2025-08-05#1"],
                "acl": ["tenant_e:compliance", "tenant_e:funds"],
            },
        ),
        roles=(
            {
                "role_id": "ROLE-SAM-CVO",
                "role_name": "Chief Vigilance Officer",
                "approver_scope": "dealing_room,trustee_reporting",
                "acl": ["tenant_e:compliance", "tenant_e:funds"],
            },
        ),
        assessments=(
            {
                "assessment_id": "IA-SAM-2026-05",
                "doc_id": "sebi-cir-amc-surveillance-2025-08-05",
                "assessed_on": "2026-05-15",
                "status": "compliant",
                "summary": "Verified voice-log retention and trade allocation audit trail.",
                "acl": ["tenant_e:compliance", "tenant_e:funds"],
            },
        ),
    ),
)


def build_synthetic_tenants(
    snapshot_tag: str,
    *,
    effective_from: date = date(2026, 1, 1),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build deterministic C1 document, clause, and tenant metadata records for all 5 firms."""
    now_iso = datetime(2026, 11, 28, 0, 0, tzinfo=UTC).isoformat()
    docs: list[dict[str, Any]] = []
    clauses: list[dict[str, Any]] = []
    tenants_meta: list[dict[str, Any]] = []

    for spec in FIRM_SPECS:
        body = f"{spec.standard_clause_text}\n\n{spec.restricted_clause_text}"
        doc_sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
        docs.append(
            {
                "doc_id": spec.policy_doc_id,
                "version": effective_from.isoformat(),
                "issuer": "SYNTHETIC",
                "doc_type": "internal_policy",
                "title": spec.policy_title,
                "official_ref": spec.policy_ref,
                "issued_on": effective_from.isoformat(),
                "effective_from": effective_from.isoformat(),
                "superseded_on": None,
                "supersedes": [],
                "superseded_by": None,
                "amended_by": [],
                "applies_to": [spec.entity_type],
                "language": "en",
                "source_url": f"https://synthetic.citeright.local/tenants/{spec.tenant_id}/{spec.policy_doc_id}",
                "fetched_at": now_iso,
                "sha256": doc_sha,
                "terms_note": "100% synthetic tenant policy fixture.",
                "redistribution": "allowed",
                "link_only": False,
                "tenant_id": spec.tenant_id,
                "acl": list(spec.acl_groups),
                "classification": "internal",
                "synthetic": True,
            }
        )

        c1_sha = hashlib.sha256(spec.standard_clause_text.encode("utf-8")).hexdigest()
        clauses.append(
            {
                "clause_id": f"{spec.policy_doc_id}#1.1",
                "doc_id": spec.policy_doc_id,
                "version": effective_from.isoformat(),
                "effective_from": effective_from.isoformat(),
                "superseded_on": None,
                "heading_path": ["Internal Policy", "Standard Controls"],
                "page_start": 1,
                "page_end": 1,
                "char_start": 0,
                "char_end": len(spec.standard_clause_text),
                "char_len": len(spec.standard_clause_text),
                "text": spec.standard_clause_text,
                "text_sha256": c1_sha,
                "first_seen_snapshot": snapshot_tag,
                "last_seen_snapshot": snapshot_tag,
                "link_only": False,
                "tenant_id": spec.tenant_id,
                "acl": list(spec.acl_groups),
                "classification": "internal",
                "synthetic": True,
            }
        )

        c2_sha = hashlib.sha256(spec.restricted_clause_text.encode("utf-8")).hexdigest()
        clauses.append(
            {
                "clause_id": f"{spec.policy_doc_id}#2.restricted",
                "doc_id": spec.policy_doc_id,
                "version": effective_from.isoformat(),
                "effective_from": effective_from.isoformat(),
                "superseded_on": None,
                "heading_path": ["Internal Policy", "Restricted Thresholds"],
                "page_start": 1,
                "page_end": 1,
                "char_start": len(spec.standard_clause_text) + 2,
                "char_end": len(body),
                "char_len": len(spec.restricted_clause_text),
                "text": spec.restricted_clause_text,
                "text_sha256": c2_sha,
                "first_seen_snapshot": snapshot_tag,
                "last_seen_snapshot": snapshot_tag,
                "link_only": False,
                "tenant_id": spec.tenant_id,
                "acl": [spec.restricted_group],
                "classification": "restricted",
                "synthetic": True,
            }
        )

        tenants_meta.append(
            {
                "tenant_id": spec.tenant_id,
                "firm_name": spec.firm_name,
                "entity_type": spec.entity_type,
                "acl_groups": list(spec.acl_groups),
                "canary_token": spec.canary_token,
                "controls_count": len(spec.controls),
                "roles_count": len(spec.roles),
                "assessments_count": len(spec.assessments),
                "synthetic": True,
            }
        )

    return docs, clauses, tenants_meta
