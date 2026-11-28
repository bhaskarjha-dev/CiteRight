"""Deterministic C1 fixture snapshots (corpus-fixture-v1 and corpus-fixture-v2) + table audit."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from citeright.config import REPO_ROOT
from citeright.db.retrieval import InMemoryClauseRecord, InMemoryCorpusStore, InMemoryLineageRecord
from citeright.ingest.parser import ParsedTableAudit
from citeright.ingest.supersession import LineageEdge, build_clause_versions
from citeright.ingest.tenants import FIRM_SPECS, build_synthetic_tenants

FIXTURES_DIR = REPO_ROOT / "contracts/c1/fixtures"


def _doc_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _public_fixture_docs_and_clauses(
    snapshot_tag: str,
    *,
    include_v2_amendments: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[LineageEdge]]:
    now_iso = datetime(2026, 11, 28, 0, 0, tzinfo=UTC).isoformat()
    docs: list[dict[str, Any]] = []
    clauses: list[dict[str, Any]] = []
    edges: list[LineageEdge] = []

    def add_doc_and_clauses(
        *,
        doc_id: str,
        version: str,
        issuer: str,
        doc_type: str,
        title: str,
        official_ref: str,
        issued_on: str,
        effective_from: str,
        superseded_on: str | None,
        supersedes: list[str],
        superseded_by: str | None,
        amended_by: list[str],
        applies_to: list[str],
        source_url: str,
        redistribution: str,
        link_only: bool,
        language: str,
        clause_specs: list[tuple[str, list[str], int, str]],
    ) -> None:
        full_body = "\n".join(c[3] for c in clause_specs)
        docs.append(
            {
                "doc_id": doc_id,
                "version": version,
                "issuer": issuer,
                "doc_type": doc_type,
                "title": title,
                "official_ref": official_ref,
                "issued_on": issued_on,
                "effective_from": effective_from,
                "superseded_on": superseded_on,
                "supersedes": supersedes,
                "superseded_by": superseded_by,
                "amended_by": amended_by,
                "applies_to": applies_to,
                "language": language,
                "source_url": source_url,
                "fetched_at": now_iso,
                "sha256": _doc_sha(full_body),
                "terms_note": (
                    "SEBI link-only citation metadata." if link_only else "Public regulatory fixture excerpt."
                ),
                "redistribution": redistribution,
                "link_only": link_only,
                "tenant_id": "public",
                "acl": ["public"],
                "classification": "public",
                "synthetic": False,
            }
        )
        cursor = 0
        for suffix, heading_path, page_no, body in clause_specs:
            clauses.append(
                {
                    "clause_id": f"{doc_id}#{suffix}",
                    "doc_id": doc_id,
                    "version": version,
                    "effective_from": effective_from,
                    "superseded_on": superseded_on,
                    "heading_path": heading_path,
                    "page_start": page_no,
                    "page_end": page_no,
                    "char_start": cursor,
                    "char_end": cursor + len(body),
                    "char_len": len(body),
                    "text": body,
                    "text_sha256": _doc_sha(body),
                    "official_refs": [official_ref],
                    "applies_to": applies_to,
                    "first_seen_snapshot": "corpus-fixture-v1",
                    "last_seen_snapshot": snapshot_tag,
                    "link_only": link_only,
                    "source_url": source_url,
                    "tenant_id": "public",
                    "acl": ["public"],
                    "classification": "public",
                    "synthetic": False,
                }
            )
            cursor += len(body) + 1

    # 1. Historical RBI KYC Direction (2023-05-04, superseded on 2025-11-28 in v2)
    add_doc_and_clauses(
        doc_id="rbi-md-dor-kyc-2023-05-04",
        version="2023-05-04",
        issuer="RBI",
        doc_type="master_direction",
        title="Master Direction - Know Your Customer (KYC) Direction, 2016 (Updated as on May 4, 2023)",
        official_ref="RBI/DBR/2015-16/18",
        issued_on="2023-05-04",
        effective_from="2023-05-04",
        superseded_on="2025-11-28" if include_v2_amendments else None,
        supersedes=[],
        superseded_by="rbi-md-dor-kyc-2025-11-28" if include_v2_amendments else None,
        amended_by=[],
        applies_to=["commercial_bank", "nbfc", "ppi_pa"],
        source_url="https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=11566",
        redistribution="allowed",
        link_only=False,
        language="en",
        clause_specs=[
            (
                "38.a.ii",
                ["Chapter VI", "Periodic Updation", "High Risk Customers"],
                24,
                "Regulated Entities shall carry out periodic updation of KYC at least once in every two years for high risk customers, once in every eight years for medium risk customers, and once in every ten years for low risk customers.",
            ),
            (
                "18.b",
                ["Chapter V", "Customer Due Diligence", "V-CIP"],
                14,
                "Under Clause 18.b (2023 version), Regulated Entities undertaking Video-based Customer Identification Process (V-CIP) shall store audio-visual interaction records with time-stamp and geo-coordinates for at least five years.",
            ),
            (
                "45.c",
                ["Chapter VII", "Reporting Obligations", "FIU-IND"],
                31,
                "Under Clause 45.c (2023 version), Regulated Entities shall furnish Cash Transaction Reports by the 15th day of the succeeding month and preserve manual alert review logs for five years.",
            ),
        ],
    )

    # 2. Digital Lending historical guidelines (2022-09-02), amended in v2 by 2025-05-08
    add_doc_and_clauses(
        doc_id="rbi-cir-dor-dlg-2022-09-02",
        version="2022-09-02",
        issuer="RBI",
        doc_type="circular",
        title="Guidelines on Digital Lending (2022)",
        official_ref="RBI/2022-23/111",
        issued_on="2022-09-02",
        effective_from="2022-09-02",
        superseded_on="2025-05-08" if include_v2_amendments else None,
        supersedes=[],
        superseded_by="rbi-md-dor-digital-lending-2025-05-08" if include_v2_amendments else None,
        amended_by=[],
        applies_to=["commercial_bank", "nbfc"],
        source_url="https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=12382",
        redistribution="allowed",
        link_only=False,
        language="en",
        clause_specs=[
            (
                "6.2",
                ["Disbursement and Servicing", "Direct Flow"],
                5,
                "All loan disbursals and repayments must be executed only between the bank accounts of borrower and the Regulated Entity without any pass-through or pool account of the Lending Service Provider, subject to a minimum cooling-off period of three days.",
            ),
        ],
    )

    # 3. Payment Aggregator legacy rule (2020-03-17), repealed in v2 on 2025-09-15
    add_doc_and_clauses(
        doc_id="rbi-cir-dpss-pa-2020-03-17",
        version="2020-03-17",
        issuer="RBI",
        doc_type="circular",
        title="Guidelines on Regulation of Payment Aggregators and Payment Gateways (2020)",
        official_ref="RBI/2019-20/174",
        issued_on="2020-03-17",
        effective_from="2020-03-17",
        superseded_on="2025-09-15" if include_v2_amendments else None,
        supersedes=[],
        superseded_by="rbi-md-dpss-pa-2025-09-15" if include_v2_amendments else None,
        amended_by=[],
        applies_to=["ppi_pa", "commercial_bank"],
        source_url="https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=11822",
        redistribution="allowed",
        link_only=False,
        language="en",
        clause_specs=[
            (
                "11.4",
                ["Settlement and Escrow", "T+1 Timeline"],
                9,
                "Non-bank Payment Aggregators shall maintain funds collected from customers in an escrow account with a scheduled commercial bank and settle merchant payouts within T+1 working days where delivery proof is confirmed.",
            ),
        ],
    )

    if include_v2_amendments:
        # Consolidated 2025-11-28 KYC Master Direction superseding 2023-05-04
        add_doc_and_clauses(
            doc_id="rbi-md-dor-kyc-2025-11-28",
            version="2025-11-28",
            issuer="RBI",
            doc_type="master_direction",
            title="Master Direction - Reserve Bank of India (Know Your Customer) Consolidation, 2025",
            official_ref="RBI/2025-26/100",
            issued_on="2025-11-28",
            effective_from="2025-11-28",
            superseded_on=None,
            supersedes=["rbi-md-dor-kyc-2023-05-04"],
            superseded_by=None,
            amended_by=[],
            applies_to=["commercial_bank", "nbfc", "ppi_pa"],
            source_url="https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx",
            redistribution="allowed",
            link_only=False,
            language="en",
            clause_specs=[
                (
                    "38.a.ii",
                    ["Chapter VI", "Periodic Updation", "Risk Categorisation"],
                    27,
                    "Under RBI/2025-26/100 Clause 38.a.ii, Regulated Entities shall update KYC for high-risk customers every two years, medium-risk every eight years, and low-risk every ten years, and may accept self-declaration where address and identity details remain unchanged.",
                ),
                (
                    "18.b",
                    ["Chapter V", "Video CIP", "Audit Retention"],
                    16,
                    "Under RBI/2025-26/100 Clause 18.b (2025 consolidated rule), V-CIP recordings must include live geo-tagging within India, concurrent quality check before account activation, and encrypted archival for eight years.",
                ),
                (
                    "12.a",
                    ["Chapter IV", "Politically Exposed Persons"],
                    11,
                    "Under RBI/2025-26/100 Clause 12.a, senior management approval is mandatory to establish or continue a business relationship with a Politically Exposed Person (PEP), alongside enhanced ongoing transaction monitoring.",
                ),
                (
                    "31.b",
                    ["Chapter VI", "Wire Transfers", "Cross-Border"],
                    21,
                    "Regulated Entities processing domestic or cross-border wire transfers of fifty thousand rupees and above shall capture complete originator and beneficiary names, account numbers, and geographic identification.",
                ),
                (
                    "45.c",
                    ["Chapter VII", "Suspicious Transaction Reporting"],
                    33,
                    "Under RBI/2025-26/100 Clause 45.c (2025 consolidated rule), Regulated Entities must file Suspicious Transaction Reports with FIU-IND within seven working days of arriving at a reasonable conclusion.",
                ),
            ],
        )
        edges.append(
            LineageEdge(
                source_doc_id="rbi-md-dor-kyc-2025-11-28",
                target_doc_id="rbi-md-dor-kyc-2023-05-04",
                relation_type="supersedes",
                effective_from=date(2025, 11, 28),
                affected_clauses=("rbi-md-dor-kyc-2023-05-04#38.a.ii", "rbi-md-dor-kyc-2023-05-04#18.b"),
                evidence_note="Consolidated KYC Master Direction supersedes 2023 update effective 2025-11-28.",
                snapshot_tag=snapshot_tag,
            )
        )

        # Digital Lending Master Direction 2025-05-08
        add_doc_and_clauses(
            doc_id="rbi-md-dor-digital-lending-2025-05-08",
            version="2025-05-08",
            issuer="RBI",
            doc_type="master_direction",
            title="Reserve Bank of India (Digital Lending) Directions, 2025",
            official_ref="DOR.RRC.REC.302/33-01-010/2025-26",
            issued_on="2025-05-08",
            effective_from="2025-05-08",
            superseded_on=None,
            supersedes=["rbi-cir-dor-dlg-2022-09-02"],
            superseded_by=None,
            amended_by=[],
            applies_to=["commercial_bank", "nbfc"],
            source_url="https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx",
            redistribution="allowed",
            link_only=False,
            language="en",
            clause_specs=[
                (
                    "6.2",
                    ["Direct Fund Flow", "Key Fact Statement"],
                    7,
                    "Under DOR.RRC.REC.302/33-01-010/2025-26 Clause 6.2, digital loans must be disbursed directly to the borrower bank account with an Annual Percentage Rate Key Fact Statement and a mandatory look-up cooling-off window of not less than one day as fixed by Board policy.",
                ),
                (
                    "12.1",
                    ["Default Loss Guarantee", "Cap"],
                    12,
                    "Default Loss Guarantee (DLG) cover accepted by an RE from an LSP shall not exceed five percent of the total loan portfolio disbursed out of that arrangement.",
                ),
                (
                    "8.3",
                    ["Credit Limit Increases", "Borrower Consent"],
                    9,
                    "Regulated Entities shall not grant any automatic credit limit increase on digital credit lines or cards without explicit documented consent from the borrower for each enhancement.",
                ),
                (
                    "10.2",
                    ["Data Localization", "Privacy"],
                    11,
                    "Digital Lending Apps operated by REs or LSPs shall store all borrower data on servers located in India, restrict phone resource access to one-time KYC use, and obtain explicit purpose-limited consent.",
                ),
            ],
        )
        edges.append(
            LineageEdge(
                source_doc_id="rbi-md-dor-digital-lending-2025-05-08",
                target_doc_id="rbi-cir-dor-dlg-2022-09-02",
                relation_type="supersedes",
                effective_from=date(2025, 5, 8),
                affected_clauses=("rbi-cir-dor-dlg-2022-09-02#6.2",),
                evidence_note="Digital Lending Directions 2025 replace 2022 circular effective 2025-05-08.",
                snapshot_tag=snapshot_tag,
            )
        )

        # Payment Aggregator Directions 2025-09-15 repealing 2020 circular
        add_doc_and_clauses(
            doc_id="rbi-md-dpss-pa-2025-09-15",
            version="2025-09-15",
            issuer="RBI",
            doc_type="master_direction",
            title="Reserve Bank of India (Regulation of Payment Aggregators) Directions, 2025",
            official_ref="RBI/DPSS/2025-26/142",
            issued_on="2025-09-15",
            effective_from="2025-09-15",
            superseded_on=None,
            supersedes=["rbi-cir-dpss-pa-2020-03-17"],
            superseded_by=None,
            amended_by=[],
            applies_to=["ppi_pa", "commercial_bank"],
            source_url="https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx",
            redistribution="allowed",
            link_only=False,
            language="en",
            clause_specs=[
                (
                    "11.4",
                    ["Escrow Account", "Net Worth and Settlement"],
                    11,
                    "Under RBI/DPSS/2025-26/142 Clause 11.4, authorised non-bank Payment Aggregators must maintain minimum net-worth of 25 crore INR by March 2026 and execute core escrow merchant reconciliation on T+1 settlement cycles.",
                ),
                (
                    "15.2",
                    ["Payment Security", "Merchant Storage"],
                    15,
                    "Under RBI/DPSS/2025-26/142 Clause 15.2, Payment Aggregators must undergo an annual CERT-In empanelled CISA cyber security audit and forbid onboarded merchants from storing customer card-on-file credentials.",
                ),
            ],
        )
        edges.append(
            LineageEdge(
                source_doc_id="rbi-md-dpss-pa-2025-09-15",
                target_doc_id="rbi-cir-dpss-pa-2020-03-17",
                relation_type="repeals",
                effective_from=date(2025, 9, 15),
                affected_clauses=("rbi-cir-dpss-pa-2020-03-17#11.4",),
                evidence_note="2025 PA Master Direction repeals 2020 circular effective 2025-09-15.",
                snapshot_tag=snapshot_tag,
            )
        )

    # 4. Cyber Security Framework for Banks (active across both)
    add_doc_and_clauses(
        doc_id="rbi-md-dos-cyber-2024-04-15",
        version="2024-04-15",
        issuer="RBI",
        doc_type="master_direction",
        title="Master Direction on Information Technology Governance, Risk, Controls and Assurance Practices",
        official_ref="RBI/DOS/2023-24/107",
        issued_on="2024-04-15",
        effective_from="2024-04-15",
        superseded_on=None,
        supersedes=[],
        superseded_by=None,
        amended_by=[],
        applies_to=["commercial_bank", "nbfc"],
        source_url="https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx",
        redistribution="allowed",
        link_only=False,
        language="en",
        clause_specs=[
            (
                "9.1",
                ["Chapter IV", "Cyber Incident Reporting"],
                19,
                "Regulated Entities shall report unusual cyber security incidents to RBI within 6 hours of detection and conduct root-cause analysis within 30 days.",
            ),
            (
                "4.3",
                ["Chapter III", "Disaster Recovery Drills"],
                12,
                "Regulated Entities shall conduct half-yearly Disaster Recovery drills for critical systems and validate Board-approved Recovery Time Objective and Recovery Point Objective compliance.",
            ),
            (
                "7.2",
                ["Chapter IV", "Privileged Access Control"],
                16,
                "All administrative and privileged remote sessions into core banking infrastructure must enforce multi-factor authentication and quarterly access recertification.",
            ),
        ],
    )

    add_doc_and_clauses(
        doc_id="rbi-md-msme-2024-06-11",
        version="2024-06-11",
        issuer="RBI",
        doc_type="master_direction",
        title="Master Direction - Lending to Micro, Small and Medium Enterprises (MSME) Sector",
        official_ref="RBI/FIDD/2024-25/112",
        issued_on="2024-06-11",
        effective_from="2024-06-11",
        superseded_on=None,
        supersedes=[],
        superseded_by=None,
        amended_by=[],
        applies_to=["commercial_bank", "nbfc"],
        source_url="https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=11060",
        redistribution="allowed",
        link_only=False,
        language="en",
        clause_specs=[
            (
                "4.1",
                ["Collateral Security", "MSE Loans"],
                8,
                "Scheduled Commercial Banks are mandated not to accept collateral security or third-party guarantees for loans up to 10 lakh rupees extended to units in the Micro and Small Enterprises (MSE) sector.",
            ),
        ],
    )

    add_doc_and_clauses(
        doc_id="rbi-md-sbr-nbfc-2023-10-19",
        version="2023-10-19",
        issuer="RBI",
        doc_type="master_direction",
        title="Master Direction - Reserve Bank of India (Non-Banking Financial Company - Scale Based Regulation) Directions, 2023",
        official_ref="RBI/DoR/2023-24/106",
        issued_on="2023-10-19",
        effective_from="2023-10-19",
        superseded_on=None,
        supersedes=[],
        superseded_by=None,
        amended_by=[],
        applies_to=["nbfc"],
        source_url="https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx",
        redistribution="allowed",
        link_only=False,
        language="en",
        clause_specs=[
            (
                "18.4",
                ["Capital Adequacy", "Compliance Officer"],
                29,
                "Middle Layer and Upper Layer NBFCs shall maintain a minimum Capital to Risk-weighted Assets Ratio of 15 percent with Tier 1 capital not below 10 percent and appoint an independent Chief Compliance Officer for a minimum fixed tenure of three years.",
            ),
        ],
    )

    # 5. Hindi bilingual RBI circulars and Master Direction slices
    add_doc_and_clauses(
        doc_id="rbi-md-hi-kyc-2025-11-28",
        version="2025-11-28",
        issuer="RBI",
        doc_type="master_direction_hi",
        title="मास्टर निदेश - अपने ग्राहक को जानिए (केवाईसी) निदेश, 2025",
        official_ref="RBI/2025-26/100-HI",
        issued_on="2025-11-28",
        effective_from="2025-11-28",
        superseded_on=None,
        supersedes=[],
        superseded_by=None,
        amended_by=[],
        applies_to=["commercial_bank", "nbfc"],
        source_url="https://www.rbi.org.in/hindi/Scripts/BS_ViewMasDirections.aspx",
        redistribution="allowed",
        link_only=False,
        language="hi",
        clause_specs=[
            (
                "38.a.hi",
                ["अध्याय VI", "आवधिक केवाईसी अद्यतनीकरण"],
                27,
                "उच्च जोखिम वाले ग्राहकों के लिए केवाईसी (KYC) का आवधिक अद्यतनीकरण कम से कम प्रत्येक दो वर्ष में एक बार, मध्यम जोखिम के लिए आठ वर्ष में एक बार और निम्न जोखिम के लिए दस वर्ष में एक बार किया जाएगा।",
            ),
            (
                "18.b.hi",
                ["अध्याय V", "वीडियो आधारित ग्राहक पहचान"],
                16,
                "वीडियो आधारित ग्राहक पहचान प्रक्रिया (V-CIP) के ऑडियो-वीडियो रिकॉर्डिंग को भारत में लाइव भू-टैगिंग सहित कम से कम आठ वर्षों तक एन्क्रिप्टेड रूप में सुरक्षित रखना अनिवार्य है।",
            ),
            (
                "12.a.hi",
                ["अध्याय IV", "राजनीतिक रूप से प्रमुख व्यक्ति"],
                11,
                "राजनीतिक रूप से प्रमुख व्यक्तियों (PEP) के खाते खोलने या जारी रखने के लिए वरिष्ठ प्रबंधन की पूर्व स्वीकृति और निरंतर गहन निगरानी आवश्यक है।",
            ),
            (
                "45.c.hi",
                ["अध्याय VII", "संदिग्ध लेनदेन रिपोर्ट"],
                33,
                "विनियमित संस्थाओं को संदिग्ध लेनदेन (STR) का निष्कर्ष निकलने के सात कार्य दिवसों के भीतर FIU-IND को रिपोर्ट भेजनी होगी।",
            ),
        ],
    )

    add_doc_and_clauses(
        doc_id="rbi-md-hi-dlg-2025-05-08",
        version="2025-05-08",
        issuer="RBI",
        doc_type="master_direction_hi",
        title="डिजिटल ऋण (Digital Lending) दिशानिर्देश, 2025",
        official_ref="DOR/DLG/2025-26/HI",
        issued_on="2025-05-08",
        effective_from="2025-05-08",
        superseded_on=None,
        supersedes=[],
        superseded_by=None,
        amended_by=[],
        applies_to=["commercial_bank", "nbfc"],
        source_url="https://www.rbi.org.in/hindi/Scripts/BS_ViewMasDirections.aspx",
        redistribution="allowed",
        link_only=False,
        language="hi",
        clause_specs=[
            (
                "6.2.hi",
                ["प्रत्यक्ष ऋण वितरण", "मुख्य तथ्य विवरण"],
                7,
                "सभी डिजिटल ऋणों का संवितरण और पुनर्भुगतान बिना किसी तीसरे पक्ष के पास-थ्रू खाते के सीधे उधारकर्ता और विनियमित संस्था के बैंक खाते के बीच होगा, और मुख्य तथ्य विवरण (KFS) के साथ न्यूनतम एक दिन की कूलिंग-ऑफ अवधि लागू होगी।",
            ),
            (
                "12.1.hi",
                ["डिफॉल्ट लॉस गारंटी", "सीमा"],
                12,
                "डिजिटल ऋण में किसी भी ऋण सेवा प्रदाता (LSP) से स्वीकार की गई डिफॉल्ट लॉस गारंटी (DLG) कुल संवितरित ऋण पोर्टफोलियो के पांच प्रतिशत से अधिक नहीं हो सकती।",
            ),
        ],
    )

    add_doc_and_clauses(
        doc_id="rbi-md-hi-cyber-2024-04-15",
        version="2024-04-15",
        issuer="RBI",
        doc_type="master_direction_hi",
        title="सूचना प्रौद्योगिकी शासन और साइबर सुरक्षा निदेश, 2024",
        official_ref="RBI/DOS/2023-24/107-HI",
        issued_on="2024-04-15",
        effective_from="2024-04-15",
        superseded_on=None,
        supersedes=[],
        superseded_by=None,
        amended_by=[],
        applies_to=["commercial_bank", "nbfc"],
        source_url="https://www.rbi.org.in/hindi/Scripts/BS_ViewMasDirections.aspx",
        redistribution="allowed",
        link_only=False,
        language="hi",
        clause_specs=[
            (
                "9.1.hi",
                ["अध्याय IV", "साइबर सुरक्षा घटना रिपोर्टिंग"],
                19,
                "विनियमित संस्थाओं को किसी भी असामान्य साइबर सुरक्षा घटना का पता चलने के छह घंटे के भीतर भारतीय रिज़र्व बैंक को सूचित करना अनिवार्य है।",
            ),
        ],
    )

    add_doc_and_clauses(
        doc_id="rbi-md-hi-pa-2025-09-15",
        version="2025-09-15",
        issuer="RBI",
        doc_type="master_direction_hi",
        title="भुगतान एग्रीगेटर (Payment Aggregator) विनियमन निदेश, 2025",
        official_ref="RBI/DPSS/2025-26/142-HI",
        issued_on="2025-09-15",
        effective_from="2025-09-15",
        superseded_on=None,
        supersedes=[],
        superseded_by=None,
        amended_by=[],
        applies_to=["ppi_pa", "commercial_bank"],
        source_url="https://www.rbi.org.in/hindi/Scripts/BS_ViewMasDirections.aspx",
        redistribution="allowed",
        link_only=False,
        language="hi",
        clause_specs=[
            (
                "11.4.hi",
                ["एस्क्रो खाता", "न्यूनतम नेट वर्थ"],
                11,
                "अधिकृत गैर-बैंक भुगतान एग्रीगेटर्स को कम से कम 25 करोड़ रुपये का न्यूनतम नेट वर्थ बनाए रखना होगा और व्यापारी भुगतान का निपटान T+1 कार्य दिवस के भीतर एस्क्रो खाते से करना होगा।",
            ),
        ],
    )

    # 6. SEBI Citation-Only Link-Mode Entries (redistribution: permission-required, link_only: true)
    add_doc_and_clauses(
        doc_id="sebi-cir-lodr-reg30-2025-07-14",
        version="2025-07-14",
        issuer="SEBI",
        doc_type="circular",
        title="SEBI Master Circular for Compliance with LODR Regulations (Regulation 30 Disclosure Timelines)",
        official_ref="SEBI/HO/CFD/PoD2/CIR/P/2025/99",
        issued_on="2025-07-14",
        effective_from="2025-07-14",
        superseded_on=None,
        supersedes=[],
        superseded_by=None,
        amended_by=[],
        applies_to=["listed_entity"],
        source_url="https://www.sebi.gov.in/legal/master-circulars/jul-2025/master-circular-lodr.html",
        redistribution="permission-required",
        link_only=True,
        language="en",
        clause_specs=[
            (
                "1",
                ["LODR", "Regulation 30"],
                1,
                "Citation-only metadata record for SEBI/HO/CFD/PoD2/CIR/P/2025/99 covering Regulation 30 material event disclosure timelines for listed entities. Verify official text at source URL.",
            ),
        ],
    )
    add_doc_and_clauses(
        doc_id="sebi-cir-amc-surveillance-2025-08-05",
        version="2025-08-05",
        issuer="SEBI",
        doc_type="circular",
        title="SEBI Circular on Institutional Mechanism for Asset Management Companies",
        official_ref="SEBI/HO/IMD/IMD-I/CIR/P/2025/108",
        issued_on="2025-08-05",
        effective_from="2025-08-05",
        superseded_on=None,
        supersedes=[],
        superseded_by=None,
        amended_by=[],
        applies_to=["amc_broker"],
        source_url="https://www.sebi.gov.in/legal/circulars/aug-2025/amc-institutional-mechanism.html",
        redistribution="permission-required",
        link_only=True,
        language="en",
        clause_specs=[
            (
                "1",
                ["Mutual Funds", "Market Abuse Surveillance"],
                1,
                "Citation-only metadata record for SEBI/HO/IMD/IMD-I/CIR/P/2025/108 covering AMC institutional mechanism and front-running deterrence. Verify official text at source URL.",
            ),
        ],
    )

    # 7. International Reference Clauses (FCA / MAS / SEC)
    add_doc_and_clauses(
        doc_id="fca-sysc-4-1-general-organisational",
        version="2024-01-01",
        issuer="FCA",
        doc_type="handbook_rule",
        title="FCA Handbook SYSC 4.1 General Organisational Requirements",
        official_ref="FCA/SYSC/4.1",
        issued_on="2024-01-01",
        effective_from="2024-01-01",
        superseded_on=None,
        supersedes=[],
        superseded_by=None,
        amended_by=[],
        applies_to=["commercial_bank", "amc_broker"],
        source_url="https://www.handbook.fca.org.uk/handbook/SYSC/4/1.html",
        redistribution="allowed",
        link_only=False,
        language="en",
        clause_specs=[
            (
                "4.1.1",
                ["SYSC 4", "Governance"],
                1,
                "Under FCA SYSC 4.1.1R, a firm must have robust governance arrangements, including a clear organisational structure with well defined, transparent and consistent lines of responsibility and effective risk management processes.",
            ),
            (
                "6.1.1",
                ["SYSC 6", "Compliance Function"],
                4,
                "Under FCA SYSC 6.1.1R, a firm must establish, implement and maintain adequate policies and procedures sufficient to ensure compliance with its obligations under the regulatory system and maintain a permanent, effective compliance function operating independently.",
            ),
        ],
    )
    add_doc_and_clauses(
        doc_id="fca-disp-1-6-complaints-2024-01-01",
        version="2024-01-01",
        issuer="FCA",
        doc_type="handbook_rule",
        title="FCA Handbook DISP 1.6 Complaints Time Limits",
        official_ref="FCA/DISP/1.6",
        issued_on="2024-01-01",
        effective_from="2024-01-01",
        superseded_on=None,
        supersedes=[],
        superseded_by=None,
        amended_by=[],
        applies_to=["commercial_bank", "amc_broker", "ppi_pa"],
        source_url="https://www.handbook.fca.org.uk/handbook/DISP/1/6.html",
        redistribution="allowed",
        link_only=False,
        language="en",
        clause_specs=[
            (
                "1.6.2",
                ["DISP 1", "Complaint Final Response"],
                2,
                "Under FCA DISP 1.6.2R, the respondent must send the complainant a final response within eight weeks of receipt of a complaint or explain why it is not yet in a position to make a final response and inform the complainant of Ombudsman referral rights.",
            ),
        ],
    )
    add_doc_and_clauses(
        doc_id="mas-notice-626-aml-cft",
        version="2024-04-01",
        issuer="MAS",
        doc_type="notice",
        title="MAS Notice 626 Prevention of Money Laundering and Countering the Financing of Terrorism",
        official_ref="MAS/NOTICE/626",
        issued_on="2024-04-01",
        effective_from="2024-04-01",
        superseded_on=None,
        supersedes=[],
        superseded_by=None,
        amended_by=[],
        applies_to=["commercial_bank", "ppi_pa"],
        source_url="https://www.mas.gov.sg/regulation/notices/notice-626",
        redistribution="allowed",
        link_only=False,
        language="en",
        clause_specs=[
            (
                "6.3",
                ["Customer Due Diligence", "Beneficial Ownership"],
                6,
                "Under MAS Notice 626 paragraph 6.3, a bank shall identify and take reasonable measures to verify the identity of beneficial owners and ongoing monitoring of business relations.",
            ),
            (
                "10.1",
                ["Wire Transfers", "Cross-Border Originator"],
                12,
                "Under MAS Notice 626 paragraph 10.1, an ordering institution executing a cross-border wire transfer exceeding 1,500 Singapore dollars must transmit accurate originator name, account number, unique transaction reference, and verified address or national identity number.",
            ),
        ],
    )
    add_doc_and_clauses(
        doc_id="mas-trm-2021-01-18",
        version="2021-01-18",
        issuer="MAS",
        doc_type="guidelines",
        title="MAS Technology Risk Management Guidelines",
        official_ref="MAS/TRM/2021",
        issued_on="2021-01-18",
        effective_from="2021-01-18",
        superseded_on=None,
        supersedes=[],
        superseded_by=None,
        amended_by=[],
        applies_to=["commercial_bank", "ppi_pa", "amc_broker"],
        source_url="https://www.mas.gov.sg/regulation/guidelines/technology-risk-management-guidelines",
        redistribution="allowed",
        link_only=False,
        language="en",
        clause_specs=[
            (
                "9.2",
                ["IT Incident Management", "Notification SLA"],
                18,
                "Under MAS Technology Risk Management Guidelines paragraph 9.2, financial institutions should notify the Monetary Authority of Singapore within one hour upon discovering a severe IT incident or cyber intrusion having severe customer or operational impact.",
            ),
        ],
    )
    add_doc_and_clauses(
        doc_id="sec-reg-sp-248-30",
        version="2024-08-02",
        issuer="SEC",
        doc_type="rule",
        title="SEC Regulation S-P 17 CFR 248.30 Safeguard and Incident Response Procedures",
        official_ref="17-CFR-248.30",
        issued_on="2024-06-03",
        effective_from="2024-08-02",
        superseded_on=None,
        supersedes=[],
        superseded_by=None,
        amended_by=[],
        applies_to=["listed_entity", "amc_broker"],
        source_url="https://www.ecfr.gov/current/title-17/chapter-II/part-248",
        redistribution="allowed",
        link_only=False,
        language="en",
        clause_specs=[
            (
                "248.30.a.4",
                ["Regulation S-P", "Customer Notification"],
                3,
                "Under SEC 17 CFR 248.30, covered institutions must notify affected individuals as soon as practicable, and not later than 30 days, after becoming aware of unauthorized access to sensitive customer information.",
            ),
            (
                "248.30.a.5",
                ["Regulation S-P", "Service Provider Notice"],
                4,
                "Under SEC 17 CFR 248.30(a)(5)(i), covered institutions must require service providers by written policies to provide notice as soon as possible, and no later than 72 hours, after becoming aware of a breach resulting in unauthorized access to a customer information system.",
            ),
            (
                "248.30.b",
                ["Regulation S-P", "Disposal Rule"],
                6,
                "Under SEC 17 CFR 248.30(b) Disposal Rule, every covered institution, other than notice-registered broker-dealers, must properly dispose of consumer report information and customer information by taking reasonable measures to protect against unauthorized access.",
            ),
        ],
    )

    return docs, clauses, edges


def build_snapshot_manifest(
    snapshot_tag: str,
    *,
    include_v2_amendments: bool = True,
) -> dict[str, Any]:
    """Build a complete C1 manifest dictionary validated against manifest.schema.json."""
    pub_docs, pub_clauses, edges = _public_fixture_docs_and_clauses(
        snapshot_tag,
        include_v2_amendments=include_v2_amendments,
    )
    ten_docs, ten_clauses, ten_meta = build_synthetic_tenants(snapshot_tag)

    all_docs = pub_docs + ten_docs
    raw_clauses = pub_clauses + ten_clauses
    all_clauses = build_clause_versions(raw_clauses, edges)

    # Strip internal runtime-only text fields for C1 manifest JSON schema compliance,
    # keeping full clause text in accompanying clauses.jsonl next to manifest.json.
    manifest_clauses: list[dict[str, Any]] = []
    for c in all_clauses:
        manifest_clauses.append(
            {
                "clause_id": c["clause_id"],
                "doc_id": c["doc_id"],
                "version": c["version"],
                "effective_from": c["effective_from"],
                "superseded_on": c["superseded_on"],
                "heading_path": c["heading_path"],
                "page_start": c["page_start"],
                "page_end": c["page_end"],
                "char_start": c["char_start"],
                "char_end": c["char_end"],
                "char_len": c["char_len"],
                "text_sha256": c["text_sha256"],
                "first_seen_snapshot": c["first_seen_snapshot"],
                "last_seen_snapshot": c["last_seen_snapshot"],
                "link_only": c["link_only"],
            }
        )

    manifest_lineage = [
        {
            "source_doc_id": e.source_doc_id,
            "target_doc_id": e.target_doc_id,
            "relation_type": e.relation_type,
            "effective_from": e.effective_from.isoformat(),
            "affected_clauses": list(e.affected_clauses),
            "evidence_note": e.evidence_note,
        }
        for e in edges
    ]

    return {
        "schema_version": "1.0.0",
        "snapshot_tag": snapshot_tag,
        "generated_at": datetime(2026, 11, 28, 0, 0, tzinfo=UTC).isoformat(),
        "documents": all_docs,
        "lineage": manifest_lineage,
        "clauses": manifest_clauses,
        "tenants": ten_meta,
    }


def write_c1_fixtures(base_dir: Path | None = None) -> tuple[Path, Path]:
    """Write corpus-fixture-v1 and corpus-fixture-v2 manifests, clauses, and tenant records."""
    target_root = base_dir or FIXTURES_DIR
    paths: list[Path] = []
    for tag, v2 in (("corpus-fixture-v1", False), ("corpus-fixture-v2", True)):
        snap_dir = target_root / tag
        snap_dir.mkdir(parents=True, exist_ok=True)
        pub_docs, pub_clauses, edges = _public_fixture_docs_and_clauses(tag, include_v2_amendments=v2)
        ten_docs, ten_clauses, _ = build_synthetic_tenants(tag)
        all_clauses = build_clause_versions(pub_clauses + ten_clauses, edges)

        manifest = build_snapshot_manifest(tag, include_v2_amendments=v2)
        manifest_path = snap_dir / "manifest.json"
        manifest_path.write_bytes(json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8"))

        clauses_path = snap_dir / "clauses.jsonl"
        doc_map = {d["doc_id"]: d for d in (pub_docs + ten_docs)}
        clause_lines: list[str] = []
        for c in all_clauses:
            doc = doc_map[c["doc_id"]]
            enriched = {
                **c,
                "doc_title": doc["title"],
                "issuer": doc["issuer"],
                "official_ref": doc["official_ref"],
                "applies_to": doc["applies_to"],
                "official_refs": c.get("official_refs", [doc["official_ref"]]),
                "source_url": doc["source_url"],
                "tenant_id": c.get("tenant_id", doc["tenant_id"]),
                "acl": c.get("acl", doc["acl"]),
                "classification": c.get("classification", doc["classification"]),
            }
            clause_lines.append(json.dumps(enriched, ensure_ascii=False))
        clauses_path.write_bytes(("\n".join(clause_lines) + "\n").encode("utf-8"))

        # Structured tenant records under tenants/<tenant_id>/
        for spec in FIRM_SPECS:
            t_dir = snap_dir / "tenants" / spec.tenant_id
            t_dir.mkdir(parents=True, exist_ok=True)
            (t_dir / "controls.json").write_bytes(json.dumps(list(spec.controls), indent=2).encode("utf-8"))
            (t_dir / "roles.json").write_bytes(json.dumps(list(spec.roles), indent=2).encode("utf-8"))
            (t_dir / "impact_assessments.json").write_bytes(
                json.dumps(list(spec.assessments), indent=2).encode("utf-8")
            )

        checksums = [
            f"{hashlib.sha256(manifest_path.read_bytes()).hexdigest()}  manifest.json",
            f"{hashlib.sha256(clauses_path.read_bytes()).hexdigest()}  clauses.jsonl",
        ]
        (snap_dir / "checksums.txt").write_bytes(("\n".join(checksums) + "\n").encode("utf-8"))
        paths.append(manifest_path)

    return paths[0], paths[1]


def load_inmemory_snapshot_store(
    snap_dir: Path,
    *,
    snapshot_tag: str | None = None,
    use_local_embed: bool = False,
) -> InMemoryCorpusStore:
    """Load any C1 snapshot directory into InMemoryCorpusStore, optionally using cached local ONNX embeddings."""
    from citeright.db.retrieval import contextualize_clause_text

    manifest = json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8"))
    resolved_tag = snapshot_tag or str(manifest.get("snapshot_tag", snap_dir.name))
    clause_records: list[InMemoryClauseRecord] = []
    with (snap_dir / "clauses.jsonl").open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            clause_records.append(
                InMemoryClauseRecord(
                    clause_version_id=f"{row['clause_id']}@{row['effective_from']}",
                    clause_id=row["clause_id"],
                    doc_id=row["doc_id"],
                    doc_title=row["doc_title"],
                    issuer=row["issuer"],
                    official_ref=row["official_ref"],
                    version=date.fromisoformat(row["version"]),
                    effective_from=date.fromisoformat(row["effective_from"]),
                    superseded_on=(date.fromisoformat(row["superseded_on"]) if row.get("superseded_on") else None),
                    applies_to=tuple(row["applies_to"]),
                    heading_path=tuple(row["heading_path"]),
                    page_start=int(row["page_start"]),
                    page_end=int(row["page_end"]),
                    char_start=int(row["char_start"]),
                    char_end=int(row["char_end"]),
                    text=row["text"],
                    text_sha256=row["text_sha256"],
                    official_refs=tuple(row.get("official_refs", [])),
                    link_only=bool(row.get("link_only", False)),
                    source_url=row["source_url"],
                    tenant_id=row["tenant_id"],
                    acl=tuple(row["acl"]),
                    classification=row["classification"],
                    snapshot_tag=resolved_tag,
                    embedding=_deterministic_hash_vec(row["text"]),
                    contextual_embedding=_deterministic_hash_vec(
                        f"{row['doc_title']} {row['official_ref']} {' '.join(row['heading_path'])} {row['text']}"
                    ),
                )
            )

    if use_local_embed:
        from citeright.llm import get_local_onnx_embedder

        emb = get_local_onnx_embedder()
        if emb is not None:
            raw_cache_path = REPO_ROOT / "data/cache/embeddings/multilingual_e5_base_raw.jsonl"
            ctx_cache_path = REPO_ROOT / "data/cache/embeddings/multilingual_e5_base_ctx.jsonl"
            raw_cache_path.parent.mkdir(parents=True, exist_ok=True)
            for attr, cache_file, fn in (
                ("embedding", raw_cache_path, lambda rec: rec.text),
                ("contextual_embedding", ctx_cache_path, contextualize_clause_text),
            ):
                cached: dict[str, list[float]] = {}
                if cache_file.exists():
                    for ln in cache_file.read_text(encoding="utf-8").splitlines():
                        if ln.strip():
                            obj = json.loads(ln)
                            cached[str(obj["sha"])] = list(obj["vec"])
                missing: list[tuple[str, str, InMemoryClauseRecord]] = []
                for rec in clause_records:
                    txt = fn(rec)
                    sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                    if sha in cached:
                        setattr(rec, attr, cached[sha])
                    else:
                        missing.append((sha, txt, rec))
                if missing:
                    vecs = emb.embed_batch([m[1] for m in missing], is_query=False)
                    with cache_file.open("a", encoding="utf-8") as cf:
                        for (sha, _, rec), vec in zip(missing, vecs, strict=True):
                            setattr(rec, attr, vec)
                            cached[sha] = vec
                            cf.write(json.dumps({"sha": sha, "vec": [round(x, 6) for x in vec]}) + "\n")

    lineage_records = [
        InMemoryLineageRecord(
            source_doc_id=edge["source_doc_id"],
            target_doc_id=edge["target_doc_id"],
            relation_type=edge["relation_type"],
            effective_from=date.fromisoformat(edge["effective_from"]),
            affected_clauses=tuple(edge.get("affected_clauses", ())),
            evidence_note=edge.get("evidence_note", ""),
            snapshot_tag=resolved_tag,
            tenant_id="public",
            acl=("public",),
        )
        for edge in manifest.get("lineage", [])
    ]
    return InMemoryCorpusStore(clause_records, lineage_records, snapshot_tag=resolved_tag)


def load_inmemory_fixture_store(
    snapshot_tag: str = "corpus-fixture-v2",
    *,
    use_local_embed: bool = False,
) -> InMemoryCorpusStore:
    """Load a deterministic InMemoryCorpusStore from committed C1 fixture snapshots."""
    snap_dir = FIXTURES_DIR / snapshot_tag
    if not (snap_dir / "manifest.json").exists():
        write_c1_fixtures()
    return load_inmemory_snapshot_store(snap_dir, snapshot_tag=snapshot_tag, use_local_embed=use_local_embed)


def _deterministic_hash_vec(text: str, dims: int = 768) -> list[float]:
    """Deterministic lightweight pseudo-embedding used strictly for offline fixture smoke checks."""
    vec = [0.0] * dims
    for tok in text.lower().split():
        idx = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16) % dims
        vec[idx] += 1.0
    norm = sum(v * v for v in vec) ** 0.5
    if norm > 0:
        return [v / norm for v in vec]
    return vec


def default_fixture_table_audits() -> list[ParsedTableAudit]:
    """Generate baseline structural check entries for fixture annexures (overridden by Docling live audit)."""
    return [
        ParsedTableAudit(
            doc_id="rbi-md-dor-kyc-2025-11-28",
            table_index=1,
            page_number=27,
            row_count=3,
            col_count=3,
            non_empty_cell_ratio=1.0,
            headers=("Risk Category", "Re-KYC Interval", "Documentary Requirement"),
            verified=True,
            notes="Fixture structural reference",
        )
    ]
