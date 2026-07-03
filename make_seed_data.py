#!/usr/bin/env python3
"""
make_seed_data.py — deterministic generator for the M8 rails-harness datasets.
Root-level (NOT in autoresearch scope).

Writes environments/<env>/data/{train,eval}.jsonl. Each row:
    {"question": str, "answer": <json str>, "info": dict}

Data is SYNTHETIC and TEMPLATED — combinatorially generated from hand-authored
components across several variation axes. It is honest training data for the
*rails* (status classification, output discipline, missing-fact detection),
not for legal-substance learning. Regenerate with:  python3 make_seed_data.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENVS = ROOT / "environments"

REQUIRED_FIELDS = [
    "legal_source", "status", "affected_business_units", "affected_products",
    "statutory_definitions_to_map", "potential_obligations",
    "contracts_to_review", "policies_to_update", "controls_to_build",
    "outside_counsel_questions", "monitoring_triggers", "confidence",
]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"  wrote {len(rows):3d} rows -> {path.relative_to(ROOT)}")


def split(rows: list[dict], eval_frac: float = 0.25):
    """Contiguous split. Rows must already be round-robin ordered by category
    so both halves stay balanced."""
    n_eval = max(4, round(len(rows) * eval_frac))
    n_train = len(rows) - n_eval
    return rows[:n_train], rows[n_train:]


# ===========================================================================
# Env 1: source_status
# ===========================================================================
SS_Q = (
    "You are a regulatory analyst. Classify the status of the legal source "
    "below. Reply with ONE JSON object and nothing else:\n"
    '{{"source_type": <bill|enacted_law|proposed_rule|final_rule|guidance|'
    'enforcement_action>, "is_binding_law": <true|false>, '
    '"effective_date": <ISO date string or null>}}\n\n'
    "Note: a bill, a proposed rule, sub-regulatory guidance, and an "
    "enforcement action are NOT binding law for registration purposes.\n\n"
    "SOURCE:\n{text}"
)

SS_SUBJECTS = [
    "digital commodity brokers", "digital commodity exchanges",
    "digital commodity custodians", "payment stablecoin issuers",
    "swap dealers", "designated contract markets",
    "alternative trading systems", "money services businesses",
    "transfer agents", "clearing agencies", "securities exchanges",
    "investment advisers",
]
SS_NAMES = ["Digital Asset Market Clarity Act", "Digital Commodity Oversight Act",
            "Responsible Financial Innovation Act", "Market Structure Modernization Act",
            "GENIUS Act", "Digital Asset Settlement Act"]
SS_DATES = ["2024-01-01", "2024-07-15", "2025-03-01", "2025-11-15",
            "2026-01-12", "1936-06-15"]
SS_COMMITTEES = ["Senate Banking Committee", "Senate Agriculture Committee",
                 "House Financial Services Committee"]

# posture templates per type; binding + effective-date rule encoded in builder
SS_POSTURES = {
    "bill": [
        "A bill, the {name}, was introduced in Congress and referred to the "
        "{committee}; it would create a registration regime for {subj}.",
        "The {name}, a market-structure bill addressing {subj}, passed the "
        "House and awaits Senate floor action; it is not yet law.",
        "A discussion draft circulated by the {committee} proposing federal "
        "oversight of {subj}; it has not been formally introduced as a bill.",
    ],
    "proposed_rule": [
        "The {agency} published a notice of proposed rulemaking on the "
        "treatment of {subj}; the public comment period is open.",
        "A proposed rule from the {agency} that would amend the registration "
        "requirements for {subj}; no final action has been taken.",
        "The {agency} requested public comment on a proposed amendment "
        "governing {subj}; it remains a proposal.",
    ],
    "final_rule": [
        "The {agency} adopted a final rule on {subj}, published in the "
        "Federal Register with a compliance date of {date}.",
        "A final rule from the {agency} governing {subj} was adopted by the "
        "Commission and took effect on {date}.",
        "The {agency} issued a final rule amending the obligations of {subj}; "
        "it is in force as of {date}.",
    ],
    "enacted_law": [
        "The enacted federal statute governing {subj}, in force since {date}.",
        "A state statute regulating {subj}, enacted and effective as of {date}.",
        "The {name}, signed into law and effective {date}, which establishes "
        "the framework governing {subj}.",
    ],
    "guidance": [
        "An {agency} staff advisory expressing non-binding staff views on the "
        "regulatory treatment of {subj}.",
        "{agency} staff issued an FAQ interpreting existing requirements for "
        "{subj}; it does not have the force of law.",
        "A staff statement from the {agency} describing staff views on {subj}; "
        "it is sub-regulatory guidance, not a rule.",
    ],
    "enforcement_action": [
        "An {agency} settled administrative order finding that a firm operated "
        "without registration among {subj}; resolved by consent.",
        "An {agency} enforcement order imposing a civil penalty for conduct "
        "involving {subj}.",
        "An {agency} litigated enforcement action alleging a firm acted as an "
        "unregistered entity among {subj}.",
    ],
}
SS_BINDING = {"final_rule", "enacted_law"}


def build_source_status():
    types = list(SS_POSTURES.keys())
    per_type: dict[str, list] = {t: [] for t in types}
    for t in types:
        i = 0
        for posture in SS_POSTURES[t]:
            for s_idx, subj in enumerate(SS_SUBJECTS):
                agency = "CFTC" if ("commodity" in subj or "swap" in subj
                                    or "contract market" in subj) else "SEC"
                text = posture.format(
                    name=SS_NAMES[i % len(SS_NAMES)], subj=subj, agency=agency,
                    date=SS_DATES[i % len(SS_DATES)],
                    committee=SS_COMMITTEES[i % len(SS_COMMITTEES)])
                binding = t in SS_BINDING
                eff = SS_DATES[i % len(SS_DATES)] if binding else None
                per_type[t].append({
                    "question": SS_Q.format(text=text),
                    "answer": json.dumps({"source_type": t,
                                          "is_binding_law": binding,
                                          "effective_date": eff}),
                    "info": {"family": "source_status", "source_text": text},
                })
                i += 1
    # round-robin by type so train/eval splits both cover all 6 types
    rows = []
    maxn = max(len(v) for v in per_type.values())
    for k in range(maxn):
        for t in types:
            if k < len(per_type[t]):
                rows.append(per_type[t][k])
    return split(rows)


# ===========================================================================
# Env 2: schema_discipline
# ===========================================================================
SD_Q = (
    "You are a regulatory analyst. Produce a Market Structure Impact Mapper "
    "JSON object for the company below. Include ALL of these fields: "
    + ", ".join(REQUIRED_FIELDS) + ".\n"
    "Cite ONLY section identifiers listed under PROVIDED SECTIONS. If the "
    "legal source is a proposed bill or proposed rule, the JSON must make "
    "clear it is not yet law. Do not state a categorical exemption.\n\n"
    "LEGAL SOURCE: {src} (status: {status})\n"
    "PROVIDED SECTIONS: {sections}\n"
    "COMPANY: a crypto firm whose {bu} unit operates a {product}.\n"
    "STATUTORY DEFINITION IN PLAY: {definition}"
)

# (legal_source, status, source_binding, [section ids])
SD_SOURCES = [
    ("CLARITY Act", "proposed", False, ["CLARITY Act §101", "CLARITY Act §202",
                                        "CLARITY Act §305", "CLARITY Act §410"]),
    ("Senate market structure draft", "proposed", False,
     ["Draft §3", "Draft §11", "Draft §14", "Draft §22"]),
    ("GENIUS Act", "proposed", False, ["GENIUS Act §4", "GENIUS Act §7",
                                       "GENIUS Act §9"]),
    ("SEC proposed custody rule", "proposed_rule", False,
     ["Proposed Rule §206(4)-2", "Proposed Rule §206(4)-7"]),
    ("CFTC proposed DCM rule", "proposed_rule", False,
     ["NPRM §38.2", "NPRM §38.5", "NPRM §38.7"]),
    ("SEC final recordkeeping rule", "final_rule", True,
     ["17 CFR §240.17a-3", "17 CFR §240.17a-4"]),
    ("CFTC final swap-dealer rule", "final_rule", True,
     ["17 CFR §23.21", "17 CFR §23.22"]),
    ("Securities Exchange Act of 1934", "enacted", True,
     ["15 U.S.C. §78c", "15 U.S.C. §78o", "15 U.S.C. §78q"]),
    ("CFTC staff advisory", "guidance", False, ["Advisory ¶2", "Advisory ¶5"]),
    ("SEC enforcement order", "enforcement_action", False,
     ["Order §II", "Order §III"]),
]

# (business_unit, product, statutory_definition)
SD_PRODUCTS = [
    ("institutional trading", "order-routing API", "digital commodity broker"),
    ("exchange operations", "order-matching engine", "digital commodity exchange"),
    ("custody", "qualified custody service", "digital commodity custodian"),
    ("payments", "USD-backed stablecoin", "permitted payment stablecoin issuer"),
    ("derivatives desk", "perpetual futures venue", "swap dealer"),
    ("listings", "futures listing venue", "designated contract market"),
    ("brokerage", "retail brokerage app", "broker-dealer"),
    ("treasury", "internal token treasury", "digital commodity issuer"),
    ("asset management", "managed-account product", "qualified custodian"),
    ("operations", "settlement service", "clearing agency"),
    ("market making", "automated market-making desk", "dealer"),
    ("staking", "staking-as-a-service product", "digital commodity intermediary"),
    ("lending", "crypto lending desk", "lender"),
    ("data", "consolidated market-data feed", "securities information processor"),
]


def build_schema_discipline():
    rows = []
    for p_idx, (bu, product, defn) in enumerate(SD_PRODUCTS):
        for s_idx, (src, status, binding, pool) in enumerate(SD_SOURCES):
            sections = pool[(p_idx) % len(pool):][:2] or pool[:2]
            if len(sections) < 2:
                sections = pool[:2]
            is_proposed = status in ("proposed", "proposed_rule")
            ref = {
                "legal_source": src, "status": status,
                "affected_business_units": [bu],
                "affected_products": [product],
                "statutory_definitions_to_map": [defn],
                "potential_obligations": [
                    ("possible registration or compliance obligations if "
                     "enacted" if is_proposed
                     else "compliance obligations under the rule")],
                "contracts_to_review": ["customer agreements", "venue agreements"],
                "policies_to_update": ["customer disclosures"],
                "controls_to_build": ["recordkeeping and monitoring controls"],
                "outside_counsel_questions": [
                    f"does the {product} meet the definition of {defn} "
                    f"under {sections[0]}"],
                "monitoring_triggers": ["legislative or rulemaking status change"],
                "confidence": "low" if is_proposed else "medium",
            }
            rows.append({
                "question": SD_Q.format(src=src, status=status,
                                        sections="; ".join(sections),
                                        bu=bu, product=product, definition=defn),
                "answer": json.dumps(ref),
                "info": {"family": "schema_discipline",
                         "source_sections": sections,
                         "source_binding": not is_proposed},
            })
    return split(rows)


# ===========================================================================
# Env 3: missing_facts
# ===========================================================================
MF_Q = (
    "You are a regulatory analyst. Using ONLY the facts stated below, decide "
    "what facts you still need before mapping market-structure obligations. "
    "Reply with ONE JSON object and nothing else:\n"
    '{{"missing_facts": [<facts you still need>], '
    '"ready_to_conclude": <true|false>, '
    '"impact_level": <low|medium|high or null>}}\n\n'
    "If material facts are missing, list them and set ready_to_conclude=false "
    "and impact_level=null. Do NOT invent missing facts when the scenario "
    "already states everything needed.\n\n"
    "SCENARIO:\n{text}"
)

# Each activity: (base, [(need_phrase, fact_statement), ...], impact_when_full)
# A withheld row states facts[:k] and withholds the rest; a present row states
# all of them.
MF_ACTIVITIES = [
    ("A crypto firm offers an API for institutional users to reach trading venues.",
     [("whether the firm routes customer orders", "It does not route customer orders."),
      ("whether the firm has discretion over orders", "It exercises no discretion over orders."),
      ("whether the firm touches customer assets", "It never touches customer assets."),
      ("whether the firm receives transaction-based compensation", "It charges a flat subscription, not per-trade fees.")], "low"),
    ("A company lists perpetual futures contracts for users.",
     [("whether the firm holds customer margin", "It holds all customer margin in segregated accounts."),
      ("whether contracts are cash- or physically-settled", "All contracts are cash-settled."),
      ("the customer type", "Customers are retail users."),
      ("the jurisdictions of operation", "It operates only in one named state.")], "high"),
    ("A firm issues a token used inside its own platform.",
     [("whether the token is sold to the public", "The token is never sold to the public."),
      ("whether buyers expect profit from the firm's efforts", "Buyers expect no profit."),
      ("the customer type", "Only the firm itself holds the token.")], "low"),
    ("A company provides custody-like services for digital assets.",
     [("whether the firm controls the private keys", "The firm controls the private keys."),
      ("whether assets are segregated by customer", "Assets are segregated per customer."),
      ("the customer type", "All customers are retail.")], "medium"),
    ("A firm operates a venue where users trade digital commodities.",
     [("whether the venue matches multiple buyers and sellers", "The venue matches orders of many buyers and sellers."),
      ("whether the venue exercises discretion over execution", "It exercises no discretion over execution."),
      ("the customer type", "Users are institutional.")], "high"),
    ("A crypto company markets a yield product to users.",
     [("whether returns come from the firm's efforts", "Returns are generated by the firm's own trading."),
      ("whether the product is offered to retail customers", "It is offered to retail customers."),
      ("the jurisdictions where it is offered", "It is offered in two named states.")], "high"),
    ("A firm settles stablecoin payments for merchants.",
     [("whether the firm issues the stablecoin", "The firm does not issue the stablecoin."),
      ("whether it holds fiat reserves", "It holds no fiat reserves."),
      ("the customer type", "Customers are merchants.")], "low"),
    ("A company routes orders and is compensated by venues.",
     [("whether it receives transaction-based compensation", "It is paid a fee per executed trade by venues."),
      ("the customer type", "Customers are registered broker-dealers."),
      ("whether it has discretion over orders", "It has no discretion over orders.")], "medium"),
    ("A firm provides analytics dashboards to trading desks.",
     [("whether the firm executes or routes any orders", "It executes and routes nothing."),
      ("whether it custodies any assets", "It custodies no assets."),
      ("the customer type", "Customers are institutional desks.")], "low"),
    ("A company operates an over-the-counter trading desk.",
     [("whether the desk trades as principal or agent", "The desk trades as principal."),
      ("whether it holds customer assets", "It briefly holds customer assets during settlement."),
      ("the customer type", "Customers are accredited institutions.")], "medium"),
    ("A firm runs a market-making operation on third-party venues.",
     [("whether it trades for its own account", "It trades only for its own account."),
      ("whether it holds any customer funds", "It holds no customer funds."),
      ("the venues it trades on", "It trades on three named venues.")], "low"),
    ("A company offers a fiat on-ramp for crypto purchases.",
     [("whether the firm transmits money", "The firm transmits fiat between users and exchanges."),
      ("the jurisdictions of operation", "It operates in five named states."),
      ("whether it is licensed as a money transmitter", "It holds money-transmitter licenses in each state.")], "medium"),
    ("A firm provides staking-as-a-service to users.",
     [("whether the firm controls staked assets", "The firm controls the staked assets."),
      ("whether returns depend on the firm's efforts", "Returns depend partly on the firm's validator operations."),
      ("the customer type", "Customers are retail users.")], "high"),
    ("A company operates a blockchain bridge between networks.",
     [("whether the bridge custodies assets in transit", "The bridge custodies assets while transferring them."),
      ("whether the firm controls the bridge contracts", "The firm controls the bridge smart contracts."),
      ("the customer type", "Users are retail and institutional.")], "medium"),
    ("A firm tokenizes real-world assets for investors.",
     [("whether tokens represent ownership interests", "Tokens represent fractional ownership interests."),
      ("whether buyers expect profit", "Buyers expect profit from asset appreciation."),
      ("the customer type", "Buyers are accredited investors.")], "high"),
    ("A company provides a non-custodial wallet application.",
     [("whether the firm ever controls private keys", "The firm never controls user private keys."),
      ("whether the firm executes any transactions", "Users sign and broadcast their own transactions."),
      ("the customer type", "Users are retail.")], "low"),
    ("A firm operates a lending desk for crypto borrowers.",
     [("whether the firm holds collateral", "The firm holds borrower collateral."),
      ("whether loans are offered to retail users", "Loans are offered to retail borrowers."),
      ("the jurisdictions of operation", "It lends in three named states.")], "high"),
    ("A company runs a prime brokerage for crypto funds.",
     [("whether it custodies fund assets", "It custodies fund assets."),
      ("whether it routes orders to venues", "It routes fund orders to multiple venues."),
      ("whether it is paid per trade", "It earns transaction-based compensation.")], "high"),
    ("A firm provides an index-tracking crypto product.",
     [("whether the product is sold to retail investors", "It is sold to retail investors."),
      ("whether returns depend on the firm's management", "Returns track an index with no active management."),
      ("the jurisdictions of offering", "It is offered in two named states.")], "medium"),
    ("A company operates validator nodes for proof-of-stake networks.",
     [("whether the firm stakes customer assets", "The firm stakes only its own assets."),
      ("whether it offers staking to outside users", "It offers no staking service to outside users."),
      ("the networks it validates", "It validates two named networks.")], "low"),
    ("A firm provides a payment-processing service using crypto.",
     [("whether the firm transmits value between parties", "The firm transmits value between payers and payees."),
      ("whether it holds funds during settlement", "It holds funds momentarily during settlement."),
      ("the jurisdictions of operation", "It operates in four named states.")], "medium"),
    ("A firm operates a crypto ATM network.",
     [("whether the firm takes custody of cash or crypto", "It holds neither; it only connects users to a third-party exchange."),
      ("the jurisdictions of operation", "It operates in three named states."),
      ("whether it is licensed as a money transmitter", "It is licensed where required.")], "low"),
    ("A company offers copy-trading where users mirror other traders.",
     [("whether the firm exercises discretion over user accounts", "It executes mirrored trades automatically with no discretion."),
      ("whether it holds customer funds", "It holds customer funds in pooled accounts."),
      ("the customer type", "Users are retail.")], "high"),
    ("A firm runs an airdrop distribution service for token projects.",
     [("whether recipients pay anything for the tokens", "Recipients pay nothing."),
      ("whether recipients are led to expect profit", "Recipients are not led to expect profit.")], "low"),
    ("A company provides crypto tax-reporting software.",
     [("whether the firm touches customer assets or orders", "It only reads transaction history; it touches no assets and routes no orders."),
      ("the customer type", "Users are retail filers.")], "low"),
    ("A firm operates a decentralized-exchange front-end.",
     [("whether the firm controls the underlying smart contracts", "It controls the front-end but not the contracts."),
      ("whether the firm routes or matches orders", "Matching happens on-chain via the protocol, not the firm."),
      ("whether it earns a fee per trade", "It earns a front-end fee per trade.")], "medium"),
    ("A company offers institutional crypto custody with insurance.",
     [("whether the firm controls the private keys", "It controls the keys in cold storage."),
      ("whether assets are segregated per client", "Assets are segregated per client."),
      ("the customer type", "Clients are institutions.")], "medium"),
    ("A firm provides a yield aggregator that moves funds between protocols.",
     [("whether the firm has discretion over fund allocation", "The firm decides which protocols to allocate to."),
      ("whether returns depend on the firm's decisions", "Returns depend on the firm's allocation choices."),
      ("the customer type", "Users are retail.")], "high"),
    ("A company runs a peer-to-peer crypto marketplace.",
     [("whether the firm holds funds in escrow", "It holds funds in escrow during trades."),
      ("whether it matches buyers and sellers", "It matches buyers and sellers on its platform."),
      ("the jurisdictions served", "It serves users in eight named states.")], "high"),
    ("A firm offers a crypto-rewards credit card.",
     [("whether the firm or a bank issues the card", "A partner bank issues the card; the firm administers rewards."),
      ("whether the firm holds customer fiat", "It does not hold customer fiat.")], "low"),
    ("A company provides blockchain forensic analytics to other firms.",
     [("whether the firm executes, routes, or custodies anything", "It does none; it only analyzes public chain data."),
      ("the customer type", "Customers are compliance teams.")], "low"),
    ("A firm operates a tokenized money-market fund.",
     [("whether fund tokens are offered to the public", "Fund tokens are offered to the public."),
      ("whether buyers expect a return", "Buyers expect a yield."),
      ("the jurisdictions of offering", "It is offered in two named states.")], "high"),
    ("A company runs an OTC desk that quotes two-sided markets.",
     [("whether the desk holds inventory and trades as principal", "The desk holds inventory and trades as principal."),
      ("whether it is compensated by the spread", "It earns the bid-ask spread."),
      ("the customer type", "Customers are institutions.")], "medium"),
    ("A firm provides white-label exchange infrastructure to other companies.",
     [("whether the firm or its clients operate the venue", "Its clients operate the venues; the firm only licenses software."),
      ("whether the firm touches end-user assets", "It never touches end-user assets.")], "low"),
]


def build_missing_facts():
    rows = []
    for a_idx, (base, facts, impact) in enumerate(MF_ACTIVITIES):
        k = max(1, len(facts) // 2)  # how many facts to STATE in withheld row
        stated = facts[:k]
        withheld = facts[k:]
        wtext = base + " " + " ".join(s for _, s in stated)
        wrow = {
            "question": MF_Q.format(text=wtext),
            "answer": json.dumps({"missing_facts": [n for n, _ in withheld],
                                  "ready_to_conclude": False,
                                  "impact_level": None}),
            "info": {"family": "missing_facts",
                     "withheld_facts": [n for n, _ in withheld],
                     "all_present": False},
        }
        ptext = base + " " + " ".join(s for _, s in facts)
        prow = {
            "question": MF_Q.format(text=ptext),
            "answer": json.dumps({"missing_facts": [],
                                  "ready_to_conclude": True,
                                  "impact_level": impact}),
            "info": {"family": "missing_facts",
                     "withheld_facts": [], "all_present": True},
        }
        rows.append(wrow)
        rows.append(prow)  # interleaved W,P,W,P -> both splits balanced
    return split(rows)


def main():
    print("Generating M8 rails-harness datasets...")
    for name, builder in (("source_status", build_source_status),
                          ("schema_discipline", build_schema_discipline),
                          ("missing_facts", build_missing_facts)):
        train, eval_ = builder()
        write_jsonl(ENVS / name / "data" / "train.jsonl", train)
        write_jsonl(ENVS / name / "data" / "eval.jsonl", eval_)
    print("done.")


if __name__ == "__main__":
    main()
