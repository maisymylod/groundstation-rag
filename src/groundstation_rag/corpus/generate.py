"""Deterministic synthetic generator for the Heliosnet standards corpus.

Why synthetic: a retrieval system is only honestly "large-corpus" if the corpus
is genuinely large, and a retrieval eval is only honest if the gold citations are
known ground truth. Hand-writing a few thousand spec sections is neither
reproducible nor verifiable. So this module deterministically synthesises a
catalogue of Heliosnet engineering standards, interface-control documents, and
procedures (seeded from `config.SEED`), each a multi-section Markdown file in the
same `doc#section` shape `groundstation` already uses for its ops playbooks. The
four seed playbooks copied from `groundstation` are kept verbatim and indexed
alongside the synthetic set.

Each document is *about a specific named component* (for example "primary bus
regulator", "redundant star tracker"), drawn from a per-subsystem vocabulary and
paired with a unique document id. That component name is the document's
distinctive topic: it appears in every section and in the held-out question, so a
question has exactly one correct source and retrieval has a real, unambiguous
lexical signal (this is how real standards are queried, by the component they
govern, not by subsystem alone). The per-section fact (a numeric limit, an
identifier, a step group) is embedded by the same code that emits the QA gold, so
the gold answer is exactly what the text says, not guessed afterwards.

Outputs (regenerate with `make corpus`):
- `corpus/std-*.md`, `corpus/icd-*.md`, `corpus/proc-*.md` : synthetic docs.
- `evalset/qa.jsonl` : held-out questions with gold doc + gold citation.

Determinism: a single `numpy` default_rng seeded with `config.SEED` drives every
choice; the held-out split uses `config.SPLIT_SEED`. A clean clone reproduces the
same corpus bytes and the same questions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import config

# Subsystem domains with a per-subsystem vocabulary of governed components. Names
# are neutral Heliosnet engineering terms; no real brands, vehicles, or orgs.
SUBSYSTEMS = {
    "power": (
        "Power and Energy Storage",
        ["primary bus regulator", "lithium battery pack", "solar array string",
         "load shedding controller", "power distribution unit", "shunt regulator"],
        "bus voltage",
    ),
    "thermal": (
        "Thermal Control",
        ["radiator panel", "battery heater loop", "payload cold plate",
         "louvre actuator", "heat pipe assembly", "thermistor array"],
        "battery temperature",
    ),
    "adcs": (
        "Attitude Determination and Control",
        ["reaction wheel", "star tracker", "magnetorquer rod",
         "fine sun sensor", "gyro module", "control torque loop"],
        "attitude error",
    ),
    "comms": (
        "Communications and Downlink",
        ["downlink transponder", "high gain antenna", "uplink receiver",
         "modulator chain", "ranging beacon", "diplexer filter"],
        "signal-to-noise ratio",
    ),
    "propulsion": (
        "Propulsion and Station-Keeping",
        ["thruster valve", "propellant tank", "pressure regulator",
         "feed line heater", "catalyst bed", "station-keeping controller"],
        "propellant pressure",
    ),
    "avionics": (
        "Flight Avionics and Data Handling",
        ["flight processor", "solid-state recorder", "command decoder",
         "bus interface card", "watchdog timer", "telemetry framer"],
        "bus current",
    ),
    "payload": (
        "Imaging Payload",
        ["focal plane array", "shutter mechanism", "calibration lamp",
         "optical bench", "readout electronics", "filter wheel"],
        "payload temperature",
    ),
    "ground": (
        "Ground Segment and Operations",
        ["pass scheduler", "tracking antenna", "command queue",
         "telemetry archive", "ranging station", "operator console"],
        "downlink throughput",
    ),
}
SUB_IDS = list(SUBSYSTEMS.keys())

# Document families: filename prefix + heading template
# (section_title, body_template, question_template_or_None, fact_kind).
DOC_FAMILIES = {
    "std": {
        "title": "Standard",
        "sections": [
            ("Scope", "This standard governs the {topic} for the {subsystem} subsystem of the Heliosnet bus, revision {fact}.", None, "small_int"),
            ("Normative limits", "The {topic} {channel} shall not exceed {fact} under any nominal operating mode.",
             "What is the normative limit on {channel} for the {topic}?", "limit"),
            ("Verification", "Compliance of the {topic} is verified by acceptance test {fact} before integration.",
             "Which acceptance test verifies compliance for the {topic}?", "test_code"),
            ("Margins", "A design margin of {fact} is held on the {topic} against its qualification limit.",
             "What design margin is held on the {topic} against its qualification limit?", "percent"),
            ("Nonconformance", "Any {topic} excursion is logged as nonconformance class {fact} and dispositioned by the review board.", None, "class"),
        ],
    },
    "icd": {
        "title": "Interface Control Document",
        "sections": [
            ("Interface scope", "This document controls the interface between the {topic} and bus segment {fact}.", None, "addr"),
            ("Electrical interface", "The {topic} interface operates at {fact} on the primary harness with redundant return.",
             "What is the electrical interface operating point for the {topic}?", "voltage"),
            ("Data interface", "The {topic} publishes telemetry on bus address {fact} at the standard mission cadence.",
             "On which bus address does the {topic} publish telemetry?", "addr"),
            ("Mechanical interface", "The {topic} mounting pattern conforms to keepout envelope {fact} with no protrusions.", None, "addr"),
            ("Timing", "Command acknowledgement from the {topic} is required within {fact} of receipt.",
             "Within what time must command acknowledgement arrive from the {topic}?", "ms"),
        ],
    },
    "proc": {
        "title": "Procedure",
        "sections": [
            ("Purpose", "This procedure restores nominal {topic} operation after fault code {fact}.",
             "Which fault code does the {topic} recovery procedure address?", "fault_code"),
            ("Preconditions", "Confirm the vehicle is in mode {fact} before starting the {topic} procedure.", None, "small_int"),
            ("Steps", "Execute step group {fact} on the {topic}, observing the channel after each command and holding for one pass.",
             "Which step group is executed in the {topic} recovery procedure?", "small_int"),
            ("Abort criteria", "Abort and escalate if the {topic} {channel} crosses the {fact} abort threshold during execution.",
             "What abort threshold applies during the {topic} recovery procedure?", "limit"),
            ("Post-conditions", "Verify the {topic} reports healthy for {fact} consecutive passes before closing the procedure.", None, "small_int"),
        ],
    },
}

UNITS = {
    "voltage": ("V", (24, 34)),
    "temperature": ("C", (25, 60)),
    "current": ("A", (2, 18)),
    "error": ("deg", (0.2, 2.5)),
    "ratio": ("dB", (6, 22)),
    "throughput": ("Mbps", (40, 320)),
    "pressure": ("bar", (4, 30)),
}


def _unit_for(channel: str) -> tuple[str, tuple[float, float]]:
    for key, val in UNITS.items():
        if key in channel:
            return val
    return ("units", (1, 100))


def _make_fact(rng: np.random.Generator, kind: str, channel: str) -> str:
    if kind == "limit":
        unit, (lo, hi) = _unit_for(channel)
        return f"{round(float(rng.uniform(lo, hi)), 1)} {unit}"
    if kind == "voltage":
        return f"{round(float(rng.uniform(24, 34)), 1)} V"
    if kind == "test_code":
        return f"AT-{int(rng.integers(100, 999))}"
    if kind == "percent":
        return f"{int(rng.integers(5, 30))} percent"
    if kind == "class":
        return chr(ord("A") + int(rng.integers(0, 4)))
    if kind == "addr":
        return f"0x{int(rng.integers(16, 255)):02X}"
    if kind == "ms":
        return f"{int(rng.integers(50, 500))} ms"
    if kind == "fault_code":
        return f"FC-{int(rng.integers(1000, 9999))}"
    if kind == "small_int":
        return str(int(rng.integers(1, 9)))
    return str(int(rng.integers(1, 99)))


def generate(corpus_dir: Path | None = None, evalset_path: Path | None = None) -> dict:
    corpus_dir = corpus_dir or config.CORPUS_DIR
    evalset_path = evalset_path or config.EVALSET_PATH
    corpus_dir.mkdir(parents=True, exist_ok=True)
    evalset_path.parent.mkdir(parents=True, exist_ok=True)

    # Clear previously generated synthetic docs (keep the seed playbooks).
    for prefix in ("std-", "icd-", "proc-"):
        for old in corpus_dir.glob(f"{prefix}*.md"):
            old.unlink()

    rng = np.random.default_rng(config.SEED)
    family_keys = list(DOC_FAMILIES.keys())

    qa_pool: list[dict] = []
    n_docs = 0
    n_sections = 0
    # Track component+family combos so each document's topic is distinctive
    # enough to be the unambiguous answer to its question.
    used_topics: set[str] = set()

    for idx in range(config.N_SYNTHETIC_DOCS):
        family = family_keys[idx % len(family_keys)]
        sub_id = SUB_IDS[int(rng.integers(0, len(SUB_IDS)))]
        sub_name, components, channel = SUBSYSTEMS[sub_id]

        # Pick a component and qualify it with the doc index so the topic phrase
        # is unique across the whole corpus.
        component = components[int(rng.integers(0, len(components)))]
        topic = f"{component} unit {idx:04d}"
        used_topics.add(topic)

        spec = DOC_FAMILIES[family]
        doc_stem = f"{family}-{sub_id}-{idx:04d}"
        title = f"{spec['title']}: {topic} ({doc_stem})"

        lines = [f"# {title}", ""]
        for section_title, body_tmpl, q_tmpl, fact_kind in spec["sections"]:
            fact = _make_fact(rng, fact_kind, channel)
            body = body_tmpl.format(topic=topic, subsystem=sub_name, channel=channel, fact=fact)
            body += (
                f" The {topic} is part of the {sub_name} subsystem and follows the"
                f" Heliosnet ground operations manual and the matching anomaly"
                f" playbook for {channel}."
            )
            lines += [f"## {section_title}", "", body, ""]
            n_sections += 1

            if q_tmpl is not None:
                qa_pool.append(
                    {
                        "question": q_tmpl.format(topic=topic, channel=channel),
                        "gold_doc": doc_stem,
                        "gold_section": section_title,
                        "gold_citation": f"{doc_stem}#{section_title}",
                        "answer": fact,
                    }
                )

        (corpus_dir / f"{doc_stem}.md").write_text("\n".join(lines))
        n_docs += 1

    # Held-out QA split: a deterministic sample of the QA pool. Held out means
    # these questions are never used to build the index (the index is built only
    # from corpus text); they are the evaluation ground truth.
    split_rng = np.random.default_rng(config.SPLIT_SEED)
    order = split_rng.permutation(len(qa_pool))
    held = max(60, int(len(qa_pool) * 0.08))
    selected = [qa_pool[i] for i in sorted(order[:held].tolist())]

    with open(evalset_path, "w", encoding="utf-8") as fh:
        for row in selected:
            fh.write(json.dumps(row) + "\n")

    return {
        "synthetic_docs": n_docs,
        "synthetic_sections": n_sections,
        "qa_pool": len(qa_pool),
        "held_out_qa": len(selected),
    }


def main() -> None:
    summary = generate()
    from .loader import load_chunks

    chunks = load_chunks()
    docs = {c.doc for c in chunks}
    print(
        f"corpus: {len(docs)} docs ({summary['synthetic_docs']} synthetic + "
        f"{len(docs) - summary['synthetic_docs']} seed), {len(chunks)} chunks; "
        f"held-out QA: {summary['held_out_qa']}"
    )


if __name__ == "__main__":
    main()
