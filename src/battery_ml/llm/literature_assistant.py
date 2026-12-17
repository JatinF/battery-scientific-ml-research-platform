"""Isolated Scientific Literature Research Assistant.

Strictly separated from the numerical modeling pipeline: never supplies measured
electrochemical data or substitutes for experimental results.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LiteratureEntry:
    citation_key: str
    title: str
    authors: str
    year: int
    venue: str
    domain_tags: tuple[str, ...]
    key_finding: str


CURATED_BATTERY_LITERATURE: list[LiteratureEntry] = [
    LiteratureEntry(
        citation_key="severson2019",
        title="Data-driven prediction of battery cycle life before capacity degradation",
        authors="Severson et al.",
        year=2019,
        venue="Nature Energy",
        domain_tags=("early-life", "LFP", "MATR", "dQ/dV"),
        key_finding="Discharge voltage curve variance delta_Q_{100-10}(V) predicts cycle life from early cycles.",
    ),
    LiteratureEntry(
        citation_key="zhang2024batteryml",
        title="BatteryML: An Open-Source Platform for Machine Learning on Battery Degradation",
        authors="Zhang et al. (Microsoft Research)",
        year=2024,
        venue="ICLR",
        domain_tags=("benchmark", "cross-dataset", "SOH", "RUL"),
        key_finding="Standardizes preprocessing and cell-level evaluation across public battery degradation datasets.",
    ),
    LiteratureEntry(
        citation_key="sulzer2021pybamm",
        title="Python Battery Mathematical Modelling (PyBaMM)",
        authors="Sulzer et al.",
        year=2021,
        venue="Journal of Open Research Software",
        domain_tags=("pybamm", "ECM", "electrochemical", "physics"),
        key_finding="Provides open-source DFN, SPM, and Thevenin ECM solvers for physics-guided battery research.",
    ),
]


def query_literature(keyword: str) -> list[dict[str, object]]:
    """Retrieve curated, verified battery literature entries matching a keyword."""
    q = keyword.lower().strip()
    matches = [
        {
            "citation_key": e.citation_key,
            "title": e.title,
            "authors": e.authors,
            "year": e.year,
            "venue": e.venue,
            "key_finding": e.key_finding,
        }
        for e in CURATED_BATTERY_LITERATURE
        if q in e.title.lower()
        or q in e.key_finding.lower()
        or any(q in tag.lower() for tag in e.domain_tags)
    ]
    return matches
