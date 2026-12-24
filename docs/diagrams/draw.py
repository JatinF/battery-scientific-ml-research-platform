"""Architecture diagrams for this repository: python docs/diagrams/draw.py

Writes sketch-*.svg next to this file. Edit the specs here, never the SVGs.
"""

from pathlib import Path

from sketch import write_all

OUT = Path(__file__).resolve().parent

DIAGRAMS = {
    "sketch-architecture": {
        "title": "Battery scientific ML: from simulated cycles to a held-out comparison",
        "subtitle": "The recorded results use physics-simulated cells. "
        "Dashed boxes have loaders or adapters here but no recorded result.",
        "rows": [
            {
                "groups": [
                    {
                        "label": "Data used",
                        "color": "green",
                        "frac": 1.0,
                        "boxes": [
                            ("simd", "Thevenin ECM simulator", "8 cells · 320 cycles", "green")
                        ],
                    },
                    {
                        "label": "Loaders present, not measured",
                        "color": "gray",
                        "frac": 2.0,
                        "cols": 3,
                        "fill": "white",
                        "dash": "6 5",
                        "boxes": [
                            ("nasa", "NASA PCoE", None),
                            ("calce", "CALCE", None),
                            ("matr", "MATR", None),
                        ],
                    },
                ]
            },
            {
                "label": "Prepare",
                "color": "blue",
                "chain": True,
                "boxes": [
                    ("val", "Schema validation", "units · provenance", "blue"),
                    ("feat", "Causal features", "12 per cycle\nonly cycles up to t", "blue"),
                    ("split", "Cell-level holdout", "no cell in two splits", "yellow"),
                ],
            },
            {
                "label": "Models, same held-out cells",
                "color": "purple",
                "boxes": [
                    (
                        "cls",
                        "Classical",
                        "persistence · linear · ridge\nelastic net · forest",
                        "white",
                    ),
                    ("deep", "Deep", "LSTM · GRU · TCN\nTransformer", "purple"),
                    ("pinn", "PINN", "physics loss terms", "orange"),
                    ("bf", "BatteryFusion", "transformer + physics\ncross-attention", "orange"),
                ],
            },
            {
                "label": "Evaluate and serve",
                "color": "green",
                "chain": True,
                "boxes": [
                    ("met", "Metrics", "MAE · physics violations\nablations", "green"),
                    ("rep", "Artifacts", "benchmark and ablation JSON", "green"),
                    ("api", "FastAPI", "untrained demo weights\nECM simulation", "red"),
                ],
            },
        ],
        "edges": [
            ("simd", "val"),
            ("split", "cls"),
            ("split", "deep"),
            ("split", "pinn"),
            ("split", "bf"),
            ("cls", "met"),
            ("deep", "met"),
            ("pinn", "met"),
            ("bf", "met"),
        ],
        "notes": [
            "SOH equals discharge duration x C-rate in this simulated set, "
            "so linear regression solves it. Treat SOH scores as a pipeline check.",
        ],
    },
    "sketch-batteryfusion": {
        "title": "BatteryFusion: one forward pass",
        "subtitle": "src/battery_ml/models/batteryfusion.py. "
        "Attention, physics encoder, residual and uncertainty can each be switched off for ablations.",
        "rows": [
            {
                "label": "Inputs",
                "color": "gray",
                "boxes": [
                    ("x", "Cycle sequence", "[batch, T, 12]", "white"),
                    ("c", "Operating conditions", "4 values", "white"),
                    ("p", "Physics parameters", "5 ECM values", "white"),
                ],
            },
            {
                "label": "Encoders",
                "color": "blue",
                "boxes": [
                    ("te", "Temporal Transformer", "projection + cycle positions", "blue"),
                    ("ce", "Condition encoder", "linear · norm · GELU", "blue"),
                    ("pe", "Physics encoder", "linear · norm · GELU", "blue"),
                ],
            },
            {
                "label": "Fusion",
                "color": "orange",
                "chain": True,
                "boxes": [
                    (
                        "ca",
                        "Cross-attention",
                        "query: last cycle\nkeys: condition + physics",
                        "orange",
                    ),
                    ("nm", "Add + LayerNorm", None, "orange"),
                    ("res", "Physics residual", "h + MLP(h)", "orange"),
                ],
            },
            {
                "label": "Heads",
                "color": "green",
                "boxes": [
                    ("soc", "SOC", "mean + std", "green"),
                    ("soh", "SOH", "mean + std", "green"),
                    ("rul", "RUL", "mean + std", "green"),
                    ("cap", "Capacity", "mean only", "green"),
                ],
            },
        ],
        "edges": [
            ("x", "te"),
            ("c", "ce"),
            ("p", "pe"),
            ("te", "ca", "query"),
            ("ce", "ca"),
            ("pe", "ca"),
            ("res", "soc"),
            ("res", "soh"),
            ("res", "rul"),
            ("res", "cap"),
        ],
    },
}

if __name__ == "__main__":
    write_all(DIAGRAMS, OUT)
