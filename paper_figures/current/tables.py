"""Regenerate the six quantitative LaTeX result tables and a seed summary."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, pstdev

HERE = Path(__file__).resolve().parent
DETECTORS = json.loads((HERE / "detectors.json").read_text(encoding="utf8"))
CONTROLS = json.loads((HERE / "controls.json").read_text(encoding="utf8"))
CARDIAC = CONTROLS["heart4cc_frcnn"]
SETTINGS = ["heart4cc_frcnn", "heart4cc_retinanet", "abdomen", "spine"]
BN = "heart4cc_bn_models"
CITATIONS = {
    "IoU-Filter": "ruan2024ioufilter",
    "AMROD": "cao2026amrod",
    "WHW": "yoo2024whw",
    "CD-Buffer": "song2026cdbuffer",
    "SGP": "wang2025sgp",
    "O-SFDA": "shi2024osfda",
    "VLOD-TTA objective": "belal2026vlod",
    "BufferTTA": "kim2025buffer",
    "T3A": "pu2026t3a",
    "WBF": "solovyev2021wbf",
    "CoTTA-det": "wang2022cotta",
    "Tent": "wang2021tent",
    "DomainAdaptor": "zhang2023domainadaptor",
    "VPTTA": "chen2024vptta",
    "GraTa": "chen2025grata",
}
TAC = r"\rowcolor{oursbg}\textbf{TAC}"
LABELS = {
    "TAC": r"\rowcolor{oursbg}\textbf{TAC (ours)}",
    "T3A": r"T$^3$A",
    "O-SFDA": "O-SFDA data acq.",
    "In-domain": r"\textit{In-domain reference}",
}
SINGLE = [
    "IoU-Filter",
    "AMROD",
    "WHW",
    "CD-Buffer",
    "SGP",
    "O-SFDA",
    "VLOD-TTA objective",
    "BufferTTA",
]
MULTI = ["T3A", "WBF", "WBF + re-scoring", "CoTTA-det", "TAC"]
BN_METHODS = ["Tent", "DomainAdaptor", "VPTTA", "GraTa"]


def metrics(r):
    values = r["AP_by_seed"]
    assert len(values) == 3 and all(math.isfinite(x) and 0 <= x <= 100 for x in values)
    assert 0 <= r["AP50"] <= 100
    if "AP_by_direction" in r:
        assert len(r["AP_by_direction"]) == 6
        assert math.isclose(mean(r["AP_by_direction"]), mean(values), abs_tol=1e-8)
    return [
        f"{mean(values):.2f}" + r"\sd{" + f"{pstdev(values):.2f}" + "}",
        f"{r['AP50']:.2f}",
    ]


def line(values):
    return " & ".join(values) + r" \\"


def band(n, title):
    return (
        r"\multicolumn{"
        + str(n)
        + r"}{l}{\cellcolor{sectionbg}\textit{"
        + title
        + r"}} \\"
    )


def ranked(rows, start):
    """Highlight all best displayed values. Columns before start are descriptive."""

    def value(x):
        return float(x.split("\\")[0]) if x != "--" else -1

    best = [max(value(x) for x in col) for col in list(zip(*rows))[start:]]
    for r in rows:
        yield line(
            r[:start]
            + [
                r"\textbf{" + v + "}" if v != "--" and value(v) == top else v
                for v, top in zip(r[start:], best)
            ]
        )


def comparison(sets):
    by_direction = len(sets) == 1

    def record(key, settings):
        label = LABELS.get(key, key)
        if key in CITATIONS:
            label += r"~\cite{" + CITATIONS[key] + "}"
        if key == "Source" and settings == [BN]:
            label = "Source (BN)"
        updates = key in SINGLE + BN_METHODS + ["CoTTA-det"]
        cost = "1"
        if key in MULTI:
            cost = "7" if key == "TAC" else "18"
        if key == "T3A":
            counts = [DETECTORS[s][key]["passes"] for s in settings]
            cost = "--".join(
                dict.fromkeys(
                    [
                        f"{min(counts):.1f}",
                        f"{max(counts):g}"
                        if float(max(counts)).is_integer()
                        else f"{max(counts):.1f}",
                    ]
                )
            )
        cells = [label, cost, r"\cmark" if updates else r"\xmark"]
        for setting in settings:
            r = DETECTORS[setting].get(key)
            if r is None:
                assert setting == "heart4cc_retinanet" and key in SINGLE[1:]
                cells.extend(["--", "--"])
                continue
            if by_direction:
                cells.extend(f"{v:.2f}" for v in r["AP_by_direction"])
            cells.extend(metrics(r))
        return cells

    width = 11 if by_direction else 9
    scores = list(ranked([record(key, sets) for key in SINGLE + MULTI], 3))
    yield line(record("Source", sets))
    yield band(width, "Single-view adaptation")
    yield from scores[: len(SINGLE)]
    yield band(width, "Multi-view inference")
    yield from scores[len(SINGLE) :]
    yield r"\midrule"
    yield line(record("In-domain", sets))
    if by_direction:
        yield band(width, "Separate models with trainable BatchNorm")
        yield line(record("Source", [BN]))
        yield from ranked([record(key, [BN]) for key in BN_METHODS], 3)


def composition():
    rows = []
    for name, pair in CONTROLS["composition"].items():
        original, rescaled = pair
        rows.append([name] + metrics(original) + metrics(rescaled))
    yield from ranked(rows, 1)


def ablation():
    def row(k, name, n):
        scores = []
        for setting in SETTINGS:
            if setting == SETTINGS[1] and k in ["No re-scoring", "No calibration"]:
                scores.append("--")
            else:
                scores.append(metrics(DETECTORS[setting][k])[0])
        return [name, n] + scores

    yield band(6, "(a) View acquisition")
    yield from ranked(
        [
            row("TAC-Lite", "TAC-Lite", "3"),
            row("TAC-Refine", "TAC-Refine", "3 or 5"),
            row("Fixed spacing", "Fixed spacing", "7"),
            row("TAC", TAC, "7"),
        ],
        2,
    )
    yield band(6, "(b) Components of TAC-Lite")
    block = [
        row("No re-scoring", "w/o layout re-scoring", "3"),
        row("No calibration", "w/o calibration of $L$", "3"),
        row("TAC-Lite", "TAC-Lite", "3"),
    ]
    for r in block:
        r[3] = "--"
    yield from ranked(block, 2)


def fusion():
    groups = [
        (
            "(a) Fusion on the same three inputs",
            [
                ("tac_flast", "Canonical view only"),
                ("heat", "Heat-map fusion"),
                ("nms", "Class-wise NMS"),
                ("tac", "WBF (TAC-Lite)"),
            ],
        ),
        (
            "(b) Three detector passes",
            [
                ("ss_conf3", "Highest confidence"),
                ("ss_fix3_wbf", "Grid, WBF"),
                ("ss_fix3_wbf_ar", "Grid, WBF + re-scoring"),
                ("tac", "TAC-Lite"),
            ],
        ),
        (
            "(c) Seven detector passes",
            [
                ("ss_conf7", "Highest confidence"),
                ("ss_fix7_wbf", "Grid, WBF"),
                ("ss_fix7_wbf_ar", "Grid, WBF + re-scoring"),
                ("tac_v7", "Fixed spacing"),
                ("u7_k17", TAC),
            ],
        ),
        (
            "(d) Varying the number of passes",
            [
                ("no_flip", "No flip"),
                ("ua_t12", r"Gate $\tau_s=0.12$"),
                ("ss_fix3f_wbf_ar", "Grid with flips"),
                ("ua_t08", r"Gate $\tau_s=0.08$"),
                ("tac_v11", "Fixed spacing"),
            ],
        ),
    ]
    for title, group in groups:
        yield band(4, title)
        rows = []
        for key, method in group:
            r = CARDIAC[key]
            cost = f"{r['passes']:.2f}" if key.startswith("ua_") else f"{r['passes']:g}"
            rows.append([method, cost] + metrics(r))
        yield from ranked(rows, 2)


def cost():
    for key, label in [
        ("ss_fix3_wbf_ar", "Fixed grid"),
        ("tac", "TAC-Lite"),
        ("tac_rounds2", "TAC-Refine"),
        ("ss_fix7_wbf_ar", "Fixed grid"),
        ("tac_v7", "Fixed spacing"),
        ("u7_k17", TAC),
        ("tac_v11", "Fixed spacing"),
        ("heatmap18", r"T$^3$A"),
        ("ss_all_flip_wbf_ar", "WBF + re-scoring"),
    ]:
        r = CARDIAC[key]
        passes = (
            f"{r['passes']:.1f}"
            if key in ["tac_rounds2", "heatmap18"]
            else f"{r['passes']:g}"
        )
        if key == "u7_k17":
            assert "seconds_per_frame" not in r and "peak_GiB" not in r
            timing = ["--", "--"]
        else:
            timing = [f"{r['seconds_per_frame']:.2f}", f"{r['peak_GiB']:.1f}"]
        yield line([label, passes, f"{mean(r['AP_by_seed']):.2f}"] + timing)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "main_heart": comparison(SETTINGS[:1]),
        "other": comparison(SETTINGS[1:]),
        "compose": composition(),
        "ablation": ablation(),
        "fusion": fusion(),
        "cost": cost(),
    }
    for name, rows in tables.items():
        (out / ("tab_" + name + ".tex")).write_text(
            "\n".join(rows) + "\n", encoding="utf8"
        )
    with (out / "summary.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "setting",
                "method",
                "AP_42",
                "AP_43",
                "AP_44",
                "AP",
                "population_sd",
                "AP50",
            ]
        )
        for s, rows in DETECTORS.items():
            for name, r in rows.items():
                v = r["AP_by_seed"]
                writer.writerow([s, name, *v, mean(v), pstdev(v), r["AP50"]])
    for s in SETTINGS:
        r = DETECTORS[s]["TAC"]
        assert len(r["AP_by_seed"]) == 3
        print(s, "TAC", *metrics(r))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "generated")
    main(parser.parse_args().out)
