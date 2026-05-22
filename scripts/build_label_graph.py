#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.losses.graph_utils import confusion_to_adjacency, prepare_label_graph
from src.utils.constants import ISIC2019_CLASS_NAMES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a stable ISIC 2019 label graph from one or more validation confusion matrices."
    )
    parser.add_argument("--confusion-csvs", nargs="+", required=True)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/graphs/isic2019_resnet50_ce_seeds42_2024_3407",
    )
    parser.add_argument("--class-names", nargs="+", default=list(ISIC2019_CLASS_NAMES))
    parser.add_argument("--graph-topk", type=int, default=2)
    parser.add_argument("--graph-identity-weight", type=float, default=0.7)
    parser.add_argument("--graph-power", type=float, default=1.5)
    parser.add_argument("--graph-direction-mix", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    class_names = list(args.class_names)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    confusion_frames = [read_confusion_csv(Path(path), class_names) for path in args.confusion_csvs]
    average_confusion = confusion_frames[0].copy()
    for frame in confusion_frames[1:]:
        average_confusion = average_confusion + frame
    average_confusion = average_confusion / len(confusion_frames)
    raw_adjacency = pd.DataFrame(
        confusion_to_adjacency(
            average_confusion.to_numpy(dtype=float),
            direction_mix=args.graph_direction_mix,
        ),
        index=class_names,
        columns=class_names,
    )
    label_graph = pd.DataFrame(
        prepare_label_graph(
            raw_adjacency.to_numpy(dtype=float),
            {
                "graph_topk": args.graph_topk,
                "graph_identity_weight": args.graph_identity_weight,
                "graph_power": args.graph_power,
            },
        ),
        index=class_names,
        columns=class_names,
    )

    average_confusion_path = output_dir / "average_confusion.csv"
    raw_adjacency_path = output_dir / "raw_adjacency.csv"
    label_graph_path = output_dir / "label_graph.csv"
    edges_path = output_dir / "label_graph_edges.csv"
    manifest_path = output_dir / "manifest.json"

    average_confusion.to_csv(average_confusion_path)
    raw_adjacency.to_csv(raw_adjacency_path)
    label_graph.to_csv(label_graph_path)
    build_edge_frame(label_graph).to_csv(edges_path, index=False)
    manifest_path.write_text(
        json.dumps(
            {
                "confusion_csvs": args.confusion_csvs,
                "average_confusion_csv": str(average_confusion_path),
                "raw_adjacency_csv": str(raw_adjacency_path),
                "label_graph_csv": str(label_graph_path),
                "label_graph_edges_csv": str(edges_path),
                "class_names": class_names,
                "graph_topk": args.graph_topk,
                "graph_identity_weight": args.graph_identity_weight,
                "graph_power": args.graph_power,
                "graph_direction_mix": args.graph_direction_mix,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Saved average confusion to {average_confusion_path}")
    print(f"Saved processed label graph to {label_graph_path}")
    print(f"Saved graph edges to {edges_path}")


def read_confusion_csv(path: Path, class_names: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Confusion matrix not found: {path}")
    frame = pd.read_csv(path, index_col=0)
    missing_rows = sorted(set(class_names) - set(frame.index))
    missing_columns = sorted(set(class_names) - set(frame.columns))
    if missing_rows or missing_columns:
        raise ValueError(
            f"{path} does not contain the requested class names. "
            f"Missing rows={missing_rows}, missing columns={missing_columns}"
        )
    return frame.loc[class_names, class_names].astype(float)


def build_edge_frame(label_graph: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for source in label_graph.index:
        for target in label_graph.columns:
            if source == target:
                continue
            weight = float(label_graph.loc[source, target])
            if weight <= 0.0:
                continue
            rows.append({"source": source, "target": target, "weight": weight})
    return pd.DataFrame(rows).sort_values(["source", "weight"], ascending=[True, False])


if __name__ == "__main__":
    main()
