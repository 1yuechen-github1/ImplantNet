"""Create reproducible, ImplantNum-stratified train/validation folds.

Example:
    python train_kfold.py --metadata path/to/metadata.csv --folds 10

The metadata file may be comma-separated CSV or tab-separated text. Each
output JSON contains the case IDs under ``train`` and ``val`` keys, matching
the split format used by this project.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="CSV or TSV containing ID and ImplantNum columns",
    )
    parser.add_argument(
        "--folds", "-k", type=int, required=True, help="Number of folds to create"
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("splits_kfold"),
        help="Directory for fold_00.json, fold_01.json, ... (default: splits_kfold)",
    )
    parser.add_argument(
        "--seed", type=int, default=21, help="Random seed for reproducible splits"
    )
    return parser.parse_args()


def read_cases(metadata_path: Path) -> dict[int, list[str]]:
    """Read and validate cases, grouped by ImplantNum."""
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file does not exist: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8-sig", newline="") as file:
        sample = file.read(4096)
        file.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
        except csv.Error:
            dialect = csv.excel_tab
        reader = csv.DictReader(file, dialect=dialect)
        if not reader.fieldnames:
            raise ValueError(f"Metadata file has no header: {metadata_path}")
        fields = {name.strip() for name in reader.fieldnames if name is not None}
        missing = {"ID", "ImplantNum"} - fields
        if missing:
            raise ValueError(
                "Metadata must contain ID and ImplantNum columns; missing: "
                + ", ".join(sorted(missing))
            )

        # Normalize header whitespace while preserving the original CSV reader.
        id_column = next(name for name in reader.fieldnames if name.strip() == "ID")
        count_column = next(
            name for name in reader.fieldnames if name.strip() == "ImplantNum"
        )
        groups: dict[int, list[str]] = {}
        seen: set[str] = set()
        for line_number, row in enumerate(reader, start=2):
            raw_id = (row.get(id_column) or "").strip()
            raw_count = (row.get(count_column) or "").strip()
            if not raw_id:
                raise ValueError(f"Missing ID on metadata line {line_number}")
            try:
                implant_num = int(raw_count)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid ImplantNum {raw_count!r} on line {line_number}"
                ) from exc

            # The dataset case names use zero-padded IDs, e.g. IMPLANT_001.
            case_id = f"IMPLANT_{raw_id.zfill(3)}"
            if case_id in seen:
                raise ValueError(f"Duplicate ID {raw_id!r} on line {line_number}")
            seen.add(case_id)
            groups.setdefault(implant_num, []).append(case_id)

    if not groups:
        raise ValueError(f"No cases found in metadata file: {metadata_path}")
    return groups


def make_folds(
    groups: dict[int, list[str]], folds: int, seed: int
) -> list[dict[str, list[str]]]:
    """Distribute each ImplantNum stratum evenly across validation folds."""
    if folds < 2:
        raise ValueError("--folds must be at least 2")
    total_cases = sum(len(case_ids) for case_ids in groups.values())
    if folds > total_cases:
        raise ValueError(f"--folds ({folds}) cannot exceed case count ({total_cases})")

    rng = random.Random(seed)
    validation_by_fold: list[list[str]] = [[] for _ in range(folds)]
    all_cases: set[str] = set()

    # Independently shuffle each stratum, then distribute its cases round-robin.
    # This makes each fold's count for a stratum differ by at most one.
    for implant_num in sorted(groups):
        case_ids = list(groups[implant_num])
        rng.shuffle(case_ids)
        offset = rng.randrange(folds)
        for index, case_id in enumerate(case_ids):
            validation_by_fold[(offset + index) % folds].append(case_id)
            all_cases.add(case_id)

    result = []
    for validation_ids in validation_by_fold:
        val_set = set(validation_ids)
        result.append(
            {
                "train": sorted(all_cases - val_set),
                "val": sorted(val_set),
            }
        )
    return result


def write_folds(fold_data: list[dict[str, list[str]]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    width = max(2, len(str(len(fold_data) - 1)))
    for index, split in enumerate(fold_data):
        output_path = output_dir / f"fold_{index:0{width}d}.json"
        with output_path.open("w", encoding="utf-8", newline="\n") as file:
            json.dump(split, file, indent=4, ensure_ascii=False)
            file.write("\n")
        print(
            f"{output_path}: train={len(split['train'])}, val={len(split['val'])}"
        )


def main() -> None:
    args = parse_args()
    groups = read_cases(args.metadata)
    fold_data = make_folds(groups, args.folds, args.seed)
    write_folds(fold_data, args.output_dir)

    print(f"Cases: {sum(len(case_ids) for case_ids in groups.values())}")
    print("ImplantNum counts: " + ", ".join(
        f"{implant_num}={len(groups[implant_num])}" for implant_num in sorted(groups)
    ))
    print(f"Created {len(fold_data)} folds in {args.output_dir}")


if __name__ == "__main__":
    main()
