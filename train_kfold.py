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
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        type=Path,
        required=False,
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
    parser.add_argument(
        "--dataset_dir",
        type=Path,
        default=None,
        help="Dataset directory; defaults to the directory containing metadata.csv",
    )
    parser.add_argument(
        "--pt_dir",
        type=Path,
        default=None,
        help="Optional directory of preprocessed .pt cases",
    )
    parser.add_argument(
        "--model",
        choices=("unet", "segresnet", "unetr", "vnet", "unet3d", "resunet3d"),
        default="unet3d",
        help="Model trained independently for each fold (default: unet3d)",
    )
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--val_every", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--in_channels",
        type=int,
        default=None,
        help="Number of input channels; default: auto-detect from the data",
    )
    parser.add_argument(
        "--generate_only",
        action="store_true",
        help="Only write split JSON files; do not start model training",
    )
    parser.add_argument(
        "--resume", "--export_val_only", dest="export_val_only",
        action="store_true",
        help="Load existing fold JSONs and best.pt checkpoints and export val masks only",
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


def train_folds(args: argparse.Namespace, fold_data: list[dict[str, list[str]]]) -> None:
    """Run the project's existing trainer once per generated fold."""
    train_script = Path(__file__).with_name("train.py")
    dataset_dir = (args.dataset_dir or args.metadata.parent).resolve()
    output_dir = args.output_dir.resolve()
    pt_dir = args.pt_dir.resolve() if args.pt_dir else None

    for index in range(len(fold_data)):
        width = max(2, len(str(len(fold_data) - 1)))
        split_path = output_dir / f"fold_{index:0{width}d}.json"
        task_name = f"fold_{index:0{width}d}"
        command = [
            sys.executable,
            str(train_script),
            "--dataset_dir", str(dataset_dir),
            "--split_json", str(split_path),
            "--results_dir", str(output_dir),
            "--task", task_name,
            "--model", args.model,
            "--num_epochs", str(args.num_epochs),
            "--val_every", str(args.val_every),
            "--batch_size", str(args.batch_size),
            "--num_workers", str(args.num_workers),
        ]
        if pt_dir is not None:
            command.extend(["--pt_dir", str(pt_dir)])
        if args.in_channels is not None:
            command.extend(["--in_channels", str(args.in_channels)])

        print(f"\nStarting fold {index + 1}/{len(fold_data)}: {task_name}", flush=True)
        subprocess.run(command, cwd=train_script.parent, check=True)


def export_val_masks(args: argparse.Namespace) -> None:
    """Use saved splits unchanged; each checkpoint predicts its own val cases."""
    if args.folds < 2:
        raise ValueError("--folds must be at least 2")
    dataset_dir = args.dataset_dir or (args.metadata.parent if args.metadata else None)
    if dataset_dir is None:
        raise ValueError("Validation export requires --dataset_dir or --metadata")
    dataset_dir = dataset_dir.resolve()
    output_dir = args.output_dir.resolve()
    script = Path(__file__).resolve().with_name("test.py")
    width = max(2, len(str(args.folds - 1)))
    commands = []
    for index in range(args.folds):
        task = f"fold_{index:0{width}d}"
        split_path = output_dir / f"{task}.json"
        checkpoint = output_dir / task / "weight" / "best.pt"
        for path in (split_path, checkpoint):
            if not path.is_file():
                raise FileNotFoundError(f"Missing saved fold file: {path}")
        with split_path.open(encoding="utf-8-sig") as file:
            split = json.load(file)
        if not split.get("val"):
            raise ValueError(f"Empty validation set in {split_path}")
        if set(split["val"]) & set(split.get("train", [])):
            raise ValueError(f"Train/val overlap in {split_path}")
        command = [
            sys.executable, str(script),
            "--dataset_dir", str(dataset_dir),
            "--split_json", str(split_path),
            "--checkpoint", str(checkpoint),
            "--results_dir", str(output_dir),
            "--task", task, "--model", args.model,
            "--num_workers", str(args.num_workers),
        ]
        if args.in_channels is not None:
            command.extend(["--in_channels", str(args.in_channels)])
        commands.append(command)
    for index, command in enumerate(commands):
        print(f"Exporting val masks: fold {index + 1}/{args.folds}", flush=True)
        subprocess.run(command, cwd=script.parent, check=True)


def main() -> None:
    args = parse_args()
    if args.generate_only and args.export_val_only:
        raise ValueError("--generate_only cannot be combined with --resume")
    if args.export_val_only:
        export_val_masks(args)
        return
    if args.metadata is None:
        raise ValueError("--metadata is required to generate folds")
    args.metadata = args.metadata.resolve()
    args.output_dir = args.output_dir.resolve()
    groups = read_cases(args.metadata)
    fold_data = make_folds(groups, args.folds, args.seed)
    write_folds(fold_data, args.output_dir)

    print(f"Cases: {sum(len(case_ids) for case_ids in groups.values())}")
    print("ImplantNum counts: " + ", ".join(
        f"{implant_num}={len(groups[implant_num])}" for implant_num in sorted(groups)
    ))
    print(f"Created {len(fold_data)} folds in {args.output_dir}")
    if not args.generate_only:
        train_folds(args, fold_data)


if __name__ == "__main__":
    main()
