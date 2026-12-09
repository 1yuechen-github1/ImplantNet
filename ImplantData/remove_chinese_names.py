from pathlib import Path
import argparse
import re


def clean_name(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("._")
    return name or "unnamed"


def get_unique_target(path: Path) -> Path:
    new_name = clean_name(path.name)
    target = path.with_name(new_name)

    if target == path or not target.exists():
        return target

    stem = target.stem
    suffix = target.suffix
    index = 1

    while True:
        candidate = path.with_name(f"{stem}_{index}{suffix}")
        if not candidate.exists():
            return candidate
        index += 1


def rename_tree(root: Path, apply: bool):
    print(f"开始扫描目录: {root}", flush=True)

    items = []

    for i, path in enumerate(root.rglob("*"), 1):
        items.append(path)

        if i % 1000 == 0:
            print(f"已扫描 {i} 项...", flush=True)

    print(f"扫描完成，共 {len(items)} 项", flush=True)

    items.sort(key=lambda p: len(p.parts), reverse=True)

    changes = []

    for i, old_path in enumerate(items, 1):
        if not old_path.exists():
            continue

        new_path = get_unique_target(old_path)

        if new_path != old_path:
            changes.append((old_path, new_path))

        if i % 1000 == 0:
            print(f"已检查 {i}/{len(items)} 项", flush=True)

    print(f"\n发现 {len(changes)} 项需要改名：", flush=True)

    for old_path, new_path in changes:
        print(f"{old_path} -> {new_path}", flush=True)

    if not apply:
        print("\n预览完成，请确认后使用 --apply 执行。", flush=True)
        return

    for i, (old_path, new_path) in enumerate(changes, 1):
        if old_path.exists():
            old_path.rename(new_path)

        if i % 100 == 0 or i == len(changes):
            print(f"改名进度: {i}/{len(changes)}", flush=True)

    print(f"\n已完成，共改名 {len(changes)} 项。", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)

    if not root.is_dir():
        raise FileNotFoundError(f"目录不存在: {root}")

    rename_tree(root, args.apply)


if __name__ == "__main__":
    main()