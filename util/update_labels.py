# update old label files with new ones from Roboflow
# assumes both old and new labels are in the same directory
# usage: replace_old_labels_with_new(label_dir, dry_run=True)
# if dry_run=False, it will actually do the replacement
# returns how many files were (or would be) replaced
# example usage at bottom
import re
import shutil
from pathlib import Path

def new_to_old_label_name(name: str) -> str:
    """
    Turn a 'new' label filename into its 'old' counterpart by:
      1) Removing the trailing '_<imgext>.rf.<hash>' before '.txt'
      2) (Optional) Converting '_MP4' (etc) to '.MP4' when it appears before '__'
    """
    # 1) drop Roboflow suffix like: _jpg.rf.<hash>  (also handles jpeg/png)
    name2 = re.sub(r'_(jpg|jpeg|png)\.rf\.[^.]+(?=\.txt$)', '', name, flags=re.IGNORECASE)

    # 2) if present, convert things like '_MP4__' to '.MP4__'
    name2 = re.sub(r'_(MP4|MOV|AVI|M4V)(?=__)', r'.\1', name2, flags=re.IGNORECASE)

    return name2

def replace_old_labels_with_new(label_dir: str | Path, dry_run: bool = True) -> int:
    """
    In label_dir, for each '*.txt' that contains '.rf.' in its name,
    compute the old-style name and overwrite it if it exists.
    Returns how many files would be (or were) replaced.
    """
    label_dir = Path(label_dir)
    replaced = 0

    for new_path in label_dir.glob("*.txt"):
        if ".rf." not in new_path.name:
            continue  # only treat files clearly marked as 'new'
        old_name = new_to_old_label_name(new_path.name)
        old_path = label_dir / old_name
        if old_path.exists():
            if not dry_run:
                shutil.copy2(new_path, old_path)
            replaced += 1
        # If you'd like to see misses:
        # else:
        #     print(f"[WARN] Old label not found for: {new_path.name} -> {old_name}")

    return replaced

# ---- Example usage ----
# label_dir = "/path/to/labels"
# print("Dry run:", replace_old_labels_with_new(label_dir, dry_run=True), "matches")
# print("Replacing...")
# print("Replaced:", replace_old_labels_with_new(label_dir, dry_run=False), "files")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Replace old label files with new ones in a directory.")
    parser.add_argument("label_dir", type=str, help="Directory containing label .txt files")
    parser.add_argument("--dry-run", action="store_true", help="If set, only report how many files would be replaced without doing it")

    args = parser.parse_args()
    count = replace_old_labels_with_new(args.label_dir, dry_run=args.dry_run)
    if args.dry_run:
        print(f"[DRY RUN] {count} files would be replaced.")
    else:
        print(f"{count} files replaced.")