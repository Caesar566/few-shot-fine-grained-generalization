"""Find exact and perceptual duplicate candidates against a local image set."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def images(path: Path):
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)


def fingerprints(path: Path):
    with path.open("rb") as stream:
        exact = hashlib.file_digest(stream, "sha256").hexdigest()
    with Image.open(path) as source:
        gray = source.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        values = gray.tobytes()
    bits = sum((values[y * 9 + x] > values[y * 9 + x + 1]) << (y * 8 + x)
               for y in range(8) for x in range(8))
    return exact, bits


def build_tree(rows):
    root = None
    for row in rows:
        node = {"hash": row[2], "rows": [row], "children": {}}
        if root is None:
            root = node
            continue
        cursor = root
        while True:
            distance = (row[2] ^ cursor["hash"]).bit_count()
            if distance == 0:
                cursor["rows"].append(row)
                break
            child = cursor["children"].get(distance)
            if child is None:
                cursor["children"][distance] = node
                break
            cursor = child
    return root


def nearby(root, visual, radius):
    stack = [root]
    while stack:
        node = stack.pop()
        distance = (visual ^ node["hash"]).bit_count()
        if distance <= radius:
            yield from ((row, distance) for row in node["rows"])
        stack.extend(child for edge, child in node["children"].items()
                     if distance - radius <= edge <= distance + radius)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path,
                        help="Locally obtained pretraining images or one image file")
    parser.add_argument("--cub", type=Path, default=ROOT / "data/raw/CUB_200_2011/images")
    parser.add_argument("--max-distance", type=int, default=4,
                        help="64-bit difference-hash Hamming distance for manual-review candidates")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/records/pretraining_overlap_candidates.json")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Output must remain inside the project")
    if not 0 <= args.max_distance <= 64:
        raise ValueError("max-distance must be between 0 and 64")
    reference = images(args.reference.resolve())
    cub = images(args.cub.resolve())
    if not reference or not cub:
        raise ValueError("Both image sets must contain readable images")
    cub_rows = [(path, *fingerprints(path)) for path in cub]
    tree = build_tree(cub_rows)
    exact_index = {}
    for path, digest, _ in cub_rows:
        exact_index.setdefault(digest, []).append(path)
    matches = []
    for source in reference:
        digest, visual = fingerprints(source)
        for target in exact_index.get(digest, []):
            matches.append({"reference": str(source), "cub": str(target),
                            "kind": "exact_sha256", "dhash_distance": 0})
        for (target, target_digest, _), distance in nearby(tree, visual, args.max_distance):
            if target_digest == digest:
                continue
            matches.append({"reference": str(source), "cub": str(target),
                            "kind": "visual_candidate", "dhash_distance": distance})
    result = {
        "reference_count": len(reference), "cub_count": len(cub),
        "max_dhash_distance": args.max_distance,
        "exact_count": sum(row["kind"] == "exact_sha256" for row in matches),
        "visual_candidate_count": sum(row["kind"] == "visual_candidate" for row in matches),
        "limitations": "dHash candidates require visual review; no match does not prove absence of source overlap",
        "matches": matches,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("reference_count", "cub_count", "exact_count",
                                                     "visual_candidate_count")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
