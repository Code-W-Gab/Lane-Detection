"""Rebuild the four Roboflow exports by recording group, then merge.

Install: python -m pip install pyyaml
Place beside floor_a, floor_b, floor_c and floor_d. Run:
    python merge_datasets_fixed.py

The allocation assumes that each floor's recording identifiers represent
independent recordings. If images were digitally edited from another floor,
supply a global provenance CSV (--provenance) and revise the split plan if
the same original appears in multiple target partitions. This program does
NOT certify whether floors are real or synthetic.
"""
import argparse
import csv
import hashlib
import math
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

FLOORS = ('floor_a', 'floor_b', 'floor_c', 'floor_d')
SPLITS = ('train', 'valid', 'test')
CLASSES = ('straight', 'left_curve', 'right_curve', 'intersection')
SCENES = CLASSES + ('no_visible_path',)
EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
# Per-scene allocation; 5 scene categories per floor.
TARGETS = {
    'floor_a': (60, 20, 20),
    'floor_b': (30, 10, 0),
    'floor_c': (30, 0, 10),
    'floor_d': (0, 0, 40),
}


def normalized(name):
    return re.sub(r'[\s-]+', '_', str(name).strip().lower())


def load_floor(root, floor):
    base = root / floor
    config = next((base / n for n in ('data.yaml', 'data.yml')
                   if (base / n).is_file()), None)
    if config is None:
        raise ValueError(f'Cannot find data.yaml in {base}')
    names = yaml.safe_load(config.read_text(encoding='utf-8-sig'))['names']
    if isinstance(names, list):
        names = dict(enumerate(names))
    names = {int(k): normalized(v) for k, v in names.items()}
    if len(names) != 4 or set(names.values()) != set(CLASSES):
        raise ValueError(f'{floor} unexpected classes: {names}')
    mapping = {i: CLASSES.index(c) for i, c in names.items()}
    groups = defaultdict(list)
    for split in SPLITS:
        folder = base / split
        if split == 'valid' and not folder.exists():
            folder = base / 'val'
        if not folder.exists():
            continue
        for p in sorted((folder / 'images').iterdir()):
            if not p.is_file() or p.suffix.lower() not in EXTS:
                continue
            # Roboflow preserves the clip identifier before _frame.
            match = re.match(r'(?i)^(.*?)[_-]frame[_-]?\d+', p.name)
            if not match:
                raise ValueError(f'Cannot infer original clip ID: {p.name}')
            group = match.group(1)
            label = folder / 'labels' / (p.stem + '.txt')
            if not label.is_file():
                raise ValueError(f'Missing label; verify null status first: {label}')
            rows, ids = [], set()
            for line in label.read_text(encoding='utf-8-sig').splitlines():
                parts = line.split()
                if not parts:
                    continue
                if len(parts) < 7 or (len(parts) - 1) % 2:
                    raise ValueError(f'Invalid polygon row: {label}')
                cid = mapping[int(parts[0])]
                coords = list(map(float, parts[1:]))
                if not all(math.isfinite(v) and 0 <= v <= 1 for v in coords):
                    raise ValueError(f'Coordinate outside [0,1]: {label}')
                parts[0] = str(cid)
                rows.append(' '.join(parts))
                ids.add(cid)
            groups[group].append({
                'floor': floor, 'group': group, 'source_split': split,
                'image': p,
                'labels': '\n'.join(rows) + ('\n' if rows else ''),
                'ids': tuple(sorted(ids)),
            })
    if not groups:
        raise ValueError(f'No images in {base}')
    print(f'{floor}: {sum(map(len, groups.values()))} images, {len(groups)} clips')
    return groups


def allocate(groups, target):
    """Exact grouped allocation maximizing retained source split membership."""
    groups = sorted(groups, key=lambda item: item[0])
    if sum(len(v) for _, v in groups) != sum(target):
        raise ValueError(f'Scene total differs from target {target}')
    # Dynamic programming over exact train and valid counts; test is implicit.
    states = {(0, 0): (0, ())}
    processed = 0
    for group, records in groups:
        n = len(records)
        previous = Counter(r['source_split'] for r in records)
        new = {}
        for (tr, va), (score, choices) in states.items():
            for j, split in enumerate(SPLITS):
                a = tr + (n if j == 0 else 0)
                b = va + (n if j == 1 else 0)
                c = processed + n - a - b
                if a > target[0] or b > target[1] or c > target[2]:
                    continue
                val = (score + previous[split], choices + (j,))
                old = new.get((a, b))
                if old is None or val[0] > old[0]:
                    new[a, b] = val
        states = new
        processed += n
    end = states.get(target[:2])
    if end is None:
        raise ValueError(f'No exact clip-preserving allocation for {target}')
    return [(group, records, SPLITS[j]) for (group, records), j
            in zip(groups, end[1])]


def provenance_map(path):
    if path is None:
        return {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        keys = {'environment', 'clip_id', 'original_recording_id'}
        if not keys.issubset(reader.fieldnames or []):
            raise ValueError(f'Provenance CSV needs {sorted(keys)}')
        result = {}
        for row in reader:
            key = (row['environment'], row['clip_id'])
            if key in result or not row['original_recording_id'].strip():
                raise ValueError(f'Invalid provenance entry {key}')
            result[key] = row['original_recording_id'].strip()
        return result


def merge(root, output, provenance=None):
    if output.exists():
        raise ValueError(f'Output exists: {output}. Rename it before rerunning.')
    originals = provenance_map(provenance)
    planned = []
    audit = []
    for floor in FLOORS:
        groups = load_floor(root, floor)
        by_scene = defaultdict(list)
        for clip, rows in groups.items():
            majority = Counter(r['ids'] for r in rows).most_common(1)[0][0]
            if majority == ():
                scene = 'no_visible_path'
            elif len(majority) == 1:
                scene = CLASSES[majority[0]]
            else:
                raise ValueError(f'Cannot infer one scene for {floor}:{clip}')
            for r in rows:
                r['scene'] = scene
                if r['ids'] != majority:
                    audit.append((floor, clip, r['image'].name,
                                  scene, ';'.join(CLASSES[i] for i in r['ids'])))
            by_scene[scene].append((clip, rows))
        for scene in SCENES:
            for clip, rows, split in allocate(by_scene[scene], TARGETS[floor]):
                for r in rows:
                    r['final_split'] = split
                    planned.append(r)

    # Check all recording groups and exact duplicate hashes before writing.
    assignments = defaultdict(set)
    hashes = {}
    seen = set()
    counts = Counter()
    nulls = Counter()
    scene_counts = Counter()
    for r in planned:
        key = (r['floor'], r['group'])
        if provenance is not None and key not in originals:
            raise ValueError(f'Missing original recording mapping: {key}')
        r['original'] = originals.get(key, ':'.join(key))
        assignments[r['original']].add(r['final_split'])
        split = r['final_split']
        digest = hashlib.sha256(r['image'].read_bytes()).hexdigest()
        if digest in hashes and hashes[digest][0] != split:
            raise ValueError(f'Exact duplicate across splits: {r["image"]} and {hashes[digest][1]}')
        hashes[digest] = (split, r['image'])
        stem = f'{r["floor"]}_{r["image"].stem}'
        outkey = (split, stem.casefold())
        if outkey in seen:
            raise ValueError(f'Filename collision: {outkey}')
        seen.add(outkey)
        r['stem'] = stem
        counts[r['floor'], split] += 1
        scene_counts[r['scene'], split] += 1
        nulls[split] += int(not r['labels'])
    overlaps = {k: v for k, v in assignments.items() if len(v) > 1}
    if overlaps:
        raise ValueError(f'Original recording leakage: {overlaps}. Revise split plan.')
    print('\nFinal allocation:')
    for floor in FLOORS:
        print(floor, *(counts[floor, s] for s in SPLITS))
    print('TOTAL', *(sum(counts[f, s] for f in FLOORS) for s in SPLITS))
    if len(planned) != 1100:
        raise ValueError(f'Expected 1100 images; got {len(planned)}')

    for split in SPLITS:
        for typ in ('images', 'labels'):
            (output / split / typ).mkdir(parents=True, exist_ok=True)
    with (output / 'merge_report.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['environment', 'clip_id', 'original_recording_id',
                    'source_split', 'final_split', 'source_filename',
                    'merged_filename', 'scene_category', 'annotation_status'])
        for r in planned:
            split = r['final_split']
            name = r['stem'] + r['image'].suffix.lower()
            shutil.copy2(r['image'], output / split / 'images' / name)
            (output / split / 'labels' / (r['stem'] + '.txt')).write_text(
                r['labels'], encoding='utf-8')
            w.writerow([r['floor'], r['group'], r['original'],
                        r['source_split'], split, r['image'].name, name,
                        r['scene'], 'polygon' if r['labels'] else 'null'])
    with (output / 'annotation_review.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['environment', 'clip_id', 'source_filename',
                    'clip_majority_scene', 'polygon_classes_in_image'])
        w.writerows(audit)
    with (output / 'split_summary.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['category', *SPLITS, 'total'])
        for scene in SCENES:
            v = [scene_counts[scene, s] for s in SPLITS]
            w.writerow([scene, *v, sum(v)])
    cfg = {'train': 'train/images', 'val': 'valid/images',
           'test': 'test/images', 'nc': 4, 'names': list(CLASSES)}
    (output / 'data.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False),
                                      encoding='utf-8')
    (output / 'README.txt').write_text(
        'Merged YOLO segmentation dataset (1100 images).\n'
        'Train 600, validation 150, test 350. Floor D is test-only.\n'
        'All original clip groups detectable from filenames are kept together.\n'
        'Class labels remapped from the source data.yaml files. No augmentation applied here.\n'
        'No Visible Path is a null/background scene, not a fifth polygon class.\n'
        'Review annotation_review.csv for any mixed-class frames; polygons were preserved.\n'
        'IMPORTANT: This split is provisional until original recording provenance '
        'across floors is confirmed. Different clip IDs do not prove independence. '
        'Do not report an independent real-world unseen-floor evaluation for '
        'digitally edited variants of other recordings.\n'
        'If using Colab, optionally set path: /content/lane-detection-dataset '
        'in data.yaml after extraction.\n', encoding='utf-8')
    print('Background images by split:', dict(nulls))
    print(f'Annotation review flags: {len(audit)} (annotations retained)')
    if provenance is None:
        print('WARNING: cross-floor original recording provenance is UNVERIFIED.')
    print('MERGE COMPLETE:', output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--provenance', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or root / 'lane-detection-dataset').resolve()
    try:
        merge(root, output, args.provenance)
    except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as error:
        print('ERROR:', error, file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
