#!/usr/bin/env python3
"""Inventory local assets without executing Toolkit code or loading best.pt."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from visdrone_contract import (CLASSES, MODEL_REVISION, WEIGHTS_SHA256, default_assets,
                               sha256, write_json)


def inspect(root):
    weights = root / 'models/yolo26x-visdrone/best.pt'
    actual = sha256(weights)
    if actual != WEIGHTS_SHA256:
        raise ValueError('best.pt does not match the pinned publisher hash')
    splits = []
    for task in ('DET', 'VID'):
        for split in ('train', 'val', 'test-dev', 'test-challenge'):
            directory = root / f'data/{task}/VisDrone2019-{task}-{split}'
            image_root = directory / ('images' if task == 'DET' else 'sequences')
            images = sum(1 for p in image_root.rglob('*.jpg')) if image_root.is_dir() else 0
            annotations = sum(1 for p in (directory / 'annotations').glob('*.txt'))
            splits.append(dict(task=task, split=split, path=str(directory.resolve()),
                               images=images, annotation_files=annotations,
                               present=images > 0, public_ground_truth=split != 'test-challenge'))
    return dict(created_utc=datetime.now(timezone.utc).isoformat(), assets=str(root.resolve()),
                model=dict(repository='dronefreak/visdrone-yolo26x', revision=MODEL_REVISION,
                           path=str(weights.resolve()), sha256=actual, class_names=list(CLASSES)),
                splits=splits, partial_archives=[p.name for p in sorted((root / 'archives').glob('*.part'))],
                note='Presence/counts are not full dataset integrity or deployment acceptance.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=default_assets())
    parser.add_argument('--output', type=Path, default=Path('outputs/asset_inventory.json'))
    args = parser.parse_args()
    report = inspect(args.assets)
    write_json(args.output, report)
    print('PASS: pinned best.pt SHA256')
    for split in report['splits']:
        print(f"{split['task']} {split['split']}: images={split['images']}, "
              f"annotations={split['annotation_files']}, present={split['present']}")
    print(f"Partial downloads: {report['partial_archives']}; inventory: {args.output.resolve()}")


if __name__ == '__main__':
    main()
