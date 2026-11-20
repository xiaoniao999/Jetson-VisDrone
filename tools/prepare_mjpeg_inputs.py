#!/usr/bin/env python3
"""Prepare independent 720p JPEG frames; encoding is outside the live sender."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from PIL import Image

SEQUENCES = ('uav0000268_05773_v', 'uav0000086_00000_v',
             'uav0000182_00000_v', 'uav0000117_02622_v')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequences', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=144)
    args = parser.parse_args()
    if not 1 <= args.frames <= 349:
        parser.error('Use a finite prefix of 1..349 source frames')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    manifest = dict(source_fps=24, source_rate_provenance='user_confirmed_original_JPEG_sequence_rate',
                    timebase='reconstructed fixed 24 Hz; original capture PTS unavailable',
                    format='MJPG', width=1280, height=720, jpeg_quality=90,
                    sampling='one original JPEG per output frame; no repetition or 12 Hz offline sampling',
                    source_root=str(args.sequences.resolve()), streams=[])
    for stream_id, sequence in enumerate(SEQUENCES):
        directory = args.output / f'stream{stream_id}'
        directory.mkdir()
        rows = []
        for frame_id in range(args.frames):
            source = args.sequences / sequence / f'{frame_id + 1:07d}.jpg'
            data = source.read_bytes()
            with Image.open(source) as image:
                original_size = image.size
                ratio = min(1280 / image.width, 720 / image.height)
                resized = image.convert('RGB').resize(
                    (round(image.width * ratio), round(image.height * ratio)), Image.Resampling.BILINEAR)
                canvas = Image.new('RGB', (1280, 720), (114, 114, 114))
                canvas.paste(resized, ((1280 - resized.width) // 2, (720 - resized.height) // 2))
                target = directory / f'{frame_id:06d}.jpg'
                canvas.save(target, quality=90, subsampling=2)
            rows.append(dict(frame_id=frame_id, file=target.name, source_file=str(source),
                             source_size=original_size, source_sha256=hashlib.sha256(data).hexdigest(),
                             jpeg_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                             bytes=target.stat().st_size))
        manifest['streams'].append(dict(stream_id=stream_id, sequence=sequence,
                                        directory=directory.name, frames=rows))
    manifest['offline_prepare_seconds'] = time.monotonic() - started
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(streams=4, frames_per_stream=args.frames,
                          elapsed=manifest['offline_prepare_seconds'])))


if __name__ == '__main__':
    main()
