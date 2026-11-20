#!/usr/bin/env python3
"""Freeze deterministic VID-derived H.264 inputs; no model or AP evaluation.

Requires PyAV and Pillow. Source JPEGs have no authoritative PTS: the caller
must explicitly supply the assumed source rate and its provenance statement.
"""
import argparse
import csv
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path

DEFAULT_SEQUENCES = (
    'uav0000268_05773_v', 'uav0000086_00000_v',
    'uav0000182_00000_v', 'uav0000117_02622_v',
)


def frame_indices(count, source_fps, target_fps):
    if count <= 0 or source_fps <= 0 or target_fps <= 0:
        raise ValueError('Frame count and rates must be positive')
    # Sample the latest source frame at/before each target timestamp.
    total = (count * target_fps / source_fps).__ceil__()
    return [int(i * source_fps / target_fps) for i in range(total)]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def prepare(args):
    import av
    from PIL import Image, __version__ as pillow_version
    source_fps, target_fps = Fraction(args.assumed_source_fps), Fraction(getattr(args, "target_fps", 15))
    if source_fps < target_fps:
        raise ValueError('This preparation requires source rate >= target rate; no duplicate input frames')
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / 'video_manifest.json').exists():
        raise FileExistsError('Inputs already frozen; reuse manifest or choose a new output directory')
    manifest = {
        'schema_version': 1, 'status': 'preparing', 'target_fps': f'{target_fps.numerator}/{target_fps.denominator}',
        'source_timebase_status': getattr(args, 'source_timebase_status', 'assumption_not_original_capture_timestamps'),
        'assumed_source_fps': str(source_fps), 'timebase_reason': args.timebase_reason,
        'selection': f'source_index=floor(output_index*assumed_source_fps/{target_fps}); zero based',
        'selection_scope': 'offline input preparation only; all frozen frames must be decoded at runtime',
        'source_root': str(args.sequences.resolve()),
        'tools': {'pyav': av.__version__, 'pillow': pillow_version,
                  'ffmpeg_libraries': av.library_versions},
        'encoder': {'name': 'libx264', 'pixel_format': 'yuv420p', 'crf': '18',
                    'preset': 'medium', 'bframes': 0, 'gop': 30, 'threads': 2,
                    'reason': 'quality-preserving test inputs; no B-frame reorder; bounded host CPU use'},
        'geometry': {'target': [1280, 720], 'resize': 'Pillow bilinear',
                     'aspect': 'fit, integer round-half-even, centered padding RGB114'},
        'streams': [],
    }
    for stream_id, sequence in enumerate(args.sequence or DEFAULT_SEQUENCES):
        source = args.sequences / sequence
        files = sorted(source.glob('*.jpg'))
        # Filenames are the provenance; gaps must not silently compress time.
        ids = [int(p.stem) for p in files]
        if not ids or ids != list(range(1, len(ids) + 1)):
            raise ValueError(f'Expected contiguous one-based JPEG sequence: {source}')
        limit = getattr(args, "source_frame_limit", 0)
        if limit:
            files = files[:limit]
        indices = frame_indices(len(files), source_fps, target_fps)
        video = dest / f'stream{stream_id}.mp4'
        partial = dest / f'stream{stream_id}.partial.mp4'
        mapping_path = dest / f'stream{stream_id}_mapping.csv'
        if video.exists() or partial.exists() or mapping_path.exists():
            raise FileExistsError(f'Refusing to overwrite prior stream outputs: {video}')
        with Image.open(files[0]) as first:
            width, height = first.size
        scale = min(1280 / width, 720 / height)
        rw, rh = round(width * scale), round(height * scale)
        left, top = (1280 - rw) // 2, (720 - rh) // 2
        rows = []
        with av.open(str(partial), 'w', format='mp4', options={'movflags': '+faststart'}) as output:
            stream = output.add_stream('libx264', rate=target_fps)
            stream.width, stream.height, stream.pix_fmt = 1280, 720, 'yuv420p'
            stream.codec_context.thread_count = 2
            stream.codec_context.gop_size = 30
            stream.codec_context.max_b_frames = 0
            stream.options = {'crf': '18', 'preset': 'medium',
                              'x264-params': 'bframes=0:keyint=30:min-keyint=30:scenecut=0'}
            for output_index, source_index in enumerate(indices):
                data = files[source_index].read_bytes()
                with Image.open(io.BytesIO(data)) as image:
                    if image.size != (width, height):
                        raise ValueError(f'Source dimensions changed: {files[source_index]}')
                    image = image.convert('RGB').resize((rw, rh), Image.Resampling.BILINEAR)
                    canvas = Image.new('RGB', (1280, 720), (114, 114, 114))
                    canvas.paste(image, (left, top))
                    frame = av.VideoFrame.from_image(canvas)
                frame.pts, frame.time_base = output_index, 1 / target_fps
                for packet in stream.encode(frame):
                    output.mux(packet)
                rows.append({'output_frame_id': output_index,
                             'output_time_seconds': str(Fraction(output_index, 1) / target_fps),
                             'source_frame_id': source_index + 1,
                             'source_file': files[source_index].name,
                             'source_assumed_time_seconds': str(Fraction(source_index, 1) / source_fps),
                             'source_sha256': hashlib.sha256(data).hexdigest()})
            for packet in stream.encode():
                output.mux(packet)
        # One actual full decode validates the artifact we just created: count,
        # dimensions and timestamps (not visual quality or model accuracy).
        decoded = 0
        with av.open(str(partial)) as check:
            stream = check.streams.video[0]
            if stream.codec_context.name != 'h264' or stream.average_rate != target_fps:
                raise ValueError('Encoded stream codec/rate mismatch')
            if stream.codec_context.has_b_frames:
                raise ValueError('Unexpected B-frames')
            for decoded, frame in enumerate(check.decode(stream), 1):
                i = decoded - 1
                if i >= len(rows) or (frame.width, frame.height) != (1280, 720):
                    raise ValueError('Decoded frame count/dimensions mismatch')
                if frame.pts is None or frame.pts * frame.time_base != Fraction(i, 1) / target_fps:
                    raise ValueError(f'Unexpected PTS at frame {i}')
                rows[i].update(encoded_pts=frame.pts, encoded_time_base=str(frame.time_base))
        if decoded != len(indices):
            raise ValueError(f'Decoded {decoded}, expected {len(indices)}')
        partial.rename(video)
        with mapping_path.open('x', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        entry = {'stream_id': stream_id, 'source_sequence': sequence,
                 'source_frames': len(files), 'source_dimensions': [width, height],
                 'resized_dimensions': [rw, rh], 'padding_left_top': [left, top],
                 'scale_x_y': [rw / width, rh / height],
                 'video': video.name, 'sha256': sha256(video), 'bytes': video.stat().st_size,
                 'frames': decoded, 'duration_seconds': str(Fraction(decoded, 1) / target_fps),
                 'time_base': rows[0]['encoded_time_base'], 'first_pts': rows[0]['encoded_pts'],
                 'last_pts': rows[-1]['encoded_pts'], 'mapping': mapping_path.name,
                 'mapping_sha256': sha256(mapping_path),
                 'validation': 'full_decode_frame_count_dimensions_exact_pts_pass'}
        manifest['streams'].append(entry)
        print(json.dumps(entry), flush=True)
    manifest['status'] = 'frozen_h264_inputs_host_decode_verified'
    manifest['preparation_script_sha256'] = sha256(Path(__file__))
    (dest / 'video_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequences', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--assumed-source-fps', required=True)
    parser.add_argument('--timebase-reason', required=True)
    parser.add_argument('--target-fps', default='15')
    parser.add_argument('--source-frame-limit', type=int, default=0)
    parser.add_argument('--source-timebase-status', default='assumption_not_original_capture_timestamps')
    parser.add_argument('--sequence', action='append')
    prepare(parser.parse_args())


if __name__ == '__main__':
    main()
