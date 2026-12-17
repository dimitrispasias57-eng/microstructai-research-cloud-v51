"""Bounded in-memory transport. No paths, sampling, inferred timing or model calls."""
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from fractions import Fraction


def folder(files):
    roots, values = set(), []
    for item in files:
        parts = item.name.replace(chr(92), '/').split('/')
        if len(parts) > 2 or any(not p or p.startswith('.') or ':' in p for p in parts):
            raise ValueError('Choose one flat folder of images without nested folders or hidden files.')
        roots.add(tuple(parts[:-1]))
        values.append((parts[-1], item.getvalue()))
    if len(roots) > 1:
        raise ValueError('Select a single recording folder.')
    return values


def extract(raw):
    import av
    kind = ('avi' if raw[:4] == b'RIFF' and raw[8:12] == b'AVI '
            else 'mov' if raw[4:8] == b'ftyp' else None)
    if not kind:
        raise ValueError('Expected a self-contained MP4, MOV or AVI file.')
    options = dict(protocol_whitelist='none', err_detect='explode')
    if kind == 'mov':
        options.update(enable_drefs='0', use_absolute_path='0')
    out, rows, times = io.BytesIO(), [], []
    with av.open(io.BytesIO(raw), format=kind, options=options) as src, zipfile.ZipFile(out, 'w') as archive:
        if len(src.streams.video) != 1:
            raise ValueError('Exactly one video stream is required.')
        stream = src.streams.video[0]
        codec = stream.codec_context
        if codec.name not in {'h264', 'mpeg4', 'mjpeg', 'rawvideo', 'png'}:
            raise ValueError('Unsupported video codec. Use H.264, MPEG-4 Part 2, MJPEG, PNG or raw video.')
        if not 2 <= stream.frames <= 200:
            raise ValueError('The container must declare 2–200 frames.')
        w, h = codec.width, codec.height
        if not 0 < w*h <= 1_000_000 or w*h*stream.frames > 16_000_000:
            raise ValueError('Video exceeds the image or recording pixel limit.')
        codec.thread_count = 1
        codec.options = {'err_detect': 'explode'}
        for i, frame in enumerate(src.decode(stream)):
            if (i >= stream.frames or frame.is_corrupt or (frame.width, frame.height) != (w, h)
                    or frame.rotation or frame.interlaced_frame):
                raise ValueError('Unexpected count, corruption, rotation, interlacing or a frame size change.')
            if frame.pts is None or not frame.time_base or frame.time_base <= 0:
                raise ValueError('Each frame needs its original presentation timestamp.')
            t = frame.pts * frame.time_base
            if times and t <= times[-1]:
                raise ValueError('Timestamps must be strictly increasing in presentation order.')
            times.append(t)
            if not i:
                fmt = frame.format.name
                if fmt not in {'gray', 'rgb24', 'bgr24', 'yuv420p', 'yuv422p', 'yuv444p',
                               'yuvj420p', 'yuvj422p', 'yuvj444p'}:
                    raise ValueError('Only supported 8-bit grayscale, RGB and YUV video is accepted.')
                gray = fmt == 'gray'
                if w*h*stream.frames*(1 if gray else 3) > 16_000_000:
                    raise ValueError('Decoded video exceeds 16 million channel-pixels.')
            if frame.format.name != fmt:
                raise ValueError('Pixel format changed within this recording.')
            png = io.BytesIO()
            if gray:
                from PIL import Image
                plane = frame.planes[0]
                im = Image.frombytes('L', (w, h), bytes(plane), 'raw', 'L', plane.line_size)
            else:
                im = frame.to_image()
            im.save(png, format='PNG')
            name = f'frame_{i+1:04d}.png'
            archive.writestr(name, png.getvalue())
            rows.append(dict(filename=name, pts=frame.pts, time_base=str(frame.time_base),
                             seconds=str(t), video_time_s=float(t-times[0]),
                             png_sha256=hashlib.sha256(png.getvalue()).hexdigest()))
        if len(rows) != stream.frames:
            raise ValueError('Incomplete recording. Decoded count differs from the declared count.')
        intervals = {b-a for a, b in zip(times, times[1:])}
        rate = str(Fraction(1)/intervals.pop()) if len(intervals) == 1 else None
        meta = dict(sha256=hashlib.sha256(raw).hexdigest(), decoder='PyAV '+av.__version__,
                    codec=codec.name, source_format=fmt, output='gray8' if gray else 'RGB24',
                    width=w, height=h, fps_exact=rate, declared_frames=stream.frames,
                    clock='container presentation timestamps, relative to first frame', frames=rows)
    return meta, out.getvalue()


def decode(raw):
    if not 0 < len(raw) <= 32*1024**2:
        raise ValueError('Select a nonempty video up to 32 MiB.')
    try:
        job = subprocess.run([sys.executable, '-B', __file__], input=raw,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             env={**os.environ, 'OPENBLAS_NUM_THREADS': '1'}, timeout=35)
    except subprocess.TimeoutExpired:
        raise ValueError('Decoder time limit reached. No partial recording accepted.') from None
    if job.returncode:
        raise ValueError(job.stdout.decode() if job.returncode == 2 and job.stdout
                         else 'Video unavailable, corrupt or outside decoder limits. Use complete image files.')
    header, data = job.stdout.split(b'\n', 1)
    return json.loads(header), data


def video_input(file, prefix, rbc):
    import streamlit as st
    import pandas as pd
    import extensions
    key = prefix+'_video_data'
    if not file:
        st.session_state.pop(key, None)
        return [], None
    raw = file.getvalue()
    token = hashlib.sha256(raw).hexdigest()
    if st.session_state.get(key, ({},))[0].get('sha256') != token:
        st.session_state.pop(key, None)
        with extensions.capacity(), st.spinner('Checking every video frame and timestamp…'):
            st.session_state[key] = decode(raw)
    meta, data = st.session_state[key]
    rate = meta['fps_exact']
    st.write(f"{meta['declared_frames']} frames · {meta['width']} × {meta['height']} · "
             f"{meta['codec']} · {meta['source_format']} → {meta['output']} · "
             + (f'{rate} frames/s' if rate else 'variable timing'))
    st.caption('Presentation times can differ from acquisition time. Confirm independently. '
               'Lossy encoding and color conversion can affect masks. Audio is ignored.')
    st.download_button('Download decoded frames', data, 'frames.zip', 'application/zip')
    st.download_button('Download video manifest', json.dumps(meta, indent=2), 'video.json', 'application/json')
    st.download_button('Download frame timestamps', pd.DataFrame(meta['frames']).to_csv(index=False),
                       'timestamps.csv', 'text/csv')
    if rbc and not rate:
        st.warning('The frozen RBC engine requires constant timing. Use General with explicit timestamps.')
        return [], None
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return [(n, archive.read(n)) for n in archive.namelist()], meta


if __name__ == '__main__':
    if sys.platform.startswith('linux'):
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (768*1024**2,)*2)
        resource.setrlimit(resource.RLIMIT_CPU, (25, 26))
    try:
        meta, data = extract(sys.stdin.buffer.read(32*1024**2))
    except ValueError as exc:
        if type(exc) is ValueError:
            sys.stdout.buffer.write(str(exc).encode())
        sys.exit(2)
    sys.stdout.buffer.write(json.dumps(meta).encode()+b'\n'+data)
