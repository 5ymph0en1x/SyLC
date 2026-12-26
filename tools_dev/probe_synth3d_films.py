"""Offscreen film validation. Local JSON input, anonymised counters only.

The manifest is a list of {path, start_s, fps, grid_h} objects. Use the same
entry for all variants of an excerpt. Reports decode + CPU submission wall
time separately from the media timestamp of the selected depth map.
"""
import argparse
import ctypes
import json
import sys
import time
from collections import Counter, deque
from ctypes import wintypes as w
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from sylc.runtime_paths import configure_runtime_environment

configure_runtime_environment()
import mvc_demuxer_cpp as native
from sylc.export_sdr import transfer_sel_for
from sylc.lavf_hevc_source import LavfHevcSource
from sylc.lookahead_scout import LookAheadScout
from sylc.synth3d_delivery import LeadCache, adjust_lead


def window(width=1920, height=1080):
    user = ctypes.windll.user32
    user.CreateWindowExW.restype = w.HWND
    user.CreateWindowExW.argtypes = [
        w.DWORD, w.LPCWSTR, w.LPCWSTR, w.DWORD, w.INT, w.INT, w.INT, w.INT,
        w.HWND, w.HMENU, w.HINSTANCE, w.LPVOID]
    user.DestroyWindow.argtypes = [w.HWND]
    hwnd = user.CreateWindowExW(0, 'STATIC', 'SyLC test', 0x80000000, 0, 0, width, height,
                                None, None, None, None)
    if not hwnd:
        raise ctypes.WinError()
    rect = w.RECT()
    if (not user.GetClientRect(w.HWND(hwnd), ctypes.byref(rect))
            or (rect.right, rect.bottom) != (width, height)):
        user.DestroyWindow(hwnd)
        raise RuntimeError('The hidden swapchain would be resized')
    return hwnd


def percentiles(seq):
    return np.percentile(seq, [50, 95, 99]).round(3).tolist() if seq else []


def fields(status):
    return dict(x.split('=', 1) for x in status.split() if '=' in x)


class MatteSession:
    """Optional real Comfort bridge, run synchronously on this benchmark."""
    def __init__(self):
        from sylc.synth3d_matting_service import MatAnyone2Runtime, MatAnyone2Service
        runtime = MatAnyone2Runtime.discover(ROOT)
        if runtime is None:
            raise RuntimeError('No local MatAnyone2 runtime')
        self.service = MatAnyone2Service(runtime)
        if not self.service.start():
            raise RuntimeError('MatAnyone2 startup failed')

    def reset(self, ctl, r):
        from sylc.synth3d_coordination_mixin import Synth3DCoordinationMixin

        class Host(Synth3DCoordinationMixin):
            def _display_widgets(self):
                return []

        host = self.host = Host()
        host._synth3d_active = host._hevc_mode_active = True
        host._synth3d_strength, host._synth3d_convergence = .8, .62
        host._synth3d_matte_service = self.service
        host.hevc_thread = ctl
        self.service.reset('new sample')
        r.synth3d_set_human_matte(None)
        self.modes = Counter()
        self.previous = self.service.status()

    def apply(self, r, planes, pts, cut, measured):
        if cut is not None and cut >= 0 and cut > getattr(
                self.host, '_synth3d_matte_cut_seen_ms', -1.):
            self.host._synth3d_pending_cuts = [float(cut)]
        matte = self.host._synth3d_matte_bridge(planes, pts)
        if matte is None:
            mode = 'off'
            ok = r.synth3d_set_human_matte(None)
        else:
            mode = 'contour' if matte.allow_contour else 'guard'
            if matte.packed is not None:
                ok = r.synth3d_set_packed_matte(matte.packed, mode)
            else:
                ok = r.synth3d_set_human_matte(matte.alpha, mode, matte.reliability)
        if not ok:
            raise RuntimeError('Matte upload failed')
        if measured:
            self.modes[mode] += 1

    def summary(self):
        st = self.service.status()
        if st['error'] or not self.service.running:
            raise RuntimeError(st['error'] or 'MatAnyone2 stopped')
        return dict(self.modes, **{k: st[k] - self.previous[k]
                                  for k in ('outputs', 'submitted', 'dropped')})


def trial(r, src, row, args, mode, matte=None):
    info = src.info
    if not src.seek(int(row['start_s'] * 1000)):
        raise RuntimeError('Seek failed')
    r.synth3d_notify_seek()
    cache = LeadCache()
    promote = mode in ('adaptive', 'cached')
    scout = LookAheadScout(reorder_depth=0)
    fps = row['fps']
    period = 1000 / fps
    ctl = SimpleNamespace(target_frame_time=1 / fps, synth3d_lead_frames=3)
    scale = 1. if src.hw_active() else 65535. / 1023.
    if matte:
        matte.reset(ctl, r)
    queue = deque()
    gaps, times, work, lateness = [], [], [], []
    missing = hits = flat = cuts = cross = 0
    flat_exact = face_frames = tracked = 0
    face_cost, convergence, reset_pts = [], [], set()
    lead_hist = Counter()
    seen_cuts = set()
    target = row['start_s'] * 1000
    warm = round((args.warmup if args.warmup is not None else (18 if matte else 2)) * fps)
    start = first = None
    for i in range(warm + round(args.seconds * fps)):
        t0 = time.perf_counter()
        while len(queue) < 6:
            item = src.read_frame()
            if item is None:
                raise RuntimeError('Early EOF')
            planes, pts = item
            if pts < target:
                continue
            scout.push(planes[0], float(pts))
            queue.append(item)
        planes, pts = queue.popleft()
        if start is None or i == warm:
            start, first = time.perf_counter(), pts
        due = start + (pts - first) / 1000
        decoded = (time.perf_counter() - t0) * 1000
        time.sleep(max(0., due - time.perf_counter()))
        events = scout.next_events(pts)
        cut = events.get('cut_pts_ms')
        if cut is not None and cut >= 0:
            seen_cuts.add(cut)
        r.synth3d_set_lookahead(*(float(events[k]) if events.get(k) is not None else default
                                for k, default in [('cut_in_ms', -1.e9),
                                                   ('storm_in_ms', -1.e9), ('cut_pts_ms', -1.)]))
        t1 = time.perf_counter()
        if matte:
            matte.apply(r, planes, pts, cut, i >= warm)
        r.set_video_time_ms(pts)
        cached = promote and cache.reuse(r, planes, pts, scale)
        if not cached:
            if info.bit_depth == 10:
                ok = r.set_yuv_frame16(*planes, None, None, None, scale)
            else:
                ok = r.set_yuv_frame(*planes)
            if not ok:
                raise RuntimeError(r.last_error())
        n = ctl.synth3d_lead_frames if mode != 'zero' else 0
        if n:
            future, ft = queue[n - 1]
            offered = (cache.offer(r, future, ft) if promote
                       else r.synth3d_lead(*future, ft))
            if not offered:
                raise RuntimeError(f'Lead rejected at {i=} {pts=} {ft=} {n=} '
                                   f'{[(a.shape, a.strides, a.dtype) for a in future]} '
                                   f'{r.last_error()}')
        if not r.present(0):
            raise RuntimeError(r.last_error())
        end = time.perf_counter()
        status = r.synth3d_status()
        st = fields(status)
        if st['state'] != 'running':
            raise RuntimeError(status)
        if mode == 'adaptive' and (i + 1) % round(2 * fps) == 0:
            adjust_lead(ctl, status)
        depth = float(st['depth_pts_ms'])
        if depth > pts + .001:
            raise RuntimeError('Future depth was displayed')
        if i >= warm:
            times.append((end - t1) * 1000)
            work.append(decoded + times[-1])
            lateness.append((end - due) * 1000)
            hits += int(cached)
            lead_hist[n] += 1
            if float(st['pts_gap_ms']) < 0:
                missing += 1
            else:
                gaps.append(float(st['pts_gap_ms']))
            flat += int(st['flat_copy'])
            flat_exact += int(st['flat_copy'] == '1' and abs(depth - pts) <= .001)
            if depth >= 0:
                reset = float(st.get('snap_pts', -1))
                if reset >= first:
                    reset_pts.add(reset)
                if 'conv' in st:
                    convergence.append(float(st['conv']))
                if st.get('face') == '1':
                    face_frames += 1
                    tracked += int(st.get('face_lock') == '1')
                    face_cost.append(float(st['face_ms']))
            if any(depth < c <= pts for c in seen_cuts) and depth >= 0:
                cuts += 1
                cross += int(st['flat_copy'] != '1')
    if not gaps:
        raise RuntimeError(f'No eligible depth map in {len(times)} frames. {status}')
    return dict(mode=mode, matte=matte.summary() if matte else None, size=[info.width, info.height], bits=info.bit_depth,
                hdr=info.color_trc == 'smpte2084', prep=st.get('prep'), fps=round(fps, 3),
                hw=src.hw_active(), provider=st['provider'], grid_h=row['grid_h'],
                views=int(st.get('views', '1')), output=[1920, 1080],
                frames=len(times), valid=len(gaps), exact=gaps.count(0.0),
                missing=missing, hits=hits, flat=flat, lead=dict(lead_hist),
                cuts=len(seen_cuts), stale_across_cut=cuts, unguarded=cross,
                flat_exact=flat_exact, resets=len(reset_pts),
                face_model=int(st.get('face_model', 0)), face_frames=face_frames,
                face_tracked=tracked, face_ms=percentiles(face_cost),
                convergence=percentiles(convergence),
                gap_ms=percentiles(gaps), submit_ms=percentiles(times),
                decode_submit_ms=percentiles(work), finish_ms=percentiles(lateness),
                over_period=sum(v > period for v in lateness),
                infer_ms=st.get('infer_ms'), layers=st.get('layers'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--seconds', type=float, default=8.)
    parser.add_argument('--warmup', type=float, help='seconds before measurement')
    parser.add_argument('--auto-convergence', action='store_true',
                        help='Use automatic subject-aware convergence')
    parser.add_argument('--matte', action='store_true',
                        help='local MatAnyone2, manual Comfort without temporal fill')
    parser.add_argument('--modes', default='fixed,adaptive',
                        help='comma-separated zero, fixed, cached, adaptive')
    parser.add_argument('--ort-dir', type=Path, default=ROOT / 'ort_tensorrt')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.warmup is not None and args.warmup < 1:
        parser.error('Allow at least one second of warm-up')
    if args.seconds <= 0 or set(args.modes.split(',')) - {'zero', 'fixed', 'cached', 'adaptive'}:
        parser.error('Invalid duration or mode')
    rows = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    if args.output.resolve() in {args.manifest.resolve(), *(Path(row['path']).resolve() for row in rows)}:
        parser.error('Output must be separate from input')
    if not rows or any(row['fps'] < 1 or row['fps'] > 120 or row['start_s'] < 0 for row in rows):
        parser.error('Invalid manifest')
    hwnd = window()
    r = native.NativeRenderer()
    matte = None
    try:
        if args.matte:
            matte = MatteSession()
        if not r.initialize(int(hwnd), 1920, 1080, False):
            raise RuntimeError(r.last_error())
        r.set_uniforms(2, 0)
        r.synth3d_set_contour_layers(True)
        r.synth3d_set_safety_valve_local(True)
        with args.output.open('x', encoding='utf-8') as out:
            for j, row in enumerate(rows):
                src = LavfHevcSource()
                try:
                    info = src.open(row['path'], allow_hw=True)
                    r.set_source_aspect(info.width / info.height)
                    r.set_color_params(2 if info.color_space == 'bt2020nc' else 1,
                                       transfer_sel_for(info.color_trc, False))
                    grid = row['grid_h']
                    suffix = '' if grid == 756 else f'x{grid}'
                    model = ROOT / 'models' / f'da3_base_756{suffix}.onnx'
                    if row.get('model'):
                        model = Path(row['model']).resolve()
                    strength, conv = (.8, .62) if matte else (1.5, .52)
                    if not r.set_synth3d(True, strength, conv, False, str(model),
                                         str(args.ort_dir.resolve()), grid_width=756,
                                         grid_height=grid, temporal_fill=not matte,
                                         auto_convergence=args.auto_convergence):
                        raise RuntimeError(r.last_error())
                    deadline = time.monotonic() + 900
                    while fields(r.synth3d_status())['state'] != 'running':
                        if time.monotonic() > deadline or 'state=error' in r.synth3d_status():
                            raise RuntimeError(r.synth3d_status())
                        time.sleep(.05)
                    modes = args.modes.split(',')
                    for mode in (modes if j % 2 == 0 else modes[::-1]):
                        result = trial(r, src, row, args, mode, matte)
                        result['sample'] = j + 1
                        print(json.dumps(result), file=out, flush=True)
                        print(json.dumps(result), flush=True)
                finally:
                    src.close()
    finally:
        if matte:
            matte.service.stop(2)
        r.shutdown()
        ctypes.windll.user32.DestroyWindow(hwnd)


if __name__ == '__main__':
    main()
