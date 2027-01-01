"""Exercise the compiled MV-HEVC exporter on a generated stereo clip, offline."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def verify(folder):
    root = Path(folder).resolve(strict=True)
    player = root / 'SyLC_3D_Player.exe'
    paths = {
        'ffmpeg': root / 'runtime/ffmpeg.exe',
        'ffprobe': root / 'runtime/ffprobe.exe',
        'x265': root / 'tools/x265/x265.exe',
        'mp4box': root / 'tools/gpac/mp4box.exe',
    }
    for path in [player, *paths.values(), root / 'runtime/FFmpeg-LICENSE.txt']:
        if not path.is_file():
            raise FileNotFoundError(path)

    with tempfile.TemporaryDirectory(prefix='SyLC export ') as temp:
        work = Path(temp).resolve()
        env = {k: v for k, v in os.environ.items()
               if not k.upper().startswith(('SYLC_', 'PYTHON', 'QT_', 'VIRTUAL_ENV'))}
        windows = Path(os.environ['SystemRoot'])
        env['PATH'] = os.pathsep.join(map(str, (windows / 'System32', windows)))
        for key in ('APPDATA', 'LOCALAPPDATA', 'USERPROFILE', 'HOME', 'TEMP', 'TMP'):
            env[key] = str(work)

        def run(*cmd):
            result = subprocess.run(cmd, cwd=work, env=env, capture_output=True,
                                    creationflags=subprocess.CREATE_NO_WINDOW, timeout=120)
            if result.returncode:
                raise RuntimeError(f'{cmd[0]} exited with {result.returncode}\n'
                                   + result.stderr[-1500:].decode(errors='replace'))
            return result.stdout

        # A bright left view and a dark right view make a swap or a duplicate
        # visible in the decoded pixels. A silent track exercises the audio mux.
        ffmpeg = paths['ffmpeg']
        run(ffmpeg, '-v', 'error', '-nostdin', '-f', 'lavfi', '-i',
            'color=white:s=320x240:r=24[l];color=black:s=320x240:r=24[r];[l][r]hstack',
            '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-t', '2',
            '-c:v', 'libx264', '-preset', 'ultrafast', '-c:a', 'aac', 'fixture.sbs.mkv')
        report = work / 'report.json'
        env['SYLC_EXPORT_SELFTEST'] = str(report)
        run(player, '--selftest-export-sbs')
        data = json.loads(report.read_text(encoding='utf-8'))
        if data.get('error') or not data.get('tools_available'):
            raise RuntimeError(f'Export failed. {data}')
        for name, path in paths.items():
            if Path(data[name]).resolve() != path:
                raise RuntimeError(f'External tool selected for {name}. {data[name]}')

        movie = work / 'result.mov'
        if not data.get('exported') or Path(data['exported']) != movie or not movie.is_file():
            raise RuntimeError(f'No exported movie. {data}')
        streams = json.loads(run(paths['ffprobe'], '-v', 'error', '-show_entries',
                                 'stream=codec_name,codec_type', '-of', 'json', movie))['streams']
        if not any(s.get('codec_name') == 'hevc' for s in streams) or not any(
                s.get('codec_type') == 'audio' for s in streams):
            raise RuntimeError(f'Expected HEVC and audio. {streams}')
        for view in (0, 1):
            pixels = run(ffmpeg, '-v', 'error', '-nostdin', '-i', movie,
                         '-map', f'0:v:view:{view}', '-fps_mode', 'passthrough',
                         '-vf', 'scale=16:16', '-pix_fmt', 'gray', '-f', 'rawvideo', '-')
            if len(pixels) != 48 * 256 or (min(pixels) < 200 if view == 0 else max(pixels) > 50):
                raise RuntimeError(f'Unexpected image count or brightness for view {view}. '
                                   f'{len(pixels) // 256} frames')
        print('Portable export OK. 48 pairs at 24 fps, left white, right black, audio present.')


if __name__ == '__main__':
    verify(sys.argv[1])
