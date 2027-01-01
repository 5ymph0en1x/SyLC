# Project layout

SyLC keeps the repository root intentionally small. Each directory has one
kind of responsibility:

```text
SyLC_Final/
├── SyLC_3D_Player.py       stable source/Nuitka entry point
├── src/sylc/               Python application package
│   ├── cast_sender/        Quest streaming package
│   └── native_renderer/    Python facade for the native renderer
├── runtime/                shipped DLLs, ffmpeg, ffprobe and mvc_demuxer_cpp.pyd
├── assets/                 icons, splash screen and documentation images
├── scripts/build/          Nuitka build entry points
├── tools/                  distributable diagnostic tools
├── tools_dev/              developer-only maintenance and benchmark tools
├── tests/                  characterization and policy tests
├── models/                 depth and human matte manifests, optional DA3 graphs
│   └── face/               bundled detector, face mesh and notices
├── matanyone2/             human matte runtime, present only once installed
│                           on demand (never tracked, never shipped)
├── docs/                   engineering and user documentation
│   ├── releases/           public release notes and portable ZIP checksums
│   └── validation/         anonymised measurement tables
└── native source trees     edge264/, mvc_realtime_demuxer/, quest_app_native/
```

## Runtime rule

Native runtime files belong in `runtime/`; Python modules must not search for
DLLs beside their own source files. `sylc.runtime_paths` discovers the correct
runtime and asset directories in a source checkout, Nuitka standalone build or
Nuitka one-file extraction, then configures `sys.path`, `%PATH%` and Windows'
DLL directory before mpv or the native extension is imported.

The stable launcher remains at the root because shortcuts, documentation and
Nuitka commands already use that name. All application implementation lives in
the `sylc` package.

## Common commands

```powershell
# Source launch
.venv\Scripts\python.exe SyLC_3D_Player.py

# Tests
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest

# Standalone build
scripts\build\build_exe_v530.bat
```
