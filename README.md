<div align="center">

# SyLC 3D Player

<img src="assets/splash.png" alt="SyLC 3D Player" width="220" />

**A free, open-source Windows player for everyone who kept their 3D Blu-rays.**

[![Version](https://img.shields.io/badge/version-5.7.1-1f6feb?style=for-the-badge)](docs/releases/v5.7.1.md)
![Windows x64](https://img.shields.io/badge/Windows-x64-0078D6?style=for-the-badge)
![Stereo MVC](https://img.shields.io/badge/3D-MVC-e10098?style=for-the-badge)
![HDR](https://img.shields.io/badge/HDR-Direct3D%2011-5c2d91?style=for-the-badge)
[![License](https://img.shields.io/badge/license-GPL%20v3-2ea44f?style=for-the-badge)](LICENSE)

[**Download for Windows**](https://github.com/5ymph0en1x/SyLC/releases) · [**What's new in 5.7.1**](docs/releases/v5.7.1.md) · [Get started](#get-started) · [Wiki](https://github.com/5ymph0en1x/SyLC/wiki) · [Build from source](#build-from-source)

<img src="assets/GUI.jpg" alt="SyLC playback window with the timeline and controls" width="1000" />

</div>

## Why this exists

I kept my 3D Blu-rays. One by one, the players that could show them in 3D disappeared.
The strange thing was that a film could still open, play smoothly and sound perfect
while an entire camera view went missing.

A 3D Blu-ray stores one view as ordinary H.264 video. The second view uses information
from the first to reconstruct what the other camera saw. A player that reads only
the base view gives you a perfectly convincing 2D film.

I built SyLC to get **both eyes** back on screen. It plays MVC discs and files,
drives a 3D projector, converts ordinary films to stereo in real time and exports
two-view video. It's free, with no account, activation or paid features.

## What's new in 5.7.1

Windows told me the picture was 2,205 lines high. The projector was getting
1,080. That explained the narrow desktop, the black bars and the glasses
that never woke up.

- **Frame packing at the film's own pace.** If the 23.976 Hz mode is missing,
  SyLC can ask NVIDIA for it just for the film. The player checks the active
  signal twice and follows the projector if Windows moves it. No custom
  resolution is saved. Your existing 24 Hz mode stays where it was.
- **Tested through the glasses.** A Sony 3D projector connected to an RTX 4090
  showed the correct image to each eye. A minute of Blu-ray 3D MVC followed
  with smooth motion and synchronized sound. Other projectors still need testing.
- **A smaller fix for a very big screen.** The mouse pointer now disappears
  with the controls in the frame-packed and Dual Projector windows.
- **Take the exporter with you.** The ZIP now includes `ffmpeg.exe` alongside
  `ffprobe.exe`, x265 and MP4Box. You can [export a scene](#export-a-film-or-a-scene)
  on a PC that has never had FFmpeg installed.

**And on my desk, a different pair of glasses.** After a reboot I sat down
to watch a film and had to leave the player to prepare the Leap Motion.
That seemed a silly reason to leave a film. SyLC now pauses it, prepares
the Leap and picks up where you left off.

On a screen running at **240 Hz or more**, hold **Ctrl** as you open the
3D output list and choose **Shutter glasses**. With a 2013 Leap Motion
Controller on factory firmware 1.7.0, you can prepare it once or ask SyLC
to repeat the job when that same Leap needs it. Automatic preparation is
off by default. HDMI projectors need none of this.

**Read the [Leap guide](docs/SHUTTER.md) before you agree.** Preparation
permanently erases the previous contents of the spare firmware slot. Keep
the PC on and the Leap plugged in until it finishes.

Read the [5.7.1 release notes](docs/releases/v5.7.1.md) for the measurements,
upgrade instructions and ZIP checksum. If your projector stays in 2D, there's
a [short HDMI diagnostic](scripts/hdmi/HDMI-3D.md) you can run without a film.

## And in 5.7.0

- **Side-by-side and top-bottom H.264 films.** Most carry no 3D tag, and SyLC
  took them for 2D. It now reads the layout from the file name and checks it
  against the shape of the picture. Half-SBS and Half-OU keep their proportions.
- **Your own subtitle files.** Drop an SRT, ASS or SUP file on the window, or
  open it from the subtitle menu. It appears on every output, in both eyes.
- **简体中文.** The interface speaks Simplified Chinese when Windows does.
- **Shutter glasses on a fast screen.** On a display of 240 Hz or more, SyLC can
  show each eye in turn. A Leap Motion keeps Sony infrared glasses in sync.
- **A way back from "Out of Range".** If a display refuses frame packing, the
  desktop returns by itself after 25 seconds.
- **Slow discs no longer freeze the window**, and the sound keeps its exact pace.

The [5.7.0 release notes](docs/releases/v5.7.0.md) cover these changes in detail.

## And in 5.6.0

The test for that release was simple. Could I sit through a film and forget
I was watching a conversion?

- **Cuts feel steadier.** SyLC gives the first picture of a new shot priority.
  When the depth map is ready, stereo stays at full strength. If the map is late,
  depth returns gradually over the next few pictures.
- **Faces have more shape.** A local 468-point mesh refines the main face in a
  close-up. Automatic convergence follows the subject more closely. Manual
  convergence stays where you set it.
- **Cleaner outlines.** The renderer separates soft foreground edges from the
  background, reducing broken outlines and doubled edges around hair and profiles.
- **Human masks arrive sooner.** On a 23.976 fps HDR clip on an RTX 4090,
  MatAnyone 2 delivered **23.79 new masks/s** in two passes. In each pass,
  [419 of 430 pictures](#did-the-mask-arrive-in-time) had their own mask in time.
- **Preview and projection work together.** The player adapts to the time needed
  to calculate depth, even when the projector supplies the frames. Compatible
  outputs can reuse the same stereo pair on the GPU.
- **HDR reaches the timeline.** Pause the pointer for 100 ms to see a preview
  with the film's brightness settings. FramePack shows one thumbnail per eye.
  A second click on **AI** closes the menu in the same window.
- **Check NVIDIA acceleration during playback.** Open **Depth models…** to
  see the engine in use and its depth update rate. When verifying a model,
  SyLC now checks that TensorRT itself produced a valid depth map.
- **Frame-accurate depth for export.** When converting a 2D film to MV-HEVC,
  the encoder waits for the depth map at each output timestamp.

The [5.6.0 notes](docs/releases/v5.6.0.md) give the measurements and the
limits of the conversion.

## Get started

You need **Windows 10 or 11 x64**, an **AVX2** CPU and a **Direct3D 11** GPU.
For stereoscopic projection, connect a compatible 3D display. For HDR, enable
HDR in Windows on the screen you intend to use.

1. Download `SyLC_3D_Player_v5.7.1-portable_win-x64.zip` from
   [Releases](https://github.com/5ymph0en1x/SyLC/releases). Choose the portable
   ZIP under **Assets**. The source archives are for development.
2. Extract the entire folder somewhere writable. Run `SyLC_3D_Player.exe`
   alongside its `runtime`, `models` and `tools` folders. Python and the playback
   codecs are already included.
3. Drag a film, a Blu-ray folder or an ISO onto the player. Use the disc button
   for an optical drive. For an MVC film, enable the 3D output and you're ready.
   **Native 3D playback needs no AI downloads.**

| What you have | What to do |
|---|---|
| 3D Blu-ray, BDMV folder, ISO, SSIF or MVC MKV | Open it directly. SyLC decodes the two views recorded on the disc. |
| Side-by-side or top-bottom video | Check the stereo layout and eye order. Use the matching input mode if detection needs help. |
| A 2D film or Blu-ray | Open **2D → 3D → Depth models…**, install **Small**, then enable conversion during native playback. |
| MV-HEVC spatial video | Open the two-view file for playback or use the export range bar to save a clip. |

### Choosing a depth model

SyLC estimates depth locally. Start with **Small**, which supports all three presets.
**Base** adds detail where the GPU has enough time to process it. Downloads resume
after an interruption and SyLC checks each file against the [model manifest](models/MANIFEST.json).

| Component | Where to find it | When to use it |
|---|---|---|
| DirectML and the two face models | Included in the ZIP | The standard inference engine and close-up refinement |
| Depth Anything V3 Small | **Depth models…** · about 960 MiB | First conversion, lighter GPUs or higher refresh rates |
| Depth Anything V3 Base | **Depth models…** · about 3.67 GiB | More detailed depth with Balanced or Quality |
| NVIDIA TensorRT | **Depth models…** on supported NVIDIA GPUs | Optional inference acceleration |
| MatAnyone 2 | **Human matte…** · about 3.09 GiB to download | Optional person outlines on supported NVIDIA GPUs, under the [non-commercial S-Lab licence](NOTICE-THIRD-PARTY.md) |

**Performance** uses a smaller model. **Balanced** and **Quality** favour detail.
On wide films, SyLC can use a rectangular inference grid to avoid spending time
on black bars. The 2D → 3D menu shows which engine, preset and grid are active.

**Upgrading a TensorRT installation on the same PC?** Close SyLC. If you
already have a trusted installation, copy the entire `ort_tensorrt` folder,
including `trt_cache`, beside the new executable. Open **Depth models…**
with no video loaded and choose **Verify** or **Re-verify**. Allow several
minutes per engine that needs rebuilding. Repeat after adding a model pack.
During playback, check **Depth in use**. The engine can vary by model.

### Fine-tuning stereo

Leave the defaults in place for a first viewing. Try one adjustment at a time.

In **AI → Stereo geometry**, choose **Comfort** or **Cinema** as a starting
point. Adjusting **Depth strength** or **Convergence** clears the checkmark
and changes the label to **Custom**. Your depth model stays selected.

In the FramePack window, click **AI** again to close the stereo menu.

| Control | What changes |
|---|---|
| **Enhance surface depth** | Adds subtle relief within reliable surfaces. Off by default. |
| **Floating stereo window** | Masks the outer edges of the stereo pair to reduce conflicts where a foreground object meets the screen border. Off by default. |
| **Temporal fill (experimental)** | Reuses background details visible in earlier pictures when a moving subject uncovers them. |

Depth is an estimate. An occluded face or a profile can interrupt face tracking.
A slow GPU may briefly show a flat picture after a cut while the next depth
map arrives. SyLC keeps the film playing and discards the old shot's geometry.

## Playback and projection

- **3D output.** Keep a 2D preview on the desktop while a detached window
  drives a projector or TV. SyLC also supports side-by-side, top-bottom,
  dual-projector and glasses modes.
- **Automatic frame packing.** When the display advertises 3D support, SyLC
  can select 1920 × 2205 at 23.976 or 24 Hz and restore the desktop mode
  afterwards. On supported NVIDIA setups, SyLC can borrow a missing timing
  for the fullscreen session without saving a custom resolution. The film
  may pause for a few seconds while the projector switches. Confirm the
  picture on first use, or press Esc to return to the desktop.
- **HDR and SDR.** The native Direct3D 11 renderer uses a floating-point scRGB
  surface. PQ and HLG sources follow the output display. The **HDR brightness**
  menu offers **As mastered**, **Brighter** and **Like the desktop**.
  SDR displays use the player's BT.2390 tone mapping.
- **Anamorphic lenses.** Set the lens ratio for your room and the picture format
  for each title. Independent horizontal and vertical adjustments apply to
  all outputs.
- **Audio and subtitles.** Use PCM or pass AC-3, E-AC-3, DTS, DTS-HD and TrueHD
  bitstreams to a compatible receiver, including Atmos and DTS:X where present.
  Unsupported bitstreams fall back to PCM. Blu-ray PGS subtitles appear on
  the preview and the stereo output. So do subtitle files (SRT, ASS and others):
  drop one on the window, or use **Open a subtitle file…** in the subtitle menu.
- **Language.** English or Simplified Chinese, following Windows or chosen under
  **Language / 语言** in the picture format menu.
- **Navigation and archiving.** Hold the pointer still on the timeline for
  100 ms to request a preview, including on mounted ISOs. In FramePack,
  each eye gets one preview. PQ and HLG previews retain HDR on compatible
  displays and use the player's tone mapping on SDR displays. The disc
  archiver can save a Blu-ray to an ISO with optional SHA-256 verification.

## Export a film or a scene

**Export to MV-HEVC (.mov)** creates a two-view file for Apple Vision Pro
and compatible players. Sources include MVC, packed stereo, MV-HEVC and live
2D → 3D conversion. Use **Export a range…** to mark the scene you want.

**Extract the whole ZIP.** Keep `runtime` and `tools` next to the player.
SyLC uses its own copies of FFmpeg, ffprobe, x265 and MP4Box, even if you
already have FFmpeg installed. You can leave your Windows `PATH` alone.

<p align="center"><img src="assets/range_bar.png" alt="Range bar with IN and OUT handles, duration and encoding options" width="900" /></p>

**Direct copy** preserves compatible MV-HEVC streams and snaps the marks to
available cut points. **Quality** and **Fast** re-encode the selected frames.
Keeping HDR on re-encode needs an NVIDIA encoder capable of two-view 10-bit
HEVC. **Convert to SDR** uses the same tone mapping as playback.

<p align="center"><img src="assets/hdr_menus.png" alt="HDR options for playback and MV-HEVC export" width="560" /></p>

For 2D → 3D, export uses the active depth grid and crop. The offline engine
can wait for each picture. Live human masks stay out of the export, so the
result can differ slightly from playback, particularly at cuts.

### Keyboard shortcuts

| Key | Action |
|---|---|
| `Space` | Play or pause |
| `Esc` | Close the range bar or exit fullscreen |
| `[` / `]` | Trim A/V sync in 50 ms steps |
| `I` / `O` | Set IN or OUT while the range bar is open |
| `←` / `→` | Move the last mark one picture, or one cut point in Direct copy mode |
| `Shift` + `←` / `→` | Move the mark by one second |
| `Enter` | Export the marked range |

## Under the hood

### From disc to projector

The custom build of [edge264](https://github.com/tvlabs/edge264) reconstructs the base and
dependent H.264/MVC views. The C++ demuxer pairs the pictures and hands them
to Direct3D 11. The renderer converts YUV to RGB and packs each eye into its own
slot. The audio clock comes from libmpv.

```text
MVC disc or file  →  C++ demuxer  →  edge264  →  left + right views  ┐
Packed stereo     →  decode       →  split    →  left + right views  ├─→  D3D11  →  display
2D film           →  decode       →  depth    →  stereo synthesis    ┘
```

The native decoder selects its worker count from the available CPU budget.
For tuning on low-power Zen 2 hardware, see the [Ryzen Z2 A measurements](docs/Z2A_VALIDATION.md).

### How a 2D frame becomes a stereo pair

A 24 fps film gives the player about 41.7 ms to show each picture. A single depth
calculation can take longer. SyLC adjusts its lead between two and five pictures.
With full-rate HEVC matting it can reserve a fourth picture for depth.
One renderer feeds a shared depth service.
The preview and projector use the same map for the same presentation,
even when they run on different Direct3D devices.

A moving silhouette exposes parts of the background that the camera couldn't
see in that picture. SyLC separates the subject and the background into layers
at a depth boundary. Version 5.6.0 refines how the two layers share a soft edge
and how much of the background can be recovered from previous frames.

<details>
<summary>See how the two-layer renderer works</summary>

The diagram shows the two-layer method introduced in 5.5.1. Follow the
horizontal rails as the foreground object shifts to the right.

![A single warp stretches the rails at the edge of the subject. Two layers let the background continue behind it.](assets/synth3d_two_layers.png)

</details>

### The cut that looked like an eye swap

For one picture after a cut, it could feel as if the eyes had traded places.
The captured views told a different story. Both eyes briefly received the
same flat picture. When depth arrived, the whole stereo separation came back
at once.

With two windows open, the player could be measuring the preview's lead
while the projector was supplying depth. The preview correctly reported zero.
That left the player asking for depth too late. SyLC now follows the output
doing the work, gives the new shot priority and eases stereo back in only
when a flat frame was necessary.

On an RTX 4090 with TensorRT, both outputs opened all **13 tested cuts**
in full stereo with the correct depth map. We also read back the first three
stereo pairs of each shot. Across 39 pairs, left matched left and right matched
right on the two outputs, pixel for pixel in luma.

### Did the mask arrive in time?

A perfect outline of the actor's head is of limited use if he's already
turned it. So I counted how many pictures had their **own** mask by the time
they reached the screen.

We replayed the same 430 pictures with two HDR outputs. MatAnyone 2 kept its
1228 × 512 masks. DA3 Base ran at 756 × 322 on TensorRT. The worker now
receives the video planes through shared memory and can replay CUDA graphs.
The HEVC decoder can give it a three-picture head start within a confirmed shot.

| RTX 4090 · 23.976 fps HEVC | New masks/s before | New masks/s after | Own mask in time after |
|---|---:|---:|---:|
| Playback | 5.29 | **23.79** | **419/430** |
| Live diagnostics on | 2.72 | 18.57 | 194/430 |
| Live diagnostics off again | 5.24 | **23.79** | **419/430** |

The diagnostic view draws a fair amount of its own. Switch it off when
measuring ordinary playback. Rates exclude startup. The last column includes
every picture, even the first one after the seek. A mask carried forward
by motion can still help, but earns no second tick on the counter.

In the AI menu, `matte 23.8/24.0 fps` means about 23.8 new masks per second
over the last two seconds, with 24 requested. The film has its own clock.
These offscreen tests cover one GPU and specific scenes. The
[RTX 4090 report](docs/validation/SyLC_5.6.0_RTX4090.md) gives the conditions,
the separate DirectML comparison and the extra frame of startup after a seek.
The [development notes](docs/SYNTH3D_DELIVERY.md) and
[original cut measurements](docs/validation/Synth3D_cuts_5.6.0.csv) trace the
earlier experiments. Both reports are in French.

<details>
<summary>More engineering stories from the decoder, the disc drive and the renderer</summary>

**The film that came out in stripes.** A missing scaling list in a picture
parameter set made the decoder fall back to a flat quantization matrix.
The stream needed the H.264 default matrices. Correcting that one choice
removed horizontal bands of wrong colour across the film.

**The bad read that looked like a decoder error.** One disc produced a
repeatable staircase of damaged blocks. An ISO made from a good read played
cleanly. That investigation is why SyLC includes a disc archiver with an
optional checksum.

**The 4K film that finished before the 1080p one.** A UHD HEVC master
reached 24 depth maps per second. A 1080p H.264 version reached 19.5, even
though inference on the smaller source took only 9 ms. The lighter frame
gave the driver too little work to submit a GPU copy. Explicitly flushing
the copy reduced stalled handoffs from 436 in 1,991 to one on that test.

**The last picture of a Blu-ray.** A playlist can advertise a duration
slightly longer than the stream. Setting an OUT mark at the very end used
to close the film while the export bar waited for a picture. At end of
stream in pause, the player now holds the last decoded picture.

**The freeze that left audio running.** The HEVC decoder waits for the
interface to acknowledge its last delivery. In one trace, a single lost
acknowledgement caused 576 of the next 582 pictures to be discarded.
The player now reclaims a delivery held longer than a second and records
the event in the log.

</details>

## Build from source

The [build guide](BUILD.md) covers Python 3.14, the Windows SDK, MSVC 2022,
vcpkg and the MSYS2/MinGW build of edge264. The [project layout](docs/PROJECT_LAYOUT.md)
maps the application, native sources and runtime files.

For a source checkout, copy `mpv-2.dll`, `avcodec-62.dll` and `avfilter-11.dll`
from the **same release's** portable `runtime` folder into the checkout's
`runtime` folder. These large files are excluded from Git.

```powershell
uv sync --frozen
.\.venv\Scripts\python.exe SyLC_3D_Player.py
```

After native changes, rebuild the extension and copy the Release `.pyd`
to `runtime` before packaging. The standalone build uses
[`scripts/build/build_exe_v530.bat`](scripts/build/build_exe_v530.bat).
The filename is historical. It stamps **5.7.1** and produces the portable
folder with the face models and their notices. The build finishes by
exporting a short test clip and checking both views and the audio track.

## Licence and credits

SyLC is free and open source. See the [project licence](LICENSE),
[third-party notices](NOTICE-THIRD-PARTY.md) and [face model credits](models/face/NOTICE.txt).

Thanks to the people behind [edge264](https://github.com/tvlabs/edge264),
[FFmpeg](https://ffmpeg.org/), [mpv](https://mpv.io/),
[libmatroska and libebml](https://www.matroska.org/),
[Qt for Python](https://www.qt.io/), [Nuitka](https://nuitka.net/),
Depth Anything V3, MediaPipe and MatAnyone 2.

---

<div align="center">

**If SyLC brings one of your discs back to life, that's the whole reward.**

[![Hits](https://hits.sh/github.com/5ymph0en1x/SyLC.svg?view=today-total&style=plastic&labelColor=007ec6)](https://hits.sh/github.com/5ymph0en1x/SyLC/)

</div>
