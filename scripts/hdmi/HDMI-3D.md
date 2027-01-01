# SyLC · HDMI 3D

The question is simple. Does the projector lock on to 3D, and do the glasses show the right view to each eye?

## Start with the regular player

Open `SyLC_3D_Player.exe`, play a 3D film, select **MultiView** and enable **Frame-Packed Output**. Two stacked pictures in a small window are normal. If SyLC does not move the window automatically, move it onto the projector and press **F**. Confirm only when the picture looks right through the glasses. **Esc** brings the desktop back.

With an HDMI 3D display and a compatible NVIDIA driver, SyLC can request a missing 23.976 or 24 Hz timing temporarily. It checks the active signal twice. This is the path tested on the Sony. You can skip the experimental outputs below if it works for you.

## Check the driver first

1. Extract the whole ZIP to a writable folder. Keep the projector connected in its normal desktop mode.
2. Run **SyLC-HDMI-Diagnostic.cmd**. No film is needed. It checks the driver and the two render paths in hidden windows. It never requests exclusive fullscreen.
3. Keep the small **SyLC-HDMI-….txt** report. It contains display numbers, driver results and synthetic pixel checks. No movie names, account names or library paths are requested.

The diagnostic ZIP ends here. You can send the report by itself.

## Optional experiment with the driver's stereo outputs

First make sure ordinary 1080p24 works. If it does not, stop here. Leave the projector on **3D Auto** and start from the ordinary desktop. No custom resolution, registry edits or driver installation are required for this test.

1. Run **SyLC-HDMI-Test.cmd** from the extracted portable folder. It skips automatic placement for this session. Open an SDR 3D movie, select **MultiView** and enable **Frame-Packed Output**.
2. Move the small window onto the projector. The two stacked views are expected here.
3. Right-click the picture and choose **NVIDIA 3D Vision (Direct3D 9)** for a PC where that driver already works with another player. **Ctrl+Shift+F** chooses an enabled Windows stereo timing first, then NVIDIA D3D9Ex if Windows lists none. Direct3D 11 and DXGI can also be selected individually.
4. Confirm with **Enter** only if the projector reports 3D and both eyes look right. **Esc** returns to the preview. If the screen goes black, press **Esc**. The first unconfirmed picture has a 25-second timeout. There is also a separate startup timeout. **Space** pauses or resumes playback.

The native experiment targets SDR at 1920 × 1080 per eye and 23.976 or 24 Hz, on the same GPU as the renderer. SyLC gives the driver two views. The driver controls the HDMI packets. A successful presentation cannot by itself prove what reached the projector.

**F** still requests the original fullscreen path. On a PC set up for automatic frame packing it may request the tall desktop mode. Avoid that shortcut during the native trial. Launching the regular player directly restores its usual startup behaviour.

## What to report

Please include the diagnostic TXT, which menu item you tried, the projector's signal information, whether it switched to 3D automatically and what you saw through the glasses. From the player log, only the lines tagged `[HDMI]` and `[DISPLAY-SIGNAL]` around the attempt are useful. Check those lines before sharing. The full log may contain private filenames.

Four `bad=0` results mean the synthetic pictures survived the GPU transfers intact. They say nothing about HDMI signalling. An enabled Windows stereo switch alone cannot supply a missing mode. NVIDIA status −219 means a stereo/DirectX driver version mismatch and −140 means stereo did not initialize. Neither identifies a missing DLL by itself. [NVIDIA status codes](https://docs.nvidia.com/nvapi/group__nvapistatus.html) · [NVIDIA stereo API](https://docs.nvidia.com/nvapi/group__stereoapi.html) · [Windows stereo status](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/stereo-rendering-stereo-status-notifying)
