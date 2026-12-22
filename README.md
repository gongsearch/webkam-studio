# WebKam Studio

A virtual camera for Linux (PipeWire) that puts you in front of another background - an image,
a video or your blurred room - and adds the studio touches of a modern video-call setup. Every
video app that can use a PipeWire or V4L2 camera sees it as a camera called **"WebKam Studio"**.

```
webcam ─► PipeWire camera node (MJPEG) ─► person detection (AI, optional empty-room plates)
                                                   │
                       background, light wrap, effects, overlays ◄─┘
                                   │
     PipeWire node "WebKam Studio" (pwcam-out helper: every resolution, the app picks) ─► your call app
```

**Features**

* **Background replacement** with images, videos, animated GIF/WebP, a solid colour or the
  blurred room (with an optional portrait look: depth of field and bokeh), light wrap and colour
  match so you look photographed in the scene, and backgrounds that change with the time of day.
* **Person detection** with Robust Video Matting (crisp hair and edges, on the GPU via
  ncnn/Vulkan), PP-HumanSeg v2 or MediaPipe - optionally combined with photos of your empty room
  ("plates"), made for a **height-adjustable desk**: it knows the desk height from the picture
  and can switch scenes when you stand up or sit down.
* **Studio effects:** reactions (hearts, confetti, fireworks, ... by button, KDE shortcut or hand
  gesture), Center Stage (keeps you framed), studio light, soft focus, low-light boost.
* **Presenting:** presenter overlay with your screen (you in front of it, or in a bubble), an output
  window to share in any call app, *be right back* card, lower third with your name, a mute
  badge while your microphone is muted, and short recordings (MP4, encoded on the GPU).
* **Scenes:** saved looks, switched by hand, by shortcut, or automatically per app.
* **Light control** for Logitech Litra lights: keeps your face evenly lit and follows the background.
* **KDE Plasma tray app** with a live preview to tune everything while it runs.

## Requirements

* Linux with **PipeWire** (and WirePlumber); KDE Plasma 6 for the tray app and the portal-based
  screen sharing of the presenter overlay (other desktops: the service works, the tray may not).
* Python ≥ 3.12, GStreamer 1.22+ with the base, good, bad (VA-API) and PipeWire plugins,
  PipeWire development headers (to build the `pwcam-out` helper).
* Optional: a GPU with Vulkan for Robust Video Matting (tested on an AMD Radeon iGPU), VA-API for
  hardware video decoding and recording, `pactl` (pipewire-pulse) for the mute badge,
  `lcli` from the litra-driver project for a Litra light.

On Arch / CachyOS:
```bash
sudo pacman -S base-devel python python-gobject python-numpy gstreamer gst-plugins-base \
    gst-plugins-good gst-plugins-bad gst-plugin-pipewire gst-plugin-va gst-libav libpipewire \
    pipewire-pulse noto-fonts noto-fonts-emoji xdg-user-dirs
# for the tray app (qt6-svg draws its icons, ffmpegthumbnailer makes the video thumbnails)
sudo pacman -S cmake extra-cmake-modules qt6-base qt6-svg kstatusnotifieritem kglobalaccel \
    ffmpegthumbnailer
```

## Installation

```bash
git clone https://github.com/gongsearch/webkam-studio ~/webkam-studio
cd ~/webkam-studio
python -m venv --system-site-packages .venv      # system-site for python-gobject (GStreamer)
.venv/bin/pip install -r requirements.txt
# optional: the chair filter and hand gestures - see requirements-optional.txt
# the virtual-camera helper (offers every resolution to the apps)
cc -O2 -o pwcam-out pwcam-out.c $(pkg-config --cflags --libs libpipewire-0.3)
cp webkam-studio.toml.example webkam-studio.toml   # then adjust it
```
Without `pwcam-out`, WebKam Studio falls back to GStreamer's `pipewiresink` (one fixed size).

Run it once in the terminal to see that it works, then as a service:
```bash
.venv/bin/python webkam_studio.py run -v          # Ctrl+C to stop
mkdir -p ~/.config/systemd/user
cp webkam-studio.service ~/.config/systemd/user/ && systemctl --user enable --now webkam-studio
```
The service file expects the project in `~/webkam-studio`; adjust `ExecStart` otherwise.

The tray app:
```bash
cmake -S tray -B tray/build -DCMAKE_INSTALL_PREFIX=$HOME/.local && cmake --build tray/build -j8
cmake --install tray/build      # ~/.local/bin/webkam-studio-tray; its menu has "Start at login"
```

**Models:** RVM (GPU, `models/rvm_mobilenetv3_512x288.ncnn.*`) and PP-HumanSeg v2
(`models/pphumansegv2_portrait_256x144.onnx`) come with the repository; the MediaPipe models,
the RVM ONNX model for the CPU fallback and the gesture model are downloaded on first use and
checksum-verified.

## Quick start

1. In your video app, pick the camera **"WebKam Studio"**. The real webcam only runs while an app
   uses it (or the tray's preview is open).
2. Open the tray app, pick a background (*Other image...* adds your own), and try the effects.
3. *Write to config...* keeps what you tuned.
4. Optional, for the best results with a fixed camera: lock exposure and white balance
   (`webkam_studio.py calibrate`) and record your empty room (`capture-sweep`, below).

## Empty-room plates (optional)

Plates are photos of your room without you. They are needed for `segmenter = "hybrid"`
(AI + plate comparison) and for the standing/sitting detection; RVM alone (`segmenter = "ml"`)
works without them.

### Capturing

**Recommended: one sweep covers every height.**

```bash
.venv/bin/python webkam_studio.py capture-sweep        # 10 s to leave, then records 60 s
```
After the bell, move the desk all the way down, then all the way up, and back, staying out of
the picture (reach the desk buttons from the side). The video is saved to
`backgrounds/sweeps/desk.avi`. WebKam Studio tracks how far the view shifts and writes one plate
per 5% of shift (`desk_00.png`, `desk_01.png`, …). Each plate is the median of 15 frames, so a
hand or arm that was briefly in view disappears. You can rebuild the plates later with other settings:
`webkam_studio.py build-plates backgrounds/sweeps/desk.avi --step 0.04`.

**Or capture single plates by hand.** Leave the camera's view completely. Capture one plate **per desk height you use**; most desks
have memory presets, so use one plate per preset:

```bash
.venv/bin/python webkam_studio.py capture-bg sit      # 5 s countdown, then 45 frames → backgrounds/sit.png
.venv/bin/python webkam_studio.py capture-bg stand
.venv/bin/python webkam_studio.py capture-bg mid      # optional: in-between height
```

Each capture writes `NAME.png` (median image) and `NAME.noise.png` (per-pixel noise). Noisy areas,
such as plant leaves or the lamp, then need a larger difference before they count as foreground.

## Backgrounds

Pick one in the tray app, put any `.jpg`/`.png` into this directory (the first one found is used
when nothing is set), or choose one explicitly:

```bash
.venv/bin/python webkam_studio.py run --replace office.jpg     # or '#203040', or 'blur'
```

`--image-blur 4` softens the replacement image like a camera's shallow depth of field, which makes
it look more like a real room behind you (2 = subtle, 4 = natural, 8 = strong). The blur is
applied once when the image loads, so it costs nothing per frame.

## Running

```bash
.venv/bin/python webkam_studio.py run -v
```

In your video app, select **"WebKam Studio"** as the camera. The real webcam is only switched on while
an app is using WebKam Studio (`--no-on-demand` keeps it on all the time).

**Resolutions:** WebKam Studio offers every size the webcam has (here 320×180 … 2560×1440, including
4:3 sizes, all at 30 fps); 1280×720 is the default for apps that don't ask. The app's choice
is logged (`client format: …`), and the webcam mode follows it: the smallest 16:9 mode that covers
the requested size is captured, at most `--capture-max 1600x896`, and the result is scaled to the
requested size. 4:3 requests are centre-cropped. `--modes 1280x720,1920x1080` limits the list.

* `--segmenter hybrid|plate|ml` picks the method. `hybrid` is the default; `ml` needs no plates
  (with RVM it uses the matte directly, see *Robust Video Matting*).
  With no plates at all, WebKam Studio falls back to `ml` by itself.
* `kill -USR1 <pid>` cycles the debug views: `composite → mask → diff → plate → split`.
  In `diff`, **red** = plate difference only, **green** = AI model only, **yellow** = both agree.
  The `split` view shows the frame, the aligned plate, the difference and the result,
  plus the current plate, shift and fit score.
* `kill -HUP <pid>` re-reads `webkam-studio.toml` and reloads the plates and the replacement image
  (after `capture-bg`). The log lists what changed; input, output, device, sizes, fps, light on/off
  and the node name still need a restart (the log says so). A broken file keeps the old settings.
* `snapshot` processes a single frame and writes PNGs to `./snapshot/`, which helps with tuning:
  `.venv/bin/python webkam_studio.py snapshot` (add `--thresh-low 8` etc. to experiment).

Run it as a service:
```bash
cp webkam-studio.service ~/.config/systemd/user/ && systemctl --user enable --now webkam-studio
```

Logs: `journalctl --user -u webkam-studio -f` (or `systemctl --user status webkam-studio`).
After changing settings: `systemctl --user reload webkam-studio` (no interruption; see above which
ones still need `systemctl --user restart webkam-studio`).

**Robustness:**
* if a client fails format negotiation, the virtual camera is rebuilt instead of the service dying;
* a watchdog (`--watchdog 10`) dumps all thread stacks to the log and exits if the main loop
  stalls; systemd then restarts the service;
* `kill -USR2 <pid>` dumps all thread stacks on demand;
* if another app holds the real webcam, WebKam Studio retries every 2 s.

Settings can be kept in `webkam-studio.toml`.

## Light control (Logitech Litra Glow / Beam)

With `light = "/path/to/lcli"` in `webkam-studio.toml` (`lcli` is the command-line tool of the
litra-driver project), WebKam Studio drives the light:

* **on and off with the camera:** on when an app starts using WebKam Studio (at the last values),
  off when the camera goes off and when WebKam Studio stops;
* **closed loop:** about once a second it measures the skin pixels in the head area of the person
  the AI detects, and nudges the light's brightness (±4% per step) and colour temperature
  (±150 K per step, 2700–6500 K). The face then keeps the brightness and warmth learned by
  `calibrate` (`light_target = "brightness,R/B"`), whatever the daylight does;
* **off when not needed:** if the light is at 1% and the face is still too bright for 10 s, it
  switches off, and comes back on when it gets darker (`--no-light-auto-off` disables this);
* `calibrate` sets the light to 50% / 4600 K first, so exposure is locked with the light included
  and the controller has room both ways. `capture-sweep` and `capture-bg` switch the light on as
  well, so the plates look like they do in use;
* `lcli` cannot read the light's state, so the last values are kept in `~/.cache/webkam-studio/light.json`;
* `-v` logs every step: `light: face Y 158/162 R/B 1.41/1.40 -> 30% 5300 K`.

If something else already switches the light with the camera (a script watching `wpctl status`,
for example), turn that off: two controllers would fight.

## Tray app (live tuning)

`tray/` is a small KDE Plasma tray app (Qt 6 + KStatusNotifierItem) that
tunes the running service over D-Bus (`io.github.webkam_studio`, the service's `--control`, on by
default):

* window: live preview (result, mask, evidence, plate, or all four - only in the window), status
  (resolution the apps get, fps, segmentation time, plate, light), a background picker with
  thumbnails (recently used first - also images from other folders and colours, kept in
  `~/.config/webkam-studio-tray/` -, then the WebKam Studio folder, the blurred
  room, other image..., solid colour...; right-click takes any but the current one out of the
  list - images of the WebKam Studio folder are only hidden, using one again brings it back), image
  and room blur, AI model, chair filter on/off and its
  threshold, the detection sliders (advanced ones behind a checkbox), in five tabs
  (Background, Effects, Presenting, Scenes, Person detection); the Effects tab has the reactions, gestures, Center
  Stage, portrait look and studio light (see [Effects](#effects)). Changes apply at once.
  *Turn the camera on for the preview* (on by default): while the window is open the tray counts
  as a viewer (D-Bus `Watch`, renewed every second), so camera and light run as in a call even
  when no app uses WebKam Studio; after closing, the camera goes off with the usual idle delay.
* **From config** goes back to `webkam-studio.toml`; **Defaults** sets the detection sliders to the
  built-in defaults; **Write to config...** shows the changed values, then writes them into
  `webkam-studio.toml` (comments stay, commented-out keys are filled in in place, a backup is kept).
* tray menu: scenes, be right back, show my name, presenter overlay, reactions & effects (each also a KDE global shortcut), background (the same list with small thumbnails), model, chair filter, output view (what the apps get), restart the
  service, start at login. The icon is grey while no app uses the camera.

Build and install (needs cmake, extra-cmake-modules, Qt 6, KF6 StatusNotifierItem and GlobalAccel):

```sh
cmake -S tray -B tray/build -DCMAKE_INSTALL_PREFIX=$HOME/.local && cmake --build tray/build -j8
cmake --install tray/build      # ~/.local/bin/webkam-studio-tray
```

D-Bus methods (arguments and results are JSON strings, unless noted):

| Method | What it does |
|---|---|
| `GetState` | settings, status, defaults, scenes, recent errors |
| `Set '{"temporal": 0.6}'` | change settings live (checked; refused values give a D-Bus error) |
| `Reload` | back to the values in `webkam-studio.toml` |
| `Save 'true'` / `Save 'false'` | dry run (list the changes) / write them into `webkam-studio.toml` |
| `Watch <seconds>` (double) | count as a viewer for that long: camera and light run |
| `GetPreview <width> <view>` (int, string) | a JPEG of the current picture (`composite`, `mask`, `diff`, `plate`, `split`) |
| `React <name>` | play a reaction (hearts, confetti, ...) |
| `SaveScene '{"name": "Work", "apps": ["zoom"]}'` | the current look becomes a scene |
| `ApplyScene <name>` / `DeleteScene <name>` | switch to / remove a scene |
| `ChooseScreen` | pick the screen or window for the presenter overlay (portal dialog) |
| `Record <start\|stop\|toggle>` | short MP4 recordings into your Videos folder |

Example:
`gdbus call --session --dest io.github.webkam_studio --object-path /io/github/webkam_studio --method io.github.webkam_studio.Control.Set '{"image_blur": 3}'`

## Moving backgrounds (videos, animated images)

`replace` (or the tray's picker / *Other image...*) also takes a **video** (`.mp4 .m4v .mkv .webm
.mov .avi .ogv`) or an **animated GIF / WebP** (`animated.py`):

- Videos are decoded by GStreamer on their own thread with the GPU's VA-API decoder (H.264, H.265,
  VP9 here), converted and scaled on the GPU (`vapostproc`), so only the finished frame is copied:
  about 0.3 CPU cores for a 1080p video at 30 fps (0.95 cores without the GPU steps). With
  `image_blur` the GPU delivers a quarter-size frame that is blurred and scaled up - no extra cost.
- Animated images are decoded once into memory (at most 400 MB) and play at their own frame timing.
- Both loop endlessly; a video dissolves from its last frame into its start (0.5 s), so the jump
  is not visible. They play only while the camera is on and go on from where they stopped.
  `background_paused = true` (tray: *Pause the video / animation*) holds the current frame.
- The tray shows a still (via `ffmpegthumbnailer`, cached in `~/.cache/webkam-studio-tray/`) with a
  play mark; reactions and the other effects work on top as usual.

Tips: calm, slow loops work best in calls (rain on a window, a city at night, a fireplace);
1080p is plenty - 4K only costs decoding.

## Robust Video Matting (`model = "rvm"`)

A matting model (MobileNetV3, ONNX, GPL-3.0, downloaded once from the project's GitHub
release) with memory between frames: crisper hair and edges than PP-HumanSeg, and on the
recorded chair clip it left the chair out better (0.1 % of the chair area kept on average vs.
0.7 %). **On the GPU** (Vulkan through ncnn, fp16) when `models/rvm_mobilenetv3_512x288.ncnn.*`
exist - they are made from the ONNX model by `tools/convert_rvm_ncnn.py` (needs a separate
environment with the converters, see the script). On the Radeon iGPU here a frame takes ~33 ms
like on the CPU, but only ~8 ms of CPU time instead of ~120 ms: the whole service runs at
about 1.9 cores at 30 fps with RVM, against ~2.2 with PP-HumanSeg and ~5 with RVM on the CPU.
(The GPU's fp32 path gives wrong mattes on RADV, so it is fp16 throughout.) Without ncnn or
Vulkan it falls back to onnxruntime on 4 CPU threads. The model runs at most 15x a second in the
background (each frame takes the newest matte, nothing waits for it); with automatic quality,
level 1 makes that 10x a second, and on the CPU path level 2 hands over to PP-HumanSeg until
there is room again.

**RVM alone** (`segmenter = "ml"`): on the recorded chair clip it kept the chair out as well as
the hybrid (0 % kept either way), with slightly calmer edges and about 0.8 cores less. In this
mode the matte is used as it is - only stray specks away from you are removed and a light
temporal blend (at most `temporal` 0.25) smooths the steps between the 15 runs a second; no
thresholding, hole filling or guided filter, which would cut hair back to a hard edge. The plate,
chair filter and edge settings then do nothing (the tray greys them out). Things held in the hand
were the plates' strength - if a cup or headset flickers, go back to `segmenter = "hybrid"`.

## Studio features (`studio.py`, `screencast.py`)

- **Blend me in** (`light_wrap = 0.5`, 0–1): light wrap and colour match - the background's light
  spills a little over your edges, your colours lean towards the scene's. Works only around you.
- **Low light** (`low_light = "auto"` / `"on"` / `"off"`): when the picture is dark (mean
  brightness below ~80), noise is averaged out where nothing moves and the shadows are lifted.
- **Light follows the background** (`light_follow = 0.5`): the Litra's targets shift with the
  background - warmer light for a warm scene, a little brighter for a bright one (videos: checked
  every 2 s). Off for the blurred real room and while presenting.
- **Be right back** (`brb = true`, tray menu / KDE shortcut): a card ("Be right back, since
  14:05") over the strongly blurred background, or the frozen picture with a small badge
  (`brb_style = "freeze"`). `brb_auto = 30` shows it after 30 s without you and goes back when
  you return. `brb_text` and `brb_subtext` (`{time}` = when it started, empty = no second line)
  change the text, e.g. `brb_text = "Gleich zurück"`, `brb_subtext = "seit {time} Uhr"`.
- **Lower third**: your name (`lower_third_name`, from your user account) and a second line
  (`lower_third_title`) slide in at the bottom for `lower_third_seconds`; *Show my name* in the
  tray menu, a KDE shortcut, `React lower_third`, or `lower_third_auto = true` at every camera start.
  `lower_third_always = true` (tray: *Keep it shown*, tray menu *Keep my name shown*, also a
  shortcut and part of scenes) keeps it up the whole time: it slides in once and stays, name and
  title changes apply at once, switched off it slides out. `lower_third_color = "#28a0ff"` (tray:
  *Line colour*, also part of scenes) is the colour of the line at its left.
- **Presenter overlay** (`presenter = "large"` / `"small"`): your screen through KDE's screen
  sharing (the first time KDE asks which screen or window; the choice is remembered in
  `~/.cache/webkam-studio/screencast.token`, *Share another screen or window...* asks again).
  While a new screen or window is being chosen (or the capture restarts), the card from *Be right
  back* is shown with its own text: `switch_text` / `switch_subtext` ("One moment, please" /
  "switching the screen"). *Large*: the screen is the background, you stand in front of it (`presenter_size`,
  `presenter_position` left/right/centre). *Small*: the screen fills the picture, you are in a
  round bubble (`bubble_size`, a corner). In the tray's preview you can drag the bubble (or
  yourself, in large mode) to another corner; it glides there.
  **Output window** (tray: Presenter overlay → *Output window for screen sharing*, or the button in
  the Presenting tab): while it is open the overlay goes into that window in 1920×1080
  (`window_size`) and the camera sends your normal picture again. Share the window in your call
  app's screen sharing - sharp text, and you stay in your camera tile. Frames reach the window
  through `$XDG_RUNTIME_DIR/webkam-studio-window` (shared memory, private to you); you can drag the bubble in the window too. Reactions
  play across the whole window (the bubble itself stays clean), *Be right back* and the lower third
  show in both outputs. Without the window the camera picture follows exactly the same rules (it is the same picture
  at the camera's size). The screen is captured at the size it is shown at - the window's while it is open,
  else the camera's - and switching renegotiates the running capture instead of restarting it, so
  opening or closing the window shows no gap; the window picture is made in its own thread (15 fps while reactions
  run or the CPU is short, else up to 30) so the camera keeps its 30 fps. Capture runs only while the camera is on, at 15 fps.
- **Scenes** (`scenes.toml`, tray tab *Scenes*): named sets of background, effects, light and
  presenting. Apply from the window, the tray menu or a KDE shortcut (one per scene). *Apps...*
  makes a scene switch on by itself when that app starts using the camera (part of the name is
  enough; the apps seen so far are listed). D-Bus: `SaveScene '{"name": "Team", "apps": ["teams"]}'`,
  `ApplyScene Team`, `DeleteScene Team`.
- **Automatic quality** (`auto_quality = true`): every 5 s the frame rate and the time per frame
  are checked. When frames are lost to the CPU (not to a slow camera), the effects get lighter in
  two steps - 1: no low-light, gestures 3/s; 2: also no light wrap, no portrait blur, no chair
  filter - and come back after 30 s with room to spare. The tray shows the level.
- **Microphone muted** (`mute_indicator = "top-left"`, `micmute.py`): a small frosted badge with a
  crossed-out microphone in that corner (both outputs) while the default PipeWire microphone is
  muted - KDE's mic-mute key or the volume applet. Event driven (`pactl subscribe`), no polling.
  `mute_sources = ["dect_headset_mic"]` adds sources whose mute counts too (e.g. a headset's own
  mic). A mute button inside Teams or Zoom is not visible to the system and cannot be shown.
- **Soft focus** (`soft_focus = 0.4`, 0..1, tray *Effects*): edge-preserving smoothing (bilateral,
  half resolution) on skin-coloured parts of the head only; eyes, brows, glasses and hair stay
  sharp. 3–5 ms per frame while on; off at automatic quality level 2.
- **Record a clip** (`recorder.py`; tray *Presenting*, tray menu, KDE shortcut "Record a clip";
  D-Bus `Record start|stop|toggle`): what others see - the output window's picture while it shows
  the presenter overlay, else the camera picture - with the default microphone
  (`record_audio = false` for none) into `~/Videos/WebKam Studio <date> <time>.mp4` (`record_dir`).
  H.264 on the GPU (VA-API `vah264enc`, else x264), AAC sound, fragmented MP4 (plays even if
  WebKam Studio stops abruptly). A recording keeps the camera on, also when no app uses it.
- **Backgrounds by time of day** (`time_backgrounds = ["07:00=morning.jpg", "17:30=evening.mp4"]`,
  tray *Background > Time of day...*): at each time the background switches by itself (the Litra
  follows the new background as usual); a background picked by hand stays until the next time.
  Checked every 10 s, also while the camera is off.
- **Standing or sitting** (`automation.py`, tray *Scenes*): the camera sits on the desk, so the
  room behind you moves in the picture with the desk height. Once a second the background (you
  masked out) is compared with the capture-sweep plates, which run from the lowest (0) to the
  highest desk position (~1.3 ms); from `standing_from` (default: the upper half) on you count as
  standing, after three agreeing looks. `sitting_scene` / `standing_scene` switch to a scene when
  that changes (e.g. a closer Center Stage zoom when standing). Only while the camera is on.

Cost at 720p here: everything on together (portrait look, studio light, blend-in, lower third,
low light) 30–35 ms per frame on the presenter thread - at the limit, which is what the automatic
quality is for; with a background image and the usual effects ~18 ms.

## Effects

Made for WebKam Studio (`effects.py`); everything is drawn live, with depth from the person mask: part
of the hearts and balloons, the fireworks and the laser show pass *behind* you.

- **Reactions** (a few seconds each): hearts, thumbs up/down, balloons, confetti, fireworks
  (the room goes dark), rain (the room clouds over), laser show, a rocket that flies past
  behind you, and emoji reactions - laughing, love it, wow, sad, applause, fire, party,
  thanks, wave, 100, thinking - each with its own motion (shake, heartbeat, stamp, wave...),
  some with small copies flying up. Everything that flies in starts fully outside the picture. Start them from the tray
  (window tab *Effects*, or the menu *Reactions & effects*), a KDE global shortcut, a hand
  gesture, or from a script:
  `gdbus call --session --dest io.github.webkam_studio --object-path /io/github/webkam_studio --method io.github.webkam_studio.Control.React confetti`.
  They only play while the camera is on.
- **Hand gestures** (`gestures = true`, MediaPipe gesture recognizer, ~6 checks/s, about 0.2
  CPU cores while the camera is on; `models/gesture_recognizer.task` is downloaded on first
  use). Hold still for about half a second; a gesture fires once until the hands go down:
  thumb up / down, both thumbs up = fireworks, both thumbs down = rain, victory sign =
  balloons, with both hands = confetti, heart with both hands = hearts, both hands with thumb,
  index and little finger out = laser show. Needs the mediapipe package
  (`.venv/bin/pip install --no-deps mediapipe absl-py matplotlib`; its opencv dependency is
  not wanted next to OpenCV 5).
- **Studio light** (`studio_light = 0.6`, 0–1): lifts and evens out your face (a soft spot on
  the head), dims the room and adds a vignette.
- **Center Stage** (`center_stage = true`, `center_stage_zoom = 1.6`): head-and-shoulders
  framing that follows you with a spring (dead zone against jitter, ~0.6 s to settle). Only
  you are zoomed, the background image stays.
- **Portrait look** (`portrait = true`, with `replace = "blur"`): instead of an even blur,
  the room is blurred more the farther it is from you, you are cut out before blurring (no
  halo) and bright spots become bokeh discs. `blur` sets the strength.

Cost at 720p on this machine: 3–19 ms per frame on the presenter thread (rain/balloons the
most), so 30 fps stay. **KDE shortcuts:** every reaction and the four switches are listed in
System Settings > Keyboard > Shortcuts > *WebKam Studio* (no keys preset, to avoid clashes).

## Models

`--model` picks the AI person model (set in `webkam-studio.toml`). Measured on the development
setup (time per frame on the CPU, chair area kept, person kept):

| `--model` | model | per frame | office chair counted as person* | person kept* |
|---|---|---|---|---|
| `landscape` (default) | MediaPipe selfie segmenter, 256×144 | 4.4 ms | 68% | 99.8% |
| `square` | MediaPipe selfie segmenter, 256×256 | – | – | – |
| `pphumanseg` | PaddleSeg PP-HumanSeg v2 portrait, 256×144 | 7.8 ms | 23.5% | 98.2% |
| `pphumanseg-v1` | PP-HumanSeg v1, OpenCV model zoo, 192×192 | 10.1 ms | 29.7% | 97.8% |

\* model alone, on 7 live frames with the mesh office chair behind the head. Through the whole
hybrid pipeline: chair visible 37.7% (MediaPipe), 9.5% (PP-HumanSeg), 9.3% (MediaPipe + veto),
6.1% (PP-HumanSeg + veto); flicker is lowest with PP-HumanSeg. Hence `model = "pphumanseg"` and
`veto = "off"` here: PP-HumanSeg alone matches MediaPipe + veto without the veto's ~0.6 cores.

All are Apache-2.0 and run in OpenCV (no extra runtime). The MediaPipe and v1 models are
downloaded automatically and checksum-verified. **PP-HumanSeg v2** is only published in
Paddle's format; the converted model comes with this repository (`tools/convert_pphumanseg.py`
reproduces it (instructions in the script; needs a
Python 3.12 environment with Paddle, about 1 GB, only for the conversion). The result is
byte-identical (sha256 is checked)). If the file is missing, WebKam Studio falls back to `landscape`.

### Fine-tuning PP-HumanSeg on your room (`pphumanseg-tuned`)

The model can be taught that the office chair is background. CPU only, a few minutes per run;
no GPU needed (the model is small: ~0.1 GFLOP per image).

1. Record (camera must be free, i.e. close OBS; the light is used as in a call):
   `webkam_studio.py capture-training chair` - the empty chair in many positions, step out of view
   in between (frames with someone in view are skipped automatically);
   `webkam_studio.py capture-training person --duration 150` - you in the chair: talk, turn, lean
   back against the headrest, lean sideways, stand up and sit down, change the desk height.
   More clips (other clothes, daylight / evening) make it more robust; they all go to
   `backgrounds/training/`.
2. Labels: `.venv/bin/python tools/make_training_set.py` - the hybrid pipeline with the chair
   veto plus the multiclass model label every pixel as you / background / unsure. The empty-room
   sweep video and the empty-chair clips count as pure background.
3. Train (separate Python 3.12 environment with CPU PyTorch, see the script's header):
   `nice <venv>/bin/python tools/finetune_pphumanseg.py`. It reports, on held-out frames, how
   much of what the original model wrongly took for a person (the chair) is still taken, and
   how much of you is kept; it keeps the best checkpoint and writes
   `models/pphumansegv2_portrait_256x144_tuned.onnx`.
4. `model = "pphumanseg-tuned"` in `webkam-studio.toml`, then `systemctl --user reload webkam-studio`.
   Back to the original: `model = "pphumanseg"`.

Result of the first run (2026-12-21; 1277 frames of you, 298 empty chair, 154 empty room,
1500 steps, 25 min on the CPU), tested on the 78 frames from the morning (other session, chair
clearly behind the head, not in the training): model alone, chair counted as person 26.0% ->
21.8%, person core 98.1% -> 97.5%; whole pipeline unchanged (chair visible 5.6% -> 5.5%,
flicker 0.54% -> 0.46%). So the original PP-HumanSeg with today's learned plates is already at
the floor; the tuned model is not worth switching to. More chair-behind-you footage (leaning
back, turning, other clothes, other light) would be the next thing to try.

## How it works

1. **Plate selection and alignment:** phase correlation gives a rough shift, and ECC refines it.
   Both use only pixels that the last frame classified as background. A full search over all
   plates runs every 5 s, or right away when the background stops matching (the desk is moving).
   A cheap refinement runs every 10 frames. `--motion affine` also handles zoom and tilt.
2. **Brightness compensation:** per-channel gains from background pixels absorb auto-exposure and
   white-balance drift.
3. **Difference:** in YCrCb, colour counts double compared with brightness. Each pixel is compared
   with the *min/max of its neighbourhood* in the plate, which tolerates misalignment of
   ±2 px. Soft shadows (darker but same colour) are mostly ignored.
4. **AI model and fusion (hybrid):** the MediaPipe selfie segmenter (landscape, 256×144, about 3 ms,
   Apache-2.0) runs in OpenCV's own TFLite loader, so there is no extra dependency. It is
   downloaded to `models/` on first use and its checksum is checked. The two results are
   combined by weighing each source's confidence (log-odds; `--ml-weight 1.5`, `--plate-weight 1`):
   * where the model is confident, it wins. That fills camouflaged areas (dark shirt in front of
     dark furniture) and drops moved furniture (your office chair);
   * where the model is unsure (edges, hair, things you hold), the sharper plate difference decides;
   * the framed photo of a person on the cabinet stays background, because the plate says so
     clearly and the model hardly reacts to it;
   * while the desk moves and the plates don't line up yet, the model takes over.
   The model's person area also guides plate alignment, so the first frame already picks the
   right plate.
5. **Mask cleanup:** opening and closing, keeping the largest blob(s), filling small holes, a guided
   filter for soft edges, and temporal smoothing. The mask is computed at 480 px width; the
   composite is full resolution. `--edge-low 0.3 --edge-high 0.9` tightens the soft edge, which
removes the light halo of wall colour around the hair.

6. **Veto model for things next to you** (`--veto auto|multiclass|off`): the fast model counts
   the office chair's headrest as part of you, and the see-through mesh looks like the wall to the
   plate comparison. A second model, MediaPipe's *multiclass* selfie segmenter (background, hair,
   body skin, face, clothes, others; Apache-2.0), leaves the chair out. It is ~30× slower, so it
   runs on its own thread 3×/s (`--veto-fps`, ~0.2 cores per run per second, about 0.6 cores
   in total) and is used only as a veto:
   * where it is ≥ 0.8 sure of "background", the fast model becomes neutral and the plate decides;
     from 0.85 on, the fast model is overruled;
   * pixels that changed since the frame it saw (`--veto-motion 12`) are left alone, so its lag
     never cuts into you while you move;
   * measured on live frames: chair 74% → 12% visible (16% → 8%, 58% → 32% in other frames);
     your head and body stay ~99%. A dark shoulder the model half-misses (0.71) stays.
   * it gets the unblurred frame: even a slight blur drops its chair confidence from 0.88 to 0.49.
   It needs the LiteRT runtime (`pip install ai-edge-litert`, ~55 MB); `auto` uses it when
   installed. The model (16 MB) is downloaded to `models/` and checksum-verified.
7. **Self-calibration while running:**
   * **Plate learning** (`--plate-update 60`, seconds; `0` = off): background pixels that the
     plate, the model and the mask all agree on are slowly blended into the active plate, and its
     noise map learns the real per-pixel noise. Daylight changes and moved objects are absorbed.
     The scene is learned, not the lighting: the current brightness/colour gains are taken out
     first, so the parts hidden behind you don't keep an old light and leave a two-tone plate.
     **What was learned is saved** to `backgrounds/learned/` (every 5 min, when the camera goes off
     and at exit; `--save-learned 0` turns that off) and loaded at the next start; the log shows
     `desk_00 (learned)`. A learned plate is ignored once its original is newer (after a new
     `capture-sweep`). To go back to the captured plates, delete `backgrounds/learned/` while
     the service is stopped.
   * **Regional brightness** (`--gain-grid 6x4`, `0` = off): a 6×4 grid of colour gains instead of
     one, for uneven light (window side brighter).
   * **Noise-adaptive thresholds** (`--adaptive-thresholds`, default on): the thresholds follow the
     95th percentile of the difference in areas the AI model calls background. They go up when the
     picture gets noisy (low light, gain) and down when it is clean. Without the model they only go up.
   The status line shows the current offset (`thr+1.2`).
   * **Objects next to you** (`--keep-attached 0.12`, default off): within that band around the
     person, the plate decides alone, so solid things that touch you (headset, mug) stay visible
     instead of being vetoed by the AI model. It does *not* help with the mesh office chair (see-through, looks like the wall); the veto
     model above handles that.
8. **Threads:** the camera decode (GStreamer), the AI model (alongside the plate comparison), the veto model,
   plate alignment and the full plate search, the self-calibration, the output (compose, scale,
   convert, hand to PipeWire) and the light control each run on their own thread. All state
   changes happen on the main thread. `--threads 2` sets OpenCV's own worker threads (4 was not
   faster here but cost ~0.7 cores more).

Measured here (hybrid): segmentation about 18 ms per frame (p99 23 ms); a steady 30 fps; about
1.3 CPU cores at 720p and 1.8 at 1080p output.

## Notes on cameras (developed with a Poly Studio P5)

* **PipeWire input: ask for MJPEG.** The PipeWire/libcamera node for the P5 has every size as
  MJPEG (up to 2560×1440; 30 fps, 24 fps for 1080p and 1440p), but uncompressed YUY2 only up to
  640×480: USB bandwidth. An app that asks the node for raw video therefore gets 640×480 at most.
  In OBS, pick the MJPG format in the PipeWire camera source. WebKam Studio asks for MJPEG
  (`--input pipewire`, set in `webkam-studio.toml`; `--input v4l2` reads the device directly).
* **libcamera switches auto exposure back on when a stream starts,** also when *another* app
  opens the camera. WebKam Studio applies `camera_controls` again after its first frame and then checks
  them every 10 s, re-applying them if something reset them (logged as "camera controls were reset").
* **OBS with a 4K canvas costs WebKam Studio frames:** while OBS was rendering, WebKam Studio delivered
  22–26 fps; with OBS closed it is a steady 30 fps (segmentation ~17 ms, with or without the veto
  model). The verbose status line (`-v`) shows the split: frame wait, segmentation, rest.
* **The 1920×1080 and 2560×1440 modes see a wider field** (full sensor, about 15% wider) than the
  modes up to 1600×896, which all show the same field as the plates. Hence `--capture-max 1600x896`.
  Pan/tilt settings (e.g. from a udev rule) visibly shift only those two large modes. Picture
  settings applied outside WebKam Studio (gamma, contrast, ...) are part of the look the plates
  were recorded with: keep them as they were when you captured.
* **`videoconvert` → `pipewiresink` drops to about 3 fps,** because of buffer-pool negotiation.
  It is fixed with `identity drop-allocation=true`.

## Tips and ideas

* **Lock exposure and white balance** (`webkam_studio.py calibrate`): sit at the desk as usual and
  run it while nothing uses the camera (about a minute). It finds fixed values that reproduce what
  automatic mode produces and writes `camera_controls` and `color_gains` into `webkam-studio.toml`;
  they are applied every time the camera opens. Some cameras cannot reach neutral white in manual
  mode - then calibrate adds fixed software gains (`color_gains = "B,G,R"`, ~1 ms per frame).
  Re-run it when the room lighting changes for good, then capture the plates again.
* **Plates per desk preset and lighting** (`sit-day`, `sit-evening`, `stand-day`, ...) are
  picked automatically in hybrid mode.
* **Apps without PipeWire camera support** (Zoom, Teams desktop, Chrome without a flag): load
  v4l2loopback and pass `--v4l2-out`:
  ```bash
  sudo pacman -S v4l2loopback-dkms
  sudo modprobe v4l2loopback video_nr=10 card_label="WebKam Studio" exclusive_caps=1
  .venv/bin/python webkam_studio.py run --v4l2-out /dev/video10
  ```
  Firefox (`media.webrtc.camera.allow-pipewire`), Chrome/Chromium
  (`chrome://flags/#enable-webrtc-pipewire-camera`) and OBS ("PipeWire Video Capture") use the
  PipeWire node directly.
* Ideas: read the desk height from motorised desks that report it (Linak, IKEA Idåsen via BLE)
  instead of from the picture; larger matting models on stronger GPUs.

## License

Copyright © 2026 The WebKam Studio authors.

WebKam Studio is free software under the **GNU General Public License v3.0 or later** (see
[LICENSE](LICENSE)); every source file carries an `SPDX-License-Identifier: GPL-3.0-or-later`
header.

Models in `models/` and the ones downloaded on first use keep their own licences:

| Model | Source | Licence |
|---|---|---|
| Robust Video Matting (MobileNetV3), incl. the ncnn conversion | [PeterL1n/RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting) | GPL-3.0 |
| PP-HumanSeg v2 portrait (converted to ONNX) | [PaddlePaddle/PaddleSeg](https://github.com/PaddlePaddle/PaddleSeg) | Apache-2.0 |
| PP-HumanSeg v1 | [OpenCV model zoo](https://github.com/opencv/opencv_zoo) | Apache-2.0 |
| MediaPipe selfie segmenter, multiclass segmenter, gesture recogniser | [Google MediaPipe](https://ai.google.dev/edge/mediapipe) | Apache-2.0 |
