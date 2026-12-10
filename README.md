# Photo People

Find everyone in your family photos **and videos**, on your own Windows PC. Photo People looks through the folders you
choose, finds every face, groups the faces into people, and lets you name them. Then pick a person and see every photo
they are in, and every moment they appear in a video.

Nothing leaves your computer: no account, no cloud, no upload. The app only reads your files; it never moves, renames
or deletes them.

## What it does

- **People list.** Everyone found, named people A to Z, with how many pictures each is in.
- **Photos and videos together.** Video faces show as stills; open one to see the frame, or play the video from that moment (with [VLC](https://www.videolan.org/), otherwise from the start).
- **"Who is this?"** Each time you open the app it shows one clear face nobody has named. Type a name, and other pictures that clearly look like the same person move with it.
- **"Is this the same person?" cards** on the start page: an unnamed face next to the named person it looks like. Yes or No.
- **Fix mistakes.** Tick pictures and move them to someone else, or move the open picture with M. Merge two groups that are the same person. "Re-check pictures" finds pictures that look more like someone else. Everything can be undone (Ctrl+Z).
- **One face per person per picture.** If a move would put someone in a picture twice, the other face goes to whoever it looks like most.
- **Show faces.** Outline the person's face on every small picture.
- Zoom (mouse wheel), rotate (R), duplicates shown once, "Show in folder".

## Install

You need Windows 10 or 11 and about 2 GB of free space for the app, plus a little for each photo found.

### The easy way: ask Claude

Give this repository's link to Claude (Claude Code or the Claude desktop app) and say *"install this for me"*. It
follows [CLAUDE.md](CLAUDE.md): sets up Python, downloads the face models, makes a desktop shortcut, and asks which
folders to look in.

### By hand

1. Install Python 3.12 if you don't have it: `winget install -e --id Python.Python.3.12`
2. Download this repository (green **Code** button, **Download ZIP**) and unzip it somewhere permanent, e.g. `Documents\Photo People`.
3. In that folder, right-click `install.ps1` and choose **Run with PowerShell**, or run:
   ```powershell
   powershell -ExecutionPolicy Bypass -File install.ps1
   ```
   Add `-NoGpu` if your PC has ever crashed or frozen under heavy graphics load.
4. Open **Photo People** from the desktop shortcut.

## Choosing your folders

The first time, the **Folders** window opens by itself. Click **Add a folder…** to pick one with the Windows folder
picker, or paste a path. Add as many as you like, now or later: folders inside them are included, and a scan starts by
itself each time you add one.

When you put new photos or videos into those folders later, open **📁 Folders** and press **Scan**. Only new files
are looked at, and only new faces are sorted into people, so names and corrections you made always stay. A folder on
a drive that isn't plugged in is simply skipped until it's back.

**Remove** a folder to stop looking in it. You'll be asked whether to also take its pictures out of the app; your files
are never touched either way.

How long a scan takes depends on your PC: roughly 1 to 2 seconds per photo, and about 5 minutes per 10 minutes of video,
on a recent laptop. You can keep using the app while it scans, close the window, or press **Stop**; the next scan carries on.

## Your graphics card, NPU and processor

The face models run on the fastest chip in your PC that gives exactly the same answers as the plain processor: an NPU
(on Intel Core Ultra / AI PCs), the graphics card (NVIDIA, AMD or Intel), or the processor itself. Each chip is tested
when a scan starts and skipped if its answers differ, so a bad driver makes things slower, never wrong. To never use
the graphics card, set `"use_gpu": false` in `data\settings.json` (or install with `-NoGpu`).

## Where your data is

Everything the app learns (faces, names, small thumbnails, your folder list) is in the `data` folder next to the app.
Back it up to keep your names. Deleting it starts over from scratch. `data\names_backup.json` is a plain list of the
names you gave, rewritten after each change.

## Optional: family-tree suggestions

If you keep an online family tree, a small file `tree_photos.py` next to `app.py` can supply its members
(`members()` returning `[{"name", "nameEn", "has_photo"}]`). The start page then suggests the clearest photo of each
named person whose tree entry has no picture yet. Without that file, this section doesn't appear.

## Credits and licence

- Face detection and recognition: [InsightFace](https://github.com/deepinsight/insightface) `buffalo_l` models (SCRFD and ArcFace).
  **The models are free for non-commercial use only**, under InsightFace's licence. They are downloaded by the installer, not included here.
- Runs on [OpenVINO](https://github.com/openvinotoolkit/openvino) and [ONNX Runtime (DirectML)](https://onnxruntime.ai/).
- The app's own code: MIT licence, see [LICENSE](LICENSE).
