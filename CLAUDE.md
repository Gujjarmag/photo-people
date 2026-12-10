# Photo People: notes for Claude

A local Windows app: finds faces in the user's photos and videos, groups them into people, and shows a browser UI
(Python standard-library HTTP server on 127.0.0.1:8770, plain HTML/JS, SQLite).

## Installing it for someone

1. **Where:** keep the app in a permanent folder the user chooses (not Downloads or a temp folder). If they gave you a
   GitHub link, clone or download it there.
2. **Python:** 3.10-3.13. If none is found, install with `winget install -e --id Python.Python.3.12`, then open a new shell.
3. **Ask one question first:** "Has this PC ever crashed, frozen or shown a blue screen during games or heavy graphics
   work?" If yes, install with `-NoGpu`. Don't guess; the default (no flag) lets the app use the graphics card.
4. **Run the installer** from the app folder (it creates `.venv`, installs packages, downloads and checks the face
   models, makes a desktop shortcut):
   ```powershell
   powershell -ExecutionPolicy Bypass -File install.ps1          # add -NoGpu if step 3 said so
   ```
5. **Folders:** ask which folders hold their photos and videos (several are fine; subfolders are included). Either let
   them add the folders in the app (the Folders window opens on first start), or add them yourself, which also starts
   a scan. A scan can take hours for a big library, so run it in the background:
   ```powershell
   .venv\Scripts\python.exe scan.py --add "D:\Photos" "E:\Family videos"
   ```
6. **Start it:** the desktop shortcut, or `Start Photo People.bat`. It opens http://127.0.0.1:8770 in the browser.
   Tell the user: name people with "Who is this?", fix mistakes by ticking pictures and choosing "Move selected to…",
   Ctrl+Z undoes.

Never upload, copy or print anything from `data/`: it holds the user's faces, names and folder paths.

## Files

| File | What it is |
| --- | --- |
| `app.py` | the server: people, pictures, moves, undo, look-alike suggestions, folders, starts scans |
| `app.html` | the whole UI |
| `scan.py` | finds new photos/videos in the folders, detects and embeds faces; videos: one frame every 2 s, an appearance kept once |
| `group.py` | sorts only new faces into people (never touches named, moved or grouped faces) |
| `faces.py` | SCRFD detection + ArcFace embeddings; picks the fastest chip that matches the CPU's answers |
| `config.py` | data folder (`PHOTO_PEOPLE_DATA` env to override), port (`PHOTO_PEOPLE_PORT`), `data/settings.json` |
| `install.ps1` | installer; model SHA-256s are pinned there |
| `test_group.py` | self-check for grouping, no models needed: `.venv\Scripts\python.exe test_group.py` |

## Data (data/people.db)

- `photos`: one row per photo file; per video, one row for the file itself (`folder='video file'`, marks it done) plus
  one row per face appearance (`video_path`, `t` seconds, `path` = `<video>#t=<t>#<n>`, full image cut from the video on demand).
  A row with `error` is retried on the next scan.
- `faces`: `box` is `x1,y1,x2,y2` as 0..1 of the picture; `emb` 512 float32; `person_id` NULL = Unsorted, -1 = removed
  by the user ("Not this person", `removed_from` says from whom); `grouped=1` once group.py has seen it.
- `persons`: `name` NULL = unnamed group; `hidden=1` = not family / not a face.
- `undo_log`: snapshots for Undo; `skipped`: answers to "No" / "Skip" so they aren't asked again.

Duplicate files (same SHA-1) are shown as one picture; everything that compares faces skips faces in the same picture.
