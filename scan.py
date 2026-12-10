"""Look through your folders for photos and videos and find the faces in them.

    python scan.py                    scan every folder in data/settings.json (new files only)
    python scan.py --add "D:\\Pics"    add one or more folders, then scan

Safe to stop and run again: files already done are skipped, and nothing is ever deleted or changed on your disk.
A file named STOP in the data folder stops it cleanly. When it finishes, new faces are grouped into people (group.py).
"""
import argparse, hashlib, io, json, os, sqlite3, sys, time
import numpy as np
import cv2
from PIL import Image, ImageFile, ImageOps
import pillow_heif
import config
from faces import FaceEngine, face_quality

pillow_heif.register_heif_opener()
ImageFile.LOAD_TRUNCATED_IMAGES = True   # a photo cut short (bad copy or recovery) still shows its faces; the rest is grey
Image.MAX_IMAGE_PIXELS = None
PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".heic", ".heif", ".webp"}
VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".m4v", ".mpg", ".mpeg", ".wmv", ".3gp", ".mts", ".m2ts", ".vob", ".webm", ".flv"}
WORK = 1600      # longest side used for finding faces in a photo
THUMB = 480
MIN_FACE = 36    # px; smaller faces are too blurry to recognise
STEP = 2.0       # seconds between the video frames looked at
GAP = 6.0        # a face seen again within this many seconds in a video is the same appearance

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos(id INTEGER PRIMARY KEY, path TEXT UNIQUE, folder TEXT, size INTEGER, mtime REAL,
  taken TEXT, width INTEGER, height INTEGER, sha1 TEXT, n_faces INTEGER, error TEXT, thumb BLOB,
  video_path TEXT, t REAL, rot INTEGER);
CREATE TABLE IF NOT EXISTS faces(id INTEGER PRIMARY KEY, photo_id INTEGER, box TEXT, face_px INTEGER, det_score REAL,
  quality REAL, frontal REAL, emb BLOB, crop BLOB, person_id INTEGER, removed_from INTEGER, grouped INTEGER);
CREATE TABLE IF NOT EXISTS persons(id INTEGER PRIMARY KEY, name TEXT, cover_face INTEGER, hidden INTEGER DEFAULT 0);
CREATE INDEX IF NOT EXISTS ix_faces_photo ON faces(photo_id);
CREATE INDEX IF NOT EXISTS ix_faces_person ON faces(person_id);
CREATE INDEX IF NOT EXISTS ix_photos_sha ON photos(sha1);
"""


def connect():
    con = sqlite3.connect(config.DB, timeout=60)
    con.execute("PRAGMA journal_mode=WAL")   # the app can keep reading while a scan writes
    con.executescript(SCHEMA)
    return con


def status(**s):
    tmp = config.STATUS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({**s, "time": time.time()}, f)
    os.replace(tmp, config.STATUS)


def jpeg(im, q):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return b.getvalue()


def taken_date(im):
    try:
        ex = im.getexif()
        d = ex.get_ifd(0x8769).get(36867) or ex.get(306)   # DateTimeOriginal, else DateTime
        if d and d[:4].isdigit() and d[:4] != "0000":
            return d[:10].replace(":", "-") + d[10:19]
    except Exception:
        pass
    return None


def load_photo(data):
    im = Image.open(io.BytesIO(data))
    taken = taken_date(im)
    if im.format == "JPEG":
        im.draft("RGB", (WORK, WORK))   # decode big camera JPEGs at reduced size: much faster
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((WORK, WORK), Image.LANCZOS)
    return im, taken


def faces_of(eng, im):
    """PIL RGB image -> [(box, score, kps, chip, emb, quality, frontal)]"""
    bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    dets = [d for d in eng.detect(bgr) if d[0][3] - d[0][1] >= MIN_FACE and d[1] >= 0.6]
    chips = [eng.align(bgr, k) for _, _, k in dets]
    embs = eng.embed(chips)
    out = []
    for (box, score, kps), chip, e in zip(dets, chips, embs):
        q, fr, _ = face_quality(box, score, kps, chip)
        out.append((box, score, kps, chip, e, q, fr))
    return out


def face_row(im, box, score, e, q, fr):
    w, h = im.size
    x1, y1, x2, y2 = box
    m = (y2 - y1) * 0.35   # margin so the crop shows the whole head
    crop = im.crop((max(0, x1 - m), max(0, y1 - m), min(w, x2 + m), min(h, y2 + m)))
    crop.thumbnail((160, 160), Image.LANCZOS)
    return (f"{max(0, x1) / w:.4f},{max(0, y1) / h:.4f},{min(w, x2) / w:.4f},{min(h, y2) / h:.4f}", int(y2 - y1),
            score, q, fr, e.astype(np.float32).tobytes(), jpeg(crop, 85))


def add_faces(con, pid, rows):
    con.executemany("INSERT INTO faces(photo_id, box, face_px, det_score, quality, frontal, emb, crop) VALUES(?,?,?,?,?,?,?,?)",
                    [(pid, *r) for r in rows])


def scan_photo(eng, con, p, st):
    data = open(p, "rb").read()
    im, taken = load_photo(data)
    found = faces_of(eng, im)
    th = im.copy(); th.thumbnail((THUMB, THUMB), Image.LANCZOS)
    with con:
        pid = con.execute("INSERT INTO photos(path, folder, size, mtime, taken, width, height, sha1, n_faces, thumb) "
                          "VALUES(?,?,?,?,?,?,?,?,?,?)",
                          (p, os.path.basename(os.path.dirname(p)), st.st_size, st.st_mtime, taken, im.width, im.height,
                           hashlib.sha1(data).hexdigest(), len(found), jpeg(th, 80))).lastrowid
        add_faces(con, pid, [face_row(im, b, s, e, q, fr) for b, s, _, _, e, q, fr in found])


def scan_video(eng, con, p, st):
    """One frame every STEP seconds. A face seen again soon after (and looking alike) is the same appearance; each
    appearance is kept once: its clearest frame, with the average look of all its frames."""
    cap = cv2.VideoCapture(p)
    if not cap.isOpened():
        raise RuntimeError("could not open the video")
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 240 else 25
    every = max(1, int(round(fps * STEP)))
    tracks, n = [], 0   # each: {"last": t, "embs": [...], "best": (q, t, im, row)}
    while cap.grab():
        n += 1
        if (n - 1) % every:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        t = (n - 1) / fps
        im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        im.thumbnail((WORK, WORK), Image.LANCZOS)
        for box, score, kps, chip, e, q, fr in faces_of(eng, im):
            live = [k for k in tracks if t - k["last"] <= GAP]
            sims = [float(np.mean(k["embs"], 0) @ e) for k in live]
            k = live[int(np.argmax(sims))] if sims and max(sims) >= 0.5 else None
            if k is None:
                k = {"embs": [], "best": None}
                tracks.append(k)
            k["last"] = t
            k["embs"].append(e)
            if k["best"] is None or q > k["best"][0]:   # keep a small copy only: long videos have hundreds of faces
                th = im.copy(); th.thumbnail((THUMB, THUMB), Image.LANCZOS)
                k["best"] = (q, t, jpeg(th, 80), im.size, face_row(im, box, score, e, q, fr))
        if os.path.exists(config.STOP):
            raise KeyboardInterrupt
    cap.release()
    title = os.path.splitext(os.path.basename(p))[0]
    with con:
        for i, k in enumerate(tracks):
            q, t, thumb, (w, h), row = k["best"]
            if q < 0.15:   # only ever seen blurry / side-on: not worth showing
                continue
            mean = np.mean(k["embs"], 0); mean /= np.linalg.norm(mean)
            row = row[:5] + (mean.astype(np.float32).tobytes(),) + row[6:]
            pid = con.execute("INSERT INTO photos(path, folder, size, n_faces, width, height, thumb, video_path, t) "
                              "VALUES(?,?,?,?,?,?,?,?,?)", (f"{p}#t={t:.1f}#{i}", title, 0, 1, w, h, thumb, p, t)).lastrowid
            add_faces(con, pid, [row])
        # the video file itself is noted as done (its faces are the rows above)
        con.execute("INSERT INTO photos(path, folder, size, mtime, n_faces) VALUES(?,?,?,?,?)",
                    (p, "video file", st.st_size, st.st_mtime, len(tracks)))


def find_new(con, folders):
    with con:   # files that failed last time are tried again (an unreadable file fails fast)
        con.execute("DELETE FROM photos WHERE error IS NOT NULL")
    done = {p.lower() for (p,) in con.execute("SELECT path FROM photos")}
    todo = {}
    for root in folders:
        for dp, _, fs in os.walk(root):   # a folder on an unplugged drive simply yields nothing
            for f in fs:
                if f.startswith("._"):   # notes a Mac leaves next to copied files, not pictures
                    continue
                ext = os.path.splitext(f)[1].lower()
                p = os.path.join(dp, f)
                if (ext in PHOTO_EXTS or ext in VIDEO_EXTS) and p.lower() not in done:
                    todo[p.lower()] = p   # folders inside other added folders are walked once
    moved = relink(con, todo.values())
    return sorted(p for p in todo.values() if p not in moved)


def relink(con, new_files):
    """Files that were moved or renamed keep their faces and names: a new file is the same as a known one whose old
    place is gone (on a drive that is plugged in) when a photo has the same SHA-1, or a video the same name and size.
    Returns the new paths that were linked."""
    with con:   # videos from older versions were stored without their size; note it while the file is still there
        for i, p in con.execute("SELECT id, path FROM photos WHERE folder='video file' AND COALESCE(size, 0)=0").fetchall():
            if os.path.isfile(p):
                con.execute("UPDATE photos SET size=? WHERE id=?", (os.path.getsize(p), i))
    names = {}
    for p in new_files:
        names.setdefault(os.path.basename(p).lower(), []).append(p)
    if not names:
        return set()
    gone = {}   # file name -> known rows whose file is no longer there
    for i, p, size, sha, folder in con.execute("SELECT id, path, size, sha1, folder FROM photos WHERE video_path IS NULL AND error IS NULL"):
        n = os.path.basename(p).lower()
        if n in names and os.path.isdir(os.path.splitdrive(p)[0] + os.sep) and not os.path.exists(p):
            gone.setdefault(n, []).append((i, p, size, sha, folder == "video file"))
    linked = set()
    with con:
        for n, olds in gone.items():
            for i, old, size, sha, video in olds:
                for p in names[n]:
                    if p in linked or os.path.getsize(p) != size:
                        continue
                    if not video:
                        with open(p, "rb") as f:
                            if hashlib.sha1(f.read()).hexdigest() != sha:
                                continue
                        con.execute("UPDATE photos SET path=?, folder=? WHERE id=?", (p, os.path.basename(os.path.dirname(p)), i))
                    else:   # the video's face rows are named <video>#t=..#n and cut their pictures from video_path
                        con.execute("UPDATE photos SET path=? WHERE id=?", (p, i))
                        con.execute("UPDATE photos SET video_path=?, path=?||SUBSTR(path, ?) WHERE video_path=?", (p, p, len(old) + 1, old))
                    linked.add(p)
                    break
    if linked:
        print(f"{len(linked)} moved or renamed file(s) found again, names kept", flush=True)
    return linked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", nargs="*", default=[], help="folders to add before scanning")
    a = ap.parse_args()
    s = config.load()
    for f in a.add:
        f = os.path.abspath(f)
        if not os.path.isdir(f):
            sys.exit(f"Not a folder: {f}")
        if f.lower() not in {x.lower() for x in s["folders"]}:
            s["folders"].append(f)
    config.save(s)
    if os.path.exists(config.STOP):
        os.remove(config.STOP)
    con = connect()
    status(running=True, phase="Looking for new files…", done=0, total=0)
    todo = find_new(con, s["folders"])
    print(f"{len(todo)} new files in {len(s['folders'])} folder(s)", flush=True)
    stopped = False
    if todo:
        status(running=True, phase="Starting the face finder…", done=0, total=len(todo))
        eng = FaceEngine(use_gpu=s["use_gpu"])
        print("engine:", eng.device, flush=True)
        t0 = time.time()
        for n, p in enumerate(todo, 1):
            if os.path.exists(config.STOP):
                stopped = True
                break
            video = os.path.splitext(p)[1].lower() in VIDEO_EXTS
            status(running=True, phase=f"Finding faces: {os.path.basename(p)}", done=n - 1, total=len(todo))
            try:
                st = os.stat(p)
                (scan_video if video else scan_photo)(eng, con, p, st)
            except KeyboardInterrupt:
                stopped = True
                break
            except Exception as e:
                with con:   # noted for this run; the next scan tries it again
                    con.execute("INSERT OR REPLACE INTO photos(path, folder, error) VALUES(?,?,?)",
                                (p, os.path.basename(os.path.dirname(p)), repr(e)[:300]))
            if n % 100 == 0:
                el = time.time() - t0
                print(f"{n}/{len(todo)}  ~{(len(todo) - n) * el / n / 60:.0f} min left", flush=True)
    status(running=True, phase="Sorting faces into people…", done=len(todo), total=len(todo))
    import group
    msg = group.group(con)
    print(msg, flush=True)
    status(running=False, phase=("Stopped. " if stopped else "Done. ") + msg, done=len(todo), total=len(todo))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        status(running=False, phase=f"Scan failed: {e}", done=0, total=0)
        raise
