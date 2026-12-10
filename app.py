"""Photo People: pick a person, see every photo and video moment they are in.

Run:  .venv\\Scripts\\python.exe app.py      (opens http://127.0.0.1:8770 in your browser)
Only listens on this computer. Everything it knows is in the data folder (see config.py).
"""
import io, json, os, sqlite3, subprocess, sys, threading, urllib.parse
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from PIL import Image, ImageOps
import pillow_heif
import config

pillow_heif.register_heif_opener()
HERE = config.HERE
DB, PORT = config.DB, config.PORT
VLC = next((p for p in [r"C:\Program Files\VideoLAN\VLC\vlc.exe", r"C:\Program Files (x86)\VideoLAN\VLC\vlc.exe"] if os.path.exists(p)), None)
WEB_OK ={".jpg", ".jpeg", ".png", ".bmp", ".gif"}   # the rest (HEIC, TIFF) are converted for the browser


def db():
    con = sqlite3.connect(DB, timeout=30)
    con.row_factory = sqlite3.Row
    return con


def setup():
    from scan import connect
    con = connect()   # creates the tables on first start
    with con:
        # each change you make is snapshotted here so "Undo" can put it back
        con.execute("CREATE TABLE IF NOT EXISTS undo_log(id INTEGER PRIMARY KEY, label TEXT, data TEXT)")
        # questions you answered "No" / "Skip" to, so they are not asked again (person 0 = skipped "Who is this?")
        con.execute("CREATE TABLE IF NOT EXISTS skipped(face_id INTEGER, person_id INTEGER, PRIMARY KEY(face_id, person_id))")
    con.close()
    threading.Thread(target=lambda: matches(db()), daemon=True).start()   # warm up the start page's suggestions


PCOLS = "id, name, cover_face, hidden"
UNSORTED, UNSORTED_SHOWN = -2, 3000   # faces in no group yet (person_id NULL) are listed as person -2


def snapshot(con, label, person_ids=(), face_ids=(), created=(), moved=None):
    persons = [list(r) for r in con.execute(f"SELECT {PCOLS} FROM persons WHERE id IN ({','.join('?' * len(person_ids))})", list(person_ids))]
    faces = []
    for i in range(0, len(face_ids), 900):
        chunk = list(face_ids[i:i + 900])
        faces += [list(r) for r in con.execute(f"SELECT id, person_id, removed_from FROM faces WHERE id IN ({','.join('?' * len(chunk))})", chunk)]
    d = {"persons": persons, "faces": faces, "created": list(created)}
    if moved is not None:
        d["moved"] = list(moved)   # the faces you moved by hand (faces may also hold others that could change)
    con.execute("INSERT INTO undo_log(label, data) VALUES(?,?)", (label, json.dumps(d)))
    con.execute("DELETE FROM undo_log WHERE id <= (SELECT MAX(id) FROM undo_log) - 100")


def undo(con):
    r = con.execute("SELECT id, label, data FROM undo_log ORDER BY id DESC LIMIT 1").fetchone()
    if not r:
        return None
    d = json.loads(r["data"])
    con.executemany(f"INSERT OR REPLACE INTO persons({PCOLS}) VALUES(?,?,?,?)", d["persons"])
    con.executemany("UPDATE faces SET person_id=?, removed_from=? WHERE id=?", [(p, rf, f) for f, p, rf in d["faces"]])
    con.executemany("DELETE FROM persons WHERE id=? AND NOT EXISTS (SELECT 1 FROM faces WHERE person_id=persons.id)",
                    [(c,) for c in d["created"]])
    con.execute("DELETE FROM undo_log WHERE id=?", (r["id"],))
    return r["label"], (d["persons"][0][0] if d["persons"] else None)


def last_undo(con):
    r = con.execute("SELECT label FROM undo_log ORDER BY id DESC LIMIT 1").fetchone()
    return r[0] if r else None


def pname(con, pid):
    if pid == -1:
        return "Removed"
    if pid == UNSORTED:
        return "Unsorted"
    r = con.execute("SELECT name FROM persons WHERE id=?", (pid,)).fetchone()
    return (r and r[0]) or f"Unnamed #{pid}"


def faces_in(con, pid, photo_ids):
    """face ids of person `pid` in the given pictures and their identical copies"""
    out = []
    for ph in photo_ids:
        r = con.execute("SELECT sha1, path FROM photos WHERE id=?", (int(ph),)).fetchone()
        if not r:
            continue
        # look the copies up by sha1 (or path) first: a COALESCE(...) match can't use an index and scans every face
        copies = (f"sha1=?", r[0]) if r[0] else ("path=? AND sha1 IS NULL", r[1])
        out += [f for (f,) in con.execute(f"SELECT f.id FROM faces f WHERE COALESCE(f.person_id, -2)=? AND f.photo_id IN "
                f"(SELECT id FROM photos WHERE {copies[0]})", (pid, copies[1]))]
    return out


def photo_faces(con, face_ids):
    """(picture ids, every face id in those pictures) for the pictures these faces are in"""
    phs, fs = set(), []
    for i in range(0, len(face_ids), 900):
        c = list(face_ids[i:i + 900])
        phs |= {p for (p,) in con.execute(f"SELECT DISTINCT photo_id FROM faces WHERE id IN ({','.join('?' * len(c))})", c)}
    phs = list(phs)
    for i in range(0, len(phs), 900):
        c = phs[i:i + 900]
        fs += [f for (f,) in con.execute(f"SELECT id FROM faces WHERE photo_id IN ({','.join('?' * len(c))})", c)]
    return phs, fs


def hand_moved(con):
    """faces you moved yourself (still in the undo history)"""
    out = set()
    for (d,) in con.execute("""SELECT data FROM undo_log WHERE label LIKE 'Move %' OR data LIKE '%"moved":%'"""):
        d = json.loads(d)
        out.update(d.get("moved", [f[0] for f in d["faces"]]))
    return out


def one_per_person(con, photo_ids=None, prefer=(), k=5):
    """A person can be in a picture only once. Where two or more faces of one person share a picture, keep the face
    you moved there yourself (`prefer`), else the one most like their other pictures; each other face goes to the
    named person it matches best (top-k similarity >= 0.5, someone not already in the picture), else to Removed.
    Returns the number of faces changed."""
    import numpy as np
    dup = []
    if photo_ids is None:
        dup = con.execute("""SELECT f.photo_id, f.person_id FROM faces f JOIN persons p ON p.id=f.person_id
                             WHERE p.hidden=0 GROUP BY 1, 2 HAVING COUNT(*)>1""").fetchall()
    else:
        phs = list(photo_ids)
        for i in range(0, len(phs), 900):
            c = phs[i:i + 900]
            dup += con.execute(f"""SELECT f.photo_id, f.person_id FROM faces f JOIN persons p ON p.id=f.person_id
                 WHERE p.hidden=0 AND f.photo_id IN ({','.join('?' * len(c))}) GROUP BY 1, 2 HAVING COUNT(*)>1""", c).fetchall()
    if not dup:
        return 0
    dup = [tuple(r) for r in dup]
    named = {p for (p,) in con.execute("SELECT id FROM persons WHERE hidden=0 AND name IS NOT NULL AND name!=''")}
    who = sorted(named | {p for _, p in dup})
    rows = []
    for i in range(0, len(who), 900):
        c = who[i:i + 900]
        rows += con.execute(f"""SELECT f.id, f.person_id, f.photo_id, COALESCE(ph.sha1, ph.path), f.emb FROM faces f
                 JOIN photos ph ON ph.id=f.photo_id WHERE f.person_id IN ({','.join('?' * len(c))})""", c).fetchall()
    rows.sort(key=lambda r: r[1])
    fid = np.array([r[0] for r in rows]); per = np.array([r[1] for r in rows]); pho = np.array([r[2] for r in rows])
    keys = {}; key = np.array([keys.setdefault(r[3], len(keys)) for r in rows])
    E = np.vstack([np.frombuffer(r[4], np.float32) for r in rows]); E /= np.linalg.norm(E, axis=1, keepdims=True)
    P, start = np.unique(per, return_index=True); end = np.r_[start[1:], len(per)]

    def top(j):   # mean of the k closest faces of every person, never counting this picture or its identical copies
        s = E @ E[j]; s[key == key[j]] = -1
        return {int(P[q]): float(np.sort(s[a:b])[-k:].mean()) for q, (a, b) in enumerate(zip(start, end))}

    prefer, changes = set(prefer), []
    for ph, p in dup:
        here = np.where(pho == ph)[0]
        faces = [int(j) for j in here if per[j] == p]
        T = {j: top(j) for j in faces}
        mine = [j for j in faces if int(fid[j]) in prefer]
        keep = mine[0] if len(mine) == 1 else max(mine or faces, key=lambda j: T[j][p])
        present = {int(per[j]) for j in here}
        for j in faces:
            if j == keep:
                continue
            cand = {q: s for q, s in T[j].items() if q in named and q not in present}
            to = max(cand, key=cand.get) if cand else -1
            if to != -1 and cand[to] < 0.5:
                to = -1
            present.add(to)
            changes.append((to, p if to == -1 else None, int(fid[j])))
    con.executemany("UPDATE faces SET person_id=?, removed_from=? WHERE id=?", changes)
    return len(changes)


def recheck(con, pid, k=5, margin=0.05):
    """Pictures of `pid` whose face looks more like another named person (or like faces you removed from `pid`).
    Each face is compared with its k closest faces of every person, so a person who changes with age still matches."""
    import numpy as np
    rows = con.execute("""SELECT f.id, CASE WHEN f.person_id=-1 THEN -2 ELSE f.person_id END, f.emb,
                                 COALESCE(ph.sha1, ph.path), ph.id FROM faces f
           JOIN photos ph ON ph.id=f.photo_id LEFT JOIN persons p ON p.id=f.person_id
           WHERE (p.hidden=0 AND p.name IS NOT NULL AND p.name!='') OR f.person_id=? OR (f.person_id=-1 AND f.removed_from=?)
           ORDER BY 2""", (pid, pid)).fetchall()
    if not rows:
        return []
    cls = np.array([r[1] for r in rows])
    E = np.vstack([np.frombuffer(r[2], np.float32) for r in rows]); E /= np.linalg.norm(E, axis=1, keepdims=True)
    keys = {}; key = np.array([keys.setdefault(r[3], len(keys)) for r in rows])
    P, start = np.unique(cls, return_index=True); end = np.r_[start[1:], len(cls)]
    if pid not in P:
        return []
    me = int(np.where(P == pid)[0][0]); a, b = start[me], end[me]
    if b - a < 3:
        return []
    out = []
    for c0 in range(a, b, 500):   # 500 faces at a time keeps memory small for people with thousands of faces
        c1 = min(c0 + 500, b)
        S = E[c0:c1] @ E.T
        S[key[c0:c1, None] == key[None, :]] = -1   # never compare a face with its own picture or identical copies
        T = np.full((c1 - c0, len(P)), -1.0)
        for q in range(len(P)):
            s = S[:, start[q]:end[q]]; kk = min(k, s.shape[1])
            T[:, q] = np.partition(s, -kk, axis=1)[:, -kk:].mean(1)
        own = T[:, me].copy(); T[:, me] = -1
        j = T.argmax(1); best = T.max(1)
        for i in range(c1 - c0):
            to = None
            if best[i] > own[i] + margin and best[i] >= 0.5:
                to = int(P[j[i]])
            elif own[i] < 0.3:
                to = -2
            if to is not None:
                out.append({"k": rows[c0 + i][3], "to": -1 if to == -2 else to,
                            "own": round(float(own[i]), 2), "other": round(float(best[i]), 2)})
    seen, res = set(), []
    for o in out:   # one suggestion per picture (copies / two faces of this person in one photo)
        if o["k"] not in seen:
            seen.add(o["k"])
            o["photo"] = con.execute("SELECT MIN(id) FROM photos WHERE COALESCE(sha1, path)=?", (o.pop("k"),)).fetchone()[0]
            o["to_name"] = pname(con, o["to"])
            res.append(o)
    return res


# --- matching faces nobody has named yet to named people ---------------------------------------------------
# Thresholds were checked on 4,000 named faces treated as unknown (on a family library of ~100k faces): best person with score >= 0.4
# and a 0.05 lead was right 99.3% of the time; with score >= 0.55 and a 0.12 lead, 99.9%. Unknown faces are harder
# than that test (clustering already left them out), so cards ask you, and only the strict rule moves on its own.
ASK_SCORE, ASK_LEAD = 0.40, 0.05
AUTO_SCORE, AUTO_LEAD = 0.55, 0.12
REF_PER_PERSON = 300   # each named person is represented by their 300 clearest faces (keeps it to ~2 s)
_match = None


def unit_rows(rows, col):
    import numpy as np
    if not rows:   # e.g. nobody named yet
        return np.zeros((0, 512), np.float32)
    E = np.vstack([np.frombuffer(r[col], np.float32) for r in rows]); E /= np.linalg.norm(E, axis=1, keepdims=True)
    return E


def references(con):
    """(face ids, person ids, picture keys, unit embeddings) of named people's clearest faces, sorted by person"""
    import numpy as np
    rows = con.execute("""SELECT id, person_id, k, emb FROM (SELECT f.id, f.person_id, COALESCE(ph.sha1, ph.path) AS k, f.emb,
             ROW_NUMBER() OVER (PARTITION BY f.person_id ORDER BY f.quality DESC) AS rn FROM faces f
             JOIN photos ph ON ph.id=f.photo_id JOIN persons p ON p.id=f.person_id
             WHERE p.hidden=0 AND p.name IS NOT NULL AND p.name!='') WHERE rn<=? ORDER BY person_id""", (REF_PER_PERSON,)).fetchall()
    return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), [r[2] for r in rows], unit_rows(rows, 3))


def top_k(S, start, end, k=5):
    """mean of the k best similarities in each person's column range -> [rows, persons]"""
    import numpy as np
    T = np.full((S.shape[0], len(start)), -1.0, np.float32)
    for j, (a, b) in enumerate(zip(start, end)):
        s = S[:, a:b]; kk = min(k, s.shape[1]); T[:, j] = np.partition(s, -kk, axis=1)[:, -kk:].mean(1)
    return T


def matches(con):
    """For every clear-enough face nobody has named (no group yet, or an unnamed group): the named person it looks
    most like (mean of the 5 closest of their faces, never comparing within one picture), that score, and the
    runner-up's score. Cached until the next change."""
    global _match
    if _match is not None:
        return _match
    import numpy as np
    _, rper, rkey, R = references(con)
    P, start = np.unique(rper, return_index=True); end = np.r_[start[1:], len(rper)]
    rows = con.execute("""SELECT f.id, COALESCE(ph.sha1, ph.path), f.emb, f.person_id FROM faces f JOIN photos ph ON ph.id=f.photo_id
           LEFT JOIN persons p ON p.id=f.person_id
           WHERE (f.person_id IS NULL OR (p.hidden=0 AND (p.name IS NULL OR p.name=''))) AND f.quality>=0.4 AND f.face_px>=50""").fetchall()
    res = {"fid": np.zeros(0, int), "best": np.zeros(0, int), "score": np.zeros(0), "second": np.zeros(0), "P": P}
    if rows and len(P) >= 2:
        U = unit_rows(rows, 2); keys = {}
        rk = np.array([keys.setdefault(k, len(keys)) for k in rkey]); uk = np.array([keys.setdefault(r[1], len(keys)) for r in rows])
        best, score, second = [], [], []
        for c0 in range(0, len(rows), 1000):
            S = U[c0:c0 + 1000] @ R.T
            S[uk[c0:c0 + 1000, None] == rk[None, :]] = -1   # someone already in this picture can't be this face too
            T = top_k(S, start, end)
            o = np.argsort(-T, 1)[:, :2]; n = np.arange(len(T))
            best.append(P[o[:, 0]]); score.append(T[n, o[:, 0]]); second.append(T[n, o[:, 1]])
        res.update(fid=np.array([r[0] for r in rows]), best=np.concatenate(best), score=np.concatenate(score), second=np.concatenate(second))
    _match = res
    return res


def changed():
    global _match
    _match = None


def api_who(con, q):
    """one clear face nobody has named, for the "Who is this?" card: from the biggest unnamed groups first"""
    r = con.execute("""SELECT f.id, f.photo_id, f.box, ph.video_path, COALESCE(ph.rot, 0) AS rot, ph.folder, ph.taken,
             (SELECT COUNT(*) FROM faces g WHERE g.person_id=f.person_id) AS n FROM faces f
           JOIN photos ph ON ph.id=f.photo_id LEFT JOIN persons p ON p.id=f.person_id
           WHERE (f.person_id IS NULL OR (p.hidden=0 AND (p.name IS NULL OR p.name=''))) AND f.quality>=0.5 AND f.face_px>=80
             AND f.frontal>=0.5 AND f.id NOT IN (SELECT face_id FROM skipped WHERE person_id=0)
           ORDER BY ph.video_path IS NOT NULL, (f.person_id IS NULL), n DESC, f.quality DESC LIMIT 1""").fetchone()   # photos before blurry video frames
    if not r:
        return {"face": None}
    return {"face": r["id"], "photo": r["photo_id"], "box": face_box(r["box"], r["video_path"]), "rot": r["rot"],
            "where": f'{r["folder"] or ""}{" · " + r["taken"][:10] if r["taken"] else ""}'}


def api_suggest(con, q):
    """"Is this the same person?" cards: unknown faces that look like one named person, most alike first"""
    import numpy as np
    m = matches(con)
    no = {(f, p) for f, p in con.execute("SELECT face_id, person_id FROM skipped")}
    ok = np.where((m["score"] >= ASK_SCORE) & (m["score"] - m["second"] >= ASK_LEAD))[0]
    out, per = [], {}
    for i in ok[np.argsort(-m["score"][ok])]:
        f, p = int(m["fid"][i]), int(m["best"][i])
        if (f, p) in no or per.get(p, 0) >= 2:   # at most two cards per person, so one sibling doesn't fill the page
            continue
        r = con.execute("""SELECT f.photo_id, COALESCE(ph.rot, 0), pe.name, pe.cover_face,
                 (SELECT COALESCE(ph2.rot, 0) FROM faces f2 JOIN photos ph2 ON ph2.id=f2.photo_id WHERE f2.id=pe.cover_face),
                 f.box, ph.video_path FROM faces f JOIN photos ph ON ph.id=f.photo_id, persons pe WHERE f.id=? AND pe.id=?""", (f, p)).fetchone()
        if not r:
            continue
        per[p] = per.get(p, 0) + 1
        out.append({"face": f, "photo": r[0], "rot": r[1], "person": p, "name": r[2], "cover": r[3], "crot": r[4] or 0,
                    "box": face_box(r[5], r[6]), "score": round(float(m["score"][i]), 2)})
        if len(out) >= int(q.get("n", 12)):
            break
    return out


def follow_ups(con, pid, face):
    """after you said `face` is `pid`: other unknown faces that now clearly look like `pid` (strict rule)"""
    import numpy as np
    m = matches(con)
    rows = con.execute("""SELECT f.id, COALESCE(ph.sha1, ph.path), f.emb FROM faces f JOIN photos ph ON ph.id=f.photo_id
           WHERE f.person_id=? ORDER BY f.quality DESC LIMIT ?""", (pid, REF_PER_PERSON), ).fetchall()
    rows = [r for r in rows if r[0] != face] + con.execute("""SELECT f.id, COALESCE(ph.sha1, ph.path), f.emb FROM faces f
           JOIN photos ph ON ph.id=f.photo_id WHERE f.id=?""", (face,)).fetchall()
    cand = np.where(m["fid"] != face)[0]
    if not len(cand) or not rows:
        return []
    ids = [int(x) for x in m["fid"][cand]]
    urows = {}
    for i in range(0, len(ids), 900):
        c = ids[i:i + 900]
        urows.update((r[0], r) for r in con.execute(f"""SELECT f.id, COALESCE(ph.sha1, ph.path), f.emb FROM faces f
                     JOIN photos ph ON ph.id=f.photo_id WHERE f.id IN ({','.join('?' * len(c))})""", c))
    U = unit_rows([urows[i] for i in ids], 2); X = unit_rows(rows, 2)
    S = U @ X.T
    S[np.array([urows[i][1] for i in ids])[:, None] == np.array([r[1] for r in rows])[None, :]] = -1
    kk = min(5, S.shape[1]); mine = np.partition(S, -kk, axis=1)[:, -kk:].mean(1)
    other = np.where(m["best"][cand] == pid, m["second"][cand], m["score"][cand])   # best score among everyone else
    ok = (mine >= AUTO_SCORE) & (mine - other >= AUTO_LEAD)
    return [int(m["fid"][i]) for i in cand[ok]]


def order_by_likeness(con, pid, photos):
    """pictures of an unnamed group (closest to the group first) or of Unsorted (each next to the most alike one)"""
    import numpy as np
    if len(photos) < 3:
        return photos
    ks = [p["_k"] for p in photos]; want = set(ks); key_of = {}
    where = "f.person_id IS NULL" if pid == UNSORTED else "f.person_id=?"
    for k, emb, ql in con.execute(f"""SELECT COALESCE(ph.sha1, ph.path), f.emb, f.quality FROM faces f JOIN photos ph ON ph.id=f.photo_id
                                     WHERE {where}""", () if pid == UNSORTED else (pid,)):
        if k in want and (k not in key_of or ql > key_of[k][1]):   # the clearest face of this group in each picture
            key_of[k] = (emb, ql)
    E = unit_rows([(key_of[k][0],) for k in ks], 0)
    if pid != UNSORTED:
        c = E.mean(0); c /= np.linalg.norm(c)
        s = E @ c
        o = np.argsort(-s)
        for i in o:
            photos[i]["like"] = round(float(s[i]), 2)
        return [photos[i] for i in o]
    S = E @ E.T; np.fill_diagonal(S, -2)
    left = np.ones(len(ks), bool); i = 0; order = []
    for _ in range(len(ks)):   # walk from the clearest face to its closest unvisited neighbour, and so on
        order.append(i); left[i] = False
        if not left.any():
            break
        row = np.where(left, S[i], -3); i = int(row.argmax())
    return [photos[i] for i in order]


# --- suggested portraits for the family tree --------------------------------------------------------------
def norm_name(s):
    import re
    s = re.sub(r"\(.*?\)", " ", (s or "").lower())
    s = re.sub(r"\bahmed\b", "ahmad", s); s = re.sub(r"\b(mohammad|mohammed|muhammed|mohd|muhammed)\b", "muhammad", s)
    return re.sub(r"[^a-z]", "", s)


def api_tree(con, q):
    """named people who match one person on your online family tree that has no photo yet, each with their best
    portraits. Optional: needs a tree_photos.py next to this file with members() -> [{name, nameEn, has_photo}]."""
    try:
        import tree_photos
    except ImportError:
        return {"off": True}
    try:
        members = tree_photos.members()
    except Exception as e:
        return {"error": f"Could not reach the family tree: {e}"}
    by = {}
    for m in members:
        by.setdefault(norm_name(m["nameEn"]), []).append(m)
    out = []
    for pid, name, n in con.execute("""SELECT p.id, p.name, COUNT(*) AS n FROM persons p JOIN faces f ON f.person_id=p.id
                                       WHERE p.hidden=0 AND p.name IS NOT NULL AND p.name!='' GROUP BY p.id ORDER BY n DESC"""):
        # same spelling only: a near match is too risky ("Sara Khan" is not "Sana Khan")
        hit = by.get(norm_name(name))
        if not hit or len(hit) != 1 or hit[0]["has_photo"]:
            continue   # not on the tree, two tree people with that name, or they already have a photo
        faces = con.execute("""SELECT f.id, f.photo_id, COALESCE(ph.rot, 0) FROM faces f JOIN photos ph ON ph.id=f.photo_id
               WHERE f.person_id=? AND ph.video_path IS NULL AND f.face_px>=100
               ORDER BY f.quality * f.frontal * MIN(f.face_px, 400) DESC, ph.taken DESC LIMIT 5""", (pid,)).fetchall()
        if faces:
            out.append({"person": pid, "name": name, "tree": hit[0]["name"], "treeEn": hit[0]["nameEn"], "n": n,
                        "faces": [{"face": f, "photo": ph, "rot": r} for f, ph, r in faces]})
    return {"people": out[:int(q.get("n", 12))], "total": len(out)}


def face_box(box, vpath=None):
    """where a face is in its picture, as 0..1 of width/height (None for the few without a known place)"""
    return None if not box or box.startswith("[") else [float(v) for v in box.split(",")]


def backup_names(con):
    rows = [dict(r) for r in con.execute("SELECT id, name, hidden FROM persons WHERE name IS NOT NULL OR hidden=1")]
    with open(os.path.join(config.DATA, "names_backup.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)


def api_persons(con, q):
    rows = con.execute("""SELECT p.id, p.name, p.cover_face AS cover, (SELECT COALESCE(ph2.rot, 0) FROM faces f2 JOIN photos ph2 ON ph2.id=f2.photo_id WHERE f2.id=p.cover_face) AS crot,
             COUNT(DISTINCT COALESCE(ph.sha1, ph.path)) AS n
           FROM persons p JOIN faces f ON f.person_id=p.id JOIN photos ph ON ph.id=f.photo_id
           WHERE p.hidden=0 GROUP BY p.id
           ORDER BY (p.name IS NULL OR p.name=''), LOWER(p.name), n DESC""").fetchall()   # named A-Z, then unnamed biggest first
    out = [dict(r) for r in rows]
    return [e for e in (unsorted_entry(con), removed_entry(con)) if e["n"]] + out


def removed_entry(con):
    """Faces taken off a person with "Not this person" (person_id -1), shown as their own list."""
    n, cover = con.execute("""SELECT COUNT(DISTINCT COALESCE(ph.sha1, ph.path)), MAX(f.id) FROM faces f
           JOIN photos ph ON ph.id=f.photo_id WHERE f.person_id=-1""").fetchone()
    return {"id": -1, "name": "Removed (not this person)", "cover": cover, "n": n, "removed": 1, "crot": face_rot(con, cover)}


def unsorted_entry(con):
    """Faces in no group yet, shown as their own list (the clearest first)."""
    n, cover = con.execute("""SELECT COUNT(DISTINCT COALESCE(ph.sha1, ph.path)),
           (SELECT id FROM faces WHERE person_id IS NULL ORDER BY quality DESC LIMIT 1)
           FROM faces f JOIN photos ph ON ph.id=f.photo_id WHERE f.person_id IS NULL""").fetchone()
    return {"id": UNSORTED, "name": "Unsorted (no group yet)", "cover": cover, "n": n, "removed": 1,
            "crot": face_rot(con, cover) if cover else 0}


def api_person(con, q):
    pid = int(q["id"])
    if pid == UNSORTED:   # shortcut: only the clearest 3,000 are listed; moving some out brings the next ones in
        rows = con.execute("""SELECT MIN(ph.id) AS id, ph.taken, ph.folder, ph.path, COUNT(*) AS copies,
                 ph.video_path IS NOT NULL AS video, ph.t, COALESCE(MAX(ph.rot), 0) AS rot, COALESCE(ph.sha1, ph.path) AS k
               FROM photos ph JOIN faces f ON f.photo_id=ph.id WHERE f.person_id IS NULL
               GROUP BY COALESCE(ph.sha1, ph.path) ORDER BY MAX(f.quality) DESC LIMIT ?""", (UNSORTED_SHOWN,)).fetchall()
        boxes = {}
        for k, box, vp in con.execute("""SELECT DISTINCT COALESCE(ph.sha1, ph.path), f.box, ph.video_path FROM faces f JOIN photos ph ON ph.id=f.photo_id
                                          WHERE f.person_id IS NULL"""):
            b = face_box(box, vp)
            if b:
                boxes.setdefault(k, []).append(b)
        photos = [dict(r) for r in rows]
        for ph in photos:
            ph["boxes"] = boxes.get(ph["k"], []); ph["_k"] = ph.pop("k")
        photos = order_by_likeness(con, UNSORTED, photos)
        for ph in photos:
            ph.pop("_k")
        return {"person": unsorted_entry(con), "photos": photos, "order": "like"}
    p = removed_entry(con) if pid == -1 else \
        con.execute("SELECT id, name, cover_face AS cover, (SELECT COALESCE(ph2.rot, 0) FROM faces f2 JOIN photos ph2 ON ph2.id=f2.photo_id WHERE f2.id=cover_face) AS crot FROM persons WHERE id=?", (pid,)).fetchone()
    # one row per distinct picture: duplicates (same file content) are shown once
    rows = con.execute("""SELECT MIN(ph.id) AS id, ph.taken, ph.folder, ph.path, COUNT(*) AS copies,
             ph.video_path IS NOT NULL AS video, ph.t, COALESCE(MAX(ph.rot), 0) AS rot, COALESCE(ph.sha1, ph.path) AS k
           FROM photos ph WHERE ph.id IN (SELECT photo_id FROM faces WHERE person_id=?)
           GROUP BY COALESCE(ph.sha1, ph.path)
           ORDER BY ph.video_path IS NOT NULL, ph.taken IS NULL, ph.taken, ph.folder, ph.t, ph.path""", (pid,)).fetchall()
    # where this person's face is in each picture (0..1 of width/height)
    boxes = {}
    for k, box, vp in con.execute("""SELECT DISTINCT COALESCE(ph.sha1, ph.path), f.box, ph.video_path FROM faces f JOIN photos ph ON ph.id=f.photo_id
                                      WHERE f.person_id=?""", (pid,)):
        b = face_box(box, vp)
        if b:
            boxes.setdefault(k, []).append(b)
    photos = [dict(r) for r in rows]
    for ph in photos:
        ph["boxes"] = boxes.get(ph["k"], []); ph["_k"] = ph.pop("k")
    unnamed = pid > 0 and p and not p["name"]
    if unnamed:   # an unnamed group: the pictures most like the group first, so look-alikes sit together
        photos = order_by_likeness(con, pid, photos)
    for ph in photos:
        ph.pop("_k")
    return {"person": dict(p) if p else None, "photos": photos, "order": "like" if unnamed else "year"}


def post(con, path, b):
    to, extra = None, {}
    with con:
        if path == "/api/name":
            pid, new = int(b["id"]), (b.get("name") or "").strip() or None
            snapshot(con, f'Name "{new or "(no name)"}" (was {pname(con, pid)})', [pid])
            con.execute("UPDATE persons SET name=? WHERE id=?", (new, pid))
        elif path == "/api/hide":
            pid = int(b["id"])
            snapshot(con, f"Hide {pname(con, pid)}", [pid])
            con.execute("UPDATE persons SET hidden=1 WHERE id=?", (pid,))
        elif path == "/api/merge":
            src, dst = int(b["from"]), int(b["into"])
            fids = [f for (f,) in con.execute("SELECT id FROM faces WHERE person_id=?", (src,))]
            phs, every = photo_faces(con, fids)   # pictures with both people get one face of them fixed below
            snapshot(con, f"Merge {pname(con, src)} into {pname(con, dst)}", [src, dst], every)
            con.execute("UPDATE faces SET person_id=? WHERE person_id=?", (dst, src))
            con.execute("DELETE FROM persons WHERE id=?", (src,))
            one_per_person(con, phs)
        elif path in ("/api/move", "/api/moves"):
            # move the faces of person `from` in the chosen pictures (and their identical copies);
            # /api/move sends them all to `to`, /api/moves (re-check suggestions) gives each picture its own `to`.
            # to="none"/-1 is "removed by you", which scans leave alone
            src = int(b["from"])
            plan = [(m["photo"], m["to"]) for m in b["moves"]] if path == "/api/moves" else [(ph, b.get("to")) for ph in b["photos"]]
            created = []
            if any(t == "new" for _, t in plan):
                created.append(con.execute("INSERT INTO persons(name) VALUES(?)", ((b.get("name") or "").strip() or None,)).lastrowid)
            plan = [(ph, created[0] if t == "new" else -1 if t in ("none", -1) else int(t)) for ph, t in plan]
            plan = [(ph, t) for ph, t in plan if t != src]   # moving to the same person does nothing
            if not plan:
                return {"ok": True, "to": None}
            per = [(faces_in(con, src, [ph]), t) for ph, t in plan]
            dests = {t for _, t in plan}
            n = len(plan)
            label = (f"Move {n} picture{'s' * (n != 1)} from {pname(con, src)} to " +
                     (pname(con, next(iter(dests))) if len(dests) == 1 else f"{len(dests)} people"))
            moved = [f for fs, _ in per for f in fs]
            phs, every = photo_faces(con, moved)
            snapshot(con, label, [src], every, created, moved)
            for fs, t in per:
                con.executemany("UPDATE faces SET person_id=?, removed_from=? WHERE id=?",
                                [(t, src if t == -1 else None, f) for f in fs])
            fixed = one_per_person(con, phs, moved)   # if the new person was already in a picture, one face has to give way
            if fixed:
                con.execute("UPDATE undo_log SET label=label||? WHERE id=(SELECT MAX(id) FROM undo_log)",
                            (f" (+{fixed} double face{'s' * (fixed != 1)} fixed)",))
            to = created[0] if created else (next(iter(dests)) if len(dests) == 1 else None)
        elif path == "/api/identify":
            # "Who is this?" (follow=true: also move unknown faces that now clearly look like them) or a "Same person?" card
            face, to = int(b["face"]), b.get("to")
            created = []
            if to == "new":
                nm = (b.get("name") or "").strip()
                if not nm:
                    return {"ok": False, "error": "Type a name"}
                to = con.execute("INSERT INTO persons(name) VALUES(?)", (nm,)).lastrowid
                created.append(to)
            to = int(to)
            # the same face in identical copies of the picture goes too
            mine = [f for (f,) in con.execute("""SELECT f.id FROM faces f JOIN photos ph ON ph.id=f.photo_id
                     WHERE f.box=(SELECT box FROM faces WHERE id=:f) AND COALESCE(ph.sha1, ph.path)=(SELECT COALESCE(p2.sha1, p2.path)
                     FROM faces f2 JOIN photos p2 ON p2.id=f2.photo_id WHERE f2.id=:f)""", {"f": face})] or [face]
            more = [f for f in follow_ups(con, to, face) if f not in mine] if b.get("follow") else []
            phs, every = photo_faces(con, mine + more)
            n = len({p for (p,) in con.execute(f"SELECT DISTINCT photo_id FROM faces WHERE id IN ({','.join(map(str, more))})")}) if more else 0
            snapshot(con, ("Who is this" if b.get("follow") else "Same person") + f": 1 picture to {pname(con, to)}" +
                     (f" (+{n} look-alike picture{'s' * (n != 1)})" if more else ""), [], every, created, mine)
            con.executemany("UPDATE faces SET person_id=?, removed_from=NULL WHERE id=?", [(to, f) for f in mine + more])
            one_per_person(con, phs, mine)
            extra = {"more": n}
        elif path == "/api/notsame":
            con.execute("INSERT OR IGNORE INTO skipped(face_id, person_id) VALUES(?,?)", (int(b["face"]), int(b.get("person") or 0)))
            return {"ok": True}
        elif path == "/api/undo":
            r = undo(con)
            if not r:
                return {"ok": False, "error": "Nothing to undo"}
            con.execute("UPDATE persons SET cover_face=(SELECT f.id FROM faces f WHERE f.person_id=persons.id ORDER BY f.quality DESC LIMIT 1)")
            changed()
            backup_names(con)
            return {"ok": True, "undone": r[0], "open": r[1]}
        elif path == "/api/rotate":
            # identical copies turn together, since they are shown as one picture
            rot = int(b["rot"]) // 90 % 4 * 90
            con.execute("UPDATE photos SET rot=? WHERE COALESCE(sha1, path)=(SELECT COALESCE(sha1, path) FROM photos WHERE id=?)",
                        (rot, int(b["photo"])))
            return {"ok": True}
        elif path == "/api/reveal":
            # a video frame has no file of its own, so show the video it came from
            p = con.execute("SELECT COALESCE(video_path, path) FROM photos WHERE id=?", (int(b["photo"]),)).fetchone()
            if p and os.path.isfile(p[0]):
                subprocess.Popen(["explorer", "/select,", p[0]])
            return {"ok": True}
        elif path == "/api/play":
            p = con.execute("SELECT video_path, t FROM photos WHERE id=? AND video_path IS NOT NULL", (int(b["photo"]),)).fetchone()
            if not (p and os.path.isfile(p[0])):
                return {"ok": False, "error": "The video file was not found (is its drive plugged in?)"}
            if VLC:   # VLC can start at the right moment; other players start at the beginning
                subprocess.Popen([VLC, f"--start-time={max(0, (p[1] or 0) - 2):.1f}", p[0]])
            else:
                os.startfile(p[0])
            return {"ok": True, "from_start": not VLC}
        elif path == "/api/folders/add":
            f = (b.get("path") or "").strip().strip('"') or pick_folder()
            if not f:
                return {"ok": True, "added": None}
            f = os.path.abspath(f)
            if not os.path.isdir(f):
                return {"ok": False, "error": f"Not a folder: {f}"}
            s = config.load()
            if f.lower() not in {x.lower() for x in s["folders"]}:
                s["folders"].append(f); config.save(s)
            start_scan()
            return {"ok": True, "added": f}
        elif path == "/api/folders/remove":
            f, s = b["path"], config.load()
            s["folders"] = [x for x in s["folders"] if x != f]; config.save(s)
            n = 0
            if b.get("forget"):   # the app forgets that folder's pictures; the files on disk are not touched
                pre = os.path.join(f, "")
                ids = [i for (i,) in con.execute("SELECT id FROM photos WHERE LOWER(SUBSTR(path, 1, ?))=LOWER(?)", (len(pre), pre))]
                for i in range(0, len(ids), 900):
                    c = ids[i:i + 900]; q = ",".join("?" * len(c))
                    con.execute(f"DELETE FROM faces WHERE photo_id IN ({q})", c)
                    n += con.execute(f"DELETE FROM photos WHERE id IN ({q})", c).rowcount
                con.execute("DELETE FROM persons WHERE (name IS NULL OR name='') AND hidden=0 AND id NOT IN (SELECT DISTINCT person_id FROM faces WHERE person_id IS NOT NULL)")
            extra = {"forgot": n}
        elif path == "/api/scan":
            if b.get("stop"):
                open(config.STOP, "w").close()
            else:
                start_scan()
            return {"ok": True}
        else:
            return None
        con.execute("UPDATE persons SET cover_face=(SELECT f.id FROM faces f WHERE f.person_id=persons.id ORDER BY f.quality DESC LIMIT 1)")
    changed()   # who looks like whom has to be worked out again
    backup_names(con)
    return {"ok": True, "to": to, **extra}


# --- folders and scanning ------------------------------------------------------------------------------------
_scan = None   # the running scan.py process


def start_scan():
    """run scan.py in the background (it finds new files in every folder); one at a time"""
    global _scan
    if _scan and _scan.poll() is None:
        return
    if os.path.exists(config.STOP):
        os.remove(config.STOP)
    with open(config.STATUS, "w", encoding="utf-8") as f:   # shows at once; scan.py takes a few seconds to start
        json.dump({"running": True, "phase": "Starting…", "done": 0, "total": 0}, f)
    log = open(os.path.join(config.DATA, "scan.log"), "w", encoding="utf-8")
    _scan = subprocess.Popen([sys.executable, os.path.join(HERE, "scan.py")], cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def pick_folder():
    """the Windows folder picker, on top of the browser (its own process: the server has no window)"""
    code = ("import tkinter as t, tkinter.filedialog as f; r=t.Tk(); r.withdraw(); r.attributes('-topmost', 1); "
            "print(f.askdirectory(title='Add a folder with photos or videos', mustexist=True) or '')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8")
    return out.stdout.strip()


def api_folders(con, q):
    s = config.load()
    try:
        st = json.load(open(config.STATUS, encoding="utf-8"))
    except Exception:
        st = {"running": False, "phase": ""}
    if st.get("running") and not (_scan and _scan.poll() is None):
        st = {**st, "running": False, "phase": "The last scan was interrupted. Press Scan to carry on."}
    if not st.get("running") and st.get("time", 0) > _seen[0]:
        _seen[0] = st["time"]; changed()   # new faces arrived: work out the look-alikes again
    out = []
    for f in s["folders"]:
        pre = os.path.join(f, "")
        n, v = con.execute("""SELECT COALESCE(SUM(video_path IS NULL AND thumb IS NOT NULL), 0), COALESCE(SUM(folder='video file'), 0)
                              FROM photos WHERE LOWER(SUBSTR(path, 1, ?))=LOWER(?)""", (len(pre), pre)).fetchone()
        out.append({"path": f, "n": n, "videos": v, "here": os.path.isdir(f)})
    return {"folders": out, "scan": st}


_seen = [0]


def video_frame(path, t):
    """the frame of a video at t seconds, as JPEG"""
    import cv2
    if not os.path.isfile(path):
        return None
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, (t or 0) * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


def face_rot(con, fid):
    r = con.execute("SELECT ph.rot FROM faces f JOIN photos ph ON ph.id=f.photo_id WHERE f.id=?", (fid,)).fetchone()
    return r[0] if r and r[0] else 0


def turned(data, rot):
    """a face picture turned the way you turned its photo (rot = degrees clockwise)"""
    if not (data and rot):
        return data
    im = Image.open(io.BytesIO(data)).convert("RGB").rotate(-rot, expand=True)
    b = io.BytesIO(); im.save(b, "JPEG", quality=88)
    return b.getvalue()


def cover_image(con, fid):
    """a sharper, bigger face picture than the stored 160 px crop, cut from the original photo"""
    r = con.execute("SELECT f.box, f.crop, ph.path, ph.video_path FROM faces f JOIN photos ph ON ph.id=f.photo_id WHERE f.id=?", (fid,)).fetchone()
    if not r:
        return None
    if r["video_path"] or not os.path.isfile(r["path"]):
        return r["crop"]
    try:
        im = Image.open(r["path"]); im.draft("RGB", (1600, 1600))
        im = ImageOps.exif_transpose(im).convert("RGB")
        x1, y1, x2, y2 = [float(v) for v in r["box"].split(",")]
        w, h = im.size; x1, x2, y1, y2 = x1 * w, x2 * w, y1 * h, y2 * h; m = (y2 - y1) * 0.35
        im = im.crop((max(0, x1 - m), max(0, y1 - m), min(w, x2 + m), min(h, y2 + m)))
        im.thumbnail((320, 320), Image.LANCZOS)
        b = io.BytesIO(); im.save(b, "JPEG", quality=88)
        return b.getvalue()
    except Exception:
        return r["crop"]


def full_image(path):
    if os.path.splitext(path)[1].lower() in WEB_OK:
        return open(path, "rb").read()
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    im.thumbnail((2560, 2560))
    b = io.BytesIO(); im.save(b, "JPEG", quality=90)
    return b.getvalue()


BLOBS = {"/face/": "SELECT crop FROM faces WHERE id=?", "/thumb/": "SELECT thumb FROM photos WHERE id=?"}
GETS = {"/api/persons": api_persons, "/api/person": api_person,
        "/api/undo": lambda con, q: {"label": last_undo(con)},
        "/api/recheck": lambda con, q: recheck(con, int(q["id"])),
        "/api/who": api_who, "/api/suggest": api_suggest, "/api/tree": api_tree, "/api/folders": api_folders}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, data, ctype="application/json"):
        if not isinstance(data, (bytes, bytearray)):
            data = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=86400" if ctype.startswith("image/") else "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = dict(urllib.parse.parse_qsl(u.query))
        con = db()
        try:
            if u.path in ("/", "/index.html"):
                return self.send(200, open(os.path.join(HERE, "app.html"), "rb").read(), "text/html; charset=utf-8")
            if u.path == "/favicon.ico":
                return self.send(200, open(os.path.join(HERE, "icon.ico"), "rb").read(), "image/x-icon")
            for pre, sql in BLOBS.items():
                if u.path.startswith(pre):
                    i = int(u.path[len(pre):])
                    r = con.execute(sql, (i,)).fetchone()
                    if not (r and r[0]):
                        return self.send(404, {"error": "not found"})
                    return self.send(200, turned(r[0], face_rot(con, i)) if pre == "/face/" else r[0], "image/jpeg")
            if u.path.startswith("/cover/"):
                fid = int(u.path[7:])
                data = turned(cover_image(con, fid), face_rot(con, fid))
                return self.send(200, data, "image/jpeg") if data else self.send(404, {"error": "not found"})
            if u.path.startswith("/full/"):
                r = con.execute("SELECT path, video_path, t FROM photos WHERE id=?", (int(u.path[6:]),)).fetchone()
                if r and r[1] and not os.path.isfile(r[0]):
                    data = video_frame(r[1], r[2])
                    return self.send(200, data, "image/jpeg") if data else self.send(404, {"error": "video not found"})
                if not r or not os.path.isfile(r[0]):
                    return self.send(404, {"error": "file not found"})
                ext = os.path.splitext(r[0])[1].lower()
                ctype = {".png": "image/png", ".bmp": "image/bmp", ".gif": "image/gif"}.get(ext, "image/jpeg")
                return self.send(200, full_image(r[0]), ctype)
            if u.path in GETS:
                return self.send(200, GETS[u.path](con, q))
            self.send(404, {"error": "not found"})
        except Exception as e:
            self.send(500, {"error": repr(e)})
        finally:
            con.close()

    def do_POST(self):
        if self.headers.get("Origin") not in (None, f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
            return self.send(403, {"error": "forbidden"})
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        con = db()
        try:
            r = post(con, self.path, body)
            self.send(200 if r else 404, r or {"error": "unknown"})
        except Exception as e:
            self.send(500, {"error": repr(e)})
        finally:
            con.close()


if __name__ == "__main__":
    import webbrowser
    url = f"http://127.0.0.1:{PORT}"
    try:
        srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    except OSError:   # already running: just open it
        webbrowser.open(url); sys.exit()
    setup()
    print(f"Photo People is running at {url}  (close this window to stop it)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    srv.serve_forever()
