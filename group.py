"""Sort newly found faces into people. Runs at the end of every scan; only faces not grouped before are touched,
so names, moves and groups you made by hand always stay as they are.

New faces that look like an existing person (named or not) join them; the rest are grouped among themselves into
new unnamed people, and small or side-on faces join the person they look most like. Faces that match nobody stay
in "Unsorted", where the app's "Who is this?" and "Same person?" cards help you place them.
"""
import numpy as np
from sklearn.cluster import AgglomerativeClustering

THRESHOLD = 0.45   # cosine distance for grouping new faces together (average linkage)
ATTACH = 0.50      # similarity a single face needs to join a person
MAX_SEED = 25000   # shortcut: average linkage needs n^2/2 distances (25k = 2.5 GB); go chunked if one scan finds far more


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def group(con):
    from app import one_per_person
    rows = con.execute("SELECT id, face_px, quality, frontal, emb FROM faces WHERE grouped IS NULL AND person_id IS NULL").fetchall()
    if not rows:
        with con:
            con.execute("UPDATE faces SET grouped=1 WHERE grouped IS NULL")
        return "No new faces."
    ids = np.array([r[0] for r in rows]); px = np.array([r[1] for r in rows])
    ql = np.array([r[2] for r in rows]); fr = np.array([r[3] for r in rows])
    E = unit(np.vstack([np.frombuffer(r[4], np.float32) for r in rows]))

    # every existing person's average look (named, unnamed and hidden: strangers keep joining the hidden ones)
    acc = {}
    for pid, emb in con.execute("SELECT person_id, emb FROM faces WHERE person_id > 0"):
        e = np.frombuffer(emb, np.float32)
        a = acc.get(pid)
        acc[pid] = e / np.linalg.norm(e) + (a if a is not None else 0)
    cents = {p: unit(a) for p, a in acc.items()}

    seed = np.where((px >= 60) & (ql >= 0.3) & (fr >= 0.4))[0]
    if len(seed) > MAX_SEED:
        seed = seed[np.argsort(-ql[seed])[:MAX_SEED]]
    labels = np.full(len(ids), -1)
    if len(seed) >= 2:
        labels[seed] = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                               distance_threshold=THRESHOLD).fit_predict(E[seed])
    groups = {}
    for i in np.where(labels >= 0)[0]:
        groups.setdefault(labels[i], []).append(i)

    new_people = 0
    assign = {}
    with con:
        P = list(cents); C = np.vstack([cents[p] for p in P]) if P else np.zeros((0, 512), np.float32)
        for members in sorted(groups.values(), key=len, reverse=True):
            c = unit(E[members].mean(0))
            s = C @ c if len(P) else np.zeros(0)
            if len(s) and s.max() >= ATTACH + 0.05:
                pid = P[int(s.argmax())]
            elif len(members) >= 2:
                pid = con.execute("INSERT INTO persons(name) VALUES(NULL)").lastrowid
                new_people += 1; cents[pid] = c
            else:
                continue
            for i in members:
                assign[i] = pid
        # the remaining (smaller / side-on) faces join whoever they look most like
        P = list(cents)
        if P:
            C = np.vstack([cents[p] for p in P])
            for i in np.where(ql >= 0.12)[0]:
                if i not in assign:
                    s = C @ E[i]; j = int(s.argmax())
                    if s[j] >= ATTACH:
                        assign[i] = P[j]
        con.executemany("UPDATE faces SET person_id=? WHERE id=?", [(int(p), int(ids[i])) for i, p in assign.items()])
        phs = [p for (p,) in con.execute("SELECT DISTINCT photo_id FROM faces WHERE grouped IS NULL")]
        n_dup = one_per_person(con, phs, prefer={int(i) for (i,) in con.execute("SELECT id FROM faces WHERE grouped=1")})
        con.execute("UPDATE faces SET grouped=1 WHERE grouped IS NULL")
        con.execute("""UPDATE persons SET cover_face=(SELECT f.id FROM faces f WHERE f.person_id=persons.id ORDER BY f.quality DESC LIMIT 1)
                       WHERE cover_face IS NULL OR cover_face NOT IN (SELECT id FROM faces WHERE person_id=persons.id)""")
    return (f"{len(ids)} new faces: {len(assign)} placed ({new_people} new people), {len(ids) - len(assign)} unsorted"
            + (f", {n_dup} doubles fixed" if n_dup else "") + ".")
