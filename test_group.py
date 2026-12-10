"""Self-check for the grouping step (no face models needed):  .venv\\Scripts\\python.exe test_group.py"""
import os, sqlite3, tempfile
import numpy as np

os.environ["PHOTO_PEOPLE_DATA"] = tempfile.mkdtemp()
import scan, group   # noqa: E402  (after the data folder is set)

rng = np.random.default_rng(1)
A, B = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 512)))


def face_like(c):
    e = c + rng.normal(scale=0.02, size=512)
    return (e / np.linalg.norm(e)).astype(np.float32).tobytes()


def add_photo(con, path, people):
    pid = con.execute("INSERT INTO photos(path, folder) VALUES(?, 'x')", (path,)).lastrowid
    for c in people:
        con.execute("INSERT INTO faces(photo_id, box, face_px, quality, frontal, emb) VALUES(?, '0.1,0.1,0.3,0.3', 120, 0.8, 0.9, ?)",
                    (pid, face_like(c)))


con = scan.connect()
with con:
    for i in range(5):
        add_photo(con, f"p{i}.jpg", [A, B])   # A and B together in five photos
print(group.group(con))
by = dict(con.execute("SELECT person_id, COUNT(*) FROM faces GROUP BY 1"))
assert len(by) == 2 and sorted(by.values()) == [5, 5], by   # two people, five faces each, one per photo
pa = con.execute("SELECT person_id FROM faces WHERE id=1").fetchone()[0]
with con:
    con.execute("UPDATE persons SET name='Alice' WHERE id=?", (pa,))
    add_photo(con, "new.jpg", [A])
print(group.group(con))
assert con.execute("SELECT person_id FROM faces ORDER BY id DESC LIMIT 1").fetchone()[0] == pa   # a new face of A joins Alice
assert con.execute("SELECT COUNT(*) FROM faces WHERE grouped IS NULL").fetchone()[0] == 0
assert group.group(con) == "No new faces."
print("ok")
