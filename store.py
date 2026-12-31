"""单机 SQLite 存储。原图以内容摘要命名，预测与编辑分别保留历史。"""

import io
from contextlib import contextmanager
import json
import sqlite3
import zipfile
from pathlib import Path

import cv2
import numpy as np
import yaml

from quality import features, parse, yolo
from triage import mandatory, phase, review_label

SUFFIX = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
STATES = ["未标注", "已预标注", "待复核", "已确认"]


def decode(raw):
    if not raw:
        return None
    try:
        return cv2.imdecode(
            np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
    except cv2.error:
        return None


def files(path):
    root = Path(path.strip().strip('"'))
    if not path.strip() or not root.exists():
        raise ValueError("请输入本机有效目录或图片路径")
    for p in sorted(root.rglob("*")) if root.is_dir() else [root]:
        if p.suffix.lower() not in SUFFIX or not p.is_file():
            continue
        label = p.with_suffix(".txt")
        for parent in p.parents:
            if parent.name.lower() == "images":
                other = parent.parent / "labels" / label.relative_to(parent)
                if other.is_file():
                    label = other
                break
        yield str(p), p.read_bytes(), (
            label.read_text(encoding="utf-8-sig", errors="replace") if label.exists() else None
        )


def class_names(path):
    root = Path(path.strip().strip('"'))
    for name in ("data.yaml", "dataset.yaml", "classes.txt"):
        p = root / name
        if p.is_file():
            text = p.read_text(encoding="utf-8-sig")
            names = text.splitlines() if name.endswith("txt") else yaml.safe_load(text)["names"]
            if isinstance(names, dict):
                names = [names[i] for i in range(len(names))]
            return [str(s).strip() for s in names if str(s).strip()]


def dump(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False)


class Library:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "rail.db", timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS sets(id INTEGER PRIMARY KEY, name TEXT UNIQUE, names TEXT);
            CREATE TABLE IF NOT EXISTS samples(id INTEGER PRIMARY KEY, sid INTEGER, source TEXT,
              asset TEXT, info TEXT, original TEXT, boxes TEXT, errors TEXT, state TEXT,
              human INTEGER, pred TEXT DEFAULT '[]', run TEXT DEFAULT '{}', rev INTEGER DEFAULT 0);
            CREATE INDEX IF NOT EXISTS samples_by_set ON samples(sid,id);
            CREATE TABLE IF NOT EXISTS preference(key TEXT PRIMARY KEY,value TEXT);
            CREATE TABLE IF NOT EXISTS profiles(sid INTEGER PRIMARY KEY, rules TEXT);
            CREATE TABLE IF NOT EXISTS versions(id INTEGER PRIMARY KEY,sid INTEGER,name TEXT,manifest TEXT,created TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS history(id INTEGER PRIMARY KEY, sample INTEGER,
              event TEXT, payload TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS latest_batch(sid INTEGER PRIMARY KEY, ids TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS projects(
              id INTEGER PRIMARY KEY, sid INTEGER NOT NULL, name TEXT NOT NULL,
              kind TEXT NOT NULL, ids TEXT NOT NULL, current_image INTEGER);
            CREATE INDEX IF NOT EXISTS projects_by_set ON projects(sid, id);
            CREATE TABLE IF NOT EXISTS event_imports(
                sid INTEGER, recording TEXT, project INTEGER NOT NULL, PRIMARY KEY(sid,recording));
            CREATE TABLE IF NOT EXISTS repairs(sample INTEGER PRIMARY KEY, added INTEGER NOT NULL);
        """
        )

        # 旧版只记录最后一次检测的图片编号。首次打开时保留这批，不猜测更早的分组。
        if self.db.execute("SELECT 1 FROM latest_batch LIMIT 1").fetchone():
            with self.db:
                self.db.execute("""INSERT INTO projects(sid,name,kind,ids)
                    SELECT sid,'上次检测','ai',ids FROM latest_batch b
                    WHERE NOT EXISTS (SELECT 1 FROM projects p WHERE p.sid=b.sid AND p.kind='ai')""")

    @contextmanager
    def transaction(self):
        """批量操作共用外层事务，任一标注失败时整批撤回。"""
        if self.db.in_transaction:
            yield
        else:
            with self.db:
                self.db.execute("BEGIN IMMEDIATE")
                yield

    def profile(self,sid,rules=None):
        if rules is not None:
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO profiles VALUES(?,?)",(sid,dump(rules)))
        row = self.db.execute("SELECT rules FROM profiles WHERE sid=?",(sid,)).fetchone()
        return json.loads(row[0]) if row else {}

    def create(self, name, names):
        if (
            not name.strip()
            or not names
            or any(not n.strip() for n in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("名称不能为空，类别须唯一")
        with self.db:
            return self.db.execute(
                "INSERT INTO sets(name,names) VALUES(?,?)", (name.strip(), dump(names))
            ).lastrowid

    def sets(self):
        return {r[0]: (r[1], json.loads(r[2])) for r in self.db.execute("SELECT * FROM sets")}

    def _new_project(self, sid, name, kind, ids):
        if not ids:
            return None
        default = "手动标注" if kind == "manual" else "AI 检测"
        name = name.strip() or f"{default} · 图片 {ids[0]} 起"
        return self.db.execute(
            "INSERT INTO projects(sid,name,kind,ids) VALUES(?,?,?,?)",
            (sid, name, kind, dump(ids)),
        ).lastrowid

    def projects(self, sid):
        return [dict(row, ids=json.loads(row["ids"])) for row in self.db.execute(
            "SELECT * FROM projects WHERE sid=? ORDER BY id DESC", (sid,))]

    def rename_project(self, sid, project, name):
        if not name.strip():
            raise ValueError("请填写项目名")
        with self.db:
            self.db.execute("UPDATE projects SET name=? WHERE sid=? AND id=?",
                            (name.strip(), sid, project))

    def remember_position(self, sid, project, image):
        with self.db:
            self.db.execute("""UPDATE projects SET current_image=? WHERE sid=? AND id=?
                               AND current_image IS NOT ?""", (image, sid, project, image))

    def remember_batch(self, sid, completed, name=""):
        ids = [r["id"] for r in completed if r["sid"] == sid]
        with self.transaction():
            return self._new_project(sid, name, "ai", ids)

    def latest_batch(self, sid):
        row = self.db.execute("SELECT ids FROM projects WHERE sid=? AND kind='ai' ORDER BY id DESC LIMIT 1",
                              (sid,)).fetchone()
        return json.loads(row[0]) if row else []

    def add(self, sid, items):
        return len(self.add_ids(sid, items))

    def add_ids(self, sid, items):
        return self._import(sid, items)[0]

    def add_manual(self, sid, items, name=""):
        return self._import(sid, items, manual_name=name)

    def _import(self, sid, items, manual_name=None):
        # 使用本次 INSERT 的真实主键，避免混入旧图或另一窗口刚导入的图片。
        nc = len(self.sets()[sid][1])
        ids, readable = [], []
        with self.transaction():
            for source, raw, txt, *extra in items:
                image = decode(raw)
                f = features(raw, image)
                if manual_name is not None:
                    # 以图片记录区分来源，相同文件也可以作为独立副本进入不同项目。
                    f["manual"] = True
                ext = Path(source).suffix.lower()
                if ext not in SUFFIX:
                    raise ValueError("图片后缀不支持")
                asset = f["sha"] + ext
                if not (self.root / asset).exists():
                    (self.root / asset).write_bytes(raw)
                boxes, errors = parse(txt, nc)
                if extra:
                    f.update(extra[0])
                    if f.get("roi_rect") and image is not None:
                        from data_engine import roi_quality
                        f["roi"] = roi_quality(image,f["roi_rect"])
                    if "shapes" in f:
                        from annotations import validate
                        validate(boxes, f["shapes"])
                cur = self.db.execute(
                    """INSERT INTO samples(sid,source,asset,info,original,boxes,errors,state,human)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                    (
                        sid,
                        source,
                        asset,
                        dump(f),
                        txt,
                        dump(boxes),
                        dump(errors),
                        STATES[0 if txt is None else 2],
                        int(txt is not None),
                    ),
                )
                ids.append(cur.lastrowid)
                if f["width"]:
                    readable.append(cur.lastrowid)
            project = None
            if manual_name is not None:
                project = self._new_project(sid, manual_name, "manual", readable)
        return ids, project

    @staticmethod
    def _sample(row):
        r = dict(row)
        for key in ["info", "boxes", "errors", "pred", "run"]:
            r[key] = json.loads(r[key])
        return r

    def rows(self, sid):
        return [self._sample(row) for row in self.db.execute(
            """SELECT s.*,coalesce(a.added,0) AS added FROM samples s
               LEFT JOIN repairs a ON a.sample=s.id WHERE s.sid=? ORDER BY s.id""", (sid,)
        )]

    def review_index(self, sid):
        """导航及重图筛查只需要摘要，避免逐张解析整个库的预测和历史参数。"""
        rows = self.db.execute(
            "SELECT id,source,state,info FROM samples WHERE sid=? ORDER BY id", (sid,)
        )
        return [dict(row, info=json.loads(row["info"])) for row in rows]

    def sample(self, sid, sample_id):
        row = self.db.execute(
            """SELECT s.*,coalesce(a.added,0) AS added FROM samples s
               LEFT JOIN repairs a ON a.sample=s.id WHERE s.sid=? AND s.id=?""", (sid, sample_id)
        ).fetchone()
        if not row:
            raise ValueError("当前数据集没有这张图")
        return self._sample(row)

    def image(self, r):
        return decode((self.root / r["asset"]).read_bytes())

    def failure(self, r, exc, model):
        """只保存错误类型，不把文件路径或异常堆栈写入导出包。"""
        self.update(r, [], run={"failed": True, "error": type(exc).__name__, "model": model})

    def update(self, r, boxes, confirm=False, run=None, origins=None, shapes=None, interpolated=None):
        nc = len(self.sets()[r["sid"]][1])
        clean, errors = parse(yolo(boxes), nc)
        if errors or not r["info"]["width"]:
            raise ValueError("框不合法或图片损坏，请检查")
        prediction = run is not None
        hint_links = []
        if not prediction and origins is not None:
            from clues import describe_origins
            hint_links = describe_origins(r, nc, origins, len(boxes))
        added = r.get("added", 0)
        if prediction:
            pred = boxes
            if r["human"] or run.get("failed"):
                clean, state, issues = r["boxes"], r["state"], r["errors"]
            else:
                state, issues = STATES[1], []
        else:
            pred, run = r["pred"], r["run"]
            state, issues = STATES[3 if confirm else 2], []
            # 只计零预测后新增并保留的框。原有导入框、先前人工工作和往返保存不重复计数。
            before = r["boxes"] if r["human"] else []
            if phase(r) == "成功无框":
                added = max(0, min(len(clean), added + len(clean)-len(before)))
            else:
                added = min(added, len(clean))
        from annotations import attributes, validate
        info = dict(r["info"])
        if prediction:
            shapes = run.get("shapes",[{} for _ in boxes])
            validate(boxes,shapes)
        if not prediction or not (r["human"] or run.get("failed")):
            if shapes is None and any(attributes(r)):
                raise ValueError("存在多类型标注，请刷新画布后操作")
            shapes = shapes if shapes is not None else [{} for _ in clean]
            validate(clean,shapes)
            info["shapes"] = shapes
            info.pop("interpolated",None)
            info.pop("second_review",None)
            if interpolated:
                info["interpolated"] = interpolated
        with self.transaction():
            cur = self.db.execute(
                """UPDATE samples SET info=?,boxes=?,errors=?,state=?,human=?,
                pred=?,run=?,rev=rev+1 WHERE id=? AND rev=?""",
                (
                    dump(info),dump(clean),
                    dump(issues),
                    state,
                    r["human"] if prediction else 1,
                    dump(pred),
                    dump(run),
                    r["id"],
                    r["rev"],
                ),
            )
            if not cur.rowcount:
                raise ValueError("此图刚被修改，请刷新后重试")
            self.db.execute("INSERT OR REPLACE INTO repairs(sample,added) VALUES(?,?)",
                            (r["id"],added))
            payload = {"pred": pred, "run": run} if prediction else {"boxes": clean}
            if hint_links:
                payload["adopted_hints"] = hint_links
            payload.update(previous_shapes=attributes(r),shapes=shapes,interpolated=interpolated,rev=r["rev"]+1, added=added, state=state, before=r["boxes"])
            event = ("推理失败" if run.get("failed") else "推理") if prediction else state
            if prediction and run.get("replay"):
                event = "历史预测回放"
            self.db.execute(
                "INSERT INTO history(sample,event,payload) VALUES(?,?,?)",
                (r["id"], event, dump(payload)),
            )

    def history(self, r, limit=-1):
        return [
            dict(time=t, event=e, data=json.loads(p))
            for t, e, p in self.db.execute(
                "SELECT created,event,payload FROM history WHERE sample=? ORDER BY id DESC LIMIT ?",
                (r["id"], limit),
            )
        ]

    def export(self, rows, names, hard=False, *, demo=False):
        buf = io.BytesIO()
        manifest = []
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for r in rows:
                if not hard and any(m.get("classify") for m in r["info"].get("shapes",[])):
                    raise ValueError("整图分类请通过多格式导出")
                if not hard and (mandatory(r) or r["state"] != STATES[3] or r["blocked"]):
                    continue
                key = f"rv_{r['id']:06}"
                z.write(self.root / r["asset"], "images/" + key + Path(r["asset"]).suffix)
                if not r["errors"] and (r["boxes"] or r["state"] == STATES[3]):
                    z.writestr("labels/" + key + ".txt", yolo(r["boxes"]))
                manifest.append(
                    dict(
                        key=key, metadata=r["info"],
                        sha256=r["info"]["sha"],
                        source=Path(r["source"]).name if demo else r["source"],
                        inference=phase(r), review=review_label(r), added=r.get("added",0),
                        **{
                            k: r[k]
                            for k in [
                                "state",
                                "original",
                                "boxes",
                                "pred",
                                "run",
                                "issues",
                                "score",
                                "reasons",
                                "human",
                            ]
                        },
                    )
                )
            z.writestr("review.json", dump(dict(names=names, review_only=hard,
                                               demo_only=demo, samples=manifest)))
            if demo:
                z.writestr("演示验证图请勿回训.txt",
                           "该包包含公开验证样例，请勿加入训练集或替换评估基准。")
            z.writestr("classes.txt", "\n".join(names))
            if not hard:
                z.writestr(
                    "data.yaml",
                    yaml.safe_dump(dict(train=None if demo else "images",
                                        val="images" if demo else None, names=names), allow_unicode=True),
                )
            else:
                z.writestr(
                    "仅供复核.txt", "包含未确认样本，缺失或无效标签不生成 TXT。请勿直接训练。"
                )
        return buf.getvalue()
