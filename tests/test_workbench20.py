import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
import numpy as np
import cv2

from annotations import validate, attributes, interpolate
from data_engine import partition, version, roi_quality, frames, sift_score
from edge import letterbox,decode
from exchange import archive,read_dataset,FORMATS
from quality import HashIndex,inspect
from store import Library


class Workbench(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lib = Library(self.root)
        self.addCleanup(self.lib.db.close)
        self.sid = self.lib.create("货运",["门"])
        self.raw = Path("sample/images/val_0001.jpg").read_bytes()
        self.im = cv2.imdecode(np.frombuffer(self.raw,np.uint8),1)

    def add(self,meta=None):
        i, = self.lib.add_ids(1,[("a.jpg",self.raw,None,meta or {})])
        return self.lib.sample(1,i)

    def test_formats(self):
        for i,fmt in enumerate(FORMATS):
            meta = [{},{"polygon":[[.25,.25],[.75,.25],[.25,.75]]},
                    {"pose":[[.25,.25,2],[.75,.75,1]]},{"truncated":True},
                    {"polygon":[[.25,.25],[.75,.25],[.25,.75]]},{"classify":True}][i]
            box = [0,.5,.5,1,1] if i==5 else [0,.5,.5,.5,.5]
            r = self.add()
            self.lib.update(r,[box],True,shapes=[meta])
            r = self.lib.sample(1,r["id"])
            self.lib.update(r,[],run=dict(model="unit"))
            r = self.lib.sample(1,r["id"])
            self.assertEqual((r["state"],attributes(r)),("已确认",[meta]))
            folder = self.root/str(i)
            with zipfile.ZipFile(io.BytesIO(archive(self.lib,[r],["门"],fmt))) as z:
                z.extractall(folder)
            self.lib.add(1,read_dataset(str(folder),fmt,["门"]))
            row = self.lib.rows(1)[-1]
            np.testing.assert_allclose(row["boxes"],[box])
            for k,v in meta.items():
                self.assertEqual(attributes(row)[0][k],v)

    def test_geometry(self):
        b = [0,.5,.5,1,1]
        for m in ({"pose":[[0,1,4]]},{"polygon":[[0,0],[1,1],[0,1],[1,0]]},{"track":-1}):
            with self.assertRaises(ValueError):
                validate([b],[m])
        with self.assertRaises(ValueError):
            validate([b,b],[{"track":1}]*2)

    def test_groups(self):
        items = [dict(id=i,info=dict(sha=str(i),ph=i*100,video=video,parent=parent))
                 for i,(video,parent) in enumerate([("a",""),("a","b"),("","b"),("","")])]
        m = partition(items,near=0)
        self.assertEqual(m[0],m[2])
        self.assertNotEqual(m[0],m[3])
        with self.assertRaises(ValueError):
            partition(items,near=0,frozen={0:"train",2:"val"})
        row = self.add()
        self.lib.update(row,[],True)
        v = version(self.lib,1,inspect(self.lib.rows(1)),[],"一",4)
        self.assertEqual(v[0]["split"],"train")
        rows = inspect(self.lib.rows(1))
        rows[0]["info"]["validation_only"]=True
        with self.assertRaises(ValueError):
            version(self.lib,1,rows,[],"不能回训",4)

    def test_hash(self):
        index = HashIndex(5)
        for v in range(0,1000,3):
            index.add(v,v)
        self.assertEqual({v for d,v in index.matches(2)},{v for v in range(0,1000,3) if (v^2).bit_count()<=5})
        self.assertGreater(sift_score(self.im,self.im),10)
        self.assertGreater(roi_quality(self.im,[0,.2,.8,1])["blur"],0)

    def test_video(self):
        path = self.root/"clip.avi"
        out = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),10,self.im.shape[1::-1])
        for _ in range(6):
            out.write(self.im)
        out.release()
        self.assertEqual(len(list(frames(str(path),.1,64))),1)
        self.lib.add(1,frames(str(path),.2,-1))
        a,b,c = self.lib.rows(1)
        self.assertEqual(c["info"]["frame"],4)
        for r,x in ((a,.2),(c,.6)):
            self.lib.update(r,[[0,x,.4,.1,.1]],True,shapes=[{"track":2}])
        self.assertEqual(interpolate(self.lib,1,1,3,2),1)
        middle = self.lib.sample(1,2)
        self.assertEqual(middle["state"],"待复核")
        self.assertAlmostEqual(middle["boxes"][0][1],.4)
        self.assertEqual(interpolate(self.lib,1,1,3,2),0)

    def test_letterbox(self):
        for h,w in [(225,781),(561,343)]:
            _,pad = letterbox(np.zeros((h,w,3),np.uint8),416)
            l,t,x,y = pad
            raw = np.array([[[l+x/2],[t+y/2],[x/2],[y/4],[.9]]])
            box, = decode(raw,pad,[.3],.5)
            np.testing.assert_allclose(box,[0,.5,.5,.5,.25,.9])
