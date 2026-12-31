"""显式选择交换格式，不猜测 TXT 类型。完整属性保存在清单中。"""
import io
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import yaml

from annotations import attributes, envelope, validate
from quality import corners, yolo, parse
from store import files, decode

FORMATS = ["YOLO Detection","YOLO Segmentation","YOLO Pose","Pascal VOC","COCO","分类目录"]


def read_dataset(path, fmt, names, mapping=None):
    root = Path(path.strip().strip('"'))
    mapping = mapping or {}
    def cls(name):
        return names.index(mapping.get(name,name))
    if not root.is_dir():
        raise ValueError("请输入本机数据集目录")
    index = {}
    if fmt=="COCO":
        doc = json.loads((root/"annotations.json").read_bytes())
        categories = {c["id"]:cls(c["name"]) for c in doc["categories"]}
        images = {a["id"]:a for a in doc["images"]}
        for a in images.values():
            key = Path(a["file_name"]).name
            if key in index:
                raise ValueError("COCO 图片重名，请先统一文件名")
            index[key] = (a,[])
        for o in doc["annotations"]:
            index[Path(images[o["image_id"]]["file_name"]).name][1].append(o)
    for source,raw,txt in files(str(root)):
        p = Path(source)
        if fmt==FORMATS[0]:
            if mapping and txt:
                txt = "\n".join(" ".join([str(mapping.get(t[0],t[0])),*t[1:]])
                               for line in txt.splitlines() if (t:=line.split()))
            yield source,raw,txt
            continue
        im = decode(raw)
        if im is None:
            yield source,raw,None
            continue
        h,w = im.shape[:2]
        boxes,shapes = [],[]
        if fmt=="COCO":
            if p.name not in index:
                yield source,raw,None
                continue
            image,objects = index.pop(p.name)
            if (w,h)!=(image["width"],image["height"]):
                raise ValueError("COCO 尺寸不符 "+source)
            for o in objects:
                cid = categories[o["category_id"]]
                x,y,b,d = o["bbox"]
                box = [cid,(x+b/2)/w,(y+d/2)/h,b/w,d/h]
                m = {}
                seg = o.get("segmentation")
                if seg:
                    if not isinstance(seg,list) or len(seg)!=1 or len(seg[0])%2:
                        raise ValueError("暂不支持 RLE、多段轮廓或非法坐标")
                    m["polygon"] = [[x/w,y/h] for x,y in zip(seg[0][::2],seg[0][1::2])]
                    box = envelope(cid,m["polygon"])
                if "keypoints" in o:
                    pts = o["keypoints"]
                    if len(pts)%3:
                        raise ValueError("COCO 关键点格式错误")
                    m["pose"] = [[x/w,y/h,v] for x,y,v in zip(pts[::3],pts[1::3],pts[2::3])]
                boxes.append(box)
                shapes.append(m)
        elif fmt=="Pascal VOC":
            xml = root/"Annotations"/(p.stem+".xml")
            if not xml.exists():
                xml = p.with_suffix(".xml")
            if not xml.exists():
                yield source,raw,None
                continue
            try:
                doc = ET.parse(xml)
            except ET.ParseError as exc:
                raise ValueError(f"VOC 文件异常 {xml.name}") from exc
            for o in doc.findall("object"):
                x,y,b,d = [float(o.findtext("bndbox/"+k,"nan")) for k in ("xmin","ymin","xmax","ymax")]
                boxes.append([cls(o.findtext("name")),(x+b-1)/(2*w),(y+d-1)/(2*h),(b-x+1)/w,(d-y+1)/h])
                shapes.append({k:o.findtext(k)=="1" for k in ("difficult","truncated")})
        elif fmt=="分类目录":
            label = p.parent.name
            cid = int(label) if label.isdecimal() and (root/"classes.txt").exists() else cls(label)
            boxes = [[cid,.5,.5,1,1]]
            shapes = [dict(classify=True)]
        elif txt is None:
            yield source,raw,None
            continue
        else:
            for line in txt.splitlines():
                if not line.strip():
                    continue
                tok = line.split()
                cid = int(mapping.get(tok[0],tok[0]))
                a = list(map(float,tok[1:]))
                if fmt=="YOLO Pose":
                    if len(a)<7 or (len(a)-4)%3 or any(not v.is_integer() for v in a[6::3]):
                        raise ValueError("需要 x y v 三元组")
                    boxes.append([cid,*a[:4]])
                    shapes.append(dict(pose=[[x,y,int(v)] for x,y,v in zip(a[4::3],a[5::3],a[6::3])]))
                else:
                    if len(a)<6 or len(a)%2:
                        raise ValueError("需要至少三个顶点")
                    pts = [a[i:i+2] for i in range(0,len(a),2)]
                    shapes.append(dict(polygon=pts))
                    boxes.append(envelope(cid,pts))
        validate(boxes,shapes)
        if parse(yolo(boxes),len(names))[1]:
            raise ValueError("类别或坐标非法 "+source)
        yield source,raw,yolo(boxes),dict(shapes=shapes)
    if index:
        raise ValueError("COCO 标注存在缺图")


def archive(lib,rows,names,fmt,output=None):
    buf = io.BytesIO() if output is None else output
    doc = dict(images=[],annotations=[],categories=[dict(id=i+1,name=n) for i,n in enumerate(names)])
    pose_count = None
    manifest = []
    with ZipFile(buf,"w") as z:
        for r in rows:
            if r.get("state","已确认")!="已确认" or r.get("blocked"):
                raise ValueError("仅能导出已确认且质检通过的图片")
            f = r["info"]
            w,h = f["width"],f["height"]
            attrs = attributes(r)
            validate(r["boxes"],attrs)
            split = r.get("split","")
            prefix = split+"/" if split else ""
            key = f"rv_{r['id']:06}"
            file = key+Path(r["asset"]).suffix
            folder = "images/"+prefix
            if fmt=="分类目录":
                if len(attrs)!=1 or not attrs[0].get("classify"):
                    raise ValueError("分类目录仅接收整图分类")
                folder = prefix+str(r["boxes"][0][0])+"/"
            z.write(lib.root/r["asset"],folder+file)
            manifest.append(dict(file=folder+file,boxes=r["boxes"],info=f,rev=r["rev"]))
            if fmt=="分类目录":
                continue
            doc["images"].append(dict(id=r["id"],width=w,height=h,file_name=folder+file))
            lines = []
            xml = ET.Element("annotation")
            ET.SubElement(xml,"filename").text=file
            dim = ET.SubElement(xml,"size")
            ET.SubElement(dim,"width").text=str(w)
            ET.SubElement(dim,"height").text=str(h)
            for b,m in zip(r["boxes"],attrs):
                if m.get("classify"):
                    raise ValueError("请使用分类目录导出整图分类")
                cid = b[0]
                x,y,u,v = corners(b)
                obj = dict(image_id=r["id"],id=len(doc["annotations"])+1,category_id=cid+1,iscrowd=0,
                           bbox=[x*w,y*h,b[3]*w,b[4]*h],area=b[3]*b[4]*w*h)
                if fmt=="YOLO Segmentation" and "polygon" not in m or fmt=="YOLO Pose" and "pose" not in m:
                    raise ValueError(f"{key} 缺少所选几何类型，禁止自动伪造")
                vals = b.copy()
                if "polygon" in m:
                    pts = m["polygon"]
                    obj["segmentation"] = [[v for a,d in pts for v in (a*w,d*h)]]
                    obj["area"] = abs(sum(a*d-c*b1 for (a,b1),(c,d) in zip(pts,pts[1:]+pts[:1])))*w*h/2
                    if fmt=="YOLO Segmentation":
                        vals = [cid]+[v for p in pts for v in p]
                if "pose" in m:
                    pts = m["pose"]
                    obj.update(keypoints=[v for a,d,t in pts for v in (a*w,d*h,t)],num_keypoints=sum(t>0 for _,_,t in pts))
                    if fmt=="YOLO Pose":
                        if pose_count and pose_count!=len(pts):
                            raise ValueError("关键点数量不一致")
                        pose_count = len(pts)
                        vals += [v for p in pts for v in p]
                doc["annotations"].append(obj)
                lines.append(" ".join(map(str,vals)))
                node = ET.SubElement(xml,"object")
                ET.SubElement(node,"name").text=names[cid]
                for k in ("difficult","truncated"):
                    ET.SubElement(node,k).text=str(int(m.get(k,False)))
                bb = ET.SubElement(node,"bndbox")
                for k,value in zip(("xmin","ymin","xmax","ymax"),(x*w+1,y*h+1,u*w,v*h)):
                    ET.SubElement(bb,k).text=str(value)
            if fmt=="Pascal VOC":
                z.writestr("Annotations/"+key+".xml",ET.tostring(xml,encoding="utf-8"))
            elif fmt.startswith("YOLO"):
                z.writestr("labels/"+prefix+key+".txt","\n".join(lines))
        if fmt=="COCO":
            z.writestr("annotations.json",json.dumps(doc,ensure_ascii=False))
        if fmt.startswith("YOLO") and manifest and split:
            cfg = dict(names=names,train="images/train",val="images/val",test="images/test")
            if pose_count:
                cfg["kpt_shape"]=[pose_count,3]
            z.writestr("data.yaml",yaml.safe_dump(cfg,allow_unicode=True))
        z.writestr("classes.txt","\n".join(names))
        z.writestr("manifest.json",json.dumps(manifest,ensure_ascii=False))
    if output is None:
        return buf.getvalue()
