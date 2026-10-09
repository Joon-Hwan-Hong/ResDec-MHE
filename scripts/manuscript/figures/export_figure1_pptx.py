"""Export the Figure 1 geometry as native editable PowerPoint objects.

Uses Python's XML/ZIP modules only. Text, vector shapes, paths and arrowheads stay
native; the seven source illustrations/logos are embedded unchanged as PNG media.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NS = {
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
for prefix, uri in NS.items():
    ET.register_namespace(prefix, uri)


def element(tag, attrs=None, parent=None, **kw):
    if ":" in tag:
        pre, name = tag.split(":")
        tag = "{" + NS[pre] + "}" + name
    e = ET.Element(tag, attrs or kw)
    if parent is not None:
        parent.append(e)
    return e


def xml(e):
    return ET.tostring(e, encoding="utf-8", xml_declaration=True)


def rels(items):
    e = ET.Element(
        "Relationships",
        xmlns="http://schemas.openxmlformats.org/package/2006/relationships",
    )
    for ident, typ, target in items:
        ET.SubElement(
            e, "Relationship", Id=ident, Type=NS["r"] + "/" + typ, Target=target
        )
    return xml(e)


def group_tree(parent):
    tree = element("p:spTree", parent=parent)
    nv = element("p:nvGrpSpPr", parent=tree)
    element("p:cNvPr", {"id": "1", "name": "Figure 1 canvas"}, nv)
    element("p:cNvGrpSpPr", parent=nv)
    element("p:nvPr", parent=nv)
    gp = element("p:grpSpPr", parent=tree)
    xf = element("a:xfrm", parent=gp)
    for tag, attrs in [
        ("off", {"x": "0", "y": "0"}),
        ("ext", {"cx": "0", "cy": "0"}),
        ("chOff", {"x": "0", "y": "0"}),
        ("chExt", {"cx": "0", "cy": "0"}),
    ]:
        element("a:" + tag, attrs, xf)
    return tree


def fill(parent, colour):
    f = element("a:solidFill" if colour else "a:noFill", parent=parent)
    if colour:
        element("a:srgbClr", {"val": colour}, f)


def stroke(parent, node, scale):
    ln = element(
        "a:ln", {"w": str(round(node.get("sw", 1) * scale)), "cap": "rnd"}, parent
    )
    fill(ln, node.get("stroke"))
    if node.get("stroke"):
        element("a:prstDash", {"val": "dash" if node.get("dash") else "solid"}, ln)


def transform(parent, x, y, w, h, scale):
    xf = element("a:xfrm", parent=parent)
    element("a:off", {"x": str(round(x * scale)), "y": str(round(y * scale))}, xf)
    element(
        "a:ext",
        {"cx": str(max(1, round(w * scale))), "cy": str(max(1, round(h * scale)))},
        xf,
    )


def shape(tree, node, ident, scale):
    k = node["kind"]
    sp = element("p:sp", parent=tree)
    nv = element("p:nvSpPr", parent=sp)
    element("p:cNvPr", {"id": str(ident), "name": node["id"]}, nv)
    element("p:cNvSpPr", {"txBox": "1"} if k == "text" else {}, nv)
    element("p:nvPr", parent=nv)
    prop = element("p:spPr", parent=sp)
    if k in ("path", "polygon"):
        points = node["points"]
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x, y = min(xs), min(ys)
        w, h = max(max(xs) - x, 1), max(max(ys) - y, 1)
    else:
        x, y, w, h = [node[a] for a in ("x", "y", "w", "h")]
    transform(prop, x, y, w, h, scale)
    if node.get("rotation"):
        prop.find("{" + NS["a"] + "}xfrm").set(
            "rot", str(round(node["rotation"] * 60000))
        )
    if k in ("path", "polygon"):
        geom = element("a:custGeom", parent=prop)
        for tag in ["avLst", "gdLst", "ahLst", "cxnLst"]:
            element("a:" + tag, parent=geom)
        element("a:rect", {"l": "0", "t": "0", "r": "r", "b": "b"}, geom)
        path = element(
            "a:path",
            {
                "w": "100000",
                "h": "100000",
                "fill": "norm" if k == "polygon" else "none",
                "stroke": "1" if node.get("stroke") else "0",
            },
            element("a:pathLst", parent=geom),
        )
        for i, (px, py) in enumerate(points):
            q = element("a:moveTo" if i == 0 else "a:lnTo", parent=path)
            element(
                "a:pt",
                {
                    "x": str(round((px - x) / w * 100000)),
                    "y": str(round((py - y) / h * 100000)),
                },
                q,
            )
        if k == "polygon":
            element("a:close", parent=path)
    else:
        geom = element(
            "a:prstGeom",
            {
                "prst": "ellipse"
                if k == "ellipse"
                else "roundRect"
                if node.get("r")
                else "rect"
            },
            prop,
        )
        av = element("a:avLst", parent=geom)
        if node.get("r"):
            element(
                "a:gd",
                {
                    "name": "adj",
                    "fmla": "val " + str(round(node["r"] / min(w, h) * 100000)),
                },
                av,
            )
    fill(prop, None if k == "text" else node.get("fill"))
    stroke(prop, {"stroke": None} if k == "text" else node, scale)
    if k != "text":
        return
    tb = element("p:txBody", parent=sp)
    element(
        "a:bodyPr",
        {
            "wrap": "none",
            "lIns": "0",
            "tIns": "0",
            "rIns": "0",
            "bIns": "0",
            "anchor": "t",
        },
        tb,
    )
    element("a:lstStyle", parent=tb)
    font = round(node["size"] * scale / 12700 * 100)
    for value in node["text"].split("\n"):
        para = element("a:p", parent=tb)
        ppr = element(
            "a:pPr",
            {"algn": {"center": "ctr", "right": "r"}.get(node["align"], "l")},
            para,
        )
        element("a:spcPct", {"val": "115000"}, element("a:lnSpc", parent=ppr))
        element("a:spcPts", {"val": "0"}, element("a:spcBef", parent=ppr))
        element("a:spcPts", {"val": "0"}, element("a:spcAft", parent=ppr))
        run = element("a:r", parent=para)
        rp = element(
            "a:rPr",
            {
                "lang": "en-US",
                "sz": str(font),
                "b": "1" if node["bold"] else "0",
                "i": "1" if node["italic"] else "0",
            },
            run,
        )
        fill(rp, node["color"])
        element("a:latin", {"typeface": "Arial"}, rp)
        t = element("a:t", parent=run)
        t.text = value
        element("a:endParaRPr", {"lang": "en-US", "sz": str(font)}, para)


def picture(tree, node, ident, relationship, scale):
    pic = element("p:pic", parent=tree)
    nv = element("p:nvPicPr", parent=pic)
    element(
        "p:cNvPr", {"id": str(ident), "name": node["id"], "descr": node["role"]}, nv
    )
    element("a:picLocks", {"noChangeAspect": "1"}, element("p:cNvPicPr", parent=nv))
    element("p:nvPr", parent=nv)
    blip = element("p:blipFill", parent=pic)
    element("a:blip", {"{" + NS["r"] + "}embed": relationship}, blip)
    if node.get("crop_bottom"):
        element("a:srcRect", {"b": str(round(node["crop_bottom"] * 100000))}, blip)
    element("a:fillRect", parent=element("a:stretch", parent=blip))
    prop = element("p:spPr", parent=pic)
    iw, ih = struct.unpack(">II", Path(node["path"]).read_bytes()[16:24])
    ih *= 1 - node.get("crop_bottom", 0)
    ratio = min(node["w"] / iw, node["h"] / ih)
    w, h = iw * ratio, ih * ratio
    transform(
        prop,
        node["x"] + (node["w"] - w) / 2,
        node["y"] + (node["h"] - h) / 2,
        w,
        h,
        scale,
    )
    element("a:avLst", parent=element("a:prstGeom", {"prst": "rect"}, prop))


def theme():
    e = element("a:theme", {"name": "Editable scientific figure"})
    el = element("a:themeElements", parent=e)
    cs = element("a:clrScheme", {"name": "Scientific roles"}, el)
    for n, v in [
        ("dk1", "242424"),
        ("lt1", "FFFFFF"),
        ("dk2", "646A70"),
        ("lt2", "F6F8FA"),
        ("accent1", "0072B2"),
        ("accent2", "D55E00"),
        ("accent3", "009E73"),
        ("accent4", "CC79A7"),
        ("accent5", "707070"),
        ("accent6", "B8C0C7"),
        ("hlink", "0072B2"),
        ("folHlink", "646A70"),
    ]:
        element("a:srgbClr", {"val": v}, element("a:" + n, parent=cs))
    fs = element("a:fontScheme", {"name": "Arial"}, el)
    for n in ["majorFont", "minorFont"]:
        f = element("a:" + n, parent=fs)
        for g in ["latin", "ea", "cs"]:
            element("a:" + g, {"typeface": "Arial"}, f)
    fm = element("a:fmtScheme", {"name": "Simple native objects"}, el)
    for list_name in ["fillStyleLst", "lnStyleLst", "effectStyleLst", "bgFillStyleLst"]:
        lst = element("a:" + list_name, parent=fm)
        for _ in range(3):
            if list_name == "effectStyleLst":
                element("a:effectLst", parent=element("a:effectStyle", parent=lst))
            elif list_name == "lnStyleLst":
                ln = element(
                    "a:ln",
                    {"w": "9525", "cap": "flat", "cmpd": "sng", "algn": "ctr"},
                    lst,
                )
                element(
                    "a:schemeClr", {"val": "phClr"}, element("a:solidFill", parent=ln)
                )
                element("a:prstDash", {"val": "solid"}, ln)
            else:
                element(
                    "a:schemeClr", {"val": "phClr"}, element("a:solidFill", parent=lst)
                )
    return xml(e)


def export_geometry(spec, output: Path, overwrite: bool = False):
    output = Path(output)
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"PPTX already exists; use --overwrite only for an intentional replacement: {output}"
        )
    scale = spec["width_inches"] * 914400 / spec["width"]
    parts = {}
    slide = element("p:sld")
    tree = group_tree(
        element("p:cSld", {"name": "Figure 1 — integrated framework"}, slide)
    )
    relationships = [("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml")]
    media = []
    for i, node in enumerate(spec["nodes"], 2):
        if node["kind"] == "image":
            name = "image" + str(len(media) + 1) + ".png"
            rid = "rId" + str(len(relationships) + 1)
            data = Path(node["path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != node["sha256"]:
                raise ValueError(
                    f"Figure1 picture changed before PPTX export: {node['path']}"
                )
            parts["ppt/media/" + name] = data
            relationships.append((rid, "image", "../media/" + name))
            media.append(
                {
                    "object": node["id"],
                    "path": node["path"],
                    "package_path": "ppt/media/" + name,
                    "sha256": node["sha256"],
                }
            )
            picture(tree, node, i, rid, scale)
        else:
            shape(tree, node, i, scale)
    element("a:masterClrMapping", parent=element("p:clrMapOvr", parent=slide))
    parts["ppt/slides/slide1.xml"] = xml(slide)
    parts["ppt/slides/_rels/slide1.xml.rels"] = rels(relationships)
    p = element("p:presentation")
    masters = element("p:sldMasterIdLst", parent=p)
    element(
        "p:sldMasterId", {"id": "2147483648", "{" + NS["r"] + "}id": "rId2"}, masters
    )
    element(
        "p:sldId",
        {"id": "256", "{" + NS["r"] + "}id": "rId1"},
        element("p:sldIdLst", parent=p),
    )
    element(
        "p:sldSz",
        {
            "cx": str(round(spec["width_inches"] * 914400)),
            "cy": str(round(spec["height_inches"] * 914400)),
            "type": "custom",
        },
        p,
    )
    element("p:notesSz", {"cx": "6858000", "cy": "9144000"}, p)
    parts["ppt/presentation.xml"] = xml(p)
    parts["ppt/_rels/presentation.xml.rels"] = rels(
        [
            ("rId1", "slide", "slides/slide1.xml"),
            ("rId2", "slideMaster", "slideMasters/slideMaster1.xml"),
        ]
    )
    master = element("p:sldMaster")
    group_tree(element("p:cSld", parent=master))
    mapping = {
        "bg1": "lt1",
        "tx1": "dk1",
        "bg2": "lt2",
        "tx2": "dk2",
        **{"accent" + str(i): "accent" + str(i) for i in range(1, 7)},
        "hlink": "hlink",
        "folHlink": "folHlink",
    }
    element("p:clrMap", mapping, master)
    element(
        "p:sldLayoutId",
        {"id": "2147483649", "{" + NS["r"] + "}id": "rId1"},
        element("p:sldLayoutIdLst", parent=master),
    )
    tx = element("p:txStyles", parent=master)
    for n in ["titleStyle", "bodyStyle", "otherStyle"]:
        element("p:" + n, parent=tx)
    parts["ppt/slideMasters/slideMaster1.xml"] = xml(master)
    parts["ppt/slideMasters/_rels/slideMaster1.xml.rels"] = rels(
        [
            ("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml"),
            ("rId2", "theme", "../theme/theme1.xml"),
        ]
    )
    layout = element("p:sldLayout", {"type": "blank", "preserve": "1"})
    group_tree(element("p:cSld", {"name": "Blank figure canvas"}, layout))
    element("a:masterClrMapping", parent=element("p:clrMapOvr", parent=layout))
    parts["ppt/slideLayouts/slideLayout1.xml"] = xml(layout)
    parts["ppt/slideLayouts/_rels/slideLayout1.xml.rels"] = rels(
        [("rId1", "slideMaster", "../slideMasters/slideMaster1.xml")]
    )
    parts["ppt/theme/theme1.xml"] = theme()
    parts["_rels/.rels"] = rels([("rId1", "officeDocument", "ppt/presentation.xml")])
    ct = ET.Element(
        "Types", xmlns="http://schemas.openxmlformats.org/package/2006/content-types"
    )
    for ext, mime in [
        ("rels", "application/vnd.openxmlformats-package.relationships+xml"),
        ("xml", "application/xml"),
        ("png", "image/png"),
    ]:
        ET.SubElement(ct, "Default", Extension=ext, ContentType=mime)
    for path, kind in [
        ("ppt/presentation.xml", "presentation.main"),
        ("ppt/slides/slide1.xml", "slide"),
        ("ppt/slideMasters/slideMaster1.xml", "slideMaster"),
        ("ppt/slideLayouts/slideLayout1.xml", "slideLayout"),
    ]:
        ET.SubElement(
            ct,
            "Override",
            PartName="/" + path,
            ContentType="application/vnd.openxmlformats-officedocument.presentationml."
            + kind
            + "+xml",
        )
    ET.SubElement(
        ct,
        "Override",
        PartName="/ppt/theme/theme1.xml",
        ContentType="application/vnd.openxmlformats-officedocument.theme+xml",
    )
    parts["[Content_Types].xml"] = xml(ct)
    for name, data in parts.items():
        if name.endswith((".xml", ".rels")):
            ET.fromstring(data)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=".figure1-pptx-", suffix=".pptx", dir=output.parent, delete=False
    ) as tmp:
        temporary = Path(tmp.name)
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in sorted(parts.items()):
                info = zipfile.ZipInfo(name, (2026, 10, 5, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(info, data)
        if overwrite:
            os.replace(temporary, output)
        else:
            os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    report = {
        "pptx_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "geometry_sha256": hashlib.sha256(
            json.dumps(spec, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest(),
        "native_objects": len(spec["nodes"]) - len(media),
        "native_textboxes": sum(n["kind"] == "text" for n in spec["nodes"]),
        "native_vector_objects": sum(
            n["kind"] not in ("text", "image") for n in spec["nodes"]
        ),
        "picture_objects": media,
        "full_slide_screenshot_present": False,
        "slide_inches": [spec["width_inches"], spec["height_inches"]],
        "scope": "Native OOXML shapes/text/custom paths from shared geometry; unchanged PNG logos/source plots; no model calculation or installation.",
    }
    output.with_suffix(output.suffix + ".package.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    from figure1_design import build_geometry

    result = export_geometry(build_geometry(args.assets), args.out, args.overwrite)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "picture_objects"}, indent=2
        )
    )
