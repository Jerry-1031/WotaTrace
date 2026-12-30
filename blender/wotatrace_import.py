"""Install this one file via Preferences > Add-ons > Install from Disk.
This is a snapshot of a time window, not a 3D reconstruction of the stage.
"""

bl_info = {
    "name": "WotaTrace • Light trails",
    "author": "WotaTrace",
    "version": (0, 1, 0),
    "blender": (4, 3, 0),
    "location": "File > Import > WotaTrace (.wota.json)",
    "category": "Import-Export",
}

import json
from pathlib import Path

import bpy
from bpy.props import FloatProperty, StringProperty
from bpy_extras.io_utils import ImportHelper
from mathutils import Vector


def points(samples, t, height, width, start, end, depth):
    """Catmull–Rom interpolation in the image plane, time along Blender Y."""
    coords = [
        Vector(
            (
                (x - width / 2) * 12 / width,
                depth * ((t[i] - start) / (end - start) - 0.5),
                (height - y) * 12 / width,
            )
        )
        for i, x, y, *_ in samples
    ]
    result = []
    for i in range(len(coords) - 1):
        p, q = coords[i : i + 2]
        a = coords[max(0, i - 1)]
        b = coords[min(len(coords) - 1, i + 2)]
        for j in range(5):
            u = j / 5
            p3 = (
                2 * p
                + (-a + q) * u
                + (2 * a - 5 * p + 4 * q - b) * u * u
                + (-a + 3 * p - 3 * q + b) * u**3
            ) * 0.5
            p3.y = p.y + (q.y - p.y) * u
            result.append(p3)
    return result + coords[-1:]


def import_trails(context, filepath, end=1.0, window=0.45, depth=1.6, radius=0.016):
    doc = json.loads(Path(filepath).read_text(encoding="utf-8-sig"))
    if doc.get("schema") != "wotatrace/1" or doc.get("fields", [])[:3] != ["frame", "x", "y"]:
        raise ValueError("Expected a WotaTrace v1 file")
    src = doc["source"]
    n, d = src["time_base"]
    pts = src["pts"]
    t = [(p - pts[0]) * n / d for p in pts]
    start = end - window
    if window <= 0 or end < 0 or start > t[-1]:
        raise ValueError("Time is outside the video")
    paths = []
    for tr in doc["tracks"]:
        rows = [r for r in tr["samples"] if start <= t[r[0]] <= end]
        if len(rows) < 2:
            continue
        coords = points(rows, t, src["height"], src["width"], start, end, depth)
        rgb = tuple(float(c) / 255 for c in tr["rgb"])
        paths.append((int(tr["id"]), coords, rgb))
    if not paths:
        raise ValueError(f"No moving sticks here. Choose another end time (0–{t[-1]:.2f} s).")
    group = bpy.data.collections.new(f"WotaTrace  ·  {end:.3f}s")
    context.scene.collection.children.link(group)
    group["time_end_s"] = end
    group["window_s"] = window
    group["depth_is_time"] = True
    for key, coords, rgb in paths:
        name = f"Track {key:04d}"
        curve_type = next(
            x.identifier
            for x in bpy.types.BlendDataCurves.bl_rna.functions["new"].parameters["type"].enum_items
            if x.identifier == "CURVE"
        )
        cu = bpy.data.curves.new(name, curve_type)
        cu.dimensions = next(
            v.identifier
            for v in cu.bl_rna.properties["dimensions"].enum_items
            if v.identifier.startswith("3")
        )
        cu.bevel_depth = radius
        cu.bevel_resolution = 3
        cu.use_fill_caps = True
        spline_type = next(
            x.identifier
            for x in bpy.types.CurveSplines.bl_rna.functions["new"].parameters["type"].enum_items
            if x.identifier.startswith("POL")
        )
        sp = cu.splines.new(spline_type)
        sp.points.add(len(coords) - 1)
        for i, p in enumerate(coords):
            sp.points[i].co = (*p, 1)
            sp.points[i].radius = min(1.0, 0.1 + 5 * i / len(coords))
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        mat.diffuse_color = (*rgb, 1)
        bs = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        bs.inputs["Base Color"].default_value = (*rgb, 1)
        bs.inputs["Emission Color"].default_value = (*[x**2.2 for x in rgb], 1.0)
        bs.inputs["Emission Strength"].default_value = 7.0
        cu.materials.append(mat)
        obj = bpy.data.objects.new(name, cu)
        obj["track_id"] = key
        group.objects.link(obj)
    return group


class WOTATRACE_OT_import(bpy.types.Operator, ImportHelper):
    bl_idname = "import_curve.wotatrace"
    bl_label = "Import WotaTrace"
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".json"
    filter_glob: StringProperty(default="*.json", options={"HIDDEN"})
    end: FloatProperty(name="End time (s)", default=1.0, min=0.0, precision=3)
    window: FloatProperty(name="Trail (s)", default=0.45, min=0.01, max=10)
    depth: FloatProperty(name="Time depth", default=1.6, min=0.0, max=30)
    radius: FloatProperty(name="Tube radius", default=0.016, min=0.001, max=0.5, precision=3)

    def execute(self, context):
        try:
            group = import_trails(
                context, self.filepath, self.end, self.window, self.depth, self.radius
            )
        except (OSError, KeyError, ValueError, TypeError, IndexError, ZeroDivisionError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Imported {len(group.objects)} paths")
        return {"FINISHED"}


def menu(self, context):
    self.layout.operator(WOTATRACE_OT_import.bl_idname, text="WotaTrace (.wota.json)")


def register():
    bpy.utils.register_class(WOTATRACE_OT_import)
    bpy.types.TOPBAR_MT_file_import.append(menu)


def unregister():
    bpy.types.TOPBAR_MT_file_import.remove(menu)
    bpy.utils.unregister_class(WOTATRACE_OT_import)


if __name__ == "__main__":
    register()
