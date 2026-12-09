# A sculpture in time is the right frame for this—when a masonry wall breathes and ripples out of a field of wild grass, the tension between rigid geometry and living growth carries its own quiet drama.

import os
import bpy
from bpy.app.handlers import persistent

ANIM_DIR = "/mnt/software/gh_Anim"
TARGET_OBJ_NAME = "wall_frame_0001"
MATERIAL_NAME = "BrickWall_Mat"
IMPORT_SCALE = 0.50

APPLY_RENDER_DEFAULTS = False
PRESERVE_EXISTING_MATERIAL = True
SAMPLES = 128
USE_DENOISE = True


def ensure_brick_material(name=MATERIAL_NAME):
    mat = bpy.data.materials.get(name)
    if mat is not None:
        if PRESERVE_EXISTING_MATERIAL:
            mat.use_nodes = True
            return mat

    if mat is None:
        mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True

    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    if len(nodes) == 0:
        out = nodes.new("ShaderNodeOutputMaterial")
        out.location = (400, 0)
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (100, 0)
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    return mat


def _find_frame_obj_path(frame_num):
    candidates = [
        os.path.join(ANIM_DIR, f"frame_{frame_num:04d}.obj"),
        os.path.join(ANIM_DIR, f"frame_{frame_num:05d}.obj"),
        os.path.join(ANIM_DIR, f"frame_{frame_num}.obj"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def _parse_obj_fast(filepath, scale=1.0):
    """Pure-Python OBJ parser loading vertices and faces directly in Z-up orientation."""
    verts = []
    faces = []
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                x = float(parts[1]) * scale
                y = float(parts[2]) * scale
                z = float(parts[3]) * scale
                verts.append((x, y, z))
            elif line.startswith("f "):
                parts = line.split()[1:]
                face = [int(p.split("/")[0]) - 1 for p in parts]
                if len(face) >= 3:
                    faces.append(face)
    return verts, faces


def _apply_material_to_mesh(mesh, mat):
    if mesh is None or mat is None:
        return
    if len(mesh.materials) == 0:
        mesh.materials.append(mat)
    else:
        mesh.materials[0] = mat
    if len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("material_index", [0] * len(mesh.polygons))


def _purge_orphan_meshes(keep_mesh):
    for m in list(bpy.data.meshes):
        if m != keep_mesh and m.users == 0:
            bpy.data.meshes.remove(m)


def apply_render_settings(scene):
    scene.render.use_lock_interface = True
    if not APPLY_RENDER_DEFAULTS:
        return
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = SAMPLES
    scene.cycles.use_denoising = USE_DENOISE
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        pass


@persistent
def update_brick_frame(scene, depsgraph=None):
    obj = bpy.data.objects.get(TARGET_OBJ_NAME)
    if obj is None or obj.type != "MESH":
        return

    frame_num = scene.frame_current
    obj_path = _find_frame_obj_path(frame_num)
    if obj_path is None:
        return

    expected_tag = f"gh_frame_{frame_num:04d}"
    if obj.data and obj.data.get("gh_frame_tag") == expected_tag:
        return

    try:
        verts, faces = _parse_obj_fast(obj_path, scale=IMPORT_SCALE)
    except Exception as exc:
        print(f"[brickDance] Failed reading {obj_path}: {exc}")
        return

    if not verts or not faces:
        return

    new_mesh = bpy.data.meshes.new(name=f"wall_mesh_{frame_num:04d}")
    new_mesh.from_pydata(verts, [], faces)
    new_mesh.update()

    mat = ensure_brick_material(MATERIAL_NAME)
    _apply_material_to_mesh(new_mesh, mat)
    new_mesh["gh_frame_tag"] = expected_tag

    old_mesh = obj.data
    obj.data = new_mesh

    if old_mesh and old_mesh != new_mesh and old_mesh.users == 0:
        bpy.data.meshes.remove(old_mesh)
    _purge_orphan_meshes(new_mesh)


@persistent
def on_render_init(scene, depsgraph=None):
    obj = bpy.data.objects.get(TARGET_OBJ_NAME)
    if obj and obj.data and "gh_frame_tag" in obj.data:
        del obj.data["gh_frame_tag"]
    update_brick_frame(scene, depsgraph)


@persistent
def on_render_pre(scene, depsgraph=None):
    update_brick_frame(scene, depsgraph)


def register_handler():
    scene = bpy.context.scene
    ensure_brick_material(MATERIAL_NAME)
    apply_render_settings(scene)

    for handler_list in (
        bpy.app.handlers.frame_change_pre,
        bpy.app.handlers.render_init,
        bpy.app.handlers.render_pre,
    ):
        for h in list(handler_list):
            if getattr(h, "__name__", "") in (
                "update_brick_frame",
                "on_render_init",
                "on_render_pre",
            ):
                handler_list.remove(h)

    bpy.app.handlers.frame_change_pre.append(update_brick_frame)
    bpy.app.handlers.render_init.append(on_render_init)
    bpy.app.handlers.render_pre.append(on_render_pre)
    update_brick_frame(scene)


register_handler()