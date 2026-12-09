#! python 3
import os
import Rhino
import scriptcontext as sc

can_export = bool(export) if "export" in globals() and export is not None else False
frame_idx = sc.sticky.get("gh_current_frame", -1)

raw_dir = str(folder).strip() if "folder" in globals() and folder else r"H:\gh_Anim\obj_out"
out_folder = ("Z:" + raw_dir.replace("/", "\\")) if raw_dir.startswith("/") else raw_dir.replace("/", "\\")

incoming = mesh if "mesh" in globals() and mesh is not None else []
if not isinstance(incoming, (list, tuple)):
    incoming = [incoming]

def _to_meshes(item):
    if item is None:
        return []
    if isinstance(item, Rhino.Geometry.Mesh):
        return [item]
    if isinstance(item, Rhino.Geometry.Brep):
        ms = Rhino.Geometry.Mesh.CreateFromBrep(item, Rhino.Geometry.MeshingParameters.Default)
        return list(ms) if ms else []
    if hasattr(item, "ToBrep"):
        b = item.ToBrep()
        if b:
            ms = Rhino.Geometry.Mesh.CreateFromBrep(b, Rhino.Geometry.MeshingParameters.Default)
            return list(ms) if ms else []
    return []

if can_export and frame_idx >= 0 and len(incoming) > 0:
    try:
        if not os.path.exists(out_folder):
            os.makedirs(out_folder)

        base_name = f"frame_{frame_idx:04d}"
        obj_path = os.path.join(out_folder, f"{base_name}.obj")
        mtl_path = os.path.join(out_folder, f"{base_name}.mtl")

        # Collect and combine all meshes into one fast combined Rhino Mesh
        combined = Rhino.Geometry.Mesh()
        mesh_count = 0
        for item in incoming:
            if hasattr(item, "__iter__") and not isinstance(item, Rhino.Geometry.GeometryBase):
                for sub in item:
                    for m in _to_meshes(sub):
                        combined.Append(m)
                        mesh_count += 1
            else:
                for m in _to_meshes(item):
                    combined.Append(m)
                    mesh_count += 1

        if mesh_count > 0 and combined.Vertices.Count > 0:
            combined.Normals.ComputeNormals()

            # 1. Write matching .mtl file
            with open(mtl_path, "w", encoding="utf-8") as mf:
                mf.write("newmtl Default_Wall_Mat\n")
                mf.write("Ka 0.2000 0.2000 0.2000\n")
                mf.write("Kd 0.8000 0.8000 0.8000\n")
                mf.write("Ks 0.1000 0.1000 0.1000\n")
                mf.write("Ns 32.0\n")
                mf.write("d 1.0\n")
                mf.write("illum 2\n")

            # 2. Write .obj file referencing the .mtl
            lines = [
                f"# Rhino 9 Grasshopper Frame {frame_idx}\n",
                f"mtllib {base_name}.mtl\n",
                f"o wall_{base_name}\n",
                "usemtl Default_Wall_Mat\n",
            ]

            for v in combined.Vertices:
                lines.append(f"v {v.X:.6f} {v.Y:.6f} {v.Z:.6f}\n")

            for n in combined.Normals:
                lines.append(f"vn {n.X:.6f} {n.Y:.6f} {n.Z:.6f}\n")

            has_normals = (combined.Normals.Count == combined.Vertices.Count)
            for f in combined.Faces:
                a, b, c, d = f.A + 1, f.B + 1, f.C + 1, f.D + 1
                if f.IsQuad:
                    if has_normals:
                        lines.append(f"f {a}//{a} {b}//{b} {c}//{c} {d}//{d}\n")
                    else:
                        lines.append(f"f {a} {b} {c} {d}\n")
                else:
                    if has_normals:
                        lines.append(f"f {a}//{a} {b}//{b} {c}//{c}\n")
                    else:
                        lines.append(f"f {a} {b} {c}\n")

            with open(obj_path, "w", encoding="utf-8") as of:
                of.writelines(lines)

            path = f"Saved {obj_path} + .mtl ({mesh_count} meshes)"
        else:
            path = f"Frame {frame_idx}: 0 valid meshes"
    except Exception as e:
        path = f"Error: {e}"
else:
    path = f"Idle (export={can_export}, frame={frame_idx})"
