bl_info = {
    "name": "RF Character Tools (V3C/V3M/RFA)",
    "author": "RF VFX Tools",
    "version": (1, 13, 0),
    "blender": (4, 0, 0),
    "location": "File > Import/Export, 3D View > Sidebar > RF Character",
    "description": "Import and export Red Faction character meshes, animations, and rigs",
    "category": "Import-Export",
}

import bpy
import struct
import math
import json
import os
import base64
import traceback
from bpy.props import StringProperty, BoolProperty, EnumProperty, IntProperty, CollectionProperty
from bpy_extras.io_utils import ImportHelper, ExportHelper
from mathutils import Vector, Quaternion, Matrix

from . import rf_fit
from . import rf_arms


# ═══════════════════════════════════════════════════════════════════════════════
#  COORDINATE CONVERSION
# ═══════════════════════════════════════════════════════════════════════════════
#
# RF: left-handed, Y-up  →  Blender: right-handed, Z-up
# Redux pipeline: RF → RH Y-up (negate X) → glTF → Blender (RH Z-up)
#
# Position:  RF(x,y,z)       → BL(-x, -z, y)
# Quaternion: RF(qx,qy,qz,qw) → BL Quaternion(qw, -qx, -qz, qy)
# UV: v_bl = 1 - v_rf
# Winding: swap indices 1↔2 (CW→CCW)

def rf_to_bl_pos(rx, ry, rz):
    """Convert RF position to Blender position."""
    return Vector((-rx, -rz, ry))

def rf_to_bl_quat(qx, qy, qz, qw):
    """Convert RF quaternion (x,y,z,w) to Blender Quaternion (w,x,y,z)."""
    return Quaternion((qw, -qx, -qz, qy))

def rh_to_bl_pos(x, y, z):
    """Convert RH Y-up position to Blender Z-up."""
    return Vector((x, -z, y))

def rh_to_bl_quat_xyzw(qx, qy, qz, qw):
    """Convert RH Y-up quaternion (x,y,z,w) to Blender Quaternion (w,x,y,z)."""
    return Quaternion((qw, qx, -qz, qy))


# ── Reverse conversions (Blender → RF) for export ──

def bl_to_rf_pos(v):
    """Convert Blender position back to RF coordinates.
    Reverse of rf_to_bl_pos: BL(X,Y,Z) → RF(-X, Z, -Y)."""
    return (-v[0], v[2], -v[1])

def bl_to_rf_quat(q):
    """Convert Blender Quaternion back to RF quaternion (x,y,z,w).
    Reverse of the import chain: BL→RH→RF.
    BL Quat(w,x,y,z) → RH(x, z, -y, w) → RF(-x, z, -(-y), w) = (-x, z, y, w).
    But import RF→RH negates x, so reverse RH→RF also negates x:
    RF = (-rh_x, rh_y, rh_z, rh_w) where RH = (bl.x, bl.z, -bl.y, bl.w)."""
    rh_x, rh_y, rh_z, rh_w = q.x, q.z, -q.y, q.w
    return (-rh_x, rh_y, rh_z, rh_w)  # RH→RF: negate x


# ═══════════════════════════════════════════════════════════════════════════════
#  BINARY HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _ascii(data, off, length):
    raw = data[off:off+length]
    end = raw.find(b'\x00')
    return raw[:end if end >= 0 else length].decode('ascii', errors='replace')

def _zstr(data, off):
    end = data.index(b'\x00', off)
    return data[off:end].decode('ascii', errors='replace'), end + 1

def _a16(o):
    return o + ((0x10 - (o % 0x10)) % 0x10)


# ═══════════════════════════════════════════════════════════════════════════════
#  V3C/V3M PARSER
# ═══════════════════════════════════════════════════════════════════════════════

_V3M_SIG = 0x52463344; _V3C_SIG = 0x5246434D; _V3D_VER = 0x00040000
_SEC_SUBM = 0x5355424D; _SEC_CSPH = 0x43535048; _SEC_BONE = 0x424F4E45
LOD_CHAR = 0x02; LOD_ORIGMAP = 0x01; LOD_PLANES = 0x20


def parse_v3c(filepath):
    with open(filepath, 'rb') as f:
        data = f.read()
    off = 0
    sig = struct.unpack_from("<I", data, off)[0]; off += 4
    ver = struct.unpack_from("<I", data, off)[0]; off += 4
    if sig not in (_V3M_SIG, _V3C_SIG):
        raise ValueError(f"Not V3M/V3C (0x{sig:08X})")
    is_v3c = (sig == _V3C_SIG)
    off += 4*7
    num_cspheres = struct.unpack_from("<i", data, off)[0]; off += 4

    result = {'is_character': is_v3c, 'submeshes': [], 'bones': [], 'cspheres': []}

    while off < len(data) - 8:
        sec_type = struct.unpack_from("<I", data, off)[0]
        sec_size = struct.unpack_from("<I", data, off+4)[0]
        off += 8
        if sec_type == 0: break
        elif sec_type == _SEC_SUBM:
            sm, off = _parse_submesh(data, off)
            result['submeshes'].append(sm)
        elif sec_type == _SEC_BONE:
            result['bones'] = _parse_bones(data, off, sec_size)
            off += sec_size
        elif sec_type == _SEC_CSPH:
            # Each CSPH section contains exactly ONE collision sphere
            cs = _parse_one_csphere(data, off)
            result['cspheres'].append(cs)
            off += sec_size
        else:
            off += sec_size
    return result


def _parse_submesh(data, off):
    sm = {}
    sm['name'] = _ascii(data, off, 24); off += 24
    sm['parent_name'] = _ascii(data, off, 24); off += 24
    off += 4  # version
    num_lods = struct.unpack_from("<i", data, off)[0]; off += 4

    lod_distances = []
    for i in range(num_lods):
        d = struct.unpack_from("<f", data, off)[0]; off += 4
        lod_distances.append(d)

    off += 12 + 4 + 12 + 12  # bounding: offset + radius + bboxmin + bboxmax

    sm['lods'] = []
    for li in range(num_lods):
        lod, off = _parse_lod(data, off, lod_distances[li])
        sm['lods'].append(lod)

    num_materials = struct.unpack_from("<i", data, off)[0]; off += 4
    sm['materials'] = []
    sm['material_flags'] = []
    for mi in range(num_materials):
        diffuse = _ascii(data, off, 32); off += 32
        off += 4*4  # emissive, specular, glossiness, reflection
        off += 32   # reflection map
        mat_flags = struct.unpack_from("<I", data, off)[0]; off += 4
        sm['materials'].append(diffuse)
        sm['material_flags'].append(mat_flags)

    num_unk = struct.unpack_from("<i", data, off)[0]; off += 4
    off += num_unk * 28

    return sm, off


def _parse_lod(data, off, distance):
    lod = {'distance': distance}
    flags = struct.unpack_from("<I", data, off)[0]; off += 4
    num_verts = struct.unpack_from("<i", data, off)[0]; off += 4
    num_chunks = struct.unpack_from("<H", data, off)[0]; off += 2
    data_block_size = struct.unpack_from("<i", data, off)[0]; off += 4

    lod['flags'] = flags
    lod['num_verts'] = num_verts

    data_block = data[off:off+data_block_size]
    off += data_block_size
    off += 4  # unk1

    chunk_infos = []
    for ci in range(num_chunks):
        vals = struct.unpack_from("<7HI", data, off); off += 18
        chunk_infos.append(vals)

    num_proppoints = struct.unpack_from("<i", data, off)[0]; off += 4
    num_textures = struct.unpack_from("<i", data, off)[0]; off += 4

    lod['textures'] = []
    for t in range(num_textures):
        tex_id = data[off]; off += 1
        tex_name, off = _zstr(data, off)
        lod['textures'].append((tex_id, tex_name))

    has_planes = bool(flags & LOD_PLANES)
    has_origmap = bool(flags & LOD_ORIGMAP)

    lod['chunks'], lod['prop_points'] = _unpack_data_block(
        data_block, chunk_infos, num_proppoints, num_verts, has_planes, has_origmap)

    return lod, off


def _unpack_data_block(db, chunk_infos, num_proppoints, num_verts, has_planes, has_origmap):
    num_chunks = len(chunk_infos)
    db_off = 0

    chunk_tex_indices = []
    for ci in range(num_chunks):
        db_off += 0x20
        tex_idx = struct.unpack_from("<i", db, db_off)[0]; db_off += 4
        db_off += 0x14
        chunk_tex_indices.append(tex_idx)
    db_off = _a16(db_off)

    chunks = []
    for ci in range(num_chunks):
        info = chunk_infos[ci]
        ci_verts, ci_faces, ci_vecs, ci_facesalloc, ci_samepos, ci_wi, ci_uvs, ci_rflags = info

        # ci_verts is the authoritative vertex count.
        # Byte size fields (ci_vecs, ci_wi, ci_uvs) include 16-byte alignment padding,
        # so dividing by element size can overcount. Use ci_verts for reading,
        # byte sizes only for advancing the data block offset.
        num_verts_chunk = ci_verts
        # ci_faces is the triangle count; ci_facesalloc is padded to 16 bytes, so
        # dividing it would read a zero triangle from the padding of odd counts
        num_tris = ci_faces
        num_samepos = ci_samepos // 2

        positions = []
        for i in range(num_verts_chunk):
            x, y, z = struct.unpack_from("<3f", db, db_off); db_off += 12
            positions.append((x, y, z))
        db_off = _a16(db_off)

        normals = []
        for i in range(num_verts_chunk):
            nx, ny, nz = struct.unpack_from("<3f", db, db_off); db_off += 12
            normals.append((nx, ny, nz))
        db_off = _a16(db_off)

        uvs = []
        for i in range(num_verts_chunk):
            u, v = struct.unpack_from("<2f", db, db_off); db_off += 8
            uvs.append((u, v))
        db_off = _a16(db_off)

        triangles = []
        for i in range(num_tris):
            i0, i1, i2, fl = struct.unpack_from("<4H", db, db_off); db_off += 8
            triangles.append((i0, i1, i2))
        db_off = _a16(db_off)

        if has_planes:
            db_off += num_tris * 16
            db_off = _a16(db_off)

        db_off += num_samepos * 2
        db_off = _a16(db_off)

        bone_links = []
        if ci_wi > 0:
            for i in range(num_verts_chunk):
                weights = struct.unpack_from("<4B", db, db_off); db_off += 4
                bones = struct.unpack_from("<4B", db, db_off); db_off += 4
                bone_links.append((weights, bones))
            db_off = _a16(db_off)

        # Skip origmap data if present (per-chunk, uses total LOD vertex count)
        if has_origmap:
            db_off += num_verts * 2
            db_off = _a16(db_off)

        chunks.append({
            'positions': positions, 'normals': normals, 'uvs': uvs,
            'triangles': triangles, 'bone_links': bone_links,
            'texture_index': chunk_tex_indices[ci]
        })

    prop_points = []
    for p in range(num_proppoints):
        pp_name = _ascii(db, db_off, 0x44); db_off += 0x44
        qx, qy, qz, qw = struct.unpack_from("<4f", db, db_off); db_off += 16
        px, py, pz = struct.unpack_from("<3f", db, db_off); db_off += 12
        parent_bone = struct.unpack_from("<i", db, db_off)[0]; db_off += 4
        prop_points.append({
            'name': pp_name, 'pos': (px,py,pz),
            'quat': (qx,qy,qz,qw), 'parent_bone': parent_bone
        })

    return chunks, prop_points


def _parse_bones(data, off, size):
    bones = []
    num_bones = struct.unpack_from("<I", data, off)[0]; off += 4
    for bi in range(num_bones):
        name = _ascii(data, off, 24); off += 24
        qx, qy, qz, qw = struct.unpack_from("<4f", data, off); off += 16
        tx, ty, tz = struct.unpack_from("<3f", data, off); off += 12
        parent_index = struct.unpack_from("<i", data, off)[0]; off += 4
        bones.append({
            'name': name,
            'inv_bind_quat': (qx, qy, qz, qw),
            'inv_bind_pos': (tx, ty, tz),
            'parent_index': parent_index
        })
    return bones


def _parse_one_csphere(data, off):
    """Parse a single collision sphere (44 bytes): name(24) + parent(4) + pos(12) + radius(4)."""
    name = _ascii(data, off, 24); off += 24
    parent_bone = struct.unpack_from("<i", data, off)[0]; off += 4
    px, py, pz = struct.unpack_from("<3f", data, off); off += 12
    radius = struct.unpack_from("<f", data, off)[0]; off += 4
    return {'name': name, 'parent_bone': parent_bone,
            'pos': (px, py, pz), 'radius': radius}


# ═══════════════════════════════════════════════════════════════════════════════
#  RFA PARSER
# ═══════════════════════════════════════════════════════════════════════════════

RFA_MAGIC = 0x46564D56
RFA_TPS = 4800.0


def parse_rfa(filepath):
    with open(filepath, 'rb') as f:
        data = f.read()
    magic = struct.unpack_from("<I", data, 0)[0]
    if magic != RFA_MAGIC:
        raise ValueError(f"Not RFA (0x{magic:08X})")
    version = struct.unpack_from("<I", data, 4)[0]
    # bytes 8-27: preserved for round-trip (ramp_in, ramp_out, etc.)
    header_extra = data[8:28]
    start_time = struct.unpack_from("<I", data, 16)[0]
    end_time = struct.unpack_from("<I", data, 20)[0]
    num_bones = struct.unpack_from("<I", data, 24)[0]

    bone_offsets = [struct.unpack_from("<I", data, 80+i*4)[0] for i in range(num_bones)]

    bones = []
    for bi in range(num_bones):
        off = bone_offsets[bi]
        unk_float = struct.unpack_from("<f", data, off)[0]
        num_rot, num_pos = struct.unpack_from("<2H", data, off+4)

        rot_keys = []
        roff = off + 8
        for ki in range(num_rot):
            time = struct.unpack_from("<i", data, roff)[0]
            qx, qy, qz, qw = struct.unpack_from("<4h", data, roff+4)
            roff += 16
            rot_keys.append({'time': time,
                             'quat': (qx/16383.0, qy/16383.0, qz/16383.0, qw/16383.0)})

        pos_keys = []
        poff = roff
        for ki in range(num_pos):
            time = struct.unpack_from("<i", data, poff)[0]
            in_tan = struct.unpack_from("<3f", data, poff+4)
            value = struct.unpack_from("<3f", data, poff+16)
            out_tan = struct.unpack_from("<3f", data, poff+28)
            poff += 40
            pos_keys.append({'time': time, 'in_tangent': in_tan,
                             'value': value, 'out_tangent': out_tan})

        bones.append({'rot_keys': rot_keys, 'pos_keys': pos_keys,
                      'blend_weight': unk_float})

    return {'version': version, 'header_extra': header_extra,
            'start_time': start_time, 'end_time': end_time,
            'num_bones': num_bones, 'bones': bones,
            'raw_bytes': data}


# ═══════════════════════════════════════════════════════════════════════════════
#  BIND POSE RECOVERY (Redux-exact)
# ═══════════════════════════════════════════════════════════════════════════════

def _quat_rotate(q, v):
    """Rotate vector v by quaternion q=(x,y,z,w)."""
    qx,qy,qz,qw = q
    vx,vy,vz = v
    tx = 2*(qy*vz - qz*vy)
    ty = 2*(qz*vx - qx*vz)
    tz = 2*(qx*vy - qy*vx)
    return (vx + qw*tx + qy*tz - qz*ty,
            vy + qw*ty + qz*tx - qx*tz,
            vz + qw*tz + qx*ty - qy*tx)


def _quat_mul(a, b):
    """Multiply quaternions a*b, both as (x,y,z,w)."""
    ax,ay,az,aw = a
    bx,by,bz,bw = b
    return (aw*bx + ax*bw + ay*bz - az*by,
            aw*by - ax*bz + ay*bw + az*bx,
            aw*bz + ax*by - ay*bx + az*bw,
            aw*bw - ax*bx - ay*by - az*bz)


def _quat_normalize(q):
    ln = math.sqrt(sum(c**2 for c in q))
    return tuple(c/ln for c in q) if ln > 0 else q


def recover_bind_poses_rh(bones):
    """Redux-exact bind pose recovery. Works in RH Y-up space.
    Returns (bind_rot_rh[], bind_pos_rh[], local_transforms[])."""
    n = len(bones)
    bind_rot = [None]*n
    bind_pos = [None]*n

    for bi, b in enumerate(bones):
        qx,qy,qz,qw = b['inv_bind_quat']
        tx,ty,tz = b['inv_bind_pos']
        rh_q = _quat_normalize((-qx, qy, qz, qw))
        rh_t = (-tx, ty, tz)
        br = _quat_normalize((-rh_q[0], -rh_q[1], -rh_q[2], rh_q[3]))
        bp = _quat_rotate(br, (-rh_t[0], -rh_t[1], -rh_t[2]))
        bind_rot[bi] = br
        bind_pos[bi] = bp

    local_transforms = []
    for bi, b in enumerate(bones):
        pi = b['parent_index']
        if pi >= 0 and pi < n:
            pr = bind_rot[pi]
            inv_pr = _quat_normalize((-pr[0], -pr[1], -pr[2], pr[3]))
            lr = _quat_normalize(_quat_mul(inv_pr, bind_rot[bi]))
            dx = bind_pos[bi][0] - bind_pos[pi][0]
            dy = bind_pos[bi][1] - bind_pos[pi][1]
            dz = bind_pos[bi][2] - bind_pos[pi][2]
            lp = _quat_rotate(inv_pr, (dx, dy, dz))
        else:
            lr = bind_rot[bi]
            lp = bind_pos[bi]
        local_transforms.append({'rotation': lr, 'translation': lp})

    return bind_rot, bind_pos, local_transforms


# ═══════════════════════════════════════════════════════════════════════════════
#  BLENDER MESH IMPORT
# ═══════════════════════════════════════════════════════════════════════════════

def _import_mesh(v3c, arm_obj, bone_names, lod_index=0, name_suffix=""):
    """Create Blender mesh from V3C data, parent to armature, assign weights."""
    sm = v3c['submeshes'][0]
    if lod_index >= len(sm['lods']):
        return None
    lod = sm['lods'][lod_index]
    chunks = lod['chunks']
    tex_list = lod['textures']
    num_bones = len(v3c['bones'])

    # Merge all chunks into one mesh
    all_verts = []
    all_faces = []
    all_uvs = []
    all_normals = []
    all_bone_links = []  # per-vertex (weights, bone_indices)
    all_mat_indices = []
    vert_offset = 0

    def add_vertex(chunk, links, i):
        all_verts.append(rf_to_bl_pos(*chunk['positions'][i]))
        if i < len(chunk['normals']):
            all_normals.append(rf_to_bl_pos(*chunk['normals'][i]))
        if i < len(chunk['uvs']):
            u, v = chunk['uvs'][i]
            all_uvs.append((u, 1.0 - v))  # flip V axis
        if i < len(links):
            all_bone_links.append(links[i])

    for ci, chunk in enumerate(chunks):
        vert_offset = len(all_verts)
        links = []
        for bl_w, bl_b in chunk['bone_links']:
            cj = tuple(b if b < num_bones else 0 for b in bl_b)
            cw = tuple(w if b < num_bones else 0 for w, b in zip(bl_w, bl_b))
            links.append((cw, cj))
        for i in range(len(chunk['positions'])):
            add_vertex(chunk, links, i)
        # Blender can't hold two faces on the same three vertices. An exact repeat is
        # dropped; a reversed repeat (a double-sided spot) gets its own vertices
        seen = {}
        for tri in chunk['triangles']:
            idx = tuple(tri)
            key = frozenset(idx)
            prev = seen.get(key)
            if prev is None or len(key) < 3:
                seen.setdefault(key, idx)
            elif idx in (prev, prev[1:] + prev[:1], prev[2:] + prev[:2]):
                continue
            else:
                copies = []
                for i in idx:
                    copies.append(len(all_verts) - vert_offset)
                    add_vertex(chunk, links, i)
                idx = tuple(copies)
            # Flip winding: RF is LH (CW), Blender is RH (CCW) — swap indices 1↔2
            all_faces.append((idx[0]+vert_offset, idx[2]+vert_offset, idx[1]+vert_offset))
            all_mat_indices.append(chunk['texture_index'])

    # Create mesh
    mesh_name = sm['name'] + name_suffix
    mesh = bpy.data.meshes.new(mesh_name)
    if not all_verts or not all_faces:
        return None
    mesh.from_pydata([tuple(v) for v in all_verts], [], all_faces)
    mesh.validate(clean_customdata=False)

    # Materials with proper image texture nodes
    mat_flags_list = sm.get('material_flags', [0] * len(tex_list))
    for tex_id, tex_name in tex_list:
        mat_name = tex_name.replace('.tga', '')
        mat_flag = mat_flags_list[tex_id] if tex_id < len(mat_flags_list) else 0
        has_alpha = bool(mat_flag & 0x08)

        mat = bpy.data.materials.get(mat_name)
        if not mat:
            mat = bpy.data.materials.new(mat_name)
            mat.use_nodes = True
            nodes = mat.node_tree.nodes
            links = mat.node_tree.links

            bsdf = nodes.get('Principled BSDF')
            if not bsdf:
                bsdf = nodes.new('ShaderNodeBsdfPrincipled')

            tex_node = nodes.new('ShaderNodeTexImage')
            tex_node.location = (-300, 300)

            img = bpy.data.images.get(tex_name)
            if not img:
                img = bpy.data.images.new(tex_name, width=1, height=1)
                img.filepath = tex_name
                img.source = 'FILE'
            tex_node.image = img

            links.new(tex_node.outputs['Color'], bsdf.inputs['Base Color'])
            mat.use_backface_culling = False
            # Keep the stock flags (e.g. 0x10 on visors) for re-export
            mat['rf_mat_flags'] = mat_flag

            if has_alpha:
                links.new(tex_node.outputs['Alpha'], bsdf.inputs['Alpha'])
                if hasattr(mat, 'blend_method'):
                    mat.blend_method = 'CLIP'
                if hasattr(mat, 'shadow_method'):
                    mat.shadow_method = 'CLIP'
                if hasattr(mat, 'surface_render_method'):
                    mat.surface_render_method = 'DITHERED'

        mesh.materials.append(mat)

    # Material assignment
    for fi, mat_idx in enumerate(all_mat_indices):
        if fi < len(mesh.polygons):
            mesh.polygons[fi].material_index = mat_idx

    # UVs
    if all_uvs:
        uv_layer = mesh.uv_layers.new(name="UVMap")
        for li, loop in enumerate(mesh.loops):
            vi = loop.vertex_index
            if vi < len(all_uvs):
                uv_layer.data[li].uv = all_uvs[vi]

    # Normals
    if all_normals:
        try:
            normals_list = [tuple(all_normals[l.vertex_index]) if l.vertex_index < len(all_normals)
                            else (0, 0, 1) for l in mesh.loops]
            if hasattr(mesh, 'normals_split_custom_set'):
                # Smooth faces: RF normals are per vertex, and Blender stores custom
                # normals more precisely on smooth faces (4.0 also needs auto smooth)
                mesh.polygons.foreach_set('use_smooth', [True] * len(mesh.polygons))
                if hasattr(mesh, 'use_auto_smooth'):
                    mesh.use_auto_smooth = True
                mesh.normals_split_custom_set(normals_list)
        except Exception:
            pass  # Skip custom normals if it fails (known crash in some Blender versions)

    mesh.update()

    # Create object
    obj = bpy.data.objects.new(mesh_name, mesh)
    obj['rf_original_mesh'] = True
    obj['rf_lod_level'] = lod_index
    obj['rf_lod_distance'] = lod['distance']
    bpy.context.collection.objects.link(obj)

    # Vertex groups (for bone weights)
    if bone_names and all_bone_links:
        for bname in bone_names:
            obj.vertex_groups.new(name=bname)

        for vi, (weights, bone_ids) in enumerate(all_bone_links):
            for wi in range(4):
                if weights[wi] > 0 and bone_ids[wi] < len(bone_names):
                    # Divide by 255 (not sum) to preserve exact byte values on round-trip
                    w_float = weights[wi] / 255.0
                    if w_float > 0:
                        obj.vertex_groups[bone_names[bone_ids[wi]]].add(
                            [vi], w_float, 'REPLACE')

    # Parent to armature
    if arm_obj:
        obj.parent = arm_obj
        mod = obj.modifiers.new(name='Armature', type='ARMATURE')
        mod.object = arm_obj

    return obj


# ═══════════════════════════════════════════════════════════════════════════════
#  BLENDER COLLISION SPHERE IMPORT
# ═══════════════════════════════════════════════════════════════════════════════

def _import_cspheres(v3c, arm_obj, bone_names):
    """Create collision sphere empties parented to bones."""
    cspheres = v3c.get('cspheres', [])
    if not cspheres or not arm_obj:
        return []

    created = []
    for cs in cspheres:
        name = cs['name']
        parent_bi = cs['parent_bone']
        rx, ry, rz = cs['pos']
        radius = cs['radius']

        # Create empty with sphere display
        empty = bpy.data.objects.new(f"CS_{name}", None)
        empty.empty_display_type = 'SPHERE'
        empty.empty_display_size = radius
        empty.show_in_front = True
        bpy.context.collection.objects.link(empty)

        # Parent to bone
        empty.parent = arm_obj
        if 0 <= parent_bi < len(bone_names):
            bone_name = bone_names[parent_bi]
            empty.parent_type = 'BONE'
            empty.parent_bone = bone_name
            # Bone parenting offsets by bone length along Y — compensate
            bone = arm_obj.data.bones.get(bone_name)
            bone_len = bone.length if bone else 0
            # Convert RF offset to Blender space and subtract bone tail offset
            bl_offset = rf_to_bl_pos(rx, ry, rz)
            empty.location = (bl_offset[0], bl_offset[1] - bone_len, bl_offset[2])
        else:
            empty.location = rf_to_bl_pos(rx, ry, rz)

        empty.show_name = False
        empty.color = (0.0, 1.0, 0.5, 0.3)
        created.append(empty)

    return created


# ═══════════════════════════════════════════════════════════════════════════════
#  BLENDER PROP POINT (DUMMY) IMPORT
# ═══════════════════════════════════════════════════════════════════════════════

def _import_prop_points(v3c, arm_obj, bone_names):
    """Create prop point empties (dummies) parented to bones.
    These are attachment points for weapons, flags, eyes, etc."""
    sm = v3c['submeshes'][0]
    lod = sm['lods'][0]
    prop_points = lod.get('prop_points', [])
    if not prop_points or not arm_obj:
        return []

    # Display type by name for visual clarity
    _DISPLAY = {
        'eye': ('SPHERE', 0.015),
        'mouth': ('SPHERE', 0.01),
        'helmet': ('CUBE', 0.02),
        '$prop_flag': ('PLAIN_AXES', 0.05),
        'corpse_carry': ('PLAIN_AXES', 0.04),
    }

    created = []
    for pp in prop_points:
        name = pp['name']
        parent_bi = pp['parent_bone']
        rx, ry, rz = pp['pos']
        qx, qy, qz, qw = pp['quat']

        disp_type, disp_size = _DISPLAY.get(name, ('ARROWS', 0.03))

        empty = bpy.data.objects.new(f"PP_{name}", None)
        empty.empty_display_type = disp_type
        empty.empty_display_size = disp_size
        empty.show_in_front = True
        empty['rf_prop_point'] = True
        bpy.context.collection.objects.link(empty)

        # Parent to bone
        empty.parent = arm_obj
        if 0 <= parent_bi < len(bone_names):
            bone_name = bone_names[parent_bi]
            empty.parent_type = 'BONE'
            empty.parent_bone = bone_name
            bone = arm_obj.data.bones.get(bone_name)
            bone_len = bone.length if bone else 0
            bl_offset = rf_to_bl_pos(rx, ry, rz)
            empty.location = (bl_offset[0], bl_offset[1] - bone_len, bl_offset[2])
        else:
            empty.location = rf_to_bl_pos(rx, ry, rz)

        # Apply orientation
        bl_rot = rf_to_bl_quat(qx, qy, qz, qw)
        empty.rotation_mode = 'QUATERNION'
        empty.rotation_quaternion = bl_rot

        empty.show_name = True
        created.append(empty)

    return created
# ═══════════════════════════════════════════════════════════════════════════════

def _import_armature(v3c):
    """Create Blender armature from V3C bone data. Returns armature object and bone name list."""
    bones_data = v3c['bones']
    if not bones_data:
        return None, []

    bind_rot_rh, bind_pos_rh, local_transforms = recover_bind_poses_rh(bones_data)

    # Compute world positions and rotations in Blender space
    world_pos_bl = []
    world_rot_bl = []
    for bi in range(len(bones_data)):
        world_pos_bl.append(rh_to_bl_pos(*bind_pos_rh[bi]))
        world_rot_bl.append(rh_to_bl_quat_xyzw(*bind_rot_rh[bi]))

    # Build child map
    children = [[] for _ in range(len(bones_data))]
    for bi, b in enumerate(bones_data):
        pi = b['parent_index']
        if pi >= 0 and pi < len(bones_data):
            children[pi].append(bi)

    # Create armature
    arm = bpy.data.armatures.new("Armature")
    arm.display_type = 'STICK'
    arm_obj = bpy.data.objects.new("Armature", arm)
    bpy.context.collection.objects.link(arm_obj)

    # Ensure clean context for mode switching
    try:
        if bpy.context.active_object and bpy.context.active_object.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
    except Exception:
        pass
    try:
        bpy.ops.object.select_all(action='DESELECT')
    except Exception:
        pass

    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)

    bpy.ops.object.mode_set(mode='EDIT')
    edit_bones = arm.edit_bones

    bone_names = []
    bl_bones = []

    for bi, b in enumerate(bones_data):
        eb = edit_bones.new(b['name'])
        bone_names.append(b['name'])

        head = world_pos_bl[bi]
        rot_mat = world_rot_bl[bi].to_matrix()

        # Y axis of the bind rotation = bone direction in Blender
        y_axis = rot_mat @ Vector((0, 1, 0))
        z_axis = rot_mat @ Vector((0, 0, 1))

        # Bone length: distance to nearest child, or fraction of parent distance
        bone_len = 0.03
        if children[bi]:
            min_dist = min((world_pos_bl[ci] - head).length for ci in children[bi])
            if min_dist > 0.005:
                bone_len = min_dist * 0.5
        else:
            pi = b['parent_index']
            if pi >= 0 and pi < len(bones_data):
                pdist = (head - world_pos_bl[pi]).length
                bone_len = max(pdist * 0.3, 0.02)

        eb.head = head
        eb.tail = head + y_axis.normalized() * bone_len
        eb.align_roll(z_axis)

        bl_bones.append(eb)

    # Set parents
    for bi, b in enumerate(bones_data):
        pi = b['parent_index']
        if pi >= 0 and pi < len(bones_data):
            bl_bones[bi].parent = bl_bones[pi]

    bpy.ops.object.mode_set(mode='OBJECT')

    return arm_obj, bone_names


# ═══════════════════════════════════════════════════════════════════════════════
#  BLENDER ANIMATION IMPORT
# ═══════════════════════════════════════════════════════════════════════════════

def _import_rfa(rfa, arm_obj, bones_data, anim_name):
    """Import RFA animation onto armature. Uses the proven RH conversion."""
    if not arm_obj or not arm_obj.data:
        return

    num_anim_bones = min(rfa['num_bones'], len(bones_data))
    fps = bpy.context.scene.render.fps

    # Recover rest pose (same as used during armature creation)
    _, _, local_transforms_rest = recover_bind_poses_rh(bones_data)

    # Create action
    action = bpy.data.actions.new(name=anim_name)
    arm_obj.animation_data_create()
    arm_obj.animation_data.action = action

    # Store RFA metadata for round-trip export
    action['rf_version'] = rfa.get('version', 1)
    if 'header_extra' in rfa:
        action['rf_header_extra'] = base64.b64encode(rfa['header_extra']).decode('ascii')
    blend_weights = [rfa['bones'][bi].get('blend_weight', 1.0)
                     for bi in range(min(rfa['num_bones'], len(bones_data)))]
    action['rf_blend_weights'] = json.dumps(blend_weights)

    # Store original RFA binary for perfect round-trip (bypasses float conversion)
    if 'raw_bytes' in rfa:
        action['rf_original_rfa'] = base64.b64encode(rfa['raw_bytes']).decode('ascii')

    # Blender 5.0+ uses layered actions with fcurve_ensure_for_datablock
    use_new_api = hasattr(action, 'fcurve_ensure_for_datablock')

    def make_fcurve(data_path, index):
        if use_new_api:
            return action.fcurve_ensure_for_datablock(arm_obj, data_path, index=index)
        else:
            return action.fcurves.new(data_path=data_path, index=index)

    # For each bone, convert animation keys to pose bone space
    for bi in range(num_anim_bones):
        rb = rfa['bones'][bi]
        bone_name = bones_data[bi]['name']
        pb = arm_obj.pose.bones.get(bone_name)
        if not pb:
            continue

        # Use Blender's actual bone matrix for precise delta computation
        if pb.parent:
            local_rest_mat = pb.parent.bone.matrix_local.inverted() @ pb.bone.matrix_local
        else:
            local_rest_mat = pb.bone.matrix_local
        bl_rest_rot = local_rest_mat.to_quaternion()
        bl_rest_pos = local_rest_mat.to_translation()

        # Rotation keyframes
        if rb['rot_keys']:
            data_path = f'pose.bones["{bone_name}"].rotation_quaternion'
            for ch in range(4):
                fc = make_fcurve(data_path, ch)
                kf_points = []
                for rk in rb['rot_keys']:
                    t = rk['time'] / RFA_TPS
                    frame = t * fps + 1
                    # Convert anim rotation to RH then Blender
                    aqx, aqy, aqz, aqw = rk['quat']
                    anim_rh = _quat_normalize((-aqx, aqy, aqz, aqw))
                    anim_bl = rh_to_bl_quat_xyzw(*anim_rh)
                    # Pose rotation = rest_inv * anim
                    rest_inv = bl_rest_rot.inverted()
                    pose_rot = rest_inv @ anim_bl
                    # Ensure shortest rotation path
                    if pose_rot.w < 0:
                        pose_rot = Quaternion((-pose_rot.w, -pose_rot.x, -pose_rot.y, -pose_rot.z))
                    kf_points.append((frame, pose_rot[ch]))
                fc.keyframe_points.add(count=len(kf_points))
                for ki, (frame, value) in enumerate(kf_points):
                    fc.keyframe_points[ki].co = (frame, value)
                    fc.keyframe_points[ki].interpolation = 'LINEAR'

        # Translation keyframes
        if rb['pos_keys']:
            data_path = f'pose.bones["{bone_name}"].location'
            for ch in range(3):
                fc = make_fcurve(data_path, ch)
                kf_points = []
                for pk in rb['pos_keys']:
                    t = pk['time'] / RFA_TPS
                    frame = t * fps + 1
                    # Convert anim position to RH then Blender
                    vx, vy, vz = pk['value']
                    anim_pos_bl = rh_to_bl_pos(-vx, vy, vz)
                    # Pose location must be in bone-local space (rotated by rest orientation)
                    delta_parent = anim_pos_bl - bl_rest_pos
                    delta_local = bl_rest_rot.inverted().to_matrix() @ delta_parent
                    kf_points.append((frame, delta_local[ch]))
                fc.keyframe_points.add(count=len(kf_points))
                for ki, (frame, value) in enumerate(kf_points):
                    fc.keyframe_points[ki].co = (frame, value)
                    fc.keyframe_points[ki].interpolation = 'LINEAR'

    # Fingerprint the fresh keys: export writes the stored original bytes only while
    # the keys still match, so edits made in Blender are exported
    action['rf_keys_hash'] = _action_keys_hash(action, arm_obj)

    # Set frame range
    start_frame = (rfa['start_time'] / RFA_TPS) * fps + 1
    end_frame = (rfa['end_time'] / RFA_TPS) * fps + 1
    bpy.context.scene.frame_start = int(start_frame)
    bpy.context.scene.frame_end = int(end_frame)
    bpy.context.scene.frame_set(int(start_frame))


# ═══════════════════════════════════════════════════════════════════════════════
#  RFA EXPORT
# ═══════════════════════════════════════════════════════════════════════════════

def _get_action_fcurves(action, arm_obj):
    """Get fcurves from an action, handling both legacy and Blender 5.0 layered APIs.
    Blender 5.0: action.layers[].strips[].channelbags[].fcurves
    Legacy (<5.0): action.fcurves directly."""
    # Blender 5.0+: layered action structure
    if hasattr(action, 'layers'):
        fcs = []
        for layer in action.layers:
            for strip in layer.strips:
                if hasattr(strip, 'channelbags'):
                    for cbag in strip.channelbags:
                        fcs.extend(cbag.fcurves)
        if fcs:
            return fcs
    # Legacy fallback
    if hasattr(action, 'fcurves'):
        return list(action.fcurves)
    return []


def _action_keys_hash(action, arm_obj):
    """Fingerprint of an action's keyframe positions, to tell an untouched imported
    animation from an edited one."""
    import hashlib
    h = hashlib.sha1()
    for fc in sorted(_get_action_fcurves(action, arm_obj), key=lambda f: (f.data_path, f.array_index)):
        h.update(f"{fc.data_path}[{fc.array_index}]".encode('utf-8'))
        n = len(fc.keyframe_points)
        co = [0.0] * (2 * n)
        fc.keyframe_points.foreach_get('co', co)
        h.update(struct.pack(f"<{2 * n}f", *co))
    return h.hexdigest()


def _collect_bone_keyframes(fcurves, bone_name):
    """Collect rotation and position keyframes for a bone from fcurves.
    Returns (rot_frames: sorted list, loc_frames: sorted list,
             rot_fcs: [4 fcurves or None], loc_fcs: [3 fcurves or None])."""
    rot_path = f'pose.bones["{bone_name}"].rotation_quaternion'
    loc_path = f'pose.bones["{bone_name}"].location'

    rot_fcs = [None] * 4
    loc_fcs = [None] * 3
    rot_frames = set()
    loc_frames = set()

    for fc in fcurves:
        if fc.data_path == rot_path and 0 <= fc.array_index < 4:
            rot_fcs[fc.array_index] = fc
            for kp in fc.keyframe_points:
                rot_frames.add(kp.co[0])
        elif fc.data_path == loc_path and 0 <= fc.array_index < 3:
            loc_fcs[fc.array_index] = fc
            for kp in fc.keyframe_points:
                loc_frames.add(kp.co[0])

    return sorted(rot_frames), sorted(loc_frames), rot_fcs, loc_fcs


def _export_rfa(arm_obj, action, filepath, bones_data):
    """Export a Blender action as an RFA binary file.

    Reverses the import conversion:
      Import:  RF → RH (negate x) → Blender → pose delta (rest_inv @ anim)
      Export:  pose delta → anim (rest @ pose) → Blender → RH → RF

    If original RFA binary was stored during import, writes it directly
    for perfect byte-exact round-trip of unmodified animations.
    """
    # Check for stored original RFA binary (perfect round-trip). Only while the keys
    # are untouched; actions imported before 1.10 carry no fingerprint and keep the
    # old behaviour (original bytes).
    original_b64 = action.get('rf_original_rfa', '')
    stored_hash = action.get('rf_keys_hash')
    if original_b64 and stored_hash is not None and stored_hash != _action_keys_hash(action, arm_obj):
        original_b64 = ''
    if original_b64:
        try:
            original_data = base64.b64decode(original_b64)
            with open(filepath, 'wb') as f:
                f.write(original_data)
            # Return timing from original
            start_time = struct.unpack_from("<I", original_data, 16)[0]
            end_time = struct.unpack_from("<I", original_data, 20)[0]
            return start_time, end_time
        except Exception:
            pass  # Fall through to normal export

    fps = bpy.context.scene.render.fps
    num_bones = len(bones_data)

    # Recover rest pose in RH space (same math as import)
    _, _, local_transforms_rest = recover_bind_poses_rh(bones_data)

    # Get Blender bone rest rotations/positions (same reference frame as import)
    bone_rest = []
    for bi in range(num_bones):
        bname = bones_data[bi]['name']
        bone = arm_obj.data.bones.get(bname)
        if bone:
            if bone.parent:
                lmat = bone.parent.matrix_local.inverted() @ bone.matrix_local
            else:
                lmat = bone.matrix_local
            bone_rest.append((lmat.to_quaternion(), lmat.to_translation()))
        else:
            bone_rest.append((Quaternion((1, 0, 0, 0)), Vector((0, 0, 0))))

    # Collect fcurves
    fcurves = _get_action_fcurves(action, arm_obj)

    # ── Per-bone: convert keyframes back to RF space ──
    bone_export = []
    for bi in range(num_bones):
        bname = bones_data[bi]['name']
        bl_rest_rot, bl_rest_pos = bone_rest[bi]

        rot_frames, loc_frames, rot_fcs, loc_fcs = _collect_bone_keyframes(fcurves, bname)

        # -- Rotation keys --
        rot_keys = []
        if rot_frames:
            for frame in rot_frames:
                pose_q = Quaternion((
                    rot_fcs[0].evaluate(frame) if rot_fcs[0] else 1.0,
                    rot_fcs[1].evaluate(frame) if rot_fcs[1] else 0.0,
                    rot_fcs[2].evaluate(frame) if rot_fcs[2] else 0.0,
                    rot_fcs[3].evaluate(frame) if rot_fcs[3] else 0.0,
                ))
                # Reverse import: anim_bl = rest_rot @ pose_rot
                anim_bl = bl_rest_rot @ pose_q
                # Convert Blender → RF
                rf_qx, rf_qy, rf_qz, rf_qw = bl_to_rf_quat(anim_bl)
                time_ticks = int(round((frame - 1) / fps * RFA_TPS))
                rot_keys.append((time_ticks, rf_qx, rf_qy, rf_qz, rf_qw))
        else:
            # No animation: write rest pose as single key at time 0
            lt = local_transforms_rest[bi]
            rh_x, rh_y, rh_z, rh_w = lt['rotation']
            rf_qx, rf_qy, rf_qz, rf_qw = -rh_x, rh_y, rh_z, rh_w  # RH→RF
            rot_keys.append((0, rf_qx, rf_qy, rf_qz, rf_qw))

        # -- Position keys --
        pos_keys = []
        if loc_frames:
            for frame in loc_frames:
                loc = Vector((
                    loc_fcs[0].evaluate(frame) if loc_fcs[0] else 0.0,
                    loc_fcs[1].evaluate(frame) if loc_fcs[1] else 0.0,
                    loc_fcs[2].evaluate(frame) if loc_fcs[2] else 0.0,
                ))
                # Reverse import: delta_parent = rest_rot.matrix @ location
                delta_parent = bl_rest_rot.to_matrix() @ loc
                anim_pos_bl = delta_parent + bl_rest_pos
                # Convert Blender → RF
                rf_pos = bl_to_rf_pos(anim_pos_bl)
                time_ticks = int(round((frame - 1) / fps * RFA_TPS))
                pos_keys.append((time_ticks, rf_pos))
        # (No fallback for position — bones with no pos keys simply get 0 pos keys)

        bone_export.append({'rot_keys': rot_keys, 'pos_keys': pos_keys})

    # ── Recover stored metadata for round-trip fidelity ──
    version = int(action.get('rf_version', 1))
    blend_weights_json = action.get('rf_blend_weights', '[]')
    blend_weights = json.loads(blend_weights_json) if isinstance(blend_weights_json, str) else []

    # ── Build RFA binary ──
    # Header: 80 bytes
    header = bytearray(80)
    struct.pack_into("<I", header, 0, RFA_MAGIC)
    struct.pack_into("<I", header, 4, version)

    # Keep the imported file's header fields (reductions, morph counts, ramp in/out,
    # total rotation/translation; times and bone count are set below) and its morph
    # data, which sits after the bone data (cutscene faces)
    original = None
    if action.get('rf_original_rfa'):
        try:
            original = base64.b64decode(action['rf_original_rfa'])
        except Exception:
            original = None
    morph = b''
    morph_key_rel = 0
    if original and len(original) >= 80:
        header[8:72] = original[8:72]
        nmv, nmk = struct.unpack_from("<2i", original, 28)
        mvo, mko = struct.unpack_from("<2i", original, 72)
        if (nmv or nmk) and 80 <= mvo <= mko <= len(original):
            morph = original[mvo:]
            morph_key_rel = mko - mvo
        else:
            struct.pack_into("<2i", header, 28, 0, 0)
    else:
        # Restore bytes 8-27 from original if available (ramp, timing, etc.)
        header_extra_b64 = action.get('rf_header_extra', '')
        if header_extra_b64:
            try:
                extra = base64.b64decode(header_extra_b64)
                header[8:8+len(extra)] = extra[:20]  # bytes 8-27
            except Exception:
                pass

    # Compute time range
    all_times = []
    for bd in bone_export:
        for rk in bd['rot_keys']:
            all_times.append(rk[0])
        for pk in bd['pos_keys']:
            all_times.append(pk[0])
    start_time = min(all_times) if all_times else 0
    end_time = max(all_times) if all_times else 0

    struct.pack_into("<I", header, 16, start_time)
    struct.pack_into("<I", header, 20, end_time)
    struct.pack_into("<I", header, 24, num_bones)

    # Compute bone data offsets
    bone_data_start = 80 + num_bones * 4
    bone_offsets = []
    bone_blobs = []
    current_off = bone_data_start

    for bi, bd in enumerate(bone_export):
        bone_offsets.append(current_off)
        blob = bytearray()

        # Per-bone header: blend_weight(4) + num_rot(2) + num_pos(2) = 8 bytes
        bw = blend_weights[bi] if bi < len(blend_weights) else 1.0
        blob += struct.pack("<f", bw)
        blob += struct.pack("<2H", len(bd['rot_keys']), len(bd['pos_keys']))

        # Rotation keys: 16 bytes each (time:4 + qxyzw:8 + pad:4)
        for time_t, qx, qy, qz, qw in bd['rot_keys']:
            iqx = max(-32767, min(32767, int(round(qx * 16383.0))))
            iqy = max(-32767, min(32767, int(round(qy * 16383.0))))
            iqz = max(-32767, min(32767, int(round(qz * 16383.0))))
            iqw = max(-32767, min(32767, int(round(qw * 16383.0))))
            blob += struct.pack("<i4h", time_t, iqx, iqy, iqz, iqw)
            blob += b'\x00\x00\x00\x00'  # 4 bytes padding

        # Position keys: 40 bytes each (time:4 + in:12 + value:12 + out:12).
        # Stock files store 'in' and 'out' as the two inner Bezier points of the
        # curve from this key to the next, as positions (measured over all 1,009
        # stock RFAs). Points at 1/3 and 2/3 give the straight path between keys
        # that Blender shows; the last key repeats its own value.
        pk_list = bd['pos_keys']
        for i, (time_t, pos) in enumerate(pk_list):
            x, y, z = pos
            if i + 1 < len(pk_list):
                nxt = pk_list[i + 1][1]
                in_t = tuple(pos[j] + (nxt[j] - pos[j]) / 3.0 for j in range(3))
                out_t = tuple(pos[j] + (nxt[j] - pos[j]) * 2.0 / 3.0 for j in range(3))
            else:
                in_t = out_t = tuple(pos)

            blob += struct.pack("<i", time_t)
            blob += struct.pack("<3f", *in_t)
            blob += struct.pack("<3f", x, y, z)
            blob += struct.pack("<3f", *out_t)

        bone_blobs.append(blob)
        current_off += len(blob)

    # Assemble
    output = bytearray(header)
    for off in bone_offsets:
        output += struct.pack("<I", off)
    for blob in bone_blobs:
        output += blob
    if morph:
        morph_ofs = len(output)
        struct.pack_into("<2i", output, 72, morph_ofs, morph_ofs + morph_key_rel)
        output += morph

    with open(filepath, 'wb') as f:
        f.write(output)

    return start_time, end_time


# ═══════════════════════════════════════════════════════════════════════════════
#  ANIMATION DATABASE (stock RF)
# ═══════════════════════════════════════════════════════════════════════════════

# RF Animation Database: model filename → required animation files
# Auto-generated from entity.tbl + weapons.tbl (stock Red Faction)
_RF_ANIM_DB = {
    "admin_fem.v3c": [
        "adfm_cower.rfa", "adfm_crouch.rfa", "adfm_death_blast_backwards.rfa", "adfm_death_blast_forwards.rfa",
        "adfm_death_chest_backwards.rfa", "adfm_death_chest_forwards.rfa", "adfm_death_crouch.rfa", "adfm_death_generic.rfa",
        "adfm_death_head_backwards.rfa", "adfm_death_head_forwards.rfa", "adfm_death_leg_left.rfa", "adfm_flinch_back.rfa",
        "adfm_flinch_chest.rfa", "adfm_flinch_leg_left.rfa", "adfm_flinch_leg_right.rfa", "adfm_freefall.rfa",
        "adfm_hit_alarm.rfa", "adfm_run_flail.rfa", "admin_fem_corpsecarry.rfa", "admin_fem_corpsedrop.rfa",
        "admin_fem_idle01.rfa", "admin_fem_run.rfa", "admin_fem_run_flee.rfa", "admin_fem_stand.rfa",
        "admin_fem_talk.rfa", "admin_fem_talk_short.rfa", "admin_fem_walk.rfa",
    ],
    "admin_male.v3c": [
        "admin_male_talk.rfa", "admin_male_talk_short.rfa", "tech01_blast_forwards.rfa", "tech01_corpse_carry.rfa",
        "tech01_cower_loop.rfa", "tech01_crouch.rfa", "tech01_death_corpse_drop.rfa", "tech01_death_crouch.rfa",
        "tech01_death_generic.rfa", "tech01_death_head_back.rfa", "tech01_death_head_fore.rfa", "tech01_death_leg_l.rfa",
        "tech01_death_leg_r.rfa", "tech01_death_spin_fall_l.rfa", "tech01_death_torso_forward.rfa", "tech01_flinch.rfa",
        "tech01_flinch_back.rfa", "tech01_flinch_leg_l.rfa", "tech01_flinch_leg_r.rfa", "tech01_freefall.rfa",
        "tech01_hit_alarm.rfa", "tech01_idle_01.rfa", "tech01_run.rfa", "tech01_run_flail.rfa",
        "tech01_run_flee.rfa", "tech01_stand.rfa", "tech01_walk.rfa",
    ],
    "admin_male2.v3c": [
        "adm2_cower.rfa", "adm2_death_chest_forwards.rfa", "adm2_death_generic.rfa", "adm2_flinch_back.rfa",
        "adm2_flinch_front.rfa", "adm2_flinch_leg_left.rfa", "adm2_flinch_leg_right.rfa", "adm2_idle.rfa",
        "adm2_run.rfa", "adm2_run_flail.rfa", "adm2_run_flee.rfa", "adm2_stand.rfa",
        "adm2_talk.rfa", "adm2_talk_short.rfa", "adm2_walk.rfa", "tech01_blast_back.rfa",
        "tech01_blast_forwards.rfa", "tech01_corpse_carry.rfa", "tech01_crouch.rfa", "tech01_death_corpse_drop.rfa",
        "tech01_death_crouch.rfa", "tech01_death_head_back.rfa", "tech01_death_head_fore.rfa", "tech01_death_leg_r.rfa",
        "tech01_death_spin_fall_l.rfa", "tech01_freefall.rfa", "tech01_hit_alarm.rfa",
    ],
    "auto_turret.v3c": ["turt_attack_stand.rfa", "turt_stand.rfa"],
    "baby_reeper.v3c": [
        "brpr_attack.rfa", "brpr_attack_stand.rfa", "brpr_death.rfa", "brpr_flinch.rfa",
        "brpr_run.rfa", "brpr_stand.rfa", "brpr_walk.rfa",
    ],
    "bat1.v3c": ["bat1_fly_fast.rfa", "bat1_fly_slow.rfa", "bat1_idle.rfa"],
    "big_snake.v3c": [
        "bsnk_attack_bite.rfa", "bsnk_attack_spit.rfa", "bsnk_attack_stand.rfa", "bsnk_attack_walk.rfa",
        "bsnk_death.rfa", "bsnk_stand.rfa", "bsnk_walk.rfa",
    ],
    "capek.v3c": [
        "capk_crouch.rfa", "capk_death.rfa", "capk_flinch_back.rfa", "capk_flinch_chest.rfa",
        "capk_flinch_leg_left.rfa", "capk_flinch_leg_right.rfa", "capk_freefall.rfa", "capk_idle_01.rfa",
        "capk_nano_attack.rfa", "capk_stand.rfa", "capk_talk.rfa", "capk_talk_short.rfa",
        "capk_walk.rfa",
    ],
    "combot.v3c": [
        "com1_attack_primary.rfa", "com1_drop_arms.rfa", "com1_flinch_hover.rfa", "com1_hover.rfa",
        "com1_hover_idle.rfa", "com1_ready_arms.rfa",
    ],
    "cutter01.v3c": ["cutter_attack-new.rfa", "cutter_fly.rfa", "cutter_hover.rfa"],
    "drillmissile01.vfx": [
        "fp_rocket_ammocheck.rfa", "fp_rocket_draw.rfa", "fp_rocket_fire.rfa", "fp_rocket_hold.rfa",
        "fp_rocket_holster.rfa", "fp_rocket_jump.rfa", "fp_rocket_reload.rfa", "fp_rocket_run.rfa",
        "fp_rocket_screenwipe.rfa",
    ],
    "drone01.v3c": [
        "drone_attack_armgun.rfa", "drone_attack_melee.rfa", "drone_hover.rfa", "drone_hover_droparms.rfa",
        "drone_hover_flinch.rfa", "drone_hover_idle.rfa", "drone_hover_readyarms.rfa",
    ],
    "edf_ship.v3c": ["cs10_edf1_shot01_15.rfa", "edf1_idle.rfa"],
    "elite_security_guard.v3c": [
        "esgd_attack_crouch.rfa", "esgd_attack_roll_left.rfa", "esgd_attack_roll_right.rfa", "esgd_attack_run.rfa",
        "esgd_attack_stand.rfa", "esgd_attack_walk.rfa", "esgd_firing_stand.rfa", "esgd_mp_reload.rfa",
        "esgd_stand.rfa", "esgd_talk.rfa", "esgd_talk_short.rfa", "park_grenade_throw.rfa",
        "park_grenade_throw_alt.rfa", "park_riotstick_crouch.rfa", "park_riotstick_crouch_swing.rfa", "park_riotstick_crouch_taser.rfa",
        "park_riotstick_reload.rfa", "park_riotstick_stand.rfa", "park_riotstick_swing1.rfa", "park_riotstick_taser.rfa",
        "park_run_flail.rfa", "ult2_corpse.rfa", "ult2_corpse2.rfa", "ult2_corpse3.rfa",
        "ult2_corpse_drop.rfa", "ult2_cower.rfa", "ult2_crouch.rfa", "ult2_crouch_death.rfa",
        "ult2_death_blast_forwards.rfa", "ult2_death_carry.rfa", "ult2_death_chest_backward.rfa", "ult2_death_chest_forward.rfa",
        "ult2_death_generic.rfa", "ult2_death_head_backwards.rfa", "ult2_death_head_forwards.rfa", "ult2_death_leg_left.rfa",
        "ult2_death_leg_right.rfa", "ult2_flee_run.rfa", "ult2_flinch_astand.rfa", "ult2_flinch_chestb.rfa",
        "ult2_flinch_chestf.rfa", "ult2_flinch_legl.rfa", "ult2_flinch_legr.rfa", "ult2_flinch_stand.rfa",
        "ult2_hit_alarm.rfa", "ult2_idle_hithead.rfa", "ult2_idle_look.rfa", "ult2_idle_stretch.rfa",
        "ult2_jump.rfa", "ult2_on_turret.rfa", "ult2_run.rfa", "ult2_sidestep_left.rfa",
        "ult2_sidestep_right.rfa", "ult2_stand.rfa", "ult2_walk.rfa",
    ],
    "env_scientist.v3c": [
        "esci_cower.rfa", "esci_crouch.rfa", "esci_death_chest_forwards.rfa", "esci_death_generic.rfa",
        "esci_flinch_back.rfa", "esci_flinch_chest.rfa", "esci_flinch_leg_left.rfa", "esci_flinch_leg_right.rfa",
        "esci_idle.rfa", "esci_push_button.rfa", "esci_run.rfa", "esci_run_flee.rfa",
        "esci_stand.rfa", "esci_walk.rfa", "tech01_blast_back.rfa", "tech01_blast_forwards.rfa",
        "tech01_corpse_carry.rfa", "tech01_death_corpse_drop.rfa", "tech01_death_crouch.rfa", "tech01_death_generic.rfa",
        "tech01_death_head_back.rfa", "tech01_death_head_fore.rfa", "tech01_death_leg_r.rfa", "tech01_death_spin_fall_l.rfa",
        "tech01_freefall.rfa", "tech01_run_flail.rfa",
    ],
    "envirosuit_guard.v3c": [
        "engd_arifle_attack_crouch.rfa", "engd_arifle_attack_run.rfa", "engd_arifle_attack_stand.rfa", "engd_arifle_attack_walk.rfa",
        "engd_arifle_reload.rfa", "engd_arifle_stand.rfa", "engd_arifle_stand_firing.rfa", "engd_arifle_stand_firing_2.rfa",
        "engd_rl_attack_crouch.rfa", "engd_rl_attack_stand.rfa", "engd_rl_crouch_firing.rfa", "engd_rl_run.rfa",
        "engd_rl_stand.rfa", "engd_rl_stand_firing.rfa", "engd_rl_walk.rfa", "engd_talk.rfa",
        "engd_talk_short.rfa", "esgd_attack_run.rfa", "esgd_attack_stand.rfa", "esgd_attack_walk.rfa",
        "esgd_firing_stand.rfa", "esgd_mp_reload.rfa", "esgd_stand.rfa", "park_grenade_throw.rfa",
        "park_grenade_throw_alt.rfa", "park_riotstick_crouch.rfa", "park_riotstick_crouch_swing.rfa", "park_riotstick_crouch_taser.rfa",
        "park_riotstick_reload.rfa", "park_riotstick_stand.rfa", "park_riotstick_swing1.rfa", "park_riotstick_taser.rfa",
        "park_rstick_crouch_walk.rfa", "park_run_flail.rfa", "park_shotgun_attack_stand.rfa", "park_shotgun_crouch.rfa",
        "park_shotgun_crouchfireauto.rfa", "park_shotgun_crouchfirepump.rfa", "park_shotgun_reload.rfa", "park_shotgun_run.rfa",
        "park_shotgun_stand.rfa", "park_shotgun_stand_fireauto.rfa", "park_shotgun_stand_firepump.rfa", "park_shotgun_walk.rfa",
        "park_sniper_attack_stand.rfa", "park_sniper_crouch_fire.rfa", "park_sniper_reload.rfa", "park_sniper_run.rfa",
        "park_sniper_stand.rfa", "park_sniper_stand_fire.rfa", "park_sniper_walk.rfa", "ult2_attack_crouch01.rfa",
        "ult2_attack_run.rfa", "ult2_attack_stand.rfa", "ult2_attack_walk.rfa", "ult2_corpse.rfa",
        "ult2_corpse2.rfa", "ult2_corpse3.rfa", "ult2_corpse_drop.rfa", "ult2_cower.rfa",
        "ult2_crouch_death.rfa", "ult2_death_blast_forwards.rfa", "ult2_death_carry.rfa", "ult2_death_chest_backward.rfa",
        "ult2_death_chest_forward.rfa", "ult2_death_generic.rfa", "ult2_death_head_backwards.rfa", "ult2_death_head_forwards.rfa",
        "ult2_death_leg_left.rfa", "ult2_death_leg_right.rfa", "ult2_draw.rfa", "ult2_firing_crouch.rfa",
        "ult2_firing_stand.rfa", "ult2_flee_run.rfa", "ult2_flinch_astand.rfa", "ult2_flinch_chestb.rfa",
        "ult2_flinch_chestf.rfa", "ult2_flinch_legl.rfa", "ult2_flinch_legr.rfa", "ult2_flinch_stand.rfa",
        "ult2_hit_alarm.rfa", "ult2_idle_hithead.rfa", "ult2_idle_look.rfa", "ult2_idle_stretch.rfa",
        "ult2_jump.rfa", "ult2_on_turret.rfa", "ult2_reload.rfa", "ult2_run.rfa",
        "ult2_run_flee_ar.rfa", "ult2_sidestep_left.rfa", "ult2_sidestep_right.rfa", "ult2_stand.rfa",
        "ult2_walk.rfa",
    ],
    "eos.v3c": [
        "adfm_cower.rfa", "adfm_death_blast_backwards.rfa", "adfm_death_blast_forwards.rfa", "adfm_death_chest_backwards.rfa",
        "adfm_death_chest_forwards.rfa", "adfm_death_crouch.rfa", "adfm_death_generic.rfa", "adfm_death_head_backwards.rfa",
        "adfm_death_head_forwards.rfa", "adfm_death_leg_left.rfa", "adfm_flinch_back.rfa", "adfm_flinch_chest.rfa",
        "adfm_flinch_leg_left.rfa", "adfm_flinch_leg_right.rfa", "adfm_freefall.rfa", "adfm_run_flail.rfa",
        "admin_fem_corpsedrop.rfa", "admin_fem_idle01.rfa", "admin_fem_run_flee.rfa", "eos_sidestep_left.rfa",
        "eos_sidestep_right.rfa", "eos_talk.rfa", "eos_talk_short.rfa", "mnrf_mp_attack_crouch.rfa",
        "mnrf_mp_attack_stand.rfa", "mnrf_mp_crouch.rfa", "mnrf_mp_crouch_fire.rfa", "mnrf_mp_reload.rfa",
        "mnrf_mp_run.rfa", "mnrf_mp_stand.rfa", "mnrf_mp_stand_fire.rfa", "mnrf_mp_walk.rfa",
    ],
    "fish.v3c": ["fish_stand.rfa", "fish_swim_fast.rfa", "fish_swim_slow.rfa"],
    "grab.v3c": ["grab_flinch_hover.rfa", "grab_fly.rfa", "grab_hover.rfa", "grab_rock_drop.rfa", "grab_rock_up.rfa"],
    "hendrix.v3c": [
        "hndx_talk.rfa", "hndx_talk_short.rfa", "tech01_blast_forwards.rfa", "tech01_corpse_carry.rfa",
        "tech01_cower_loop.rfa", "tech01_crouch.rfa", "tech01_death_corpse_drop.rfa", "tech01_death_crouch.rfa",
        "tech01_death_generic.rfa", "tech01_death_head_back.rfa", "tech01_death_head_fore.rfa", "tech01_death_leg_l.rfa",
        "tech01_death_leg_r.rfa", "tech01_death_spin_fall_l.rfa", "tech01_death_torso_forward.rfa", "tech01_flinch.rfa",
        "tech01_flinch_back.rfa", "tech01_flinch_leg_l.rfa", "tech01_flinch_leg_r.rfa", "tech01_freefall.rfa",
        "tech01_hit_alarm.rfa", "tech01_idle_01.rfa", "tech01_run.rfa", "tech01_run_flail.rfa",
        "tech01_run_flee.rfa", "tech01_stand.rfa", "tech01_walk.rfa",
    ],
    "masako.v3c": [
        "adfm_cower.rfa", "adfm_death_blast_forwards.rfa", "adfm_death_chest_backwards.rfa", "adfm_death_chest_forwards.rfa",
        "adfm_death_crouch.rfa", "adfm_death_generic.rfa", "adfm_death_head_backwards.rfa", "adfm_death_head_forwards.rfa",
        "adfm_death_leg_left.rfa", "adfm_death_leg_right.rfa", "adfm_freefall.rfa", "adfm_run_flail.rfa",
        "admin_fem_corpsecarry.rfa", "admin_fem_corpsedrop.rfa", "admin_fem_idle01.rfa", "admin_fem_run_flee.rfa",
        "admin_fem_walk.rfa", "eos_sidestep_left.rfa", "eos_sidestep_right.rfa", "masa_attack_roll_left.rfa",
        "masa_attack_roll_right.rfa", "masa_sar_attack_crouch.rfa", "masa_sar_attack_stand.rfa", "masa_sar_crouch.rfa",
        "masa_sar_crouch_fire.rfa", "masa_sar_flinch_back.rfa", "masa_sar_flinch_chest.rfa", "masa_sar_reload.rfa",
        "masa_sar_run.rfa", "masa_sar_stand.rfa", "masa_sar_stand_fire.rfa", "masa_sar_walk.rfa",
        "masa_talk.rfa", "masa_talk_short.rfa", "mnr3f_sr_crouch_walk.rfa",
    ],
    "medic01.v3c": [
        "medc_talk.rfa", "medc_talk_short.rfa", "medic01_heal_01.rfa", "tech01_blast_forwards.rfa",
        "tech01_corpse_carry.rfa", "tech01_cower_loop.rfa", "tech01_crouch.rfa", "tech01_death_corpse_drop.rfa",
        "tech01_death_crouch.rfa", "tech01_death_generic.rfa", "tech01_death_head_back.rfa", "tech01_death_head_fore.rfa",
        "tech01_death_leg_l.rfa", "tech01_death_leg_r.rfa", "tech01_death_spin_fall_l.rfa", "tech01_death_torso_forward.rfa",
        "tech01_flinch.rfa", "tech01_flinch_back.rfa", "tech01_flinch_leg_l.rfa", "tech01_flinch_leg_r.rfa",
        "tech01_freefall.rfa", "tech01_hit_alarm.rfa", "tech01_idle_01.rfa", "tech01_run.rfa",
        "tech01_run_flail.rfa", "tech01_run_flee.rfa", "tech01_stand.rfa", "tech01_walk.rfa",
    ],
    "merc_com.v3c": [
        "mcom_swim_stand.rfa", "mcom_swim_walk.rfa", "mrc1_attack_crouch.rfa", "mrc1_attack_crouch_rr.rfa",
        "mrc1_attack_fire.rfa", "mrc1_attack_run.rfa", "mrc1_attack_run_rr.rfa", "mrc1_attack_stand.rfa",
        "mrc1_attack_stand_grenade.rfa", "mrc1_attack_stand_rr.rfa", "mrc1_attack_walk.rfa", "mrc1_attack_walk_rr.rfa",
        "mrc1_corpse_carried.rfa", "mrc1_corpse_drop.rfa", "mrc1_cower.rfa", "mrc1_crouch.rfa",
        "mrc1_death_blast_back.rfa", "mrc1_death_blast_fore.rfa", "mrc1_death_crouch.rfa", "mrc1_death_generic.rfa",
        "mrc1_death_generic_chest.rfa", "mrc1_death_generic_head.rfa", "mrc1_death_head_back.rfa", "mrc1_death_head_fore.rfa",
        "mrc1_death_leg_l.rfa", "mrc1_death_leg_r.rfa", "mrc1_death_torso_back.rfa", "mrc1_death_torso_fore.rfa",
        "mrc1_fire_alt_ft.rfa", "mrc1_fire_grenade.rfa", "mrc1_fire_grenade_alt.rfa", "mrc1_fire_reload_rr.rfa",
        "mrc1_fire_reload_rr_c.rfa", "mrc1_fleerun.rfa", "mrc1_flinch_back.rfa", "mrc1_flinch_chest.rfa",
        "mrc1_flinch_leg_l.rfa", "mrc1_flinch_leg_r.rfa", "mrc1_freefall.rfa", "mrc1_ft_alt_fire_stand.rfa",
        "mrc1_idle.rfa", "mrc1_idle2.rfa", "mrc1_idle2_rr.rfa", "mrc1_reload-ft.rfa",
        "mrc1_reload.rfa", "mrc1_run.rfa", "mrc1_run_flail.rfa", "mrc1_sidestep_left.rfa",
        "mrc1_sidestep_right.rfa", "mrc1_stand-fire-ft.rfa", "mrc1_stand.rfa", "mrc1_stand_ft.rfa",
        "mrc1_walk.rfa", "mrc2_crouch_12mm.rfa", "mrc2_crouch_mp.rfa", "mrc2_crouch_rl.rfa",
        "mrc2_crouch_rs.rfa", "mrc2_crouch_rshield.rfa", "mrc2_crouch_sg.rfa", "mrc2_crouch_sr.rfa",
        "mrc2_crouch_walk_12mm.rfa", "mrc2_crouch_walk_ft.rfa", "mrc2_crouch_walk_grn.rfa", "mrc2_crouch_walk_hmac.rfa",
        "mrc2_crouch_walk_mp.rfa", "mrc2_crouch_walk_rl.rfa", "mrc2_crouch_walk_rr.rfa", "mrc2_crouch_walk_rs.rfa",
        "mrc2_crouch_walk_rshield.rfa", "mrc2_crouch_walk_sg.rfa", "mrc2_crouch_walk_smc.rfa", "mrc2_crouch_walk_sr.rfa",
        "mrc2_fire_12mm.rfa", "mrc2_fire_alt_sg.rfa", "mrc2_fire_mp.rfa", "mrc2_fire_rcharge.rfa",
        "mrc2_fire_rl.rfa", "mrc2_fire_rs.rfa", "mrc2_fire_rshield.rfa", "mrc2_fire_sg.rfa",
        "mrc2_fire_sr.rfa", "mrc2_reload_12mm.rfa", "mrc2_reload_mp.rfa", "mrc2_reload_rl.rfa",
        "mrc2_reload_rs.rfa", "mrc2_reload_sg.rfa", "mrc2_reload_sr.rfa", "mrc2_run_12mm.rfa",
        "mrc2_run_ft.rfa", "mrc2_run_mp.rfa", "mrc2_run_rl.rfa", "mrc2_run_rs.rfa",
        "mrc2_run_rshield.rfa", "mrc2_run_sg.rfa", "mrc2_run_sr.rfa", "mrc2_stand_12mm.rfa",
        "mrc2_stand_mp.rfa", "mrc2_stand_rl.rfa", "mrc2_stand_rs.rfa", "mrc2_stand_rshield.rfa",
        "mrc2_stand_sg.rfa", "mrc2_stand_sr.rfa", "mrc2_walk_12mm.rfa", "mrc2_walk_mp.rfa",
        "mrc2_walk_rl.rfa", "mrc2_walk_rs.rfa", "mrc2_walk_rshield.rfa", "mrc2_walk_sg.rfa",
        "mrc2_walk_sr.rfa", "mrch_attack_crouch.rfa", "mrch_attack_crouch_smw.rfa", "mrch_attack_fire.rfa",
        "mrch_attack_run.rfa", "mrch_attack_stand.rfa", "mrch_attack_stand_smw.rfa", "mrch_attack_walk.rfa",
        "mrch_attack_walk_smw.rfa", "mrch_crouch_fire.rfa", "mrch_fire_crouch_smw.rfa", "mrch_fire_smw.rfa",
        "mrch_flinch_back_smw.rfa", "mrch_flinch_front_smw.rfa", "mrch_idle_smw.rfa", "mrch_reload.rfa",
        "mrch_run_smw.rfa",
    ],
    "merc_grunt.v3c": [
        "mrc1_attack_crouch.rfa", "mrc1_attack_crouch_rr.rfa", "mrc1_attack_fire.rfa", "mrc1_attack_run.rfa",
        "mrc1_attack_run_rr.rfa", "mrc1_attack_stand.rfa", "mrc1_attack_stand_grenade.rfa", "mrc1_attack_stand_rr.rfa",
        "mrc1_attack_walk.rfa", "mrc1_attack_walk_rr.rfa", "mrc1_corpse_carried.rfa", "mrc1_corpse_drop.rfa",
        "mrc1_cower.rfa", "mrc1_crouch.rfa", "mrc1_death_blast_back.rfa", "mrc1_death_blast_fore.rfa",
        "mrc1_death_crouch.rfa", "mrc1_death_generic.rfa", "mrc1_death_generic_chest.rfa", "mrc1_death_generic_head.rfa",
        "mrc1_death_head_back.rfa", "mrc1_death_head_fore.rfa", "mrc1_death_leg_l.rfa", "mrc1_death_leg_r.rfa",
        "mrc1_death_torso_back.rfa", "mrc1_death_torso_fore.rfa", "mrc1_fire_grenade.rfa", "mrc1_fire_grenade_alt.rfa",
        "mrc1_fire_reload_rr.rfa", "mrc1_fire_reload_rr_c.rfa", "mrc1_fleerun.rfa", "mrc1_flinch_back.rfa",
        "mrc1_flinch_chest.rfa", "mrc1_flinch_leg_l.rfa", "mrc1_flinch_leg_r.rfa", "mrc1_freefall.rfa",
        "mrc1_ft_alt_fire_stand.rfa", "mrc1_idle.rfa", "mrc1_idle2.rfa", "mrc1_idle2_rr.rfa",
        "mrc1_reload-ft.rfa", "mrc1_reload.rfa", "mrc1_run.rfa", "mrc1_run_flail.rfa",
        "mrc1_sidestep_left.rfa", "mrc1_sidestep_right.rfa", "mrc1_stand-fire-ft.rfa", "mrc1_stand.rfa",
        "mrc1_stand_ft.rfa", "mrc1_walk.rfa", "mrc2_crouch_12mm.rfa", "mrc2_crouch_mp.rfa",
        "mrc2_crouch_rl.rfa", "mrc2_crouch_rs.rfa", "mrc2_crouch_rshield.rfa", "mrc2_crouch_sg.rfa",
        "mrc2_crouch_sr.rfa", "mrc2_crouch_walk_12mm.rfa", "mrc2_crouch_walk_ft.rfa", "mrc2_crouch_walk_grn.rfa",
        "mrc2_crouch_walk_hmac.rfa", "mrc2_crouch_walk_mp.rfa", "mrc2_crouch_walk_rl.rfa", "mrc2_crouch_walk_rr.rfa",
        "mrc2_crouch_walk_rs.rfa", "mrc2_crouch_walk_rshield.rfa", "mrc2_crouch_walk_sg.rfa", "mrc2_crouch_walk_smc.rfa",
        "mrc2_crouch_walk_sr.rfa", "mrc2_fire_12mm.rfa", "mrc2_fire_alt_sg.rfa", "mrc2_fire_mp.rfa",
        "mrc2_fire_rcharge.rfa", "mrc2_fire_rl.rfa", "mrc2_fire_rs.rfa", "mrc2_fire_rshield.rfa",
        "mrc2_fire_sg.rfa", "mrc2_fire_sr.rfa", "mrc2_reload_12mm.rfa", "mrc2_reload_mp.rfa",
        "mrc2_reload_rl.rfa", "mrc2_reload_rs.rfa", "mrc2_reload_sg.rfa", "mrc2_reload_sr.rfa",
        "mrc2_run_12mm.rfa", "mrc2_run_mp.rfa", "mrc2_run_rl.rfa", "mrc2_run_rs.rfa",
        "mrc2_run_rshield.rfa", "mrc2_run_sg.rfa", "mrc2_run_sr.rfa", "mrc2_stand_12mm.rfa",
        "mrc2_stand_mp.rfa", "mrc2_stand_rl.rfa", "mrc2_stand_rs.rfa", "mrc2_stand_rshield.rfa",
        "mrc2_stand_sg.rfa", "mrc2_stand_sr.rfa", "mrc2_walk_12mm.rfa", "mrc2_walk_mp.rfa",
        "mrc2_walk_rl.rfa", "mrc2_walk_rs.rfa", "mrc2_walk_rshield.rfa", "mrc2_walk_sg.rfa",
        "mrc2_walk_sr.rfa", "mrch_attack_crouch.rfa", "mrch_attack_crouch_smw.rfa", "mrch_attack_fire.rfa",
        "mrch_attack_run.rfa", "mrch_attack_stand.rfa", "mrch_attack_stand_smw.rfa", "mrch_attack_walk.rfa",
        "mrch_attack_walk_smw.rfa", "mrch_crouch_fire.rfa", "mrch_fire_crouch_smw.rfa", "mrch_fire_smw.rfa",
        "mrch_flinch_back_smw.rfa", "mrch_flinch_front_smw.rfa", "mrch_idle_smw.rfa", "mrch_reload.rfa",
        "mrch_run_smw.rfa",
    ],
    "merc_heavy.v3c": [
        "mrc1_attack_crouch.rfa", "mrc1_attack_crouch_rr.rfa", "mrc1_attack_fire.rfa", "mrc1_attack_run.rfa",
        "mrc1_attack_run_rr.rfa", "mrc1_attack_stand.rfa", "mrc1_attack_stand_grenade.rfa", "mrc1_attack_stand_rr.rfa",
        "mrc1_attack_walk.rfa", "mrc1_attack_walk_rr.rfa", "mrc1_corpse_carried.rfa", "mrc1_corpse_drop.rfa",
        "mrc1_cower.rfa", "mrc1_crouch.rfa", "mrc1_death_blast_back.rfa", "mrc1_death_blast_fore.rfa",
        "mrc1_death_crouch.rfa", "mrc1_death_generic.rfa", "mrc1_death_generic_chest.rfa", "mrc1_death_generic_head.rfa",
        "mrc1_death_head_back.rfa", "mrc1_death_head_fore.rfa", "mrc1_death_leg_l.rfa", "mrc1_death_leg_r.rfa",
        "mrc1_death_torso_back.rfa", "mrc1_death_torso_fore.rfa", "mrc1_fire_grenade.rfa", "mrc1_fire_grenade_alt.rfa",
        "mrc1_fire_reload_rr.rfa", "mrc1_fire_reload_rr_c.rfa", "mrc1_fleerun.rfa", "mrc1_flinch_back.rfa",
        "mrc1_flinch_chest.rfa", "mrc1_flinch_leg_l.rfa", "mrc1_flinch_leg_r.rfa", "mrc1_freefall.rfa",
        "mrc1_ft_alt_fire_stand.rfa", "mrc1_idle.rfa", "mrc1_idle2_rr.rfa", "mrc1_reload-ft.rfa",
        "mrc1_reload.rfa", "mrc1_run.rfa", "mrc1_run_flail.rfa", "mrc1_sidestep_left.rfa",
        "mrc1_sidestep_right.rfa", "mrc1_stand-fire-ft.rfa", "mrc1_stand.rfa", "mrc1_walk.rfa",
        "mrc2_crouch_12mm.rfa", "mrc2_crouch_mp.rfa", "mrc2_crouch_rl.rfa", "mrc2_crouch_rs.rfa",
        "mrc2_crouch_rshield.rfa", "mrc2_crouch_sg.rfa", "mrc2_crouch_sr.rfa", "mrc2_crouch_walk_12mm.rfa",
        "mrc2_crouch_walk_ft.rfa", "mrc2_crouch_walk_grn.rfa", "mrc2_crouch_walk_hmac.rfa", "mrc2_crouch_walk_mp.rfa",
        "mrc2_crouch_walk_rl.rfa", "mrc2_crouch_walk_rr.rfa", "mrc2_crouch_walk_rs.rfa", "mrc2_crouch_walk_rshield.rfa",
        "mrc2_crouch_walk_sg.rfa", "mrc2_crouch_walk_smc.rfa", "mrc2_crouch_walk_sr.rfa", "mrc2_fire_12mm.rfa",
        "mrc2_fire_alt_sg.rfa", "mrc2_fire_mp.rfa", "mrc2_fire_rcharge.rfa", "mrc2_fire_rl.rfa",
        "mrc2_fire_rs.rfa", "mrc2_fire_rshield.rfa", "mrc2_fire_sg.rfa", "mrc2_fire_sr.rfa",
        "mrc2_reload_12mm.rfa", "mrc2_reload_mp.rfa", "mrc2_reload_rl.rfa", "mrc2_reload_rs.rfa",
        "mrc2_reload_sg.rfa", "mrc2_reload_sr.rfa", "mrc2_run_12mm.rfa", "mrc2_run_mp.rfa",
        "mrc2_run_rl.rfa", "mrc2_run_rs.rfa", "mrc2_run_rshield.rfa", "mrc2_run_sg.rfa",
        "mrc2_run_sr.rfa", "mrc2_stand_12mm.rfa", "mrc2_stand_mp.rfa", "mrc2_stand_rl.rfa",
        "mrc2_stand_rs.rfa", "mrc2_stand_rshield.rfa", "mrc2_stand_sg.rfa", "mrc2_stand_sr.rfa",
        "mrc2_walk_12mm.rfa", "mrc2_walk_mp.rfa", "mrc2_walk_rl.rfa", "mrc2_walk_rs.rfa",
        "mrc2_walk_rshield.rfa", "mrc2_walk_sg.rfa", "mrc2_walk_sr.rfa", "mrch_attack_crouch.rfa",
        "mrch_attack_crouch_smw.rfa", "mrch_attack_fire.rfa", "mrch_attack_run.rfa", "mrch_attack_stand.rfa",
        "mrch_attack_stand_smw.rfa", "mrch_attack_walk.rfa", "mrch_attack_walk_smw.rfa", "mrch_crouch_fire.rfa",
        "mrch_fire_crouch_smw.rfa", "mrch_fire_smw.rfa", "mrch_flinch_back_smw.rfa", "mrch_flinch_front_smw.rfa",
        "mrch_idle_smw.rfa", "mrch_reload.rfa", "mrch_run_smw.rfa",
    ],
    "mft2.v3c": ["mft2_attack.rfa", "mft2_hover.rfa", "mft2_hover_idle.rfa"],
    "miner.v3c": [
        "engd_arifle_attack_crouch.rfa", "engd_arifle_attack_run.rfa", "engd_arifle_attack_stand.rfa", "engd_arifle_attack_walk.rfa",
        "engd_arifle_reload.rfa", "engd_arifle_stand.rfa", "engd_arifle_stand_firing.rfa", "engd_arifle_stand_firing_2.rfa",
        "engd_rl_attack_crouch.rfa", "engd_rl_attack_stand.rfa", "engd_rl_crouch_firing.rfa", "engd_rl_run.rfa",
        "engd_rl_stand.rfa", "engd_rl_stand_firing.rfa", "engd_rl_walk.rfa", "engd_sar_attack_crouch.rfa",
        "engd_sar_crouch_fire.rfa", "engd_sar_stand_firing.rfa", "esgd_attack_crouch.rfa", "esgd_attack_run.rfa",
        "esgd_attack_stand.rfa", "esgd_attack_walk.rfa", "esgd_firing_stand.rfa", "esgd_mp_reload.rfa",
        "esgd_stand.rfa", "miner_corpse_carry.rfa", "miner_dead.rfa", "miner_talk.rfa",
        "miner_talk_short.rfa", "park_death_crouch.rfa", "park_death_head_backwards.rfa", "park_ft_alt_fire_stand.rfa",
        "park_ft_attack_crouch.rfa", "park_ft_attack_stand.rfa", "park_ft_crouch_fire.rfa", "park_ft_reload.rfa",
        "park_ft_run.rfa", "park_ft_stand_fire.rfa", "park_ft_walk.rfa", "park_grenade_throw.rfa",
        "park_grenade_throw_alt.rfa", "park_hg_crouch_walk.rfa", "park_hmac_attack_crouch.rfa", "park_hmac_attack_stand.rfa",
        "park_hmac_crouch_fire.rfa", "park_hmac_crouch_walk.rfa", "park_hmac_idle.rfa", "park_hmac_reload.rfa",
        "park_hmac_run.rfa", "park_hmac_stand.rfa", "park_hmac_stand_fire.rfa", "park_hmac_walk.rfa",
        "park_jeep_driver.rfa", "park_jeep_gunner.rfa", "park_mp_crouch_walk.rfa", "park_remotecharge_throw.rfa",
        "park_riotstick_crouch.rfa", "park_riotstick_crouch_swing.rfa", "park_riotstick_crouch_taser.rfa", "park_riotstick_reload.rfa",
        "park_riotstick_stand.rfa", "park_riotstick_swing1.rfa", "park_riotstick_taser.rfa", "park_rrif_attack_crouch.rfa",
        "park_rrif_attack_stand.rfa", "park_rrif_crouch_fire.rfa", "park_rrif_idle.rfa", "park_rrif_run.rfa",
        "park_rrif_stand.rfa", "park_rrif_stand_fire.rfa", "park_rrif_walk.rfa", "park_rshield_crouch_walk.rfa",
        "park_rstick_crouch_walk.rfa", "park_run.rfa", "park_run_flail.rfa", "park_run_flee_hmac.rfa",
        "park_sc_crouch_walk.rfa", "park_sg_crouch_walk.rfa", "park_shotgun_attack_stand.rfa", "park_shotgun_crouch.rfa",
        "park_shotgun_crouchfireauto.rfa", "park_shotgun_crouchfirepump.rfa", "park_shotgun_reload.rfa", "park_shotgun_run.rfa",
        "park_shotgun_stand.rfa", "park_shotgun_stand_fireauto.rfa", "park_shotgun_stand_firepump.rfa", "park_shotgun_walk.rfa",
        "park_smw_crouch.rfa", "park_smw_crouch_fire.rfa", "park_smw_flinch_back.rfa", "park_smw_flinch_front.rfa",
        "park_smw_idle.rfa", "park_smw_run.rfa", "park_smw_stand.rfa", "park_smw_stand_fire.rfa",
        "park_smw_walk.rfa", "park_sniper_attack_crouch.rfa", "park_sniper_attack_stand.rfa", "park_sniper_crouch_fire.rfa",
        "park_sniper_reload.rfa", "park_sniper_run.rfa", "park_sniper_stand.rfa", "park_sniper_stand_fire.rfa",
        "park_sniper_walk.rfa", "park_swim_stand.rfa", "park_swim_walk.rfa", "rtgd_riotshield_attack.rfa",
        "rtgd_riotshield_attackstand.rfa", "rtgd_riotshield_crouch.rfa", "rtgd_riotshield_flinch_back.rfa", "rtgd_riotshield_flinchfront.rfa",
        "rtgd_riotshield_run.rfa", "rtgd_riotshield_stand.rfa", "rtgd_riotshield_walk.rfa", "rtgd_riotshieldattackcrouch.rfa",
        "ult2_attack_crouch01.rfa", "ult2_attack_run.rfa", "ult2_attack_stand.rfa", "ult2_attack_walk.rfa",
        "ult2_corpse_drop.rfa", "ult2_corpsecarry_stand.rfa", "ult2_corpsecarry_walk.rfa", "ult2_cower.rfa",
        "ult2_crouch.rfa", "ult2_death_blast_forwards.rfa", "ult2_death_chest_backward.rfa", "ult2_death_chest_forward.rfa",
        "ult2_death_generic.rfa", "ult2_death_head_forwards.rfa", "ult2_death_leg_left.rfa", "ult2_death_leg_right.rfa",
        "ult2_draw.rfa", "ult2_firing_crouch.rfa", "ult2_firing_stand.rfa", "ult2_flee_run.rfa",
        "ult2_flinch_astand.rfa", "ult2_flinch_chestb.rfa", "ult2_flinch_chestf.rfa", "ult2_flinch_legl.rfa",
        "ult2_flinch_legr.rfa", "ult2_flinch_stand.rfa", "ult2_idle_hithead.rfa", "ult2_jump.rfa",
        "ult2_reload.rfa", "ult2_run.rfa", "ult2_run_flee_ar.rfa", "ult2_silencer.rfa",
        "ult2_stand.rfa", "ult2_walk.rfa",
    ],
    "miner4.v3c": ["mnr4_death.rfa", "mnr4_flinch.rfa", "mnr4_stand.rfa", "mnr4_talk.rfa", "mnr4_talk_short.rfa"],
    "multi_guard2.v3c": [
        "ult3_attack_run.rfa", "ult3_attack_stand.rfa", "ult3_attack_walk.rfa", "ult3_corpse.rfa",
        "ult3_corpse2.rfa", "ult3_corpse3.rfa", "ult3_corpse_drop.rfa", "ult3_cower.rfa",
        "ult3_crouch.rfa", "ult3_death_blast_backwards.rfa", "ult3_death_blast_forwards.rfa", "ult3_death_carry.rfa",
        "ult3_death_chest_backwards.rfa", "ult3_death_chest_forwards.rfa", "ult3_death_crouch.rfa", "ult3_death_generic.rfa",
        "ult3_death_head_backward.rfa", "ult3_death_head_forward.rfa", "ult3_death_leg_left.rfa", "ult3_firing_stand.rfa",
        "ult3_flinch_back.rfa", "ult3_flinch_chest.rfa", "ult3_flinch_leg_left.rfa", "ult3_flinch_leg_right.rfa",
        "ult3_hit_alarm.rfa", "ult3_idle_handstretch.rfa", "ult3_idle_legscratch.rfa", "ult3_idle_radarlook.rfa",
        "ult3_jump.rfa", "ult3_reload.rfa", "ult3_run.rfa", "ult3_run_flail.rfa",
        "ult3_run_flee_ar.rfa", "ult3_sidestep_left.rfa", "ult3_sidestep_right.rfa", "ult3_stand.rfa",
        "ult3_talk.rfa", "ult3_talk_short.rfa", "ult3_walk.rfa",
    ],
    "mutant1.v3c": [
        "mtnt_attack_stand.rfa", "mtnt_corpse_carry.rfa", "mtnt_corpse_drop.rfa", "mtnt_death.rfa",
        "mtnt_flinch_back.rfa", "mtnt_flinch_front.rfa", "mtnt_idle.rfa", "mtnt_move_n_attack.rfa",
        "mtnt_run.rfa", "mtnt_stand.rfa", "mtnt_walk.rfa",
    ],
    "mutant2.v3c": [
        "mnt2_attack.rfa", "mnt2_attack_stand.rfa", "mnt2_corpse_carry.rfa", "mnt2_corpse_drop.rfa",
        "mnt2_death.rfa", "mnt2_flinch_back.rfa", "mnt2_flinch_front.rfa", "mnt2_idle.rfa",
        "mnt2_run.rfa", "mnt2_stand.rfa", "mnt2_walk.rfa",
    ],
    "non_env_miner_fem.v3c": [
        "adfm_cower.rfa", "adfm_crouch.rfa", "adfm_death_blast_forwards.rfa", "adfm_death_chest_backwards.rfa",
        "adfm_death_chest_forwards.rfa", "adfm_death_crouch.rfa", "adfm_death_generic.rfa", "adfm_death_head_backwards.rfa",
        "adfm_death_head_forwards.rfa", "adfm_death_leg_left.rfa", "adfm_death_leg_right.rfa", "adfm_flinch_back.rfa",
        "adfm_flinch_chest.rfa", "adfm_flinch_leg_left.rfa", "adfm_flinch_leg_right.rfa", "adfm_freefall.rfa",
        "adfm_run_flail.rfa", "admin_fem_corpsecarry.rfa", "admin_fem_corpsedrop.rfa", "admin_fem_idle01.rfa",
        "admin_fem_run.rfa", "admin_fem_run_flee.rfa", "admin_fem_stand.rfa", "admin_fem_walk.rfa",
        "eos_sidestep_left.rfa", "eos_sidestep_right.rfa", "mnrf_mp_attack_crouch.rfa", "mnrf_mp_attack_stand.rfa",
        "mnrf_mp_crouch.rfa", "mnrf_mp_crouch_fire.rfa", "mnrf_mp_reload.rfa", "mnrf_mp_run.rfa",
        "mnrf_mp_stand.rfa", "mnrf_mp_stand_fire.rfa", "mnrf_mp_walk.rfa", "mnrf_rs_attack.rfa",
        "mnrf_rs_attack_crouch.rfa", "mnrf_rs_attack_stand.rfa", "mnrf_rs_crouch_attack.rfa", "mnrf_rs_reload.rfa",
        "mnrf_rs_run.rfa", "mnrf_rs_taser.rfa", "mnrf_rs_taser_crouch.rfa", "mnrf_rs_walk.rfa",
        "mnrf_sg_attack_crouch.rfa", "mnrf_sg_attack_stand.rfa", "mnrf_sg_crouch_fire_auto.rfa", "mnrf_sg_crouch_fire_pump.rfa",
        "mnrf_sg_fire_auto.rfa", "mnrf_sg_fire_pump.rfa", "mnrf_sg_reload.rfa", "mnrf_sg_run.rfa",
        "mnrf_sg_stand.rfa", "mnrf_sg_walk.rfa", "mnrf_talk_long.rfa", "mnrf_talk_short.rfa",
        "ult2_run_flee_ar.rfa",
    ],
    "non_env_miner_male.v3c": [
        "esgd_attack_crouch.rfa", "esgd_attack_run.rfa", "esgd_attack_stand.rfa", "esgd_attack_walk.rfa",
        "esgd_firing_stand.rfa", "esgd_mp_reload.rfa", "esgd_stand.rfa", "miner_corpse_carry.rfa",
        "miner_dead.rfa", "mnrm_cower.rfa", "mnrm_death_crouch.rfa", "mnrm_death_generic.rfa",
        "mnrm_talk_long.rfa", "mnrm_talk_short.rfa", "park_death_head_backwards.rfa", "park_jeep_driver.rfa",
        "park_jeep_gunner.rfa", "park_riotstick_crouch.rfa", "park_riotstick_crouch_swing.rfa", "park_riotstick_crouch_taser.rfa",
        "park_riotstick_reload.rfa", "park_riotstick_stand.rfa", "park_riotstick_swing1.rfa", "park_riotstick_taser.rfa",
        "park_run.rfa", "park_run_flail.rfa", "park_shotgun_attack_stand.rfa", "park_shotgun_crouch.rfa",
        "park_shotgun_crouchfireauto.rfa", "park_shotgun_crouchfirepump.rfa", "park_shotgun_reload.rfa", "park_shotgun_run.rfa",
        "park_shotgun_stand.rfa", "park_shotgun_stand_fireauto.rfa", "park_shotgun_stand_firepump.rfa", "park_shotgun_walk.rfa",
        "park_swim_stand.rfa", "park_swim_walk.rfa", "ult2_attack_crouch01.rfa", "ult2_attack_run.rfa",
        "ult2_attack_stand.rfa", "ult2_attack_walk.rfa", "ult2_corpse_drop.rfa", "ult2_corpsecarry_stand.rfa",
        "ult2_corpsecarry_walk.rfa", "ult2_crouch.rfa", "ult2_death_blast_backwards.rfa", "ult2_death_blast_forwards.rfa",
        "ult2_death_chest_backward.rfa", "ult2_death_chest_forward.rfa", "ult2_death_generic.rfa", "ult2_death_head_forwards.rfa",
        "ult2_death_leg_right.rfa", "ult2_draw.rfa", "ult2_firing_crouch.rfa", "ult2_firing_stand.rfa",
        "ult2_flee_run.rfa", "ult2_flinch_astand.rfa", "ult2_flinch_chestb.rfa", "ult2_flinch_chestf.rfa",
        "ult2_flinch_legl.rfa", "ult2_flinch_legr.rfa", "ult2_flinch_stand.rfa", "ult2_idle_look.rfa",
        "ult2_jump.rfa", "ult2_reload.rfa", "ult2_run.rfa", "ult2_run_flee_ar.rfa",
        "ult2_stand.rfa", "ult2_walk.rfa", "ult3_sidestep_left.rfa", "ult3_sidestep_right.rfa",
    ],
    "nurse1.v3c": [
        "adfm_cower.rfa", "adfm_crouch.rfa", "adfm_death_blast_backwards.rfa", "adfm_death_blast_forwards.rfa",
        "adfm_death_chest_backwards.rfa", "adfm_death_chest_forwards.rfa", "adfm_death_crouch.rfa", "adfm_death_generic.rfa",
        "adfm_death_head_backwards.rfa", "adfm_death_head_forwards.rfa", "adfm_death_leg_left.rfa", "adfm_flinch_back.rfa",
        "adfm_flinch_chest.rfa", "adfm_flinch_leg_left.rfa", "adfm_flinch_leg_right.rfa", "adfm_freefall.rfa",
        "adfm_hit_alarm.rfa", "adfm_run_flail.rfa", "admin_fem_corpsecarry.rfa", "admin_fem_corpsedrop.rfa",
        "admin_fem_idle01.rfa", "admin_fem_run.rfa", "admin_fem_run_flee.rfa", "admin_fem_stand.rfa",
        "admin_fem_walk.rfa", "masa_sar_attack_crouch.rfa", "masa_sar_attack_stand.rfa", "masa_sar_crouch_fire.rfa",
        "masa_sar_reload.rfa", "masa_sar_run.rfa", "masa_sar_stand_fire.rfa", "masa_sar_walk.rfa",
        "mnr3f_12mm_crouch.rfa", "mnr3f_12mm_crouch_walk.rfa", "mnr3f_12mm_fire.rfa", "mnr3f_12mm_reload.rfa",
        "mnr3f_12mm_run.rfa", "mnr3f_12mm_stand.rfa", "mnr3f_12mm_walk.rfa", "mnr3f_ar_crouch.rfa",
        "mnr3f_ar_crouch_walk.rfa", "mnr3f_ar_fire.rfa", "mnr3f_ar_reload.rfa", "mnr3f_ar_run.rfa",
        "mnr3f_ar_stand.rfa", "mnr3f_ar_walk.rfa", "mnr3f_ft_crouch.rfa", "mnr3f_ft_crouch_walk.rfa",
        "mnr3f_ft_fire.rfa", "mnr3f_ft_fire_alt.rfa", "mnr3f_ft_reload.rfa", "mnr3f_ft_run.rfa",
        "mnr3f_ft_stand.rfa", "mnr3f_ft_walk.rfa", "mnr3f_grn_fire.rfa", "mnr3f_grn_fire_alt.rfa",
        "mnr3f_hmac_crouch.rfa", "mnr3f_hmac_crouch_walk.rfa", "mnr3f_hmac_fire.rfa", "mnr3f_hmac_reload.rfa",
        "mnr3f_hmac_run.rfa", "mnr3f_hmac_stand.rfa", "mnr3f_hmac_walk.rfa", "mnr3f_rcharge_toss.rfa",
        "mnr3f_rl_crouch.rfa", "mnr3f_rl_crouch_walk.rfa", "mnr3f_rl_fire.rfa", "mnr3f_rl_reload.rfa",
        "mnr3f_rl_run.rfa", "mnr3f_rl_stand.rfa", "mnr3f_rl_walk.rfa", "mnr3f_rr_crouch.rfa",
        "mnr3f_rr_crouch_walk.rfa", "mnr3f_rr_fire.rfa", "mnr3f_rr_run.rfa", "mnr3f_rr_stand.rfa",
        "mnr3f_rr_walk.rfa", "mnr3f_rs_crouch_walk.rfa", "mnr3f_rshield_crouch.rfa", "mnr3f_rshield_crouch_walk.rfa",
        "mnr3f_rshield_fire.rfa", "mnr3f_rshield_run.rfa", "mnr3f_rshield_stand.rfa", "mnr3f_rshield_walk.rfa",
        "mnr3f_sg_crouch_walk.rfa", "mnr3f_smc_crouch.rfa", "mnr3f_smc_crouch_walk.rfa", "mnr3f_smc_fire.rfa",
        "mnr3f_smc_run.rfa", "mnr3f_smc_stand.rfa", "mnr3f_smc_walk.rfa", "mnr3f_sr_crouch.rfa",
        "mnr3f_sr_crouch_walk.rfa", "mnr3f_sr_fire.rfa", "mnr3f_sr_reload.rfa", "mnr3f_sr_run.rfa",
        "mnr3f_sr_stand.rfa", "mnr3f_sr_walk.rfa", "mnr3f_swim_stand.rfa", "mnr3f_swim_walk.rfa",
        "mnrf_mp_attack_crouch.rfa", "mnrf_mp_attack_stand.rfa", "mnrf_mp_crouch_fire.rfa", "mnrf_mp_reload.rfa",
        "mnrf_mp_run.rfa", "mnrf_mp_stand_fire.rfa", "mnrf_mp_walk.rfa", "mnrf_rs_attack.rfa",
        "mnrf_rs_attack_crouch.rfa", "mnrf_rs_attack_stand.rfa", "mnrf_rs_crouch_attack.rfa", "mnrf_rs_reload.rfa",
        "mnrf_rs_run.rfa", "mnrf_rs_taser.rfa", "mnrf_rs_taser_crouch.rfa", "mnrf_rs_walk.rfa",
        "mnrf_sg_attack_crouch.rfa", "mnrf_sg_attack_stand.rfa", "mnrf_sg_crouch_fire_auto.rfa", "mnrf_sg_crouch_fire_pump.rfa",
        "mnrf_sg_fire_auto.rfa", "mnrf_sg_fire_pump.rfa", "mnrf_sg_reload.rfa", "mnrf_sg_run.rfa",
        "mnrf_sg_walk.rfa", "nurs_heal.rfa", "nurs_talk.rfa", "nurs_talk_short.rfa",
    ],
    "parker_sci.v3c": [
        "miner_corpse_carry.rfa", "miner_dead.rfa", "park_death_head_backwards.rfa", "park_hg_crouch_walk.rfa",
        "park_hg_run.rfa", "park_jeep_driver.rfa", "park_jeep_gunner.rfa", "park_run.rfa",
        "park_run_flail.rfa", "park_swim_stand.rfa", "park_swim_walk.rfa", "prk3_talk.rfa",
        "prk3_talk_short.rfa", "ult2_attack_crouch01.rfa", "ult2_attack_stand.rfa", "ult2_attack_walk.rfa",
        "ult2_corpse_drop.rfa", "ult2_corpsecarry_stand.rfa", "ult2_corpsecarry_walk.rfa", "ult2_cower.rfa",
        "ult2_crouch.rfa", "ult2_crouch_death.rfa", "ult2_death_blast_backwards.rfa", "ult2_death_blast_forwards.rfa",
        "ult2_death_chest_backward.rfa", "ult2_death_chest_forward.rfa", "ult2_death_generic.rfa", "ult2_death_head_forwards.rfa",
        "ult2_death_leg_right.rfa", "ult2_draw.rfa", "ult2_firing_crouch.rfa", "ult2_firing_stand.rfa",
        "ult2_flee_run.rfa", "ult2_flinch_astand.rfa", "ult2_flinch_chestb.rfa", "ult2_flinch_chestf.rfa",
        "ult2_flinch_legl.rfa", "ult2_flinch_legr.rfa", "ult2_flinch_stand.rfa", "ult2_idle_hithead.rfa",
        "ult2_jump.rfa", "ult2_reload.rfa", "ult2_silencer.rfa", "ult2_silencer_off.rfa",
        "ult2_stand.rfa", "ult2_walk.rfa",
    ],
    "parker_suit.v3c": [
        "miner_corpse_carry.rfa", "miner_dead.rfa", "park_death_head_backwards.rfa", "park_hg_crouch_walk.rfa",
        "park_hg_run.rfa", "park_jeep_driver.rfa", "park_jeep_gunner.rfa", "park_run.rfa",
        "park_run_flail.rfa", "park_swim_stand.rfa", "park_swim_walk.rfa", "prk2_talk.rfa",
        "prk2_talk_short.rfa", "ult2_attack_crouch01.rfa", "ult2_attack_stand.rfa", "ult2_attack_walk.rfa",
        "ult2_corpse_drop.rfa", "ult2_corpsecarry_stand.rfa", "ult2_corpsecarry_walk.rfa", "ult2_cower.rfa",
        "ult2_crouch.rfa", "ult2_crouch_death.rfa", "ult2_death_blast_forwards.rfa", "ult2_death_chest_backward.rfa",
        "ult2_death_chest_forward.rfa", "ult2_death_generic.rfa", "ult2_death_head_forwards.rfa", "ult2_death_leg_left.rfa",
        "ult2_death_leg_right.rfa", "ult2_draw.rfa", "ult2_firing_crouch.rfa", "ult2_firing_stand.rfa",
        "ult2_flee_run.rfa", "ult2_flinch_astand.rfa", "ult2_flinch_chestb.rfa", "ult2_flinch_chestf.rfa",
        "ult2_flinch_legl.rfa", "ult2_flinch_legr.rfa", "ult2_flinch_stand.rfa", "ult2_idle_hithead.rfa",
        "ult2_jump.rfa", "ult2_reload.rfa", "ult2_silencer.rfa", "ult2_silencer_off.rfa",
        "ult2_stand.rfa", "ult2_walk.rfa",
    ],
    "powerup_flamecan.v3c": [
        "fp_flame_altfire.rfa", "fp_flame_draw.rfa", "fp_flame_fire.rfa", "fp_flame_holster.rfa",
        "fp_flame_idle.rfa", "fp_flame_idlecheck.rfa", "fp_flame_idletap.rfa", "fp_flame_jump.rfa",
        "fp_flame_reload.rfa", "fp_flame_run.rfa", "fp_flame_switch.rfa",
    ],
    "reeper.v3c": [
        "reep_attack.rfa", "reep_attack_stand.rfa", "reep_death.rfa", "reep_flinch.rfa",
        "reep_idle_scratch.rfa", "reep_run.rfa", "reep_stand.rfa",
    ],
    "riot_guard.v3c": [
        "engd_rl_attack_crouch.rfa", "engd_rl_attack_stand.rfa", "engd_rl_crouch_firing.rfa", "engd_rl_run.rfa",
        "engd_rl_stand.rfa", "engd_rl_stand_firing.rfa", "engd_rl_walk.rfa", "miner_corpse_carry.rfa",
        "park_death_head_backwards.rfa", "park_riotstick_crouch.rfa", "park_riotstick_crouch_swing.rfa", "park_riotstick_crouch_taser.rfa",
        "park_riotstick_reload.rfa", "park_riotstick_stand.rfa", "park_riotstick_swing1.rfa", "park_riotstick_taser.rfa",
        "park_run_flail.rfa", "park_shotgun_attack_stand.rfa", "park_shotgun_crouch.rfa", "park_shotgun_crouchfireauto.rfa",
        "park_shotgun_crouchfirepump.rfa", "park_shotgun_reload.rfa", "park_shotgun_run.rfa", "park_shotgun_stand.rfa",
        "park_shotgun_stand_fireauto.rfa", "park_shotgun_stand_firepump.rfa", "park_shotgun_walk.rfa", "rtgd_riotshield_attack.rfa",
        "rtgd_riotshield_attackstand.rfa", "rtgd_riotshield_crouch.rfa", "rtgd_riotshield_flinch_back.rfa", "rtgd_riotshield_flinchfront.rfa",
        "rtgd_riotshield_run.rfa", "rtgd_riotshield_stand.rfa", "rtgd_riotshield_walk.rfa", "rtgd_riotshieldattackcrouch.rfa",
        "ult2_attack_walk.rfa", "ult2_corpse_drop.rfa", "ult2_corpsecarry_stand.rfa", "ult2_corpsecarry_walk.rfa",
        "ult2_cower.rfa", "ult2_crouch.rfa", "ult2_crouch_death.rfa", "ult2_death_blast_backwards.rfa",
        "ult2_death_blast_forwards.rfa", "ult2_death_chest_backward.rfa", "ult2_death_chest_forward.rfa", "ult2_death_generic.rfa",
        "ult2_death_head_forwards.rfa", "ult2_death_leg_right.rfa", "ult2_flee_run.rfa", "ult2_flinch_astand.rfa",
        "ult2_flinch_chestb.rfa", "ult2_flinch_chestf.rfa", "ult2_flinch_legl.rfa", "ult2_flinch_legr.rfa",
        "ult2_flinch_stand.rfa", "ult2_hit_alarm.rfa", "ult2_idle_hithead.rfa", "ult2_jump.rfa",
        "ult2_run.rfa", "ult2_run_flee_ar.rfa", "ult2_sidestep_left.rfa", "ult2_sidestep_right.rfa",
        "ult2_stand.rfa", "ult2_walk.rfa",
    ],
    "rmt_explosive.v3c": [
        "fp_rmt_chrg_draw.rfa", "fp_rmt_chrg_holster.rfa", "fp_rmt_chrg_idle.rfa", "fp_rmt_chrg_idlerub.rfa",
        "fp_rmt_chrg_idletoss.rfa", "fp_rmt_chrg_jump.rfa", "fp_rmt_chrg_place.rfa", "fp_rmt_chrg_run.rfa",
        "fp_rmt_chrg_throw.rfa",
    ],
    "rock_snake.v3c": [
        "rsnk_attack_bite.rfa", "rsnk_attack_spit.rfa", "rsnk_attack_stand.rfa", "rsnk_attack_walk.rfa",
        "rsnk_death.rfa", "rsnk_stand.rfa", "rsnk_walk.rfa",
    ],
    "sea_creature.v3c": [
        "seac_attack_ram.rfa", "seac_corpse.rfa", "seac_death.rfa", "seac_flinch.rfa",
        "seac_stand.rfa", "seac_swim_fast.rfa", "seac_swim_slow.rfa",
    ],
    "shelltest.vfx": [
        "fp_shol_draw.rfa", "fp_shol_fire.rfa", "fp_shol_holster.rfa", "fp_shol_idle.rfa",
        "fp_shol_idlemonitor.rfa", "fp_shol_idlewipe.rfa", "fp_shol_jump.rfa", "fp_shol_reload.rfa",
        "fp_shol_run.rfa",
    ],
    "tankbot.v3c": [
        "tbot_attack_melee.rfa", "tbot_attack_stand.rfa", "tbot_fire_gun.rfa", "tbot_fire_rocket.rfa",
        "tbot_stand_idle.rfa",
    ],
    "tech01.v3c": [
        "tech01_blast_back.rfa", "tech01_blast_forwards.rfa", "tech01_corpse_carry.rfa", "tech01_cower_loop.rfa",
        "tech01_crouch.rfa", "tech01_death_corpse_drop.rfa", "tech01_death_crouch.rfa", "tech01_death_generic.rfa",
        "tech01_death_head_back.rfa", "tech01_death_head_fore.rfa", "tech01_death_leg_l.rfa", "tech01_death_leg_r.rfa",
        "tech01_death_spin_fall_l.rfa", "tech01_death_torso_forward.rfa", "tech01_flinch.rfa", "tech01_flinch_back.rfa",
        "tech01_flinch_leg_l.rfa", "tech01_flinch_leg_r.rfa", "tech01_freefall.rfa", "tech01_hit_alarm.rfa",
        "tech01_idle_01.rfa", "tech01_run.rfa", "tech01_run_flail.rfa", "tech01_run_flee.rfa",
        "tech01_stand.rfa", "tech01_talk.rfa", "tech01_talk_short.rfa", "tech01_walk.rfa",
        "tech_12mm_crouch.rfa", "tech_12mm_crouch_walk.rfa", "tech_12mm_fire.rfa", "tech_12mm_reload.rfa",
        "tech_12mm_run.rfa", "tech_12mm_stand.rfa", "tech_12mm_walk.rfa", "tech_ar_crouch.rfa",
        "tech_ar_crouch_walk.rfa", "tech_ar_fire.rfa", "tech_ar_reload.rfa", "tech_ar_run.rfa",
        "tech_ar_stand.rfa", "tech_ar_walk.rfa", "tech_ft_crouch.rfa", "tech_ft_crouch_walk.rfa",
        "tech_ft_fire.rfa", "tech_ft_fire_alt.rfa", "tech_ft_reload.rfa", "tech_ft_run.rfa",
        "tech_ft_stand.rfa", "tech_ft_walk.rfa", "tech_gren_attack.rfa", "tech_gren_crouch.rfa",
        "tech_gren_crouch_walk.rfa", "tech_gren_run.rfa", "tech_gren_stand.rfa", "tech_gren_throw.rfa",
        "tech_gren_throw_alt.rfa", "tech_gren_walk.rfa", "tech_hmac_crouch.rfa", "tech_hmac_crouch_walk.rfa",
        "tech_hmac_fire.rfa", "tech_hmac_reload.rfa", "tech_hmac_run.rfa", "tech_hmac_stand.rfa",
        "tech_hmac_walk.rfa", "tech_mp_crouch.rfa", "tech_mp_crouch_walk.rfa", "tech_mp_fire.rfa",
        "tech_mp_reload.rfa", "tech_mp_run.rfa", "tech_mp_stand.rfa", "tech_mp_walk.rfa",
        "tech_rc_toss.rfa", "tech_rl_crouch.rfa", "tech_rl_crouch_walk.rfa", "tech_rl_fire.rfa",
        "tech_rl_reload.rfa", "tech_rl_run.rfa", "tech_rl_stand.rfa", "tech_rl_walk.rfa",
        "tech_rr_crouch.rfa", "tech_rr_crouch_walk.rfa", "tech_rr_reload.rfa", "tech_rr_run.rfa",
        "tech_rr_stand.rfa", "tech_rr_walk.rfa", "tech_rs_attack.rfa", "tech_rs_attack_alt.rfa",
        "tech_rs_crouch.rfa", "tech_rs_crouch_walk.rfa", "tech_rs_reload.rfa", "tech_rs_run.rfa",
        "tech_rs_stand.rfa", "tech_rs_walk.rfa", "tech_rshield_crouch.rfa", "tech_rshield_crouch_walk.rfa",
        "tech_rshield_fire.rfa", "tech_rshield_run.rfa", "tech_rshield_stand.rfa", "tech_rshield_walk.rfa",
        "tech_sar_crouch.rfa", "tech_sar_crouch_walk.rfa", "tech_sar_fire.rfa", "tech_sar_reload.rfa",
        "tech_sar_run.rfa", "tech_sar_stand.rfa", "tech_sar_walk.rfa", "tech_sg_crouch.rfa",
        "tech_sg_crouch_walk.rfa", "tech_sg_fire.rfa", "tech_sg_fire_auto.rfa", "tech_sg_reload.rfa",
        "tech_sg_run.rfa", "tech_sg_stand.rfa", "tech_sg_walk.rfa", "tech_smc_crouch.rfa",
        "tech_smc_crouch_walk.rfa", "tech_smc_fire_reload.rfa", "tech_smc_stand.rfa", "tech_smc_walk.rfa",
        "tech_sr_crouch.rfa", "tech_sr_crouch_walk.rfa", "tech_sr_fire.rfa", "tech_sr_reload.rfa",
        "tech_sr_run.rfa", "tech_sr_stand.rfa", "tech_sr_walk.rfa", "tech_swim_stand.rfa",
        "tech_swim_walk.rfa",
    ],
    "transport01.v3c": ["transport_idle.rfa", "transport_takeoff.rfa"],
    "trnsprt_rocket.v3c": ["trnsprt_rockets_fire.rfa", "trnsprt_rockets_idle.rfa"],
    "ult2_guard.v3c": [
        "esgd_attack_crouch.rfa", "esgd_attack_run.rfa", "esgd_attack_stand.rfa", "esgd_attack_walk.rfa",
        "esgd_firing_stand.rfa", "esgd_mp_reload.rfa", "esgd_stand.rfa", "park_riotstick_crouch.rfa",
        "park_riotstick_crouch_swing.rfa", "park_riotstick_crouch_taser.rfa", "park_riotstick_reload.rfa", "park_riotstick_stand.rfa",
        "park_riotstick_swing1.rfa", "park_riotstick_taser.rfa", "park_run_flail.rfa", "park_sg_crouch_walk.rfa",
        "park_shotgun_attack_stand.rfa", "park_shotgun_crouch.rfa", "park_shotgun_crouchfireauto.rfa", "park_shotgun_crouchfirepump.rfa",
        "park_shotgun_reload.rfa", "park_shotgun_run.rfa", "park_shotgun_stand.rfa", "park_shotgun_stand_fireauto.rfa",
        "park_shotgun_stand_firepump.rfa", "park_shotgun_walk.rfa", "park_sniper_attack_crouch.rfa", "park_sniper_attack_stand.rfa",
        "park_sniper_crouch_fire.rfa", "park_sniper_reload.rfa", "park_sniper_run.rfa", "park_sniper_stand.rfa",
        "park_sniper_stand_fire.rfa", "park_sniper_walk.rfa", "ult2_attack_crouch01.rfa", "ult2_attack_run.rfa",
        "ult2_attack_stand.rfa", "ult2_attack_walk.rfa", "ult2_corpse.rfa", "ult2_corpse2.rfa",
        "ult2_corpse3.rfa", "ult2_corpse_drop.rfa", "ult2_cower.rfa", "ult2_crouch_death.rfa",
        "ult2_death_blast_forwards.rfa", "ult2_death_carry.rfa", "ult2_death_chest_backward.rfa", "ult2_death_chest_forward.rfa",
        "ult2_death_generic.rfa", "ult2_death_head_backwards.rfa", "ult2_death_head_forwards.rfa", "ult2_death_leg_left.rfa",
        "ult2_death_leg_right.rfa", "ult2_draw.rfa", "ult2_firing_crouch.rfa", "ult2_firing_stand.rfa",
        "ult2_flee_run.rfa", "ult2_flinch_astand.rfa", "ult2_flinch_chestb.rfa", "ult2_flinch_chestf.rfa",
        "ult2_flinch_legl.rfa", "ult2_flinch_legr.rfa", "ult2_flinch_stand.rfa", "ult2_hit_alarm.rfa",
        "ult2_idle_look.rfa", "ult2_idle_stretch.rfa", "ult2_jump.rfa", "ult2_on_turret.rfa",
        "ult2_pistol_lean_left.rfa", "ult2_pistol_lean_right.rfa", "ult2_reload.rfa", "ult2_run.rfa",
        "ult2_run_flee_ar.rfa", "ult2_sidestep_left.rfa", "ult2_sidestep_right.rfa", "ult2_stand.rfa",
        "ult2_talk.rfa", "ult2_talk_short.rfa", "ult2_walk.rfa", "ult2_warm_hands.rfa",
    ],
    "ult_scientist.v3c": [
        "tech01_blast_forwards.rfa", "tech01_corpse_carry.rfa", "tech01_cower_loop.rfa", "tech01_crouch.rfa",
        "tech01_death_corpse_drop.rfa", "tech01_death_crouch.rfa", "tech01_death_generic.rfa", "tech01_death_head_back.rfa",
        "tech01_death_head_fore.rfa", "tech01_death_leg_l.rfa", "tech01_death_leg_r.rfa", "tech01_death_spin_fall_l.rfa",
        "tech01_death_torso_forward.rfa", "tech01_flinch.rfa", "tech01_flinch_back.rfa", "tech01_flinch_leg_l.rfa",
        "tech01_flinch_leg_r.rfa", "tech01_freefall.rfa", "tech01_hit_alarm.rfa", "tech01_idle_01.rfa",
        "tech01_run.rfa", "tech01_run_flail.rfa", "tech01_run_flee.rfa", "tech01_stand.rfa",
        "tech01_walk.rfa", "usci_talk.rfa", "usci_talk_short.rfa",
    ],
    "ultorcommand.v3c": [
        "ult3_attack_run.rfa", "ult3_attack_stand.rfa", "ult3_attack_stand_snipe.rfa", "ult3_attack_walk.rfa",
        "ult3_corpse.rfa", "ult3_corpse2.rfa", "ult3_corpse3.rfa", "ult3_corpse_drop.rfa",
        "ult3_cower.rfa", "ult3_crouch.rfa", "ult3_death_blast_backwards.rfa", "ult3_death_blast_forwards.rfa",
        "ult3_death_carry.rfa", "ult3_death_chest_backwards.rfa", "ult3_death_chest_forwards.rfa", "ult3_death_crouch.rfa",
        "ult3_death_generic.rfa", "ult3_death_head_backward.rfa", "ult3_death_head_forward.rfa", "ult3_death_leg_left.rfa",
        "ult3_fire_stand_snipe.rfa", "ult3_firing_stand.rfa", "ult3_flinch_back.rfa", "ult3_flinch_chest.rfa",
        "ult3_flinch_leg_left.rfa", "ult3_flinch_leg_right.rfa", "ult3_hit_alarm.rfa", "ult3_idle_handstretch.rfa",
        "ult3_idle_legscratch.rfa", "ult3_idle_radarlook.rfa", "ult3_jump.rfa", "ult3_reload.rfa",
        "ult3_reload_snipe.rfa", "ult3_run.rfa", "ult3_run_flail.rfa", "ult3_run_flee_ar.rfa",
        "ult3_sidestep_left.rfa", "ult3_sidestep_right.rfa", "ult3_stand.rfa", "ult3_talk.rfa",
        "ult3_talk_short.rfa", "ult3_walk.rfa",
    ],
    "weapon_grenade.v3c": [
        "fp_gren_draw.rfa", "fp_gren_holster.rfa", "fp_gren_idle.rfa", "fp_gren_idlecheck.rfa",
        "fp_gren_jump.rfa", "fp_gren_run.rfa", "fp_gren_spin.rfa", "fp_gren_throw.rfa",
        "fp_gren_twistthrow.rfa",
    ],
}


# ═══ MULTIPLAYER ANIMATION DATABASE ═══
# Generated from pc_multi.tbl + entity.tbl
# Maps V3C filenames to their MP animation sets
_RF_MP_ANIM_DB = {
    "enviro_parker.v3c": [  # MP: enviro_parker / miner1, 150 anims
        "engd_arifle_attack_crouch.rfa", "engd_arifle_attack_run.rfa", "engd_arifle_attack_stand.rfa", "engd_arifle_attack_walk.rfa",
        "engd_arifle_reload.rfa", "engd_arifle_stand.rfa", "engd_arifle_stand_firing.rfa", "engd_arifle_stand_firing_2.rfa",
        "engd_rl_attack_crouch.rfa", "engd_rl_attack_stand.rfa", "engd_rl_crouch_firing.rfa", "engd_rl_run.rfa",
        "engd_rl_stand.rfa", "engd_rl_stand_firing.rfa", "engd_rl_walk.rfa", "engd_SAR_attack_crouch.rfa",
        "engd_SAR_crouch_fire.rfa", "engd_SAR_stand_firing.rfa", "esgd_attack_crouch.rfa", "esgd_attack_run.rfa",
        "esgd_attack_stand.rfa", "esgd_attack_walk.rfa", "esgd_firing_stand.rfa", "esgd_mp_reload.rfa",
        "esgd_stand.rfa", "miner_corpse_carry.rfa", "miner_dead.rfa", "miner_talk.rfa",
        "miner_talk_short.rfa", "park_Death_crouch.rfa", "park_Death_head_backwards.rfa", "park_ft_alt_fire_stand.rfa",
        "park_ft_attack_crouch.rfa", "park_ft_attack_stand.rfa", "park_ft_crouch_fire.rfa", "park_ft_reload.rfa",
        "park_ft_run.rfa", "park_ft_stand_fire.rfa", "park_ft_walk.rfa", "park_grenade_throw.rfa",
        "park_grenade_throw_alt.rfa", "park_HG_crouch_walk.rfa", "park_hmac_attack_crouch.rfa", "park_hmac_attack_stand.rfa",
        "park_hmac_crouch_fire.rfa", "park_hmac_crouch_walk.rfa", "park_hmac_idle.rfa", "park_hmac_reload.rfa",
        "park_hmac_run.rfa", "park_hmac_stand.rfa", "park_hmac_stand_fire.rfa", "park_hmac_walk.rfa",
        "park_jeep_driver.rfa", "park_jeep_gunner.rfa", "park_MP_crouch_walk.rfa", "park_remotecharge_throw.rfa",
        "park_riotstick_crouch.rfa", "park_riotstick_crouch_swing.rfa", "park_riotstick_crouch_taser.rfa", "park_riotstick_reload.rfa",
        "park_riotstick_stand.rfa", "park_riotstick_swing1.rfa", "park_riotstick_taser.rfa", "park_rrif_attack_crouch.rfa",
        "park_rrif_attack_stand.rfa", "park_rrif_crouch_fire.rfa", "park_rrif_idle.rfa", "park_rrif_run.rfa",
        "park_rrif_stand.rfa", "park_rrif_stand_fire.rfa", "park_rrif_walk.rfa", "park_Rshield_crouch_walk.rfa",
        "park_Rstick_crouch_walk.rfa", "park_run.rfa", "park_run_flail.rfa", "park_run_flee_HMAC.rfa",
        "park_SC_crouch_walk.rfa", "park_SG_crouch_walk.rfa", "park_shotgun_attack_stand.rfa", "park_shotgun_crouch.rfa",
        "park_shotgun_crouchfireauto.rfa", "park_shotgun_crouchfirepump.rfa", "park_shotgun_reload.rfa", "park_shotgun_run.rfa",
        "park_shotgun_stand.rfa", "park_shotgun_stand_fireauto.rfa", "park_shotgun_stand_firepump.rfa", "park_shotgun_walk.rfa",
        "park_smw_crouch.rfa", "park_smw_crouch_fire.rfa", "park_smw_flinch_back.rfa", "park_smw_flinch_front.rfa",
        "park_smw_idle.rfa", "park_smw_run.rfa", "park_smw_stand.rfa", "park_smw_stand_fire.rfa",
        "park_smw_walk.rfa", "park_sniper_attack_crouch.rfa", "park_sniper_attack_stand.rfa", "park_sniper_crouch_fire.rfa",
        "park_sniper_reload.rfa", "park_sniper_run.rfa", "park_sniper_stand.rfa", "park_sniper_stand_fire.rfa",
        "park_sniper_walk.rfa", "park_swim_stand.rfa", "park_swim_walk.rfa", "rtgd_riotshield_attack.rfa",
        "rtgd_riotshield_attackstand.rfa", "rtgd_riotshield_crouch.rfa", "rtgd_riotshield_flinch_back.rfa", "rtgd_riotshield_flinchfront.rfa",
        "rtgd_riotshield_run.rfa", "rtgd_riotshield_stand.rfa", "rtgd_riotshield_walk.rfa", "rtgd_riotshieldattackcrouch.rfa",
        "ult2_attack_crouch01.rfa", "ult2_attack_run.rfa", "ult2_attack_stand.rfa", "ult2_attack_walk.rfa",
        "ult2_corpse_drop.rfa", "ult2_corpsecarry_stand.rfa", "ult2_corpsecarry_walk.rfa", "ult2_cower.rfa",
        "ult2_crouch.rfa", "ult2_Death_blast_forwards.rfa", "ult2_Death_chest_backward.rfa", "ult2_Death_chest_forward.rfa",
        "ult2_Death_Generic.rfa", "ult2_Death_head_forwards.rfa", "ult2_Death_leg_Left.rfa", "ult2_Death_leg_Right.rfa",
        "ult2_draw.rfa", "ult2_firing_crouch.rfa", "ult2_firing_stand.rfa", "Ult2_flee_run.rfa",
        "ult2_flinch_astand.rfa", "Ult2_Flinch_ChestB.rfa", "Ult2_Flinch_ChestF.rfa", "Ult2_Flinch_LegL.rfa",
        "Ult2_Flinch_LegR.rfa", "ult2_flinch_stand.rfa", "ult2_idle_HitHead.rfa", "ult2_jump.rfa",
        "ult2_reload.rfa", "ult2_run.rfa", "Ult2_run_flee_AR.rfa", "ult2_silencer.rfa",
        "ult2_stand.rfa", "ult2_walk.rfa",
    ],
    "parker_sci.v3c": [  # MP: scientist_parker / miner1, 156 anims
        "engd_arifle_attack_crouch.rfa", "engd_arifle_attack_run.rfa", "engd_arifle_attack_stand.rfa", "engd_arifle_attack_walk.rfa",
        "engd_arifle_reload.rfa", "engd_arifle_stand.rfa", "engd_arifle_stand_firing.rfa", "engd_arifle_stand_firing_2.rfa",
        "engd_rl_attack_crouch.rfa", "engd_rl_attack_stand.rfa", "engd_rl_crouch_firing.rfa", "engd_rl_run.rfa",
        "engd_rl_stand.rfa", "engd_rl_stand_firing.rfa", "engd_rl_walk.rfa", "engd_SAR_attack_crouch.rfa",
        "engd_SAR_crouch_fire.rfa", "engd_SAR_stand_firing.rfa", "esgd_attack_crouch.rfa", "esgd_attack_run.rfa",
        "esgd_attack_stand.rfa", "esgd_attack_walk.rfa", "esgd_firing_stand.rfa", "esgd_mp_reload.rfa",
        "esgd_stand.rfa", "miner_corpse_carry.rfa", "miner_dead.rfa", "miner_talk.rfa",
        "miner_talk_short.rfa", "park_Death_crouch.rfa", "park_Death_head_backwards.rfa", "park_ft_alt_fire_stand.rfa",
        "park_ft_attack_crouch.rfa", "park_ft_attack_stand.rfa", "park_ft_crouch_fire.rfa", "park_ft_reload.rfa",
        "park_ft_run.rfa", "park_ft_stand_fire.rfa", "park_ft_walk.rfa", "park_grenade_throw.rfa",
        "park_grenade_throw_alt.rfa", "park_HG_crouch_walk.rfa", "park_hg_run.rfa", "park_hmac_attack_crouch.rfa",
        "park_hmac_attack_stand.rfa", "park_hmac_crouch_fire.rfa", "park_hmac_crouch_walk.rfa", "park_hmac_idle.rfa",
        "park_hmac_reload.rfa", "park_hmac_run.rfa", "park_hmac_stand.rfa", "park_hmac_stand_fire.rfa",
        "park_hmac_walk.rfa", "park_jeep_driver.rfa", "park_jeep_gunner.rfa", "park_MP_crouch_walk.rfa",
        "park_remotecharge_throw.rfa", "park_riotstick_crouch.rfa", "park_riotstick_crouch_swing.rfa", "park_riotstick_crouch_taser.rfa",
        "park_riotstick_reload.rfa", "park_riotstick_stand.rfa", "park_riotstick_swing1.rfa", "park_riotstick_taser.rfa",
        "park_rrif_attack_crouch.rfa", "park_rrif_attack_stand.rfa", "park_rrif_crouch_fire.rfa", "park_rrif_idle.rfa",
        "park_rrif_run.rfa", "park_rrif_stand.rfa", "park_rrif_stand_fire.rfa", "park_rrif_walk.rfa",
        "park_Rshield_crouch_walk.rfa", "park_Rstick_crouch_walk.rfa", "park_run.rfa", "park_run_flail.rfa",
        "park_run_flee_HMAC.rfa", "park_SC_crouch_walk.rfa", "park_SG_crouch_walk.rfa", "park_shotgun_attack_stand.rfa",
        "park_shotgun_crouch.rfa", "park_shotgun_crouchfireauto.rfa", "park_shotgun_crouchfirepump.rfa", "park_shotgun_reload.rfa",
        "park_shotgun_run.rfa", "park_shotgun_stand.rfa", "park_shotgun_stand_fireauto.rfa", "park_shotgun_stand_firepump.rfa",
        "park_shotgun_walk.rfa", "park_smw_crouch.rfa", "park_smw_crouch_fire.rfa", "park_smw_flinch_back.rfa",
        "park_smw_flinch_front.rfa", "park_smw_idle.rfa", "park_smw_run.rfa", "park_smw_stand.rfa",
        "park_smw_stand_fire.rfa", "park_smw_walk.rfa", "park_sniper_attack_crouch.rfa", "park_sniper_attack_stand.rfa",
        "park_sniper_crouch_fire.rfa", "park_sniper_reload.rfa", "park_sniper_run.rfa", "park_sniper_stand.rfa",
        "park_sniper_stand_fire.rfa", "park_sniper_walk.rfa", "park_swim_stand.rfa", "park_swim_walk.rfa",
        "prk3_talk.rfa", "prk3_talk_short.rfa", "rtgd_riotshield_attack.rfa", "rtgd_riotshield_attackstand.rfa",
        "rtgd_riotshield_crouch.rfa", "rtgd_riotshield_flinch_back.rfa", "rtgd_riotshield_flinchfront.rfa", "rtgd_riotshield_run.rfa",
        "rtgd_riotshield_stand.rfa", "rtgd_riotshield_walk.rfa", "rtgd_riotshieldattackcrouch.rfa", "ult2_attack_crouch01.rfa",
        "ult2_attack_run.rfa", "ult2_attack_stand.rfa", "ult2_attack_walk.rfa", "ult2_corpse_drop.rfa",
        "ult2_corpsecarry_stand.rfa", "ult2_corpsecarry_walk.rfa", "ult2_cower.rfa", "ult2_crouch.rfa",
        "ult2_Crouch_Death.rfa", "ult2_Death_blast_backwards.rfa", "ult2_Death_blast_forwards.rfa", "ult2_Death_chest_backward.rfa",
        "ult2_Death_chest_forward.rfa", "ult2_Death_Generic.rfa", "ult2_Death_head_forwards.rfa", "ult2_Death_leg_Left.rfa",
        "ult2_Death_leg_Right.rfa", "ult2_draw.rfa", "ult2_firing_crouch.rfa", "ult2_firing_stand.rfa",
        "Ult2_flee_run.rfa", "ult2_flinch_astand.rfa", "Ult2_Flinch_ChestB.rfa", "Ult2_Flinch_ChestF.rfa",
        "Ult2_Flinch_LegL.rfa", "Ult2_Flinch_LegR.rfa", "ult2_flinch_stand.rfa", "ult2_idle_HitHead.rfa",
        "ult2_jump.rfa", "ult2_reload.rfa", "ult2_run.rfa", "Ult2_run_flee_AR.rfa",
        "ult2_silencer.rfa", "ult2_silencer_off.rfa", "ult2_stand.rfa", "ult2_walk.rfa",
    ],
    "parker_suit.v3c": [  # MP: exec_parker / miner1, 155 anims
        "engd_arifle_attack_crouch.rfa", "engd_arifle_attack_run.rfa", "engd_arifle_attack_stand.rfa", "engd_arifle_attack_walk.rfa",
        "engd_arifle_reload.rfa", "engd_arifle_stand.rfa", "engd_arifle_stand_firing.rfa", "engd_arifle_stand_firing_2.rfa",
        "engd_rl_attack_crouch.rfa", "engd_rl_attack_stand.rfa", "engd_rl_crouch_firing.rfa", "engd_rl_run.rfa",
        "engd_rl_stand.rfa", "engd_rl_stand_firing.rfa", "engd_rl_walk.rfa", "engd_SAR_attack_crouch.rfa",
        "engd_SAR_crouch_fire.rfa", "engd_SAR_stand_firing.rfa", "esgd_attack_crouch.rfa", "esgd_attack_run.rfa",
        "esgd_attack_stand.rfa", "esgd_attack_walk.rfa", "esgd_firing_stand.rfa", "esgd_mp_reload.rfa",
        "esgd_stand.rfa", "miner_corpse_carry.rfa", "miner_dead.rfa", "miner_talk.rfa",
        "miner_talk_short.rfa", "park_Death_crouch.rfa", "park_Death_head_backwards.rfa", "park_ft_alt_fire_stand.rfa",
        "park_ft_attack_crouch.rfa", "park_ft_attack_stand.rfa", "park_ft_crouch_fire.rfa", "park_ft_reload.rfa",
        "park_ft_run.rfa", "park_ft_stand_fire.rfa", "park_ft_walk.rfa", "park_grenade_throw.rfa",
        "park_grenade_throw_alt.rfa", "park_HG_crouch_walk.rfa", "park_hg_run.rfa", "park_hmac_attack_crouch.rfa",
        "park_hmac_attack_stand.rfa", "park_hmac_crouch_fire.rfa", "park_hmac_crouch_walk.rfa", "park_hmac_idle.rfa",
        "park_hmac_reload.rfa", "park_hmac_run.rfa", "park_hmac_stand.rfa", "park_hmac_stand_fire.rfa",
        "park_hmac_walk.rfa", "park_jeep_driver.rfa", "park_jeep_gunner.rfa", "park_MP_crouch_walk.rfa",
        "park_remotecharge_throw.rfa", "park_riotstick_crouch.rfa", "park_riotstick_crouch_swing.rfa", "park_riotstick_crouch_taser.rfa",
        "park_riotstick_reload.rfa", "park_riotstick_stand.rfa", "park_riotstick_swing1.rfa", "park_riotstick_taser.rfa",
        "park_rrif_attack_crouch.rfa", "park_rrif_attack_stand.rfa", "park_rrif_crouch_fire.rfa", "park_rrif_idle.rfa",
        "park_rrif_run.rfa", "park_rrif_stand.rfa", "park_rrif_stand_fire.rfa", "park_rrif_walk.rfa",
        "park_Rshield_crouch_walk.rfa", "park_Rstick_crouch_walk.rfa", "park_run.rfa", "park_run_flail.rfa",
        "park_run_flee_HMAC.rfa", "park_SC_crouch_walk.rfa", "park_SG_crouch_walk.rfa", "park_shotgun_attack_stand.rfa",
        "park_shotgun_crouch.rfa", "park_shotgun_crouchfireauto.rfa", "park_shotgun_crouchfirepump.rfa", "park_shotgun_reload.rfa",
        "park_shotgun_run.rfa", "park_shotgun_stand.rfa", "park_shotgun_stand_fireauto.rfa", "park_shotgun_stand_firepump.rfa",
        "park_shotgun_walk.rfa", "park_smw_crouch.rfa", "park_smw_crouch_fire.rfa", "park_smw_flinch_back.rfa",
        "park_smw_flinch_front.rfa", "park_smw_idle.rfa", "park_smw_run.rfa", "park_smw_stand.rfa",
        "park_smw_stand_fire.rfa", "park_smw_walk.rfa", "park_sniper_attack_crouch.rfa", "park_sniper_attack_stand.rfa",
        "park_sniper_crouch_fire.rfa", "park_sniper_reload.rfa", "park_sniper_run.rfa", "park_sniper_stand.rfa",
        "park_sniper_stand_fire.rfa", "park_sniper_walk.rfa", "park_swim_stand.rfa", "park_swim_walk.rfa",
        "prk2_talk.rfa", "prk2_talk_short.rfa", "rtgd_riotshield_attack.rfa", "rtgd_riotshield_attackstand.rfa",
        "rtgd_riotshield_crouch.rfa", "rtgd_riotshield_flinch_back.rfa", "rtgd_riotshield_flinchfront.rfa", "rtgd_riotshield_run.rfa",
        "rtgd_riotshield_stand.rfa", "rtgd_riotshield_walk.rfa", "rtgd_riotshieldattackcrouch.rfa", "ult2_attack_crouch01.rfa",
        "ult2_attack_run.rfa", "ult2_attack_stand.rfa", "ult2_attack_walk.rfa", "ult2_corpse_drop.rfa",
        "ult2_corpsecarry_stand.rfa", "ult2_corpsecarry_walk.rfa", "ult2_cower.rfa", "ult2_crouch.rfa",
        "ult2_Crouch_Death.rfa", "ult2_Death_blast_forwards.rfa", "ult2_Death_chest_backward.rfa", "ult2_Death_chest_forward.rfa",
        "ult2_Death_Generic.rfa", "ult2_Death_head_forwards.rfa", "ult2_Death_leg_Left.rfa", "ult2_Death_leg_Right.rfa",
        "ult2_draw.rfa", "ult2_firing_crouch.rfa", "ult2_firing_stand.rfa", "Ult2_flee_run.rfa",
        "ult2_flinch_astand.rfa", "Ult2_Flinch_ChestB.rfa", "Ult2_Flinch_ChestF.rfa", "Ult2_Flinch_LegL.rfa",
        "Ult2_Flinch_LegR.rfa", "ult2_flinch_stand.rfa", "ult2_idle_HitHead.rfa", "ult2_jump.rfa",
        "ult2_reload.rfa", "ult2_run.rfa", "Ult2_run_flee_AR.rfa", "ult2_silencer.rfa",
        "ult2_silencer_off.rfa", "ult2_stand.rfa", "ult2_walk.rfa",
    ],
    "guard2.v3c": [  # MP: guard2 / miner1, 189 anims
        "engd_arifle_attack_crouch.rfa", "engd_arifle_attack_run.rfa", "engd_arifle_attack_stand.rfa", "engd_arifle_attack_walk.rfa",
        "engd_arifle_reload.rfa", "engd_arifle_stand.rfa", "engd_arifle_stand_firing.rfa", "engd_arifle_stand_firing_2.rfa",
        "engd_rl_attack_crouch.rfa", "engd_rl_attack_stand.rfa", "engd_rl_crouch_firing.rfa", "engd_rl_run.rfa",
        "engd_rl_stand.rfa", "engd_rl_stand_firing.rfa", "engd_rl_walk.rfa", "engd_SAR_attack_crouch.rfa",
        "engd_SAR_crouch_fire.rfa", "engd_SAR_stand_firing.rfa", "esgd_attack_crouch.rfa", "esgd_attack_run.rfa",
        "esgd_attack_stand.rfa", "esgd_attack_walk.rfa", "esgd_firing_stand.rfa", "esgd_mp_reload.rfa",
        "esgd_stand.rfa", "miner_corpse_carry.rfa", "miner_dead.rfa", "miner_talk.rfa",
        "miner_talk_short.rfa", "park_Death_crouch.rfa", "park_Death_head_backwards.rfa", "park_ft_alt_fire_stand.rfa",
        "park_ft_attack_crouch.rfa", "park_ft_attack_stand.rfa", "park_ft_crouch_fire.rfa", "park_ft_reload.rfa",
        "park_ft_run.rfa", "park_ft_stand_fire.rfa", "park_ft_walk.rfa", "park_grenade_throw.rfa",
        "park_grenade_throw_alt.rfa", "park_HG_crouch_walk.rfa", "park_hmac_attack_crouch.rfa", "park_hmac_attack_stand.rfa",
        "park_hmac_crouch_fire.rfa", "park_hmac_crouch_walk.rfa", "park_hmac_idle.rfa", "park_hmac_reload.rfa",
        "park_hmac_run.rfa", "park_hmac_stand.rfa", "park_hmac_stand_fire.rfa", "park_hmac_walk.rfa",
        "park_jeep_driver.rfa", "park_jeep_gunner.rfa", "park_MP_crouch_walk.rfa", "park_remotecharge_throw.rfa",
        "park_riotstick_crouch.rfa", "park_riotstick_crouch_swing.rfa", "park_riotstick_crouch_taser.rfa", "park_riotstick_reload.rfa",
        "park_riotstick_stand.rfa", "park_riotstick_swing1.rfa", "park_riotstick_taser.rfa", "park_rrif_attack_crouch.rfa",
        "park_rrif_attack_stand.rfa", "park_rrif_crouch_fire.rfa", "park_rrif_idle.rfa", "park_rrif_run.rfa",
        "park_rrif_stand.rfa", "park_rrif_stand_fire.rfa", "park_rrif_walk.rfa", "park_Rshield_crouch_walk.rfa",
        "park_Rstick_crouch_walk.rfa", "park_run.rfa", "park_run_flail.rfa", "park_run_flee_HMAC.rfa",
        "park_SC_crouch_walk.rfa", "park_SG_crouch_walk.rfa", "park_shotgun_attack_stand.rfa", "park_shotgun_crouch.rfa",
        "park_shotgun_crouchfireauto.rfa", "park_shotgun_crouchfirepump.rfa", "park_shotgun_reload.rfa", "park_shotgun_run.rfa",
        "park_shotgun_stand.rfa", "park_shotgun_stand_fireauto.rfa", "park_shotgun_stand_firepump.rfa", "park_shotgun_walk.rfa",
        "park_smw_crouch.rfa", "park_smw_crouch_fire.rfa", "park_smw_flinch_back.rfa", "park_smw_flinch_front.rfa",
        "park_smw_idle.rfa", "park_smw_run.rfa", "park_smw_stand.rfa", "park_smw_stand_fire.rfa",
        "park_smw_walk.rfa", "park_sniper_attack_crouch.rfa", "park_sniper_attack_stand.rfa", "park_sniper_crouch_fire.rfa",
        "park_sniper_reload.rfa", "park_sniper_run.rfa", "park_sniper_stand.rfa", "park_sniper_stand_fire.rfa",
        "park_sniper_walk.rfa", "park_swim_stand.rfa", "park_swim_walk.rfa", "rtgd_riotshield_attack.rfa",
        "rtgd_riotshield_attackstand.rfa", "rtgd_riotshield_crouch.rfa", "rtgd_riotshield_flinch_back.rfa", "rtgd_riotshield_flinchfront.rfa",
        "rtgd_riotshield_run.rfa", "rtgd_riotshield_stand.rfa", "rtgd_riotshield_walk.rfa", "rtgd_riotshieldattackcrouch.rfa",
        "ult2_attack_crouch01.rfa", "ult2_attack_run.rfa", "ult2_attack_stand.rfa", "ult2_attack_walk.rfa",
        "ult2_corpse_drop.rfa", "ult2_corpsecarry_stand.rfa", "ult2_corpsecarry_walk.rfa", "ult2_cower.rfa",
        "ult2_crouch.rfa", "ult2_Death_blast_forwards.rfa", "ult2_Death_chest_backward.rfa", "ult2_Death_chest_forward.rfa",
        "ult2_Death_Generic.rfa", "ult2_Death_head_forwards.rfa", "ult2_Death_leg_Left.rfa", "ult2_Death_leg_Right.rfa",
        "ult2_draw.rfa", "ult2_firing_crouch.rfa", "ult2_firing_stand.rfa", "Ult2_flee_run.rfa",
        "ult2_flinch_astand.rfa", "Ult2_Flinch_ChestB.rfa", "Ult2_Flinch_ChestF.rfa", "Ult2_Flinch_LegL.rfa",
        "Ult2_Flinch_LegR.rfa", "ult2_flinch_stand.rfa", "ult2_idle_HitHead.rfa", "ult2_jump.rfa",
        "ult2_reload.rfa", "ult2_run.rfa", "Ult2_run_flee_AR.rfa", "ult2_silencer.rfa",
        "ult2_stand.rfa", "ult2_walk.rfa", "ult3_attack_run.rfa", "ult3_attack_stand.rfa",
        "ult3_attack_walk.rfa", "ult3_corpse.rfa", "ult3_corpse2.rfa", "ult3_corpse3.rfa",
        "ult3_corpse_drop.rfa", "ult3_cower.rfa", "ult3_crouch.rfa", "ult3_death_blast_backwards.rfa",
        "ult3_death_blast_forwards.rfa", "Ult3_Death_Carry.rfa", "ult3_death_chest_backwards.rfa", "ult3_death_chest_forwards.rfa",
        "ult3_death_crouch.rfa", "ult3_death_generic.rfa", "ult3_death_head_backward.rfa", "ult3_death_head_forward.rfa",
        "ult3_death_leg_left.rfa", "ult3_firing_stand.rfa", "ult3_flinch_back.rfa", "ult3_flinch_chest.rfa",
        "ult3_flinch_leg_left.rfa", "ult3_flinch_leg_right.rfa", "ult3_hit_alarm.rfa", "ult3_idle_handstretch.rfa",
        "ult3_idle_legscratch.rfa", "ult3_idle_radarlook.rfa", "ult3_jump.rfa", "ult3_reload.rfa",
        "ult3_run.rfa", "ult3_run_flail.rfa", "Ult3_run_flee_AR.rfa", "Ult3_sidestep_left.rfa",
        "Ult3_sidestep_right.rfa", "ult3_stand.rfa", "ult3_talk.rfa", "ult3_talk_short.rfa",
        "ult3_walk.rfa",
    ],
    "multi_guard2.v3c": [  # MP: guard2 / miner1, 189 anims
        "engd_arifle_attack_crouch.rfa", "engd_arifle_attack_run.rfa", "engd_arifle_attack_stand.rfa", "engd_arifle_attack_walk.rfa",
        "engd_arifle_reload.rfa", "engd_arifle_stand.rfa", "engd_arifle_stand_firing.rfa", "engd_arifle_stand_firing_2.rfa",
        "engd_rl_attack_crouch.rfa", "engd_rl_attack_stand.rfa", "engd_rl_crouch_firing.rfa", "engd_rl_run.rfa",
        "engd_rl_stand.rfa", "engd_rl_stand_firing.rfa", "engd_rl_walk.rfa", "engd_SAR_attack_crouch.rfa",
        "engd_SAR_crouch_fire.rfa", "engd_SAR_stand_firing.rfa", "esgd_attack_crouch.rfa", "esgd_attack_run.rfa",
        "esgd_attack_stand.rfa", "esgd_attack_walk.rfa", "esgd_firing_stand.rfa", "esgd_mp_reload.rfa",
        "esgd_stand.rfa", "miner_corpse_carry.rfa", "miner_dead.rfa", "miner_talk.rfa",
        "miner_talk_short.rfa", "park_Death_crouch.rfa", "park_Death_head_backwards.rfa", "park_ft_alt_fire_stand.rfa",
        "park_ft_attack_crouch.rfa", "park_ft_attack_stand.rfa", "park_ft_crouch_fire.rfa", "park_ft_reload.rfa",
        "park_ft_run.rfa", "park_ft_stand_fire.rfa", "park_ft_walk.rfa", "park_grenade_throw.rfa",
        "park_grenade_throw_alt.rfa", "park_HG_crouch_walk.rfa", "park_hmac_attack_crouch.rfa", "park_hmac_attack_stand.rfa",
        "park_hmac_crouch_fire.rfa", "park_hmac_crouch_walk.rfa", "park_hmac_idle.rfa", "park_hmac_reload.rfa",
        "park_hmac_run.rfa", "park_hmac_stand.rfa", "park_hmac_stand_fire.rfa", "park_hmac_walk.rfa",
        "park_jeep_driver.rfa", "park_jeep_gunner.rfa", "park_MP_crouch_walk.rfa", "park_remotecharge_throw.rfa",
        "park_riotstick_crouch.rfa", "park_riotstick_crouch_swing.rfa", "park_riotstick_crouch_taser.rfa", "park_riotstick_reload.rfa",
        "park_riotstick_stand.rfa", "park_riotstick_swing1.rfa", "park_riotstick_taser.rfa", "park_rrif_attack_crouch.rfa",
        "park_rrif_attack_stand.rfa", "park_rrif_crouch_fire.rfa", "park_rrif_idle.rfa", "park_rrif_run.rfa",
        "park_rrif_stand.rfa", "park_rrif_stand_fire.rfa", "park_rrif_walk.rfa", "park_Rshield_crouch_walk.rfa",
        "park_Rstick_crouch_walk.rfa", "park_run.rfa", "park_run_flail.rfa", "park_run_flee_HMAC.rfa",
        "park_SC_crouch_walk.rfa", "park_SG_crouch_walk.rfa", "park_shotgun_attack_stand.rfa", "park_shotgun_crouch.rfa",
        "park_shotgun_crouchfireauto.rfa", "park_shotgun_crouchfirepump.rfa", "park_shotgun_reload.rfa", "park_shotgun_run.rfa",
        "park_shotgun_stand.rfa", "park_shotgun_stand_fireauto.rfa", "park_shotgun_stand_firepump.rfa", "park_shotgun_walk.rfa",
        "park_smw_crouch.rfa", "park_smw_crouch_fire.rfa", "park_smw_flinch_back.rfa", "park_smw_flinch_front.rfa",
        "park_smw_idle.rfa", "park_smw_run.rfa", "park_smw_stand.rfa", "park_smw_stand_fire.rfa",
        "park_smw_walk.rfa", "park_sniper_attack_crouch.rfa", "park_sniper_attack_stand.rfa", "park_sniper_crouch_fire.rfa",
        "park_sniper_reload.rfa", "park_sniper_run.rfa", "park_sniper_stand.rfa", "park_sniper_stand_fire.rfa",
        "park_sniper_walk.rfa", "park_swim_stand.rfa", "park_swim_walk.rfa", "rtgd_riotshield_attack.rfa",
        "rtgd_riotshield_attackstand.rfa", "rtgd_riotshield_crouch.rfa", "rtgd_riotshield_flinch_back.rfa", "rtgd_riotshield_flinchfront.rfa",
        "rtgd_riotshield_run.rfa", "rtgd_riotshield_stand.rfa", "rtgd_riotshield_walk.rfa", "rtgd_riotshieldattackcrouch.rfa",
        "ult2_attack_crouch01.rfa", "ult2_attack_run.rfa", "ult2_attack_stand.rfa", "ult2_attack_walk.rfa",
        "ult2_corpse_drop.rfa", "ult2_corpsecarry_stand.rfa", "ult2_corpsecarry_walk.rfa", "ult2_cower.rfa",
        "ult2_crouch.rfa", "ult2_Death_blast_forwards.rfa", "ult2_Death_chest_backward.rfa", "ult2_Death_chest_forward.rfa",
        "ult2_Death_Generic.rfa", "ult2_Death_head_forwards.rfa", "ult2_Death_leg_Left.rfa", "ult2_Death_leg_Right.rfa",
        "ult2_draw.rfa", "ult2_firing_crouch.rfa", "ult2_firing_stand.rfa", "Ult2_flee_run.rfa",
        "ult2_flinch_astand.rfa", "Ult2_Flinch_ChestB.rfa", "Ult2_Flinch_ChestF.rfa", "Ult2_Flinch_LegL.rfa",
        "Ult2_Flinch_LegR.rfa", "ult2_flinch_stand.rfa", "ult2_idle_HitHead.rfa", "ult2_jump.rfa",
        "ult2_reload.rfa", "ult2_run.rfa", "Ult2_run_flee_AR.rfa", "ult2_silencer.rfa",
        "ult2_stand.rfa", "ult2_walk.rfa", "ult3_attack_run.rfa", "ult3_attack_stand.rfa",
        "ult3_attack_walk.rfa", "ult3_corpse.rfa", "ult3_corpse2.rfa", "ult3_corpse3.rfa",
        "ult3_corpse_drop.rfa", "ult3_cower.rfa", "ult3_crouch.rfa", "ult3_death_blast_backwards.rfa",
        "ult3_death_blast_forwards.rfa", "Ult3_Death_Carry.rfa", "ult3_death_chest_backwards.rfa", "ult3_death_chest_forwards.rfa",
        "ult3_death_crouch.rfa", "ult3_death_generic.rfa", "ult3_death_head_backward.rfa", "ult3_death_head_forward.rfa",
        "ult3_death_leg_left.rfa", "ult3_firing_stand.rfa", "ult3_flinch_back.rfa", "ult3_flinch_chest.rfa",
        "ult3_flinch_leg_left.rfa", "ult3_flinch_leg_right.rfa", "ult3_hit_alarm.rfa", "ult3_idle_handstretch.rfa",
        "ult3_idle_legscratch.rfa", "ult3_idle_radarlook.rfa", "ult3_jump.rfa", "ult3_reload.rfa",
        "ult3_run.rfa", "ult3_run_flail.rfa", "Ult3_run_flee_AR.rfa", "Ult3_sidestep_left.rfa",
        "Ult3_sidestep_right.rfa", "ult3_stand.rfa", "ult3_talk.rfa", "ult3_talk_short.rfa",
        "ult3_walk.rfa",
    ],
    "env_guard.v3c": [  # MP: env_guard / miner1, 168 anims
        "engd_arifle_attack_crouch.rfa", "engd_arifle_attack_run.rfa", "engd_arifle_attack_stand.rfa", "engd_arifle_attack_walk.rfa",
        "engd_arifle_reload.rfa", "engd_arifle_stand.rfa", "engd_arifle_stand_firing.rfa", "engd_arifle_stand_firing_2.rfa",
        "engd_rl_attack_crouch.rfa", "engd_rl_attack_stand.rfa", "engd_rl_crouch_firing.rfa", "engd_rl_run.rfa",
        "engd_rl_stand.rfa", "engd_rl_stand_firing.rfa", "engd_rl_walk.rfa", "engd_SAR_attack_crouch.rfa",
        "engd_SAR_crouch_fire.rfa", "engd_SAR_stand_firing.rfa", "engd_talk.rfa", "engd_talk_short.rfa",
        "esgd_attack_crouch.rfa", "esgd_attack_run.rfa", "esgd_attack_stand.rfa", "esgd_attack_walk.rfa",
        "esgd_firing_stand.rfa", "esgd_mp_reload.rfa", "esgd_stand.rfa", "miner_corpse_carry.rfa",
        "miner_dead.rfa", "miner_talk.rfa", "miner_talk_short.rfa", "park_Death_crouch.rfa",
        "park_Death_head_backwards.rfa", "park_ft_alt_fire_stand.rfa", "park_ft_attack_crouch.rfa", "park_ft_attack_stand.rfa",
        "park_ft_crouch_fire.rfa", "park_ft_reload.rfa", "park_ft_run.rfa", "park_ft_stand_fire.rfa",
        "park_ft_walk.rfa", "park_grenade_throw.rfa", "park_grenade_throw_alt.rfa", "park_HG_crouch_walk.rfa",
        "park_hmac_attack_crouch.rfa", "park_hmac_attack_stand.rfa", "park_hmac_crouch_fire.rfa", "park_hmac_crouch_walk.rfa",
        "park_hmac_idle.rfa", "park_hmac_reload.rfa", "park_hmac_run.rfa", "park_hmac_stand.rfa",
        "park_hmac_stand_fire.rfa", "park_hmac_walk.rfa", "park_jeep_driver.rfa", "park_jeep_gunner.rfa",
        "park_MP_crouch_walk.rfa", "park_remotecharge_throw.rfa", "park_riotstick_crouch.rfa", "park_riotstick_crouch_swing.rfa",
        "park_riotstick_crouch_taser.rfa", "park_riotstick_reload.rfa", "park_riotstick_stand.rfa", "park_riotstick_swing1.rfa",
        "park_riotstick_taser.rfa", "park_rrif_attack_crouch.rfa", "park_rrif_attack_stand.rfa", "park_rrif_crouch_fire.rfa",
        "park_rrif_idle.rfa", "park_rrif_run.rfa", "park_rrif_stand.rfa", "park_rrif_stand_fire.rfa",
        "park_rrif_walk.rfa", "park_Rshield_crouch_walk.rfa", "park_Rstick_crouch_walk.rfa", "park_run.rfa",
        "park_run_flail.rfa", "park_run_flee_HMAC.rfa", "park_SC_crouch_walk.rfa", "park_SG_crouch_walk.rfa",
        "park_shotgun_attack_stand.rfa", "park_shotgun_crouch.rfa", "park_shotgun_crouchfireauto.rfa", "park_shotgun_crouchfirepump.rfa",
        "park_shotgun_reload.rfa", "park_shotgun_run.rfa", "park_shotgun_stand.rfa", "park_shotgun_stand_fireauto.rfa",
        "park_shotgun_stand_firepump.rfa", "park_shotgun_walk.rfa", "park_smw_crouch.rfa", "park_smw_crouch_fire.rfa",
        "park_smw_flinch_back.rfa", "park_smw_flinch_front.rfa", "park_smw_idle.rfa", "park_smw_run.rfa",
        "park_smw_stand.rfa", "park_smw_stand_fire.rfa", "park_smw_walk.rfa", "park_sniper_attack_crouch.rfa",
        "park_sniper_attack_stand.rfa", "park_sniper_crouch_fire.rfa", "park_sniper_reload.rfa", "park_sniper_run.rfa",
        "park_sniper_stand.rfa", "park_sniper_stand_fire.rfa", "park_sniper_walk.rfa", "park_swim_stand.rfa",
        "park_swim_walk.rfa", "rtgd_riotshield_attack.rfa", "rtgd_riotshield_attackstand.rfa", "rtgd_riotshield_crouch.rfa",
        "rtgd_riotshield_flinch_back.rfa", "rtgd_riotshield_flinchfront.rfa", "rtgd_riotshield_run.rfa", "rtgd_riotshield_stand.rfa",
        "rtgd_riotshield_walk.rfa", "rtgd_riotshieldattackcrouch.rfa", "ult2_attack_crouch01.rfa", "ult2_attack_run.rfa",
        "ult2_attack_stand.rfa", "ult2_attack_walk.rfa", "ult2_corpse.rfa", "ult2_corpse2.rfa",
        "ult2_corpse3.rfa", "ult2_corpse_drop.rfa", "ult2_corpsecarry_stand.rfa", "ult2_corpsecarry_walk.rfa",
        "ult2_cower.rfa", "ult2_crouch.rfa", "ult2_Crouch_Death.rfa", "ult2_Death_blast_forwards.rfa",
        "Ult2_Death_Carry.rfa", "ult2_Death_chest_backward.rfa", "ult2_Death_chest_forward.rfa", "ult2_Death_Generic.rfa",
        "ult2_Death_head_backwards.rfa", "ult2_Death_head_forwards.rfa", "ult2_Death_leg_Left.rfa", "ult2_Death_leg_Right.rfa",
        "ult2_draw.rfa", "ult2_firing_crouch.rfa", "ult2_firing_stand.rfa", "Ult2_flee_run.rfa",
        "ult2_flinch_astand.rfa", "Ult2_Flinch_ChestB.rfa", "ult2_Flinch_ChestB.rfa", "ult2_Flinch_ChestF.rfa",
        "Ult2_Flinch_ChestF.rfa", "Ult2_Flinch_LegL.rfa", "ult2_Flinch_LegL.rfa", "ult2_Flinch_LegR.rfa",
        "Ult2_Flinch_LegR.rfa", "ult2_flinch_stand.rfa", "ult2_hit_alarm.rfa", "ult2_idle_HitHead.rfa",
        "ult2_idle_look.rfa", "ult2_idle_stretch.rfa", "ult2_jump.rfa", "ult2_on_turret.rfa",
        "ult2_reload.rfa", "ult2_run.rfa", "Ult2_run_flee_AR.rfa", "ult2_sidestep_left.rfa",
        "ult2_sidestep_right.rfa", "ult2_silencer.rfa", "ult2_stand.rfa", "ult2_walk.rfa",
    ],
    "elite.v3c": [  # MP: elite / miner1, 170 anims
        "engd_arifle_attack_crouch.rfa", "engd_arifle_attack_run.rfa", "engd_arifle_attack_stand.rfa", "engd_arifle_attack_walk.rfa",
        "engd_arifle_reload.rfa", "engd_arifle_stand.rfa", "engd_arifle_stand_firing.rfa", "engd_arifle_stand_firing_2.rfa",
        "engd_rl_attack_crouch.rfa", "engd_rl_attack_stand.rfa", "engd_rl_crouch_firing.rfa", "engd_rl_run.rfa",
        "engd_rl_stand.rfa", "engd_rl_stand_firing.rfa", "engd_rl_walk.rfa", "engd_SAR_attack_crouch.rfa",
        "engd_SAR_crouch_fire.rfa", "engd_SAR_stand_firing.rfa", "esgd_attack_crouch.rfa", "esgd_attack_roll_left.rfa",
        "esgd_attack_roll_right.rfa", "esgd_attack_run.rfa", "esgd_attack_stand.rfa", "esgd_attack_walk.rfa",
        "esgd_firing_stand.rfa", "esgd_mp_reload.rfa", "esgd_stand.rfa", "esgd_talk.rfa",
        "esgd_talk_short.rfa", "miner_corpse_carry.rfa", "miner_dead.rfa", "miner_talk.rfa",
        "miner_talk_short.rfa", "park_Death_crouch.rfa", "park_Death_head_backwards.rfa", "park_ft_alt_fire_stand.rfa",
        "park_ft_attack_crouch.rfa", "park_ft_attack_stand.rfa", "park_ft_crouch_fire.rfa", "park_ft_reload.rfa",
        "park_ft_run.rfa", "park_ft_stand_fire.rfa", "park_ft_walk.rfa", "park_grenade_throw.rfa",
        "park_grenade_throw_alt.rfa", "park_HG_crouch_walk.rfa", "park_hmac_attack_crouch.rfa", "park_hmac_attack_stand.rfa",
        "park_hmac_crouch_fire.rfa", "park_hmac_crouch_walk.rfa", "park_hmac_idle.rfa", "park_hmac_reload.rfa",
        "park_hmac_run.rfa", "park_hmac_stand.rfa", "park_hmac_stand_fire.rfa", "park_hmac_walk.rfa",
        "park_jeep_driver.rfa", "park_jeep_gunner.rfa", "park_MP_crouch_walk.rfa", "park_remotecharge_throw.rfa",
        "park_riotstick_crouch.rfa", "park_riotstick_crouch_swing.rfa", "park_riotstick_crouch_taser.rfa", "park_riotstick_reload.rfa",
        "park_riotstick_stand.rfa", "park_riotstick_swing1.rfa", "park_riotstick_taser.rfa", "park_rrif_attack_crouch.rfa",
        "park_rrif_attack_stand.rfa", "park_rrif_crouch_fire.rfa", "park_rrif_idle.rfa", "park_rrif_run.rfa",
        "park_rrif_stand.rfa", "park_rrif_stand_fire.rfa", "park_rrif_walk.rfa", "park_Rshield_crouch_walk.rfa",
        "park_Rstick_crouch_walk.rfa", "park_run.rfa", "park_run_flail.rfa", "park_run_flee_HMAC.rfa",
        "park_SC_crouch_walk.rfa", "park_SG_crouch_walk.rfa", "park_shotgun_attack_stand.rfa", "park_shotgun_crouch.rfa",
        "park_shotgun_crouchfireauto.rfa", "park_shotgun_crouchfirepump.rfa", "park_shotgun_reload.rfa", "park_shotgun_run.rfa",
        "park_shotgun_stand.rfa", "park_shotgun_stand_fireauto.rfa", "park_shotgun_stand_firepump.rfa", "park_shotgun_walk.rfa",
        "park_smw_crouch.rfa", "park_smw_crouch_fire.rfa", "park_smw_flinch_back.rfa", "park_smw_flinch_front.rfa",
        "park_smw_idle.rfa", "park_smw_run.rfa", "park_smw_stand.rfa", "park_smw_stand_fire.rfa",
        "park_smw_walk.rfa", "park_sniper_attack_crouch.rfa", "park_sniper_attack_stand.rfa", "park_sniper_crouch_fire.rfa",
        "park_sniper_reload.rfa", "park_sniper_run.rfa", "park_sniper_stand.rfa", "park_sniper_stand_fire.rfa",
        "park_sniper_walk.rfa", "park_swim_stand.rfa", "park_swim_walk.rfa", "rtgd_riotshield_attack.rfa",
        "rtgd_riotshield_attackstand.rfa", "rtgd_riotshield_crouch.rfa", "rtgd_riotshield_flinch_back.rfa", "rtgd_riotshield_flinchfront.rfa",
        "rtgd_riotshield_run.rfa", "rtgd_riotshield_stand.rfa", "rtgd_riotshield_walk.rfa", "rtgd_riotshieldattackcrouch.rfa",
        "ult2_attack_crouch01.rfa", "ult2_attack_run.rfa", "ult2_attack_stand.rfa", "ult2_attack_walk.rfa",
        "ult2_corpse.rfa", "ult2_corpse2.rfa", "ult2_corpse3.rfa", "ult2_corpse_drop.rfa",
        "ult2_corpsecarry_stand.rfa", "ult2_corpsecarry_walk.rfa", "ult2_cower.rfa", "ult2_crouch.rfa",
        "ult2_Crouch_Death.rfa", "ult2_Death_blast_forwards.rfa", "Ult2_Death_Carry.rfa", "ult2_Death_chest_backward.rfa",
        "ult2_Death_chest_forward.rfa", "ult2_Death_Generic.rfa", "ult2_Death_head_backwards.rfa", "ult2_Death_head_forwards.rfa",
        "ult2_Death_leg_Left.rfa", "ult2_Death_leg_Right.rfa", "ult2_draw.rfa", "ult2_firing_crouch.rfa",
        "ult2_firing_stand.rfa", "Ult2_flee_run.rfa", "ult2_flinch_astand.rfa", "Ult2_Flinch_ChestB.rfa",
        "ult2_Flinch_ChestB.rfa", "ult2_Flinch_ChestF.rfa", "Ult2_Flinch_ChestF.rfa", "Ult2_Flinch_LegL.rfa",
        "ult2_Flinch_LegL.rfa", "ult2_Flinch_LegR.rfa", "Ult2_Flinch_LegR.rfa", "ult2_flinch_stand.rfa",
        "ult2_hit_alarm.rfa", "ult2_idle_HitHead.rfa", "ult2_idle_look.rfa", "ult2_idle_stretch.rfa",
        "ult2_jump.rfa", "ult2_on_turret.rfa", "ult2_reload.rfa", "ult2_run.rfa",
        "Ult2_run_flee_AR.rfa", "ult2_sidestep_left.rfa", "ult2_sidestep_right.rfa", "ult2_silencer.rfa",
        "ult2_stand.rfa", "ult2_walk.rfa",
    ],
    "ult2_guard.v3c": [  # MP: elite / miner1, 170 anims
        "engd_arifle_attack_crouch.rfa", "engd_arifle_attack_run.rfa", "engd_arifle_attack_stand.rfa", "engd_arifle_attack_walk.rfa",
        "engd_arifle_reload.rfa", "engd_arifle_stand.rfa", "engd_arifle_stand_firing.rfa", "engd_arifle_stand_firing_2.rfa",
        "engd_rl_attack_crouch.rfa", "engd_rl_attack_stand.rfa", "engd_rl_crouch_firing.rfa", "engd_rl_run.rfa",
        "engd_rl_stand.rfa", "engd_rl_stand_firing.rfa", "engd_rl_walk.rfa", "engd_SAR_attack_crouch.rfa",
        "engd_SAR_crouch_fire.rfa", "engd_SAR_stand_firing.rfa", "esgd_attack_crouch.rfa", "esgd_attack_roll_left.rfa",
        "esgd_attack_roll_right.rfa", "esgd_attack_run.rfa", "esgd_attack_stand.rfa", "esgd_attack_walk.rfa",
        "esgd_firing_stand.rfa", "esgd_mp_reload.rfa", "esgd_stand.rfa", "esgd_talk.rfa",
        "esgd_talk_short.rfa", "miner_corpse_carry.rfa", "miner_dead.rfa", "miner_talk.rfa",
        "miner_talk_short.rfa", "park_Death_crouch.rfa", "park_Death_head_backwards.rfa", "park_ft_alt_fire_stand.rfa",
        "park_ft_attack_crouch.rfa", "park_ft_attack_stand.rfa", "park_ft_crouch_fire.rfa", "park_ft_reload.rfa",
        "park_ft_run.rfa", "park_ft_stand_fire.rfa", "park_ft_walk.rfa", "park_grenade_throw.rfa",
        "park_grenade_throw_alt.rfa", "park_HG_crouch_walk.rfa", "park_hmac_attack_crouch.rfa", "park_hmac_attack_stand.rfa",
        "park_hmac_crouch_fire.rfa", "park_hmac_crouch_walk.rfa", "park_hmac_idle.rfa", "park_hmac_reload.rfa",
        "park_hmac_run.rfa", "park_hmac_stand.rfa", "park_hmac_stand_fire.rfa", "park_hmac_walk.rfa",
        "park_jeep_driver.rfa", "park_jeep_gunner.rfa", "park_MP_crouch_walk.rfa", "park_remotecharge_throw.rfa",
        "park_riotstick_crouch.rfa", "park_riotstick_crouch_swing.rfa", "park_riotstick_crouch_taser.rfa", "park_riotstick_reload.rfa",
        "park_riotstick_stand.rfa", "park_riotstick_swing1.rfa", "park_riotstick_taser.rfa", "park_rrif_attack_crouch.rfa",
        "park_rrif_attack_stand.rfa", "park_rrif_crouch_fire.rfa", "park_rrif_idle.rfa", "park_rrif_run.rfa",
        "park_rrif_stand.rfa", "park_rrif_stand_fire.rfa", "park_rrif_walk.rfa", "park_Rshield_crouch_walk.rfa",
        "park_Rstick_crouch_walk.rfa", "park_run.rfa", "park_run_flail.rfa", "park_run_flee_HMAC.rfa",
        "park_SC_crouch_walk.rfa", "park_SG_crouch_walk.rfa", "park_shotgun_attack_stand.rfa", "park_shotgun_crouch.rfa",
        "park_shotgun_crouchfireauto.rfa", "park_shotgun_crouchfirepump.rfa", "park_shotgun_reload.rfa", "park_shotgun_run.rfa",
        "park_shotgun_stand.rfa", "park_shotgun_stand_fireauto.rfa", "park_shotgun_stand_firepump.rfa", "park_shotgun_walk.rfa",
        "park_smw_crouch.rfa", "park_smw_crouch_fire.rfa", "park_smw_flinch_back.rfa", "park_smw_flinch_front.rfa",
        "park_smw_idle.rfa", "park_smw_run.rfa", "park_smw_stand.rfa", "park_smw_stand_fire.rfa",
        "park_smw_walk.rfa", "park_sniper_attack_crouch.rfa", "park_sniper_attack_stand.rfa", "park_sniper_crouch_fire.rfa",
        "park_sniper_reload.rfa", "park_sniper_run.rfa", "park_sniper_stand.rfa", "park_sniper_stand_fire.rfa",
        "park_sniper_walk.rfa", "park_swim_stand.rfa", "park_swim_walk.rfa", "rtgd_riotshield_attack.rfa",
        "rtgd_riotshield_attackstand.rfa", "rtgd_riotshield_crouch.rfa", "rtgd_riotshield_flinch_back.rfa", "rtgd_riotshield_flinchfront.rfa",
        "rtgd_riotshield_run.rfa", "rtgd_riotshield_stand.rfa", "rtgd_riotshield_walk.rfa", "rtgd_riotshieldattackcrouch.rfa",
        "ult2_attack_crouch01.rfa", "ult2_attack_run.rfa", "ult2_attack_stand.rfa", "ult2_attack_walk.rfa",
        "ult2_corpse.rfa", "ult2_corpse2.rfa", "ult2_corpse3.rfa", "ult2_corpse_drop.rfa",
        "ult2_corpsecarry_stand.rfa", "ult2_corpsecarry_walk.rfa", "ult2_cower.rfa", "ult2_crouch.rfa",
        "ult2_Crouch_Death.rfa", "ult2_Death_blast_forwards.rfa", "Ult2_Death_Carry.rfa", "ult2_Death_chest_backward.rfa",
        "ult2_Death_chest_forward.rfa", "ult2_Death_Generic.rfa", "ult2_Death_head_backwards.rfa", "ult2_Death_head_forwards.rfa",
        "ult2_Death_leg_Left.rfa", "ult2_Death_leg_Right.rfa", "ult2_draw.rfa", "ult2_firing_crouch.rfa",
        "ult2_firing_stand.rfa", "Ult2_flee_run.rfa", "ult2_flinch_astand.rfa", "Ult2_Flinch_ChestB.rfa",
        "ult2_Flinch_ChestB.rfa", "ult2_Flinch_ChestF.rfa", "Ult2_Flinch_ChestF.rfa", "Ult2_Flinch_LegL.rfa",
        "ult2_Flinch_LegL.rfa", "ult2_Flinch_LegR.rfa", "Ult2_Flinch_LegR.rfa", "ult2_flinch_stand.rfa",
        "ult2_hit_alarm.rfa", "ult2_idle_HitHead.rfa", "ult2_idle_look.rfa", "ult2_idle_stretch.rfa",
        "ult2_jump.rfa", "ult2_on_turret.rfa", "ult2_reload.rfa", "ult2_run.rfa",
        "Ult2_run_flee_AR.rfa", "ult2_sidestep_left.rfa", "ult2_sidestep_right.rfa", "ult2_silencer.rfa",
        "ult2_stand.rfa", "ult2_walk.rfa",
    ],
    "riot_guard.v3c": [  # MP: riot_guard / miner1, 155 anims
        "engd_arifle_attack_crouch.rfa", "engd_arifle_attack_run.rfa", "engd_arifle_attack_stand.rfa", "engd_arifle_attack_walk.rfa",
        "engd_arifle_reload.rfa", "engd_arifle_stand.rfa", "engd_arifle_stand_firing.rfa", "engd_arifle_stand_firing_2.rfa",
        "engd_rl_attack_crouch.rfa", "engd_rl_attack_stand.rfa", "engd_rl_crouch_firing.rfa", "engd_rl_run.rfa",
        "engd_rl_stand.rfa", "engd_rl_stand_firing.rfa", "engd_rl_walk.rfa", "engd_SAR_attack_crouch.rfa",
        "engd_SAR_crouch_fire.rfa", "engd_SAR_stand_firing.rfa", "esgd_attack_crouch.rfa", "esgd_attack_run.rfa",
        "esgd_attack_stand.rfa", "esgd_attack_walk.rfa", "esgd_firing_stand.rfa", "esgd_mp_reload.rfa",
        "esgd_stand.rfa", "miner_corpse_carry.rfa", "miner_dead.rfa", "miner_talk.rfa",
        "miner_talk_short.rfa", "park_Death_crouch.rfa", "park_Death_head_backwards.rfa", "park_ft_alt_fire_stand.rfa",
        "park_ft_attack_crouch.rfa", "park_ft_attack_stand.rfa", "park_ft_crouch_fire.rfa", "park_ft_reload.rfa",
        "park_ft_run.rfa", "park_ft_stand_fire.rfa", "park_ft_walk.rfa", "park_grenade_throw.rfa",
        "park_grenade_throw_alt.rfa", "park_HG_crouch_walk.rfa", "park_hmac_attack_crouch.rfa", "park_hmac_attack_stand.rfa",
        "park_hmac_crouch_fire.rfa", "park_hmac_crouch_walk.rfa", "park_hmac_idle.rfa", "park_hmac_reload.rfa",
        "park_hmac_run.rfa", "park_hmac_stand.rfa", "park_hmac_stand_fire.rfa", "park_hmac_walk.rfa",
        "park_jeep_driver.rfa", "park_jeep_gunner.rfa", "park_MP_crouch_walk.rfa", "park_remotecharge_throw.rfa",
        "park_riotstick_crouch.rfa", "park_riotstick_crouch_swing.rfa", "park_riotstick_crouch_taser.rfa", "park_riotstick_reload.rfa",
        "park_riotstick_stand.rfa", "park_riotstick_swing1.rfa", "park_riotstick_taser.rfa", "park_rrif_attack_crouch.rfa",
        "park_rrif_attack_stand.rfa", "park_rrif_crouch_fire.rfa", "park_rrif_idle.rfa", "park_rrif_run.rfa",
        "park_rrif_stand.rfa", "park_rrif_stand_fire.rfa", "park_rrif_walk.rfa", "park_Rshield_crouch_walk.rfa",
        "park_Rstick_crouch_walk.rfa", "park_run.rfa", "park_run_flail.rfa", "park_run_flee_HMAC.rfa",
        "park_SC_crouch_walk.rfa", "park_SG_crouch_walk.rfa", "park_shotgun_attack_stand.rfa", "park_shotgun_crouch.rfa",
        "park_shotgun_crouchfireauto.rfa", "park_shotgun_crouchfirepump.rfa", "park_shotgun_reload.rfa", "park_shotgun_run.rfa",
        "park_shotgun_stand.rfa", "park_shotgun_stand_fireauto.rfa", "park_shotgun_stand_firepump.rfa", "park_shotgun_walk.rfa",
        "park_smw_crouch.rfa", "park_smw_crouch_fire.rfa", "park_smw_flinch_back.rfa", "park_smw_flinch_front.rfa",
        "park_smw_idle.rfa", "park_smw_run.rfa", "park_smw_stand.rfa", "park_smw_stand_fire.rfa",
        "park_smw_walk.rfa", "park_sniper_attack_crouch.rfa", "park_sniper_attack_stand.rfa", "park_sniper_crouch_fire.rfa",
        "park_sniper_reload.rfa", "park_sniper_run.rfa", "park_sniper_stand.rfa", "park_sniper_stand_fire.rfa",
        "park_sniper_walk.rfa", "park_swim_stand.rfa", "park_swim_walk.rfa", "rtgd_riotshield_attack.rfa",
        "rtgd_riotshield_attackstand.rfa", "rtgd_riotshield_crouch.rfa", "rtgd_riotshield_flinch_back.rfa", "rtgd_riotshield_flinchfront.rfa",
        "rtgd_riotshield_run.rfa", "rtgd_riotshield_stand.rfa", "rtgd_riotshield_walk.rfa", "rtgd_riotshieldattackcrouch.rfa",
        "ult2_attack_crouch01.rfa", "ult2_attack_run.rfa", "ult2_attack_stand.rfa", "ult2_attack_walk.rfa",
        "ult2_corpse_drop.rfa", "ult2_corpsecarry_stand.rfa", "ult2_corpsecarry_walk.rfa", "ult2_cower.rfa",
        "ult2_crouch.rfa", "ult2_Crouch_Death.rfa", "ult2_Death_blast_backwards.rfa", "ult2_Death_blast_forwards.rfa",
        "ult2_Death_chest_backward.rfa", "ult2_Death_chest_forward.rfa", "ult2_Death_Generic.rfa", "ult2_Death_head_forwards.rfa",
        "ult2_Death_leg_Left.rfa", "ult2_Death_leg_Right.rfa", "ult2_draw.rfa", "ult2_firing_crouch.rfa",
        "ult2_firing_stand.rfa", "Ult2_flee_run.rfa", "ult2_flinch_astand.rfa", "Ult2_Flinch_ChestB.rfa",
        "Ult2_Flinch_ChestF.rfa", "Ult2_Flinch_LegL.rfa", "Ult2_Flinch_LegR.rfa", "ult2_flinch_stand.rfa",
        "ult2_hit_alarm.rfa", "ult2_idle_HitHead.rfa", "ult2_jump.rfa", "ult2_reload.rfa",
        "ult2_run.rfa", "Ult2_run_flee_AR.rfa", "ult2_sidestep_left.rfa", "ult2_sidestep_right.rfa",
        "ult2_silencer.rfa", "ult2_stand.rfa", "ult2_walk.rfa",
    ],
    "nurse1.v3c": [  # MP: nurse / multi_female, 129 anims
        "ADFM_cower.rfa", "ADFM_crouch.rfa", "ADFM_death_blast_backwards.rfa", "ADFM_death_blast_forwards.rfa",
        "ADFM_death_chest_backwards.rfa", "ADFM_death_chest_forwards.rfa", "ADFM_death_crouch.rfa", "ADFM_death_generic.rfa",
        "ADFM_death_head_backwards.rfa", "ADFM_death_head_forwards.rfa", "ADFM_death_leg_left.rfa", "ADFM_death_leg_right.rfa",
        "ADFM_flinch_back.rfa", "ADFM_flinch_chest.rfa", "ADFM_flinch_leg_left.rfa", "ADFM_flinch_leg_right.rfa",
        "ADFM_freefall.rfa", "ADFM_hit_alarm.rfa", "adfm_run_flail.rfa", "admin_fem_corpsecarry.rfa",
        "admin_fem_corpsedrop.rfa", "admin_fem_idle01.rfa", "admin_fem_run.rfa", "admin_fem_run_flee.rfa",
        "admin_fem_stand.rfa", "admin_fem_walk.rfa", "masa_sar_attack_crouch.rfa", "masa_sar_attack_stand.rfa",
        "masa_sar_crouch_fire.rfa", "masa_sar_reload.rfa", "masa_sar_run.rfa", "masa_sar_stand_fire.rfa",
        "masa_sar_walk.rfa", "mnr3f_12mm_crouch.rfa", "mnr3f_12mm_crouch_walk.rfa", "mnr3f_12mm_fire.rfa",
        "mnr3f_12mm_reload.rfa", "mnr3f_12mm_run.rfa", "mnr3f_12mm_stand.rfa", "mnr3f_12mm_walk.rfa",
        "mnr3f_AR_crouch.rfa", "mnr3f_AR_crouch_walk.rfa", "mnr3f_AR_fire.rfa", "mnr3f_AR_reload.rfa",
        "mnr3f_AR_run.rfa", "mnr3f_AR_stand.rfa", "mnr3f_AR_walk.rfa", "mnr3f_FT_crouch.rfa",
        "mnr3f_FT_crouch_walk.rfa", "mnr3f_FT_fire.rfa", "mnr3f_FT_fire_ALT.rfa", "mnr3f_FT_reload.rfa",
        "mnr3f_FT_run.rfa", "mnr3f_FT_stand.rfa", "mnr3f_FT_walk.rfa", "mnr3f_GRN_fire.rfa",
        "mnr3f_GRN_fire_ALT.rfa", "mnr3f_Hmac_crouch.rfa", "mnr3f_Hmac_crouch_walk.rfa", "mnr3f_Hmac_fire.rfa",
        "mnr3f_Hmac_reload.rfa", "mnr3f_Hmac_run.rfa", "mnr3f_Hmac_stand.rfa", "mnr3f_Hmac_walk.rfa",
        "mnr3f_Rcharge_toss.rfa", "mnr3f_RL_crouch.rfa", "mnr3f_RL_crouch_walk.rfa", "mnr3f_RL_fire.rfa",
        "mnr3f_RL_reload.rfa", "mnr3f_RL_run.rfa", "mnr3f_RL_stand.rfa", "mnr3f_RL_walk.rfa",
        "mnr3f_RR_crouch.rfa", "mnr3f_RR_crouch_walk.rfa", "mnr3f_RR_fire.rfa", "mnr3f_RR_run.rfa",
        "mnr3f_RR_stand.rfa", "mnr3f_RR_walk.rfa", "mnr3f_rs_crouch_walk.rfa", "mnr3f_Rshield_crouch.rfa",
        "mnr3f_Rshield_crouch_walk.rfa", "mnr3f_Rshield_fire.rfa", "mnr3f_Rshield_run.rfa", "mnr3f_Rshield_stand.rfa",
        "mnr3f_Rshield_walk.rfa", "mnr3f_SG_crouch_walk.rfa", "mnr3f_SMC_crouch.rfa", "mnr3f_SMC_crouch_walk.rfa",
        "mnr3f_SMC_fire.rfa", "mnr3f_SMC_run.rfa", "mnr3f_SMC_stand.rfa", "mnr3f_SMC_walk.rfa",
        "mnr3f_SR_crouch.rfa", "mnr3f_SR_crouch_walk.rfa", "mnr3f_SR_fire.rfa", "mnr3f_SR_reload.rfa",
        "mnr3f_SR_run.rfa", "mnr3f_SR_stand.rfa", "mnr3f_SR_walk.rfa", "mnr3f_swim_stand.rfa",
        "mnr3f_swim_walk.rfa", "mnrf_mp_attack_crouch.rfa", "mnrf_mp_attack_stand.rfa", "mnrf_mp_crouch_fire.rfa",
        "mnrf_mp_reload.rfa", "mnrf_mp_run.rfa", "mnrf_mp_stand_fire.rfa", "mnrf_mp_walk.rfa",
        "mnrf_rs_attack.rfa", "mnrf_rs_attack_crouch.rfa", "mnrf_rs_attack_stand.rfa", "mnrf_rs_crouch_attack.rfa",
        "mnrf_rs_reload.rfa", "mnrf_rs_run.rfa", "mnrf_rs_taser.rfa", "mnrf_rs_taser_crouch.rfa",
        "mnrf_rs_walk.rfa", "mnrf_sg_attack_crouch.rfa", "mnrf_sg_attack_stand.rfa", "mnrf_sg_crouch_fire_auto.rfa",
        "mnrf_sg_crouch_fire_pump.rfa", "mnrf_sg_fire_auto.rfa", "mnrf_sg_fire_pump.rfa", "mnrf_sg_reload.rfa",
        "mnrf_sg_run.rfa", "mnrf_sg_walk.rfa", "NURS_heal.rfa", "NURS_talk.rfa",
        "NURS_talk_short.rfa",
    ],
    "miner3.v3c": [  # MP: female_miner / multi_female, 133 anims
        "ADFM_cower.rfa", "ADFM_crouch.rfa", "ADFM_death_blast_backwards.rfa", "ADFM_death_blast_forwards.rfa",
        "ADFM_death_chest_backwards.rfa", "ADFM_death_chest_forwards.rfa", "ADFM_death_crouch.rfa", "ADFM_death_generic.rfa",
        "ADFM_death_head_backwards.rfa", "ADFM_death_head_forwards.rfa", "ADFM_death_leg_left.rfa", "ADFM_death_leg_right.rfa",
        "ADFM_flinch_back.rfa", "ADFM_flinch_chest.rfa", "ADFM_flinch_leg_left.rfa", "ADFM_flinch_leg_right.rfa",
        "ADFM_freefall.rfa", "adfm_run_flail.rfa", "admin_fem_corpsecarry.rfa", "admin_fem_corpsedrop.rfa",
        "admin_fem_idle01.rfa", "admin_fem_run.rfa", "admin_fem_run_flee.rfa", "admin_fem_stand.rfa",
        "admin_fem_walk.rfa", "eos_sidestep_left.rfa", "eos_sidestep_right.rfa", "masa_sar_attack_crouch.rfa",
        "masa_sar_attack_stand.rfa", "masa_sar_crouch_fire.rfa", "masa_sar_reload.rfa", "masa_sar_run.rfa",
        "masa_sar_stand_fire.rfa", "masa_sar_walk.rfa", "mnr3f_12mm_crouch.rfa", "mnr3f_12mm_crouch_walk.rfa",
        "mnr3f_12mm_fire.rfa", "mnr3f_12mm_reload.rfa", "mnr3f_12mm_run.rfa", "mnr3f_12mm_stand.rfa",
        "mnr3f_12mm_walk.rfa", "mnr3f_AR_crouch.rfa", "mnr3f_AR_crouch_walk.rfa", "mnr3f_AR_fire.rfa",
        "mnr3f_AR_reload.rfa", "mnr3f_AR_run.rfa", "mnr3f_AR_stand.rfa", "mnr3f_AR_walk.rfa",
        "mnr3f_FT_crouch.rfa", "mnr3f_FT_crouch_walk.rfa", "mnr3f_FT_fire.rfa", "mnr3f_FT_fire_ALT.rfa",
        "mnr3f_FT_reload.rfa", "mnr3f_FT_run.rfa", "mnr3f_FT_stand.rfa", "mnr3f_FT_walk.rfa",
        "mnr3f_GRN_fire.rfa", "mnr3f_GRN_fire_ALT.rfa", "mnr3f_Hmac_crouch.rfa", "mnr3f_Hmac_crouch_walk.rfa",
        "mnr3f_Hmac_fire.rfa", "mnr3f_Hmac_reload.rfa", "mnr3f_Hmac_run.rfa", "mnr3f_Hmac_stand.rfa",
        "mnr3f_Hmac_walk.rfa", "mnr3f_Rcharge_toss.rfa", "mnr3f_RL_crouch.rfa", "mnr3f_RL_crouch_walk.rfa",
        "mnr3f_RL_fire.rfa", "mnr3f_RL_reload.rfa", "mnr3f_RL_run.rfa", "mnr3f_RL_stand.rfa",
        "mnr3f_RL_walk.rfa", "mnr3f_RR_crouch.rfa", "mnr3f_RR_crouch_walk.rfa", "mnr3f_RR_fire.rfa",
        "mnr3f_RR_run.rfa", "mnr3f_RR_stand.rfa", "mnr3f_RR_walk.rfa", "mnr3f_rs_crouch_walk.rfa",
        "mnr3f_Rshield_crouch.rfa", "mnr3f_Rshield_crouch_walk.rfa", "mnr3f_Rshield_fire.rfa", "mnr3f_Rshield_run.rfa",
        "mnr3f_Rshield_stand.rfa", "mnr3f_Rshield_walk.rfa", "mnr3f_SG_crouch_walk.rfa", "mnr3f_SMC_crouch.rfa",
        "mnr3f_SMC_crouch_walk.rfa", "mnr3f_SMC_fire.rfa", "mnr3f_SMC_run.rfa", "mnr3f_SMC_stand.rfa",
        "mnr3f_SMC_walk.rfa", "mnr3f_SR_crouch.rfa", "mnr3f_SR_crouch_walk.rfa", "mnr3f_SR_fire.rfa",
        "mnr3f_SR_reload.rfa", "mnr3f_SR_run.rfa", "mnr3f_SR_stand.rfa", "mnr3f_SR_walk.rfa",
        "mnr3f_swim_stand.rfa", "mnr3f_swim_walk.rfa", "mnrf_mp_attack_crouch.rfa", "mnrf_mp_attack_stand.rfa",
        "mnrf_mp_crouch.rfa", "mnrf_mp_crouch_fire.rfa", "mnrf_mp_reload.rfa", "mnrf_mp_run.rfa",
        "mnrf_mp_stand.rfa", "mnrf_mp_stand_fire.rfa", "mnrf_mp_walk.rfa", "mnrf_rs_attack.rfa",
        "mnrf_rs_attack_crouch.rfa", "mnrf_rs_attack_stand.rfa", "mnrf_rs_crouch_attack.rfa", "mnrf_rs_reload.rfa",
        "mnrf_rs_run.rfa", "mnrf_rs_taser.rfa", "mnrf_rs_taser_crouch.rfa", "mnrf_rs_walk.rfa",
        "mnrf_sg_attack_crouch.rfa", "mnrf_sg_attack_stand.rfa", "mnrf_sg_crouch_fire_auto.rfa", "mnrf_sg_crouch_fire_pump.rfa",
        "mnrf_sg_fire_auto.rfa", "mnrf_sg_fire_pump.rfa", "mnrf_sg_reload.rfa", "mnrf_sg_run.rfa",
        "mnrf_sg_stand.rfa", "mnrf_sg_walk.rfa", "mnrf_talk_long.rfa", "mnrf_talk_short.rfa",
        "Ult2_run_flee_AR.rfa",
    ],
    "admin_fem.v3c": [  # MP: female_admin / multi_female, 128 anims
        "ADFM_cower.rfa", "ADFM_crouch.rfa", "ADFM_death_blast_backwards.rfa", "ADFM_death_blast_forwards.rfa",
        "ADFM_death_chest_backwards.rfa", "ADFM_death_chest_forwards.rfa", "ADFM_death_crouch.rfa", "ADFM_death_generic.rfa",
        "ADFM_death_head_backwards.rfa", "ADFM_death_head_forwards.rfa", "ADFM_death_leg_left.rfa", "ADFM_death_leg_right.rfa",
        "ADFM_flinch_back.rfa", "ADFM_flinch_chest.rfa", "ADFM_flinch_leg_left.rfa", "ADFM_flinch_leg_right.rfa",
        "ADFM_freefall.rfa", "ADFM_hit_alarm.rfa", "adfm_run_flail.rfa", "admin_fem_corpsecarry.rfa",
        "admin_fem_corpsedrop.rfa", "admin_fem_idle01.rfa", "admin_fem_run.rfa", "admin_fem_run_flee.rfa",
        "admin_fem_stand.rfa", "admin_fem_talk.rfa", "admin_fem_talk_short.rfa", "admin_fem_walk.rfa",
        "masa_sar_attack_crouch.rfa", "masa_sar_attack_stand.rfa", "masa_sar_crouch_fire.rfa", "masa_sar_reload.rfa",
        "masa_sar_run.rfa", "masa_sar_stand_fire.rfa", "masa_sar_walk.rfa", "mnr3f_12mm_crouch.rfa",
        "mnr3f_12mm_crouch_walk.rfa", "mnr3f_12mm_fire.rfa", "mnr3f_12mm_reload.rfa", "mnr3f_12mm_run.rfa",
        "mnr3f_12mm_stand.rfa", "mnr3f_12mm_walk.rfa", "mnr3f_AR_crouch.rfa", "mnr3f_AR_crouch_walk.rfa",
        "mnr3f_AR_fire.rfa", "mnr3f_AR_reload.rfa", "mnr3f_AR_run.rfa", "mnr3f_AR_stand.rfa",
        "mnr3f_AR_walk.rfa", "mnr3f_FT_crouch.rfa", "mnr3f_FT_crouch_walk.rfa", "mnr3f_FT_fire.rfa",
        "mnr3f_FT_fire_ALT.rfa", "mnr3f_FT_reload.rfa", "mnr3f_FT_run.rfa", "mnr3f_FT_stand.rfa",
        "mnr3f_FT_walk.rfa", "mnr3f_GRN_fire.rfa", "mnr3f_GRN_fire_ALT.rfa", "mnr3f_Hmac_crouch.rfa",
        "mnr3f_Hmac_crouch_walk.rfa", "mnr3f_Hmac_fire.rfa", "mnr3f_Hmac_reload.rfa", "mnr3f_Hmac_run.rfa",
        "mnr3f_Hmac_stand.rfa", "mnr3f_Hmac_walk.rfa", "mnr3f_Rcharge_toss.rfa", "mnr3f_RL_crouch.rfa",
        "mnr3f_RL_crouch_walk.rfa", "mnr3f_RL_fire.rfa", "mnr3f_RL_reload.rfa", "mnr3f_RL_run.rfa",
        "mnr3f_RL_stand.rfa", "mnr3f_RL_walk.rfa", "mnr3f_RR_crouch.rfa", "mnr3f_RR_crouch_walk.rfa",
        "mnr3f_RR_fire.rfa", "mnr3f_RR_run.rfa", "mnr3f_RR_stand.rfa", "mnr3f_RR_walk.rfa",
        "mnr3f_rs_crouch_walk.rfa", "mnr3f_Rshield_crouch.rfa", "mnr3f_Rshield_crouch_walk.rfa", "mnr3f_Rshield_fire.rfa",
        "mnr3f_Rshield_run.rfa", "mnr3f_Rshield_stand.rfa", "mnr3f_Rshield_walk.rfa", "mnr3f_SG_crouch_walk.rfa",
        "mnr3f_SMC_crouch.rfa", "mnr3f_SMC_crouch_walk.rfa", "mnr3f_SMC_fire.rfa", "mnr3f_SMC_run.rfa",
        "mnr3f_SMC_stand.rfa", "mnr3f_SMC_walk.rfa", "mnr3f_SR_crouch.rfa", "mnr3f_SR_crouch_walk.rfa",
        "mnr3f_SR_fire.rfa", "mnr3f_SR_reload.rfa", "mnr3f_SR_run.rfa", "mnr3f_SR_stand.rfa",
        "mnr3f_SR_walk.rfa", "mnr3f_swim_stand.rfa", "mnr3f_swim_walk.rfa", "mnrf_mp_attack_crouch.rfa",
        "mnrf_mp_attack_stand.rfa", "mnrf_mp_crouch_fire.rfa", "mnrf_mp_reload.rfa", "mnrf_mp_run.rfa",
        "mnrf_mp_stand_fire.rfa", "mnrf_mp_walk.rfa", "mnrf_rs_attack.rfa", "mnrf_rs_attack_crouch.rfa",
        "mnrf_rs_attack_stand.rfa", "mnrf_rs_crouch_attack.rfa", "mnrf_rs_reload.rfa", "mnrf_rs_run.rfa",
        "mnrf_rs_taser.rfa", "mnrf_rs_taser_crouch.rfa", "mnrf_rs_walk.rfa", "mnrf_sg_attack_crouch.rfa",
        "mnrf_sg_attack_stand.rfa", "mnrf_sg_crouch_fire_auto.rfa", "mnrf_sg_crouch_fire_pump.rfa", "mnrf_sg_fire_auto.rfa",
        "mnrf_sg_fire_pump.rfa", "mnrf_sg_reload.rfa", "mnrf_sg_run.rfa", "mnrf_sg_walk.rfa",
    ],
    "masako.v3c": [  # MP: masako / multi_female, 134 anims
        "ADFM_cower.rfa", "ADFM_crouch.rfa", "ADFM_death_blast_backwards.rfa", "ADFM_death_blast_forwards.rfa",
        "ADFM_death_chest_backwards.rfa", "ADFM_death_chest_forwards.rfa", "ADFM_death_crouch.rfa", "ADFM_death_generic.rfa",
        "ADFM_death_head_backwards.rfa", "ADFM_death_head_forwards.rfa", "ADFM_death_leg_left.rfa", "ADFM_death_leg_right.rfa",
        "ADFM_flinch_back.rfa", "ADFM_flinch_chest.rfa", "ADFM_flinch_leg_left.rfa", "ADFM_flinch_leg_right.rfa",
        "ADFM_freefall.rfa", "adfm_run_flail.rfa", "admin_fem_corpsecarry.rfa", "admin_fem_corpsedrop.rfa",
        "admin_fem_idle01.rfa", "admin_fem_run.rfa", "admin_fem_run_flee.rfa", "admin_fem_walk.rfa",
        "eos_sidestep_left.rfa", "eos_sidestep_right.rfa", "masa_attack_roll_left.rfa", "masa_attack_roll_right.rfa",
        "masa_sar_attack_crouch.rfa", "masa_sar_attack_stand.rfa", "masa_sar_crouch.rfa", "masa_sar_crouch_fire.rfa",
        "masa_sar_flinch_back.rfa", "masa_sar_flinch_chest.rfa", "masa_sar_reload.rfa", "masa_sar_run.rfa",
        "masa_sar_stand.rfa", "masa_sar_stand_fire.rfa", "masa_sar_walk.rfa", "masa_talk.rfa",
        "masa_talk_short.rfa", "mnr3f_12mm_crouch.rfa", "mnr3f_12mm_crouch_walk.rfa", "mnr3f_12mm_fire.rfa",
        "mnr3f_12mm_reload.rfa", "mnr3f_12mm_run.rfa", "mnr3f_12mm_stand.rfa", "mnr3f_12mm_walk.rfa",
        "mnr3f_AR_crouch.rfa", "mnr3f_AR_crouch_walk.rfa", "mnr3f_AR_fire.rfa", "mnr3f_AR_reload.rfa",
        "mnr3f_AR_run.rfa", "mnr3f_AR_stand.rfa", "mnr3f_AR_walk.rfa", "mnr3f_FT_crouch.rfa",
        "mnr3f_FT_crouch_walk.rfa", "mnr3f_FT_fire.rfa", "mnr3f_FT_fire_ALT.rfa", "mnr3f_FT_reload.rfa",
        "mnr3f_FT_run.rfa", "mnr3f_FT_stand.rfa", "mnr3f_FT_walk.rfa", "mnr3f_GRN_fire.rfa",
        "mnr3f_GRN_fire_ALT.rfa", "mnr3f_Hmac_crouch.rfa", "mnr3f_Hmac_crouch_walk.rfa", "mnr3f_Hmac_fire.rfa",
        "mnr3f_Hmac_reload.rfa", "mnr3f_Hmac_run.rfa", "mnr3f_Hmac_stand.rfa", "mnr3f_Hmac_walk.rfa",
        "mnr3f_Rcharge_toss.rfa", "mnr3f_RL_crouch.rfa", "mnr3f_RL_crouch_walk.rfa", "mnr3f_RL_fire.rfa",
        "mnr3f_RL_reload.rfa", "mnr3f_RL_run.rfa", "mnr3f_RL_stand.rfa", "mnr3f_RL_walk.rfa",
        "mnr3f_RR_crouch.rfa", "mnr3f_RR_crouch_walk.rfa", "mnr3f_RR_fire.rfa", "mnr3f_RR_run.rfa",
        "mnr3f_RR_stand.rfa", "mnr3f_RR_walk.rfa", "mnr3f_rs_crouch_walk.rfa", "mnr3f_Rshield_crouch.rfa",
        "mnr3f_Rshield_crouch_walk.rfa", "mnr3f_Rshield_fire.rfa", "mnr3f_Rshield_run.rfa", "mnr3f_Rshield_stand.rfa",
        "mnr3f_Rshield_walk.rfa", "mnr3f_SG_crouch_walk.rfa", "mnr3f_SMC_crouch.rfa", "mnr3f_SMC_crouch_walk.rfa",
        "mnr3f_SMC_fire.rfa", "mnr3f_SMC_run.rfa", "mnr3f_SMC_stand.rfa", "mnr3f_SMC_walk.rfa",
        "mnr3f_SR_crouch.rfa", "mnr3f_SR_crouch_walk.rfa", "mnr3f_SR_fire.rfa", "mnr3f_SR_reload.rfa",
        "mnr3f_SR_run.rfa", "mnr3f_SR_stand.rfa", "mnr3f_SR_walk.rfa", "mnr3f_swim_stand.rfa",
        "mnr3f_swim_walk.rfa", "mnrf_mp_attack_crouch.rfa", "mnrf_mp_attack_stand.rfa", "mnrf_mp_crouch_fire.rfa",
        "mnrf_mp_reload.rfa", "mnrf_mp_run.rfa", "mnrf_mp_stand_fire.rfa", "mnrf_mp_walk.rfa",
        "mnrf_rs_attack.rfa", "mnrf_rs_attack_crouch.rfa", "mnrf_rs_attack_stand.rfa", "mnrf_rs_crouch_attack.rfa",
        "mnrf_rs_reload.rfa", "mnrf_rs_run.rfa", "mnrf_rs_taser.rfa", "mnrf_rs_taser_crouch.rfa",
        "mnrf_rs_walk.rfa", "mnrf_sg_attack_crouch.rfa", "mnrf_sg_attack_stand.rfa", "mnrf_sg_crouch_fire_auto.rfa",
        "mnrf_sg_crouch_fire_pump.rfa", "mnrf_sg_fire_auto.rfa", "mnrf_sg_fire_pump.rfa", "mnrf_sg_reload.rfa",
        "mnrf_sg_run.rfa", "mnrf_sg_walk.rfa",
    ],
    "eos.v3c": [  # MP: eos / multi_female, 128 anims
        "ADFM_cower.rfa", "ADFM_crouch.rfa", "ADFM_death_blast_backwards.rfa", "ADFM_death_blast_forwards.rfa",
        "ADFM_death_chest_backwards.rfa", "ADFM_death_chest_forwards.rfa", "ADFM_death_crouch.rfa", "ADFM_death_generic.rfa",
        "ADFM_death_head_backwards.rfa", "ADFM_death_head_forwards.rfa", "ADFM_death_leg_left.rfa", "ADFM_flinch_back.rfa",
        "ADFM_flinch_chest.rfa", "ADFM_flinch_leg_left.rfa", "ADFM_flinch_leg_right.rfa", "ADFM_freefall.rfa",
        "adfm_run_flail.rfa", "admin_fem_corpsedrop.rfa", "admin_fem_idle01.rfa", "admin_fem_run.rfa",
        "admin_fem_run_flee.rfa", "admin_fem_walk.rfa", "eos_sidestep_left.rfa", "eos_sidestep_right.rfa",
        "eos_talk.rfa", "eos_talk_short.rfa", "masa_sar_attack_crouch.rfa", "masa_sar_attack_stand.rfa",
        "masa_sar_crouch_fire.rfa", "masa_sar_reload.rfa", "masa_sar_run.rfa", "masa_sar_stand_fire.rfa",
        "masa_sar_walk.rfa", "mnr3f_12mm_crouch.rfa", "mnr3f_12mm_crouch_walk.rfa", "mnr3f_12mm_fire.rfa",
        "mnr3f_12mm_reload.rfa", "mnr3f_12mm_run.rfa", "mnr3f_12mm_stand.rfa", "mnr3f_12mm_walk.rfa",
        "mnr3f_AR_crouch.rfa", "mnr3f_AR_crouch_walk.rfa", "mnr3f_AR_fire.rfa", "mnr3f_AR_reload.rfa",
        "mnr3f_AR_run.rfa", "mnr3f_AR_stand.rfa", "mnr3f_AR_walk.rfa", "mnr3f_FT_crouch.rfa",
        "mnr3f_FT_crouch_walk.rfa", "mnr3f_FT_fire.rfa", "mnr3f_FT_fire_ALT.rfa", "mnr3f_FT_reload.rfa",
        "mnr3f_FT_run.rfa", "mnr3f_FT_stand.rfa", "mnr3f_FT_walk.rfa", "mnr3f_GRN_fire.rfa",
        "mnr3f_GRN_fire_ALT.rfa", "mnr3f_Hmac_crouch.rfa", "mnr3f_Hmac_crouch_walk.rfa", "mnr3f_Hmac_fire.rfa",
        "mnr3f_Hmac_reload.rfa", "mnr3f_Hmac_run.rfa", "mnr3f_Hmac_stand.rfa", "mnr3f_Hmac_walk.rfa",
        "mnr3f_Rcharge_toss.rfa", "mnr3f_RL_crouch.rfa", "mnr3f_RL_crouch_walk.rfa", "mnr3f_RL_fire.rfa",
        "mnr3f_RL_reload.rfa", "mnr3f_RL_run.rfa", "mnr3f_RL_stand.rfa", "mnr3f_RL_walk.rfa",
        "mnr3f_RR_crouch.rfa", "mnr3f_RR_crouch_walk.rfa", "mnr3f_RR_fire.rfa", "mnr3f_RR_run.rfa",
        "mnr3f_RR_stand.rfa", "mnr3f_RR_walk.rfa", "mnr3f_rs_crouch_walk.rfa", "mnr3f_Rshield_crouch.rfa",
        "mnr3f_Rshield_crouch_walk.rfa", "mnr3f_Rshield_fire.rfa", "mnr3f_Rshield_run.rfa", "mnr3f_Rshield_stand.rfa",
        "mnr3f_Rshield_walk.rfa", "mnr3f_SG_crouch_walk.rfa", "mnr3f_SMC_crouch.rfa", "mnr3f_SMC_crouch_walk.rfa",
        "mnr3f_SMC_fire.rfa", "mnr3f_SMC_run.rfa", "mnr3f_SMC_stand.rfa", "mnr3f_SMC_walk.rfa",
        "mnr3f_SR_crouch.rfa", "mnr3f_SR_crouch_walk.rfa", "mnr3f_SR_fire.rfa", "mnr3f_SR_reload.rfa",
        "mnr3f_SR_run.rfa", "mnr3f_SR_stand.rfa", "mnr3f_SR_walk.rfa", "mnr3f_swim_stand.rfa",
        "mnr3f_swim_walk.rfa", "mnrf_mp_attack_crouch.rfa", "mnrf_mp_attack_stand.rfa", "mnrf_mp_crouch.rfa",
        "mnrf_mp_crouch_fire.rfa", "mnrf_mp_reload.rfa", "mnrf_mp_run.rfa", "mnrf_mp_stand.rfa",
        "mnrf_mp_stand_fire.rfa", "mnrf_mp_walk.rfa", "mnrf_rs_attack.rfa", "mnrf_rs_attack_crouch.rfa",
        "mnrf_rs_attack_stand.rfa", "mnrf_rs_crouch_attack.rfa", "mnrf_rs_reload.rfa", "mnrf_rs_run.rfa",
        "mnrf_rs_taser.rfa", "mnrf_rs_taser_crouch.rfa", "mnrf_rs_walk.rfa", "mnrf_sg_attack_crouch.rfa",
        "mnrf_sg_attack_stand.rfa", "mnrf_sg_crouch_fire_auto.rfa", "mnrf_sg_crouch_fire_pump.rfa", "mnrf_sg_fire_auto.rfa",
        "mnrf_sg_fire_pump.rfa", "mnrf_sg_reload.rfa", "mnrf_sg_run.rfa", "mnrf_sg_walk.rfa",
    ],
    "merc_grunt.v3c": [  # MP: merc_grunt / multi_merc, 125 anims
        "mcom_swim_stand.rfa", "mcom_swim_walk.rfa", "mrc1_attack_crouch.rfa", "mrc1_attack_crouch_RR.rfa",
        "mrc1_attack_fire.rfa", "mrc1_attack_run.rfa", "mrc1_attack_run_RR.rfa", "mrc1_attack_stand.rfa",
        "mrc1_attack_stand_grenade.rfa", "mrc1_attack_stand_RR.rfa", "mrc1_attack_walk.rfa", "mrc1_attack_walk_RR.rfa",
        "mrc1_corpse_carried.rfa", "mrc1_corpse_drop.rfa", "mrc1_cower.rfa", "mrc1_crouch.rfa",
        "mrc1_death_blast_back.rfa", "mrc1_death_blast_fore.rfa", "mrc1_death_crouch.rfa", "mrc1_death_generic.rfa",
        "mrc1_death_generic_chest.rfa", "mrc1_death_generic_head.rfa", "mrc1_death_head_back.rfa", "mrc1_death_head_fore.rfa",
        "mrc1_death_leg_L.rfa", "mrc1_death_leg_R.rfa", "mrc1_death_torso_back.rfa", "mrc1_death_torso_fore.rfa",
        "mrc1_fire_ALT_FT.rfa", "mrc1_fire_grenade.rfa", "mrc1_fire_grenade_ALT.rfa", "mrc1_fire_reload_RR.rfa",
        "mrc1_fire_reload_RR_C.rfa", "mrc1_Fleerun.rfa", "mrc1_flinch_back.rfa", "mrc1_flinch_chest.rfa",
        "mrc1_flinch_leg_L.rfa", "mrc1_flinch_leg_R.rfa", "mrc1_freefall.rfa", "mrc1_ft_alt_fire_stand.rfa",
        "mrc1_idle.rfa", "mrc1_idle2.rfa", "mrc1_idle2_RR.rfa", "mrc1_reload-FT.rfa",
        "mrc1_reload.rfa", "mrc1_run.rfa", "mrc1_run_flail.rfa", "mrc1_sidestep_left.rfa",
        "mrc1_sidestep_right.rfa", "mrc1_stand-fire-FT.rfa", "mrc1_stand.rfa", "mrc1_stand_FT.rfa",
        "mrc1_walk.rfa", "mrc2_crouch_12mm.rfa", "mrc2_crouch_MP.rfa", "mrc2_crouch_RL.rfa",
        "mrc2_crouch_RS.rfa", "mrc2_crouch_Rshield.rfa", "mrc2_crouch_SG.rfa", "mrc2_crouch_SR.rfa",
        "mrc2_crouch_walk_12mm.rfa", "mrc2_crouch_walk_FT.rfa", "mrc2_crouch_walk_GRN.rfa", "mrc2_crouch_walk_Hmac.rfa",
        "mrc2_crouch_walk_MP.rfa", "mrc2_crouch_walk_RL.rfa", "mrc2_crouch_walk_RR.rfa", "mrc2_crouch_walk_RS.rfa",
        "mrc2_crouch_walk_Rshield.rfa", "mrc2_crouch_walk_SG.rfa", "mrc2_crouch_walk_SMC.rfa", "mrc2_crouch_walk_SR.rfa",
        "mrc2_fire_12mm.rfa", "mrc2_fire_ALT_SG.rfa", "mrc2_fire_MP.rfa", "mrc2_fire_Rcharge.rfa",
        "mrc2_fire_RL.rfa", "mrc2_fire_RS.rfa", "mrc2_fire_Rshield.rfa", "mrc2_fire_SG.rfa",
        "mrc2_fire_SR.rfa", "mrc2_reload_12mm.rfa", "mrc2_reload_MP.rfa", "mrc2_reload_RL.rfa",
        "mrc2_reload_RS.rfa", "mrc2_reload_SG.rfa", "mrc2_reload_SR.rfa", "mrc2_run_12mm.rfa",
        "mrc2_run_FT.rfa", "mrc2_run_MP.rfa", "mrc2_run_RL.rfa", "mrc2_run_RS.rfa",
        "mrc2_run_Rshield.rfa", "mrc2_run_SG.rfa", "mrc2_run_SR.rfa", "mrc2_stand_12mm.rfa",
        "mrc2_stand_MP.rfa", "mrc2_stand_RL.rfa", "mrc2_stand_RS.rfa", "mrc2_stand_Rshield.rfa",
        "mrc2_stand_SG.rfa", "mrc2_stand_SR.rfa", "mrc2_walk_12mm.rfa", "mrc2_walk_MP.rfa",
        "mrc2_walk_RL.rfa", "mrc2_walk_RS.rfa", "mrc2_walk_Rshield.rfa", "mrc2_walk_SG.rfa",
        "mrc2_walk_SR.rfa", "mrch_attack_crouch.rfa", "mrch_attack_crouch_smw.rfa", "mrch_attack_fire.rfa",
        "mrch_attack_run.rfa", "mrch_attack_stand.rfa", "mrch_attack_stand_smw.rfa", "mrch_attack_walk.rfa",
        "mrch_attack_walk_smw.rfa", "mrch_crouch_fire.rfa", "mrch_fire_crouch_smw.rfa", "mrch_fire_smw.rfa",
        "mrch_flinch_back_smw.rfa", "mrch_flinch_front_smw.rfa", "mrch_idle_smw.rfa", "mrch_reload.rfa",
        "mrch_run_smw.rfa",
    ],
    "tech1.v3c": [  # MP: tech / multi_civilian, 129 anims
        "tech01_blast_back.rfa", "tech01_blast_forwards.rfa", "tech01_corpse_carry.rfa", "tech01_cower_loop.rfa",
        "tech01_crouch.rfa", "tech01_death_corpse_drop.rfa", "tech01_death_crouch.rfa", "tech01_death_generic.rfa",
        "tech01_death_head_back.rfa", "tech01_death_head_fore.rfa", "tech01_death_leg_L.rfa", "tech01_death_leg_R.rfa",
        "tech01_death_spin_fall_L.rfa", "tech01_death_torso_forward.rfa", "tech01_flinch.rfa", "tech01_flinch_back.rfa",
        "tech01_flinch_leg_L.rfa", "tech01_flinch_leg_R.rfa", "tech01_freefall.rfa", "tech01_hit_alarm.rfa",
        "tech01_idle_01.rfa", "tech01_run.rfa", "tech01_run_flail.rfa", "tech01_run_flee.rfa",
        "tech01_stand.rfa", "tech01_talk.rfa", "tech01_talk_short.rfa", "tech01_walk.rfa",
        "tech_12mm_crouch.rfa", "tech_12mm_crouch_walk.rfa", "tech_12mm_fire.rfa", "tech_12mm_reload.rfa",
        "tech_12mm_run.rfa", "tech_12mm_stand.rfa", "tech_12mm_walk.rfa", "tech_ar_crouch.rfa",
        "tech_ar_crouch_walk.rfa", "tech_ar_fire.rfa", "tech_ar_reload.rfa", "tech_ar_run.rfa",
        "tech_ar_stand.rfa", "tech_ar_walk.rfa", "tech_ft_crouch.rfa", "tech_ft_crouch_walk.rfa",
        "tech_ft_fire.rfa", "Tech_FT_fire_ALT.rfa", "tech_ft_reload.rfa", "tech_ft_run.rfa",
        "tech_ft_stand.rfa", "tech_ft_walk.rfa", "tech_gren_attack.rfa", "tech_gren_crouch.rfa",
        "tech_gren_crouch_walk.rfa", "tech_gren_run.rfa", "tech_gren_stand.rfa", "tech_gren_throw.rfa",
        "tech_gren_throw_alt.rfa", "tech_gren_walk.rfa", "tech_hmac_crouch.rfa", "tech_hmac_crouch_walk.rfa",
        "tech_hmac_fire.rfa", "tech_hmac_reload.rfa", "tech_hmac_run.rfa", "tech_hmac_stand.rfa",
        "tech_hmac_walk.rfa", "tech_mp_crouch.rfa", "tech_mp_crouch_walk.rfa", "tech_mp_fire.rfa",
        "tech_mp_reload.rfa", "tech_mp_run.rfa", "tech_mp_stand.rfa", "tech_mp_walk.rfa",
        "tech_rc_toss.rfa", "tech_RL_crouch.rfa", "tech_RL_crouch_walk.rfa", "tech_RL_fire.rfa",
        "tech_RL_reload.rfa", "tech_RL_run.rfa", "tech_RL_stand.rfa", "tech_RL_walk.rfa",
        "tech_rr_crouch.rfa", "tech_rr_crouch_walk.rfa", "tech_rr_reload.rfa", "tech_rr_run.rfa",
        "tech_rr_stand.rfa", "tech_rr_walk.rfa", "tech_rs_attack.rfa", "tech_rs_attack_alt.rfa",
        "tech_rs_crouch.rfa", "tech_rs_crouch_walk.rfa", "tech_rs_reload.rfa", "tech_rs_run.rfa",
        "tech_rs_stand.rfa", "tech_rs_walk.rfa", "tech_rshield_crouch.rfa", "tech_rshield_crouch_walk.rfa",
        "tech_rshield_fire.rfa", "tech_rshield_run.rfa", "tech_rshield_stand.rfa", "tech_rshield_walk.rfa",
        "tech_sar_crouch.rfa", "tech_sar_crouch_walk.rfa", "tech_sar_fire.rfa", "tech_sar_reload.rfa",
        "tech_sar_run.rfa", "tech_sar_stand.rfa", "tech_sar_walk.rfa", "tech_sg_crouch.rfa",
        "tech_sg_crouch_walk.rfa", "tech_sg_fire.rfa", "tech_sg_fire_auto.rfa", "tech_sg_reload.rfa",
        "tech_sg_run.rfa", "tech_sg_stand.rfa", "tech_sg_walk.rfa", "tech_smc_crouch.rfa",
        "tech_smc_crouch_walk.rfa", "tech_smc_fire_reload.rfa", "tech_smc_stand.rfa", "tech_smc_walk.rfa",
        "tech_SR_crouch.rfa", "tech_SR_crouch_walk.rfa", "tech_SR_fire.rfa", "tech_SR_reload.rfa",
        "tech_SR_run.rfa", "tech_SR_stand.rfa", "tech_SR_walk.rfa", "Tech_swim_stand.rfa",
        "Tech_swim_walk.rfa",
    ],
    "ult_scientist.v3c": [  # MP: scientist / multi_civilian, 128 anims
        "tech01_blast_forwards.rfa", "tech01_corpse_carry.rfa", "tech01_cower_loop.rfa", "tech01_crouch.rfa",
        "tech01_death_corpse_drop.rfa", "tech01_death_crouch.rfa", "tech01_death_generic.rfa", "tech01_death_head_back.rfa",
        "tech01_death_head_fore.rfa", "tech01_death_leg_L.rfa", "tech01_death_leg_R.rfa", "tech01_death_spin_fall_L.rfa",
        "tech01_death_torso_forward.rfa", "tech01_flinch.rfa", "tech01_flinch_back.rfa", "tech01_flinch_leg_L.rfa",
        "tech01_flinch_leg_R.rfa", "tech01_freefall.rfa", "tech01_hit_alarm.rfa", "tech01_idle_01.rfa",
        "tech01_run.rfa", "tech01_run_flail.rfa", "tech01_run_flee.rfa", "tech01_stand.rfa",
        "tech01_walk.rfa", "tech_12mm_crouch.rfa", "tech_12mm_crouch_walk.rfa", "tech_12mm_fire.rfa",
        "tech_12mm_reload.rfa", "tech_12mm_run.rfa", "tech_12mm_stand.rfa", "tech_12mm_walk.rfa",
        "tech_ar_crouch.rfa", "tech_ar_crouch_walk.rfa", "tech_ar_fire.rfa", "tech_ar_reload.rfa",
        "tech_ar_run.rfa", "tech_ar_stand.rfa", "tech_ar_walk.rfa", "tech_ft_crouch.rfa",
        "tech_ft_crouch_walk.rfa", "tech_ft_fire.rfa", "Tech_FT_fire_ALT.rfa", "tech_ft_reload.rfa",
        "tech_ft_run.rfa", "tech_ft_stand.rfa", "tech_ft_walk.rfa", "tech_gren_attack.rfa",
        "tech_gren_crouch.rfa", "tech_gren_crouch_walk.rfa", "tech_gren_run.rfa", "tech_gren_stand.rfa",
        "tech_gren_throw.rfa", "tech_gren_throw_alt.rfa", "tech_gren_walk.rfa", "tech_hmac_crouch.rfa",
        "tech_hmac_crouch_walk.rfa", "tech_hmac_fire.rfa", "tech_hmac_reload.rfa", "tech_hmac_run.rfa",
        "tech_hmac_stand.rfa", "tech_hmac_walk.rfa", "tech_mp_crouch.rfa", "tech_mp_crouch_walk.rfa",
        "tech_mp_fire.rfa", "tech_mp_reload.rfa", "tech_mp_run.rfa", "tech_mp_stand.rfa",
        "tech_mp_walk.rfa", "tech_rc_toss.rfa", "tech_RL_crouch.rfa", "tech_RL_crouch_walk.rfa",
        "tech_RL_fire.rfa", "tech_RL_reload.rfa", "tech_RL_run.rfa", "tech_RL_stand.rfa",
        "tech_RL_walk.rfa", "tech_rr_crouch.rfa", "tech_rr_crouch_walk.rfa", "tech_rr_reload.rfa",
        "tech_rr_run.rfa", "tech_rr_stand.rfa", "tech_rr_walk.rfa", "tech_rs_attack.rfa",
        "tech_rs_attack_alt.rfa", "tech_rs_crouch.rfa", "tech_rs_crouch_walk.rfa", "tech_rs_reload.rfa",
        "tech_rs_run.rfa", "tech_rs_stand.rfa", "tech_rs_walk.rfa", "tech_rshield_crouch.rfa",
        "tech_rshield_crouch_walk.rfa", "tech_rshield_fire.rfa", "tech_rshield_run.rfa", "tech_rshield_stand.rfa",
        "tech_rshield_walk.rfa", "tech_sar_crouch.rfa", "tech_sar_crouch_walk.rfa", "tech_sar_fire.rfa",
        "tech_sar_reload.rfa", "tech_sar_run.rfa", "tech_sar_stand.rfa", "tech_sar_walk.rfa",
        "tech_sg_crouch.rfa", "tech_sg_crouch_walk.rfa", "tech_sg_fire.rfa", "tech_sg_fire_auto.rfa",
        "tech_sg_reload.rfa", "tech_sg_run.rfa", "tech_sg_stand.rfa", "tech_sg_walk.rfa",
        "tech_smc_crouch.rfa", "tech_smc_crouch_walk.rfa", "tech_smc_fire_reload.rfa", "tech_smc_stand.rfa",
        "tech_smc_walk.rfa", "tech_SR_crouch.rfa", "tech_SR_crouch_walk.rfa", "tech_SR_fire.rfa",
        "tech_SR_reload.rfa", "tech_SR_run.rfa", "tech_SR_stand.rfa", "tech_SR_walk.rfa",
        "Tech_swim_stand.rfa", "Tech_swim_walk.rfa", "usci_talk.rfa", "usci_talk_short.rfa",
    ],
    "medic1.v3c": [  # MP: medic1 / multi_civilian, 129 anims
        "medc_talk.rfa", "medc_talk_short.rfa", "medic01_heal_01.rfa", "tech01_blast_forwards.rfa",
        "tech01_corpse_carry.rfa", "tech01_cower_loop.rfa", "tech01_crouch.rfa", "tech01_death_corpse_drop.rfa",
        "tech01_death_crouch.rfa", "tech01_death_generic.rfa", "tech01_death_head_back.rfa", "tech01_death_head_fore.rfa",
        "tech01_death_leg_L.rfa", "tech01_death_leg_R.rfa", "tech01_death_spin_fall_L.rfa", "tech01_death_torso_forward.rfa",
        "tech01_flinch.rfa", "tech01_flinch_back.rfa", "tech01_flinch_leg_L.rfa", "tech01_flinch_leg_R.rfa",
        "tech01_freefall.rfa", "tech01_hit_alarm.rfa", "tech01_idle_01.rfa", "tech01_run.rfa",
        "tech01_run_flail.rfa", "tech01_run_flee.rfa", "tech01_stand.rfa", "tech01_walk.rfa",
        "tech_12mm_crouch.rfa", "tech_12mm_crouch_walk.rfa", "tech_12mm_fire.rfa", "tech_12mm_reload.rfa",
        "tech_12mm_run.rfa", "tech_12mm_stand.rfa", "tech_12mm_walk.rfa", "tech_ar_crouch.rfa",
        "tech_ar_crouch_walk.rfa", "tech_ar_fire.rfa", "tech_ar_reload.rfa", "tech_ar_run.rfa",
        "tech_ar_stand.rfa", "tech_ar_walk.rfa", "tech_ft_crouch.rfa", "tech_ft_crouch_walk.rfa",
        "tech_ft_fire.rfa", "Tech_FT_fire_ALT.rfa", "tech_ft_reload.rfa", "tech_ft_run.rfa",
        "tech_ft_stand.rfa", "tech_ft_walk.rfa", "tech_gren_attack.rfa", "tech_gren_crouch.rfa",
        "tech_gren_crouch_walk.rfa", "tech_gren_run.rfa", "tech_gren_stand.rfa", "tech_gren_throw.rfa",
        "tech_gren_throw_alt.rfa", "tech_gren_walk.rfa", "tech_hmac_crouch.rfa", "tech_hmac_crouch_walk.rfa",
        "tech_hmac_fire.rfa", "tech_hmac_reload.rfa", "tech_hmac_run.rfa", "tech_hmac_stand.rfa",
        "tech_hmac_walk.rfa", "tech_mp_crouch.rfa", "tech_mp_crouch_walk.rfa", "tech_mp_fire.rfa",
        "tech_mp_reload.rfa", "tech_mp_run.rfa", "tech_mp_stand.rfa", "tech_mp_walk.rfa",
        "tech_rc_toss.rfa", "tech_RL_crouch.rfa", "tech_RL_crouch_walk.rfa", "tech_RL_fire.rfa",
        "tech_RL_reload.rfa", "tech_RL_run.rfa", "tech_RL_stand.rfa", "tech_RL_walk.rfa",
        "tech_rr_crouch.rfa", "tech_rr_crouch_walk.rfa", "tech_rr_reload.rfa", "tech_rr_run.rfa",
        "tech_rr_stand.rfa", "tech_rr_walk.rfa", "tech_rs_attack.rfa", "tech_rs_attack_alt.rfa",
        "tech_rs_crouch.rfa", "tech_rs_crouch_walk.rfa", "tech_rs_reload.rfa", "tech_rs_run.rfa",
        "tech_rs_stand.rfa", "tech_rs_walk.rfa", "tech_rshield_crouch.rfa", "tech_rshield_crouch_walk.rfa",
        "tech_rshield_fire.rfa", "tech_rshield_run.rfa", "tech_rshield_stand.rfa", "tech_rshield_walk.rfa",
        "tech_sar_crouch.rfa", "tech_sar_crouch_walk.rfa", "tech_sar_fire.rfa", "tech_sar_reload.rfa",
        "tech_sar_run.rfa", "tech_sar_stand.rfa", "tech_sar_walk.rfa", "tech_sg_crouch.rfa",
        "tech_sg_crouch_walk.rfa", "tech_sg_fire.rfa", "tech_sg_fire_auto.rfa", "tech_sg_reload.rfa",
        "tech_sg_run.rfa", "tech_sg_stand.rfa", "tech_sg_walk.rfa", "tech_smc_crouch.rfa",
        "tech_smc_crouch_walk.rfa", "tech_smc_fire_reload.rfa", "tech_smc_stand.rfa", "tech_smc_walk.rfa",
        "tech_SR_crouch.rfa", "tech_SR_crouch_walk.rfa", "tech_SR_fire.rfa", "tech_SR_reload.rfa",
        "tech_SR_run.rfa", "tech_SR_stand.rfa", "tech_SR_walk.rfa", "Tech_swim_stand.rfa",
        "Tech_swim_walk.rfa",
    ],
    "env_scientist.v3c": [  # MP: env_scientist1 / multi_civilian, 133 anims
        "esci_cower.rfa", "esci_crouch.rfa", "esci_death_chest_forwards.rfa", "esci_death_generic.rfa",
        "esci_flinch_back.rfa", "esci_flinch_chest.rfa", "esci_flinch_leg_left.rfa", "esci_flinch_leg_right.rfa",
        "esci_idle.rfa", "esci_push_button.rfa", "esci_run.rfa", "esci_run_flee.rfa",
        "esci_stand.rfa", "esci_walk.rfa", "tech01_blast_back.rfa", "tech01_blast_forwards.rfa",
        "tech01_corpse_carry.rfa", "tech01_death_corpse_drop.rfa", "tech01_death_crouch.rfa", "tech01_death_generic.rfa",
        "tech01_death_head_back.rfa", "tech01_death_head_fore.rfa", "tech01_death_leg_L.rfa", "tech01_death_leg_R.rfa",
        "tech01_death_spin_fall_L.rfa", "tech01_death_torso_forward.rfa", "tech01_flinch.rfa", "tech01_flinch_back.rfa",
        "tech01_flinch_leg_L.rfa", "tech01_flinch_leg_R.rfa", "tech01_freefall.rfa", "tech01_run_flail.rfa",
        "tech_12mm_crouch.rfa", "tech_12mm_crouch_walk.rfa", "tech_12mm_fire.rfa", "tech_12mm_reload.rfa",
        "tech_12mm_run.rfa", "tech_12mm_stand.rfa", "tech_12mm_walk.rfa", "tech_ar_crouch.rfa",
        "tech_ar_crouch_walk.rfa", "tech_ar_fire.rfa", "tech_ar_reload.rfa", "tech_ar_run.rfa",
        "tech_ar_stand.rfa", "tech_ar_walk.rfa", "tech_ft_crouch.rfa", "tech_ft_crouch_walk.rfa",
        "tech_ft_fire.rfa", "Tech_FT_fire_ALT.rfa", "tech_ft_reload.rfa", "tech_ft_run.rfa",
        "tech_ft_stand.rfa", "tech_ft_walk.rfa", "tech_gren_attack.rfa", "tech_gren_crouch.rfa",
        "tech_gren_crouch_walk.rfa", "tech_gren_run.rfa", "tech_gren_stand.rfa", "tech_gren_throw.rfa",
        "tech_gren_throw_alt.rfa", "tech_gren_walk.rfa", "tech_hmac_crouch.rfa", "tech_hmac_crouch_walk.rfa",
        "tech_hmac_fire.rfa", "tech_hmac_reload.rfa", "tech_hmac_run.rfa", "tech_hmac_stand.rfa",
        "tech_hmac_walk.rfa", "tech_mp_crouch.rfa", "tech_mp_crouch_walk.rfa", "tech_mp_fire.rfa",
        "tech_mp_reload.rfa", "tech_mp_run.rfa", "tech_mp_stand.rfa", "tech_mp_walk.rfa",
        "tech_rc_toss.rfa", "tech_RL_crouch.rfa", "tech_RL_crouch_walk.rfa", "tech_RL_fire.rfa",
        "tech_RL_reload.rfa", "tech_RL_run.rfa", "tech_RL_stand.rfa", "tech_RL_walk.rfa",
        "tech_rr_crouch.rfa", "tech_rr_crouch_walk.rfa", "tech_rr_reload.rfa", "tech_rr_run.rfa",
        "tech_rr_stand.rfa", "tech_rr_walk.rfa", "tech_rs_attack.rfa", "tech_rs_attack_alt.rfa",
        "tech_rs_crouch.rfa", "tech_rs_crouch_walk.rfa", "tech_rs_reload.rfa", "tech_rs_run.rfa",
        "tech_rs_stand.rfa", "tech_rs_walk.rfa", "tech_rshield_crouch.rfa", "tech_rshield_crouch_walk.rfa",
        "tech_rshield_fire.rfa", "tech_rshield_run.rfa", "tech_rshield_stand.rfa", "tech_rshield_walk.rfa",
        "tech_sar_crouch.rfa", "tech_sar_crouch_walk.rfa", "tech_sar_fire.rfa", "tech_sar_reload.rfa",
        "tech_sar_run.rfa", "tech_sar_stand.rfa", "tech_sar_walk.rfa", "tech_sg_crouch.rfa",
        "tech_sg_crouch_walk.rfa", "tech_sg_fire.rfa", "tech_sg_fire_auto.rfa", "tech_sg_reload.rfa",
        "tech_sg_run.rfa", "tech_sg_stand.rfa", "tech_sg_walk.rfa", "tech_smc_crouch.rfa",
        "tech_smc_crouch_walk.rfa", "tech_smc_fire_reload.rfa", "tech_smc_stand.rfa", "tech_smc_walk.rfa",
        "tech_SR_crouch.rfa", "tech_SR_crouch_walk.rfa", "tech_SR_fire.rfa", "tech_SR_reload.rfa",
        "tech_SR_run.rfa", "tech_SR_stand.rfa", "tech_SR_walk.rfa", "Tech_swim_stand.rfa",
        "Tech_swim_walk.rfa",
    ],
    "comp_tech.v3c": [  # MP: hendrix / multi_civilian, 128 anims
        "hndx_talk.rfa", "hndx_talk_short.rfa", "tech01_blast_forwards.rfa", "tech01_corpse_carry.rfa",
        "tech01_cower_loop.rfa", "tech01_crouch.rfa", "tech01_death_corpse_drop.rfa", "tech01_death_crouch.rfa",
        "tech01_death_generic.rfa", "tech01_death_head_back.rfa", "tech01_death_head_fore.rfa", "tech01_death_leg_L.rfa",
        "tech01_death_leg_R.rfa", "tech01_death_spin_fall_L.rfa", "tech01_death_torso_forward.rfa", "tech01_flinch.rfa",
        "tech01_flinch_back.rfa", "tech01_flinch_leg_L.rfa", "tech01_flinch_leg_R.rfa", "tech01_freefall.rfa",
        "tech01_hit_alarm.rfa", "tech01_idle_01.rfa", "tech01_run.rfa", "tech01_run_flail.rfa",
        "tech01_run_flee.rfa", "tech01_stand.rfa", "tech01_walk.rfa", "tech_12mm_crouch.rfa",
        "tech_12mm_crouch_walk.rfa", "tech_12mm_fire.rfa", "tech_12mm_reload.rfa", "tech_12mm_run.rfa",
        "tech_12mm_stand.rfa", "tech_12mm_walk.rfa", "tech_ar_crouch.rfa", "tech_ar_crouch_walk.rfa",
        "tech_ar_fire.rfa", "tech_ar_reload.rfa", "tech_ar_run.rfa", "tech_ar_stand.rfa",
        "tech_ar_walk.rfa", "tech_ft_crouch.rfa", "tech_ft_crouch_walk.rfa", "tech_ft_fire.rfa",
        "Tech_FT_fire_ALT.rfa", "tech_ft_reload.rfa", "tech_ft_run.rfa", "tech_ft_stand.rfa",
        "tech_ft_walk.rfa", "tech_gren_attack.rfa", "tech_gren_crouch.rfa", "tech_gren_crouch_walk.rfa",
        "tech_gren_run.rfa", "tech_gren_stand.rfa", "tech_gren_throw.rfa", "tech_gren_throw_alt.rfa",
        "tech_gren_walk.rfa", "tech_hmac_crouch.rfa", "tech_hmac_crouch_walk.rfa", "tech_hmac_fire.rfa",
        "tech_hmac_reload.rfa", "tech_hmac_run.rfa", "tech_hmac_stand.rfa", "tech_hmac_walk.rfa",
        "tech_mp_crouch.rfa", "tech_mp_crouch_walk.rfa", "tech_mp_fire.rfa", "tech_mp_reload.rfa",
        "tech_mp_run.rfa", "tech_mp_stand.rfa", "tech_mp_walk.rfa", "tech_rc_toss.rfa",
        "tech_RL_crouch.rfa", "tech_RL_crouch_walk.rfa", "tech_RL_fire.rfa", "tech_RL_reload.rfa",
        "tech_RL_run.rfa", "tech_RL_stand.rfa", "tech_RL_walk.rfa", "tech_rr_crouch.rfa",
        "tech_rr_crouch_walk.rfa", "tech_rr_reload.rfa", "tech_rr_run.rfa", "tech_rr_stand.rfa",
        "tech_rr_walk.rfa", "tech_rs_attack.rfa", "tech_rs_attack_alt.rfa", "tech_rs_crouch.rfa",
        "tech_rs_crouch_walk.rfa", "tech_rs_reload.rfa", "tech_rs_run.rfa", "tech_rs_stand.rfa",
        "tech_rs_walk.rfa", "tech_rshield_crouch.rfa", "tech_rshield_crouch_walk.rfa", "tech_rshield_fire.rfa",
        "tech_rshield_run.rfa", "tech_rshield_stand.rfa", "tech_rshield_walk.rfa", "tech_sar_crouch.rfa",
        "tech_sar_crouch_walk.rfa", "tech_sar_fire.rfa", "tech_sar_reload.rfa", "tech_sar_run.rfa",
        "tech_sar_stand.rfa", "tech_sar_walk.rfa", "tech_sg_crouch.rfa", "tech_sg_crouch_walk.rfa",
        "tech_sg_fire.rfa", "tech_sg_fire_auto.rfa", "tech_sg_reload.rfa", "tech_sg_run.rfa",
        "tech_sg_stand.rfa", "tech_sg_walk.rfa", "tech_smc_crouch.rfa", "tech_smc_crouch_walk.rfa",
        "tech_smc_fire_reload.rfa", "tech_smc_stand.rfa", "tech_smc_walk.rfa", "tech_SR_crouch.rfa",
        "tech_SR_crouch_walk.rfa", "tech_SR_fire.rfa", "tech_SR_reload.rfa", "tech_SR_run.rfa",
        "tech_SR_stand.rfa", "tech_SR_walk.rfa", "Tech_swim_stand.rfa", "Tech_swim_walk.rfa",
    ],
    "admin_male.v3c": [  # MP: gryphon / multi_civilian, 128 anims
        "admin_male_talk.rfa", "admin_male_talk_short.rfa", "tech01_blast_forwards.rfa", "tech01_corpse_carry.rfa",
        "tech01_cower_loop.rfa", "tech01_crouch.rfa", "tech01_death_corpse_drop.rfa", "tech01_death_crouch.rfa",
        "tech01_death_generic.rfa", "tech01_death_head_back.rfa", "tech01_death_head_fore.rfa", "tech01_death_leg_L.rfa",
        "tech01_death_leg_R.rfa", "tech01_death_spin_fall_L.rfa", "tech01_death_torso_forward.rfa", "tech01_flinch.rfa",
        "tech01_flinch_back.rfa", "tech01_flinch_leg_L.rfa", "tech01_flinch_leg_R.rfa", "tech01_freefall.rfa",
        "tech01_hit_alarm.rfa", "tech01_idle_01.rfa", "tech01_run.rfa", "tech01_run_flail.rfa",
        "tech01_run_flee.rfa", "tech01_stand.rfa", "tech01_walk.rfa", "tech_12mm_crouch.rfa",
        "tech_12mm_crouch_walk.rfa", "tech_12mm_fire.rfa", "tech_12mm_reload.rfa", "tech_12mm_run.rfa",
        "tech_12mm_stand.rfa", "tech_12mm_walk.rfa", "tech_ar_crouch.rfa", "tech_ar_crouch_walk.rfa",
        "tech_ar_fire.rfa", "tech_ar_reload.rfa", "tech_ar_run.rfa", "tech_ar_stand.rfa",
        "tech_ar_walk.rfa", "tech_ft_crouch.rfa", "tech_ft_crouch_walk.rfa", "tech_ft_fire.rfa",
        "Tech_FT_fire_ALT.rfa", "tech_ft_reload.rfa", "tech_ft_run.rfa", "tech_ft_stand.rfa",
        "tech_ft_walk.rfa", "tech_gren_attack.rfa", "tech_gren_crouch.rfa", "tech_gren_crouch_walk.rfa",
        "tech_gren_run.rfa", "tech_gren_stand.rfa", "tech_gren_throw.rfa", "tech_gren_throw_alt.rfa",
        "tech_gren_walk.rfa", "tech_hmac_crouch.rfa", "tech_hmac_crouch_walk.rfa", "tech_hmac_fire.rfa",
        "tech_hmac_reload.rfa", "tech_hmac_run.rfa", "tech_hmac_stand.rfa", "tech_hmac_walk.rfa",
        "tech_mp_crouch.rfa", "tech_mp_crouch_walk.rfa", "tech_mp_fire.rfa", "tech_mp_reload.rfa",
        "tech_mp_run.rfa", "tech_mp_stand.rfa", "tech_mp_walk.rfa", "tech_rc_toss.rfa",
        "tech_RL_crouch.rfa", "tech_RL_crouch_walk.rfa", "tech_RL_fire.rfa", "tech_RL_reload.rfa",
        "tech_RL_run.rfa", "tech_RL_stand.rfa", "tech_RL_walk.rfa", "tech_rr_crouch.rfa",
        "tech_rr_crouch_walk.rfa", "tech_rr_reload.rfa", "tech_rr_run.rfa", "tech_rr_stand.rfa",
        "tech_rr_walk.rfa", "tech_rs_attack.rfa", "tech_rs_attack_alt.rfa", "tech_rs_crouch.rfa",
        "tech_rs_crouch_walk.rfa", "tech_rs_reload.rfa", "tech_rs_run.rfa", "tech_rs_stand.rfa",
        "tech_rs_walk.rfa", "tech_rshield_crouch.rfa", "tech_rshield_crouch_walk.rfa", "tech_rshield_fire.rfa",
        "tech_rshield_run.rfa", "tech_rshield_stand.rfa", "tech_rshield_walk.rfa", "tech_sar_crouch.rfa",
        "tech_sar_crouch_walk.rfa", "tech_sar_fire.rfa", "tech_sar_reload.rfa", "tech_sar_run.rfa",
        "tech_sar_stand.rfa", "tech_sar_walk.rfa", "tech_sg_crouch.rfa", "tech_sg_crouch_walk.rfa",
        "tech_sg_fire.rfa", "tech_sg_fire_auto.rfa", "tech_sg_reload.rfa", "tech_sg_run.rfa",
        "tech_sg_stand.rfa", "tech_sg_walk.rfa", "tech_smc_crouch.rfa", "tech_smc_crouch_walk.rfa",
        "tech_smc_fire_reload.rfa", "tech_smc_stand.rfa", "tech_smc_walk.rfa", "tech_SR_crouch.rfa",
        "tech_SR_crouch_walk.rfa", "tech_SR_fire.rfa", "tech_SR_reload.rfa", "tech_SR_run.rfa",
        "tech_SR_stand.rfa", "tech_SR_walk.rfa", "Tech_swim_stand.rfa", "Tech_swim_walk.rfa",
    ],
    "admin_male2.v3c": [  # MP: fat_admin / multi_civilian, 135 anims
        "adm2_cower.rfa", "adm2_death_chest_forwards.rfa", "adm2_death_generic.rfa", "adm2_flinch_back.rfa",
        "adm2_flinch_front.rfa", "adm2_flinch_leg_left.rfa", "adm2_flinch_leg_right.rfa", "adm2_idle.rfa",
        "adm2_run.rfa", "adm2_run_flail.rfa", "adm2_run_flee.rfa", "adm2_stand.rfa",
        "adm2_talk.rfa", "adm2_talk_short.rfa", "adm2_walk.rfa", "tech01_blast_back.rfa",
        "tech01_blast_forwards.rfa", "tech01_corpse_carry.rfa", "tech01_crouch.rfa", "tech01_death_corpse_drop.rfa",
        "tech01_death_crouch.rfa", "tech01_death_generic.rfa", "tech01_death_head_back.rfa", "tech01_death_head_fore.rfa",
        "tech01_death_leg_L.rfa", "tech01_death_leg_R.rfa", "tech01_death_spin_fall_L.rfa", "tech01_death_torso_forward.rfa",
        "tech01_flinch.rfa", "tech01_flinch_back.rfa", "tech01_flinch_leg_L.rfa", "tech01_flinch_leg_R.rfa",
        "tech01_freefall.rfa", "tech01_hit_alarm.rfa", "tech_12mm_crouch.rfa", "tech_12mm_crouch_walk.rfa",
        "tech_12mm_fire.rfa", "tech_12mm_reload.rfa", "tech_12mm_run.rfa", "tech_12mm_stand.rfa",
        "tech_12mm_walk.rfa", "tech_ar_crouch.rfa", "tech_ar_crouch_walk.rfa", "tech_ar_fire.rfa",
        "tech_ar_reload.rfa", "tech_ar_run.rfa", "tech_ar_stand.rfa", "tech_ar_walk.rfa",
        "tech_ft_crouch.rfa", "tech_ft_crouch_walk.rfa", "tech_ft_fire.rfa", "Tech_FT_fire_ALT.rfa",
        "tech_ft_reload.rfa", "tech_ft_run.rfa", "tech_ft_stand.rfa", "tech_ft_walk.rfa",
        "tech_gren_attack.rfa", "tech_gren_crouch.rfa", "tech_gren_crouch_walk.rfa", "tech_gren_run.rfa",
        "tech_gren_stand.rfa", "tech_gren_throw.rfa", "tech_gren_throw_alt.rfa", "tech_gren_walk.rfa",
        "tech_hmac_crouch.rfa", "tech_hmac_crouch_walk.rfa", "tech_hmac_fire.rfa", "tech_hmac_reload.rfa",
        "tech_hmac_run.rfa", "tech_hmac_stand.rfa", "tech_hmac_walk.rfa", "tech_mp_crouch.rfa",
        "tech_mp_crouch_walk.rfa", "tech_mp_fire.rfa", "tech_mp_reload.rfa", "tech_mp_run.rfa",
        "tech_mp_stand.rfa", "tech_mp_walk.rfa", "tech_rc_toss.rfa", "tech_RL_crouch.rfa",
        "tech_RL_crouch_walk.rfa", "tech_RL_fire.rfa", "tech_RL_reload.rfa", "tech_RL_run.rfa",
        "tech_RL_stand.rfa", "tech_RL_walk.rfa", "tech_rr_crouch.rfa", "tech_rr_crouch_walk.rfa",
        "tech_rr_reload.rfa", "tech_rr_run.rfa", "tech_rr_stand.rfa", "tech_rr_walk.rfa",
        "tech_rs_attack.rfa", "tech_rs_attack_alt.rfa", "tech_rs_crouch.rfa", "tech_rs_crouch_walk.rfa",
        "tech_rs_reload.rfa", "tech_rs_run.rfa", "tech_rs_stand.rfa", "tech_rs_walk.rfa",
        "tech_rshield_crouch.rfa", "tech_rshield_crouch_walk.rfa", "tech_rshield_fire.rfa", "tech_rshield_run.rfa",
        "tech_rshield_stand.rfa", "tech_rshield_walk.rfa", "tech_sar_crouch.rfa", "tech_sar_crouch_walk.rfa",
        "tech_sar_fire.rfa", "tech_sar_reload.rfa", "tech_sar_run.rfa", "tech_sar_stand.rfa",
        "tech_sar_walk.rfa", "tech_sg_crouch.rfa", "tech_sg_crouch_walk.rfa", "tech_sg_fire.rfa",
        "tech_sg_fire_auto.rfa", "tech_sg_reload.rfa", "tech_sg_run.rfa", "tech_sg_stand.rfa",
        "tech_sg_walk.rfa", "tech_smc_crouch.rfa", "tech_smc_crouch_walk.rfa", "tech_smc_fire_reload.rfa",
        "tech_smc_stand.rfa", "tech_smc_walk.rfa", "tech_SR_crouch.rfa", "tech_SR_crouch_walk.rfa",
        "tech_SR_fire.rfa", "tech_SR_reload.rfa", "tech_SR_run.rfa", "tech_SR_stand.rfa",
        "tech_SR_walk.rfa", "Tech_swim_stand.rfa", "Tech_swim_walk.rfa",
    ],
}


def _lookup_required_anims(model_filename):
    """Look up required animations for a model from the stock RF database.
    Merges SP (_RF_ANIM_DB) and MP (_RF_MP_ANIM_DB) animations for characters
    that appear in both. Returns deduplicated list of .rfa filenames."""
    key = os.path.basename(model_filename).lower()

    collected = []
    seen = set()

    def add_from(db, k):
        for anim in db.get(k, []):
            lc = anim.lower()
            if lc not in seen:
                seen.add(lc)
                collected.append(anim)

    # Exact match in both DBs
    add_from(_RF_ANIM_DB, key)
    add_from(_RF_MP_ANIM_DB, key)

    # Try .vcm/.v3d → .v3c variants
    if not collected:
        for ext in ['.vcm', '.v3d']:
            alt = key.replace(ext, '.v3c')
            add_from(_RF_ANIM_DB, alt)
            add_from(_RF_MP_ANIM_DB, alt)
            if collected:
                break

    return collected


# ═══════════════════════════════════════════════════════════════════════════════
#  V3C EXPORT
# ═══════════════════════════════════════════════════════════════════════════════

def _pad16(buf):
    """Pad bytearray to 16-byte alignment."""
    rem = len(buf) % 16
    if rem:
        buf += b'\x00' * (16 - rem)
    return buf


# RF keeps 7 texture slots per LOD mesh (VifMesh::tex_ids[7] / tex_handles[7]) and
# each batch's texture index picks one. An entity skin (entity.tbl $Skin) swaps
# the textures by material number; this exporter writes one material per slot, so
# skin order = slot order.
RF_MAX_TEXTURE_SLOTS = 7
# Texture names sit in 32-byte fields: 31 characters including '.tga'.
RF_MAX_TEX_NAME_LEN = 31
# Chunk byte sizes are uint16 fields: positions nv*12, triangles nt*8.
MAX_CHUNK_VERTS = 5400
MAX_CHUNK_TRIS = 8000
# Corner normals closer than this (cos ~1.1°) count as one smooth vertex
NORMAL_MERGE_DOT = 0.9998
# Stock RF meshes carry 0x01 on every material; 0x08 marks alpha.
RF_MAT_BASE = 0x01
RF_MAT_ALPHA = 0x08


def _material_uses_alpha(mat):
    """True when the material cuts out or blends with its texture's alpha.
    Blender 4.2+ gives every new material 'Dithered', so that alone means nothing."""
    if not mat:
        return False
    if hasattr(mat, 'surface_render_method'):
        if mat.surface_render_method == 'BLENDED':
            return True
    elif getattr(mat, 'blend_method', 'OPAQUE') in ('CLIP', 'HASHED', 'BLEND'):
        return True
    if mat.use_nodes and mat.node_tree:
        for node in mat.node_tree.nodes:
            if node.type == 'TEX_IMAGE' and node.outputs.get('Alpha') and node.outputs['Alpha'].is_linked:
                return True
    return False


def _material_rf_flags(mat):
    """V3D material flags. Flags read from an imported V3C (e.g. 0x10 on stock visors)
    are kept; the alpha bit follows the material."""
    flags = RF_MAT_BASE
    if mat is not None and 'rf_mat_flags' in mat:
        flags = int(mat['rf_mat_flags'])
    if _material_uses_alpha(mat):
        flags |= RF_MAT_ALPHA
    return flags


def _material_tex_name(mat):
    """The texture name the V3C writes for a material: its Base Color image's name,
    else the material's own name, always as '<name>.tga'."""
    if not mat:
        return 'default.tga'
    img = _material_base_color_image(mat)
    return _normalize_tex_name(img.name if img else mat.name)


def _used_material_indices(mesh):
    """Material indices that at least one face uses, ascending."""
    if not mesh.polygons:
        return []
    attr = mesh.attributes.get('material_index')
    if attr is None:
        return [0]
    vals = [0] * len(mesh.polygons)
    attr.data.foreach_get('value', vals)
    return sorted(set(vals))


def _texture_slots(mesh_objs):
    """The LOD texture slots an export of these meshes writes.

    One slot per distinct texture (name, case-insensitive, plus material flags),
    in the order the parts' material slots use them. Returns (slots, slot_of):
    slots is a list of {'name', 'flags', 'image', 'materials'}; slot_of maps
    (object name, material index) to a slot number."""
    slots = []
    key_to_slot = {}
    slot_of = {}
    for obj in mesh_objs:
        mslots = obj.material_slots
        used = _used_material_indices(obj.data)
        # An imported RF mesh keeps every material in its own place, used or not:
        # skins count materials by number
        original = bool(obj.get('rf_original_mesh'))
        if original:
            used = sorted(set(used) | set(range(len(mslots))))
        for mi in used:
            mat = mslots[mi].material if mi < len(mslots) else None
            name = _material_tex_name(mat)
            flags = _material_rf_flags(mat)
            key = (obj.name, mi) if original else (name.lower(), flags)
            si = key_to_slot.get(key)
            if si is None:
                si = len(slots)
                key_to_slot[key] = si
                slots.append({'name': name, 'flags': flags,
                              'image': _material_base_color_image(mat) if mat else None,
                              'materials': []})
            if mat and mat not in slots[si]['materials']:
                slots[si]['materials'].append(mat)
            slot_of[(obj.name, mi)] = si
    return slots, slot_of


def _slot_problem(slot):
    """('ERROR' | 'WARNING', text) for one texture slot, or None."""
    name = slot['name']
    if len(name) > RF_MAX_TEX_NAME_LEN:
        return 'ERROR', f"name is {len(name)} characters, RF allows {RF_MAX_TEX_NAME_LEN} with .tga"
    if not name.isascii():
        return 'ERROR', "name has non-ASCII characters"
    img = slot['image']
    if img is None:
        return 'WARNING', "colour only: Convert makes a texture"
    w, h = img.size[0], img.size[1]
    if not w or not h:
        return 'WARNING', "image file not found: Find Textures, or Replace Image"
    if (w & (w - 1)) or (h & (h - 1)):
        return 'WARNING', f"{w}x{h}: Convert resizes it to a power of two"
    if ' ' in name:
        return 'WARNING', "name has spaces"
    return None


def _texture_slot_errors(slots):
    """Problems that stop an export."""
    errors = []
    if len(slots) > RF_MAX_TEXTURE_SLOTS:
        errors.append(f"{len(slots)} textures, RF allows {RF_MAX_TEXTURE_SLOTS} per character. "
                      "Give parts the same image, or use Combine Textures")
    for i, s in enumerate(slots):
        p = _slot_problem(s)
        if p and p[0] == 'ERROR':
            errors.append(f"Texture {i} '{s['name']}': {p[1]}")
    return errors


def _corner_normals(mesh):
    """Per-corner normals as Blender shades them (custom normals, sharp edges, flat faces)."""
    n = len(mesh.loops)
    flat = [0.0] * (n * 3)
    if hasattr(mesh, 'corner_normals'):  # Blender 4.1+
        mesh.corner_normals.foreach_get('vector', flat)
    else:
        mesh.calc_normals_split()
        mesh.loops.foreach_get('normal', flat)
    return [Vector(flat[i * 3:i * 3 + 3]) for i in range(n)]


def _vertex_bone_links(obj, mesh, bone_idx):
    """Per-vertex (weights, bones) bytes for RF: top 4 RF-bone influences, normalized
    to 255. Vertices with no RF bone weight get no bones (0xFF) and weight 0."""
    group_bone = {vg.index: bone_idx.get(vg.name, -1) for vg in obj.vertex_groups}
    links = []
    unweighted = 0
    for v in mesh.vertices:
        vg_weights = []
        for g in v.groups:
            bi = group_bone.get(g.group, -1)
            if bi >= 0 and g.weight > 0.001:
                vg_weights.append((bi, g.weight))
        vg_weights.sort(key=lambda x: -x[1])
        vg_weights = vg_weights[:4]

        # Convert to 0-255 byte range, normalized to sum=255
        # Redux normalizes: divide by sum, multiply by 255, adjust slot 0
        byte_bones = [0xFF, 0xFF, 0xFF, 0xFF]  # 0xFF = unused (Redux/stock convention)
        byte_weights = [0, 0, 0, 0]
        if vg_weights:
            w_sum = sum(w for _, w in vg_weights) or 1.0
            for wi, (bi, w) in enumerate(vg_weights):
                byte_bones[wi] = min(bi, 255)
                byte_weights[wi] = max(1, min(255, int(round(w / w_sum * 255.0))))
            # Adjust slot 0 so sum is exactly 255
            bw_sum = sum(byte_weights)
            if bw_sum > 0 and bw_sum != 255:
                byte_weights[0] = max(1, min(255, byte_weights[0] + 255 - bw_sum))
        else:
            unweighted += 1
        links.append((tuple(byte_weights), tuple(byte_bones)))
    return links, unweighted


def _gather_chunks(parts, bone_names, slot_of, num_slots, smooth_normals=False):
    """Turn the exported parts into one RF chunk per texture slot.

    parts: (obj, mesh, matrix) per part; mesh is the data to write and matrix maps
    it into armature (RF model) space. Vertices split wherever UV or normal differ,
    so UV seams and hard edges survive. Returns (chunks in slot order, empty slots
    dropped, number of unweighted vertices)."""
    bone_idx = {name: i for i, name in enumerate(bone_names)}
    chunks = [{'slot': si, 'positions': [], 'normals': [], 'uvs': [], 'triangles': [],
               'bone_links': [], 'face_flags': []} for si in range(num_slots)]
    vert_maps = [{} for _ in range(num_slots)]
    unweighted = 0

    for pi, (obj, mesh, matrix) in enumerate(parts):
        mesh.calc_loop_triangles()
        uv_layer = mesh.uv_layers.active
        uv_data = uv_layer.data if uv_layer else None
        corner_n = None if smooth_normals else _corner_normals(mesh)
        nmat = matrix.to_3x3().inverted_safe().transposed()
        mirrored = matrix.determinant() < 0
        positions = [bl_to_rf_pos(matrix @ v.co) for v in mesh.vertices]
        links, part_unweighted = _vertex_bone_links(obj, mesh, bone_idx)
        unweighted += part_unweighted

        # Per material index: texture slot and double-sided flag (backface culling off)
        mslots = obj.material_slots
        fallback = min((si for (oname, _), si in slot_of.items() if oname == obj.name), default=0)
        mat_info = {}

        for tri in mesh.loop_triangles:
            mi = tri.material_index
            info = mat_info.get(mi)
            if info is None:
                mat = mslots[mi].material if mi < len(mslots) else None
                ds = 0x20 if (mat and not mat.use_backface_culling) else 0  # DOUBLE_SIDED
                info = mat_info[mi] = (slot_of.get((obj.name, mi), fallback), ds)
            si, face_flag = info
            ch = chunks[si]
            vmap = vert_maps[si]
            idx = []
            for li, vi in zip(tri.loops, tri.vertices):
                n = corner_n[li] if corner_n is not None else mesh.vertices[vi].normal
                n = (nmat @ n).normalized()
                if uv_data:
                    uv = uv_data[li].uv
                    rf_uv = (uv[0], 1.0 - uv[1])
                else:
                    rf_uv = (0.0, 0.0)
                # Corners of one vertex share an RF vertex when UVs match and normals
                # are within ~1° (Blender stores custom normals with a little noise)
                key = (pi, vi, round(rf_uv[0], 6), round(rf_uv[1], 6))
                local = None
                same = vmap.setdefault(key, [])
                for other_n, other_local in same:
                    if n.dot(other_n) > NORMAL_MERGE_DOT:
                        local = other_local
                        break
                if local is None:
                    local = len(ch['positions'])
                    same.append((n, local))
                    ch['positions'].append(positions[vi])
                    ch['normals'].append(bl_to_rf_pos(n))
                    ch['uvs'].append(rf_uv)
                    ch['bone_links'].append(links[vi])
                idx.append(local)
            # Blender CCW → RF CW (swap 1↔2); a mirrored transform already flips it
            a, b, c = idx
            ch['triangles'].append((a, b, c) if mirrored else (a, c, b))
            ch['face_flags'].append(face_flag)

    return [c for c in chunks if c['triangles']], unweighted


def _split_chunk(src):
    """Split a chunk that exceeds the uint16 size fields into chunks on the same slot."""
    out = []

    def new():
        return {'slot': src['slot'], 'positions': [], 'normals': [], 'uvs': [],
                'triangles': [], 'bone_links': [], 'face_flags': []}

    cur = new()
    remap = {}
    for tri, flag in zip(src['triangles'], src['face_flags']):
        new_verts = sum(1 for i in tri if i not in remap)
        if cur['triangles'] and (len(cur['positions']) + new_verts > MAX_CHUNK_VERTS
                                 or len(cur['triangles']) >= MAX_CHUNK_TRIS):
            out.append(cur)
            cur = new()
            remap = {}
        new_tri = []
        for i in tri:
            if i not in remap:
                remap[i] = len(cur['positions'])
                cur['positions'].append(src['positions'][i])
                cur['normals'].append(src['normals'][i])
                cur['uvs'].append(src['uvs'][i])
                cur['bone_links'].append(src['bone_links'][i])
            new_tri.append(remap[i])
        cur['triangles'].append(tuple(new_tri))
        cur['face_flags'].append(flag)
    if cur['triangles']:
        out.append(cur)
    return out


def _build_data_block(chunks, is_character, prop_points=None):
    """Build the V3C data block containing chunk headers + per-chunk vertex data.
    Returns (data_block bytes, chunk_infos list)."""
    if prop_points is None:
        prop_points = []

    db = bytearray()
    chunk_infos = []

    # ── Chunk headers (0x38 = 56 bytes each) ──
    for ci, chunk in enumerate(chunks):
        header = bytearray(0x38)
        # Offset 0x20: texture slot (index into the LOD texture list)
        struct.pack_into("<i", header, 0x20, chunk['slot'])
        db += header
    db = bytearray(_pad16(db))

    # ── Per-chunk vertex data ──
    for ci, chunk in enumerate(chunks):
        npos = len(chunk['positions'])
        nuvs = len(chunk['uvs'])
        ntris = len(chunk['triangles'])
        nweights = len(chunk['bone_links']) if is_character else 0

        # Positions
        for x, y, z in chunk['positions']:
            db += struct.pack("<3f", x, y, z)
        db = bytearray(_pad16(db))

        # Normals (same count as positions)
        for nx, ny, nz in chunk['normals']:
            db += struct.pack("<3f", nx, ny, nz)
        db = bytearray(_pad16(db))

        # UVs
        for u, v in chunk['uvs']:
            db += struct.pack("<2f", u, v)
        db = bytearray(_pad16(db))

        # Triangles (3 indices + 1 flags uint16 = 8 bytes each)
        for (i0, i1, i2), face_flags in zip(chunk['triangles'], chunk['face_flags']):
            db += struct.pack("<4H", i0, i1, i2, face_flags)
        db = bytearray(_pad16(db))

        # Samepos (cv * 2 bytes of zeros — Redux writes this, engine expects it)
        db += b'\x00' * (npos * 2)
        db = bytearray(_pad16(db))

        # Bone weights (4 bytes weights + 4 bytes bone indices = 8 per vert)
        if is_character and nweights > 0:
            for weights, bones in chunk['bone_links']:
                db += struct.pack("<4B", *weights)
                db += struct.pack("<4B", *bones)
            db = bytearray(_pad16(db))

        # Build chunk info: 7*uint16 + uint32 = 18 bytes
        # Byte size fields must include 16-byte alignment padding
        ci_vecs = _a16(npos * 12) if npos > 0 else 0
        ci_uvs = _a16(nuvs * 8) if nuvs > 0 else 0
        ci_facesalloc = _a16(ntris * 8) if ntris > 0 else 0
        ci_samepos = _a16(npos * 2) if npos > 0 else 0  # MUST be padded like all other alloc fields
        ci_wi = _a16(nweights * 8) if nweights > 0 else 0
        ci_rflags = 0x00518C41  # standard RF render flags (matches stock + Redux)
        chunk_infos.append(struct.pack("<7HI",
            npos,           # ci_verts (authoritative count)
            ntris,          # ci_faces
            ci_vecs,        # position byte size (padded)
            ci_facesalloc,  # triangle byte size (padded)
            ci_samepos,     # samepos byte size
            ci_wi,          # weight byte size (padded)
            ci_uvs,         # uv byte size (padded)
            ci_rflags       # render flags
        ))

    # ── Prop points (in data block) ──
    for pp in prop_points:
        # name: 0x44 bytes (68 bytes, null-padded)
        name_bytes = pp['name'].encode('ascii', errors='replace')[:0x43]
        db += name_bytes + b'\x00' * (0x44 - len(name_bytes))
        # quaternion (x,y,z,w)
        db += struct.pack("<4f", *pp['quat'])
        # position
        db += struct.pack("<3f", *pp['pos'])
        # parent bone
        db += struct.pack("<i", pp['parent_bone'])

    return bytes(db), chunk_infos


def _gather_scene_cspheres(arm_obj, bone_names):
    """Read collision sphere empties from the scene back to RF format."""
    cspheres = []
    for obj in arm_obj.children:
        if obj.type != 'EMPTY' or not obj.name.startswith('CS_'):
            continue
        name = obj.name[3:]  # strip 'CS_' prefix

        # Get parent bone index
        parent_bi = -1
        if obj.parent_type == 'BONE' and obj.parent_bone:
            if obj.parent_bone in bone_names:
                parent_bi = bone_names.index(obj.parent_bone)
            # Reverse the bone-tail offset compensation from import
            bone = arm_obj.data.bones.get(obj.parent_bone)
            bone_len = bone.length if bone else 0
            loc = (obj.location[0], obj.location[1] + bone_len, obj.location[2])
            rf_pos = bl_to_rf_pos(Vector(loc))
        else:
            rf_pos = bl_to_rf_pos(obj.location)

        cspheres.append({
            'name': name, 'parent_bone': parent_bi,
            'pos': list(rf_pos), 'radius': obj.empty_display_size
        })
    return cspheres


def _gather_scene_prop_points(arm_obj, bone_names):
    """Read prop point empties from the scene back to RF format."""
    prop_points = []
    for obj in arm_obj.children:
        if obj.type != 'EMPTY' or not obj.get('rf_prop_point'):
            continue
        name = obj.name[3:] if obj.name.startswith('PP_') else obj.name

        # Get parent bone index
        parent_bi = -1
        if obj.parent_type == 'BONE' and obj.parent_bone:
            if obj.parent_bone in bone_names:
                parent_bi = bone_names.index(obj.parent_bone)
            bone = arm_obj.data.bones.get(obj.parent_bone)
            bone_len = bone.length if bone else 0
            loc = (obj.location[0], obj.location[1] + bone_len, obj.location[2])
            rf_pos = bl_to_rf_pos(Vector(loc))
        else:
            rf_pos = bl_to_rf_pos(obj.location)

        # Convert orientation back to RF
        rf_quat = bl_to_rf_quat(obj.rotation_quaternion) if obj.rotation_mode == 'QUATERNION' \
            else bl_to_rf_quat(obj.rotation_euler.to_quaternion())

        prop_points.append({
            'name': name, 'pos': list(rf_pos),
            'quat': list(rf_quat), 'parent_bone': parent_bi
        })
    return prop_points


def _export_v3c(parts, slots, slot_of, sm_name, arm_obj, filepath, bones_data,
                cspheres_data=None, prop_points_data=None, smooth_normals=False):
    """Export mesh parts + armature as a V3C/V3M binary file.

    parts: (obj, mesh, matrix) per part (see _ExportParts); slots/slot_of from
    _texture_slots. Returns (verts, tris, unweighted vertex count)."""
    is_character = bool(bones_data)
    bone_names = [b['name'] for b in bones_data] if bones_data else []
    if cspheres_data is None:
        cspheres_data = []
    if prop_points_data is None:
        prop_points_data = []

    # Gather mesh chunks: one per texture slot
    chunks, unweighted = _gather_chunks(parts, bone_names, slot_of, len(slots), smooth_normals)
    if not chunks:
        raise ValueError("No mesh data to export")

    # Split chunks that exceed the uint16 byte-size fields; the pieces keep their slot
    split_chunks = []
    for chunk in chunks:
        if len(chunk['positions']) <= MAX_CHUNK_VERTS and len(chunk['triangles']) <= MAX_CHUNK_TRIS:
            split_chunks.append(chunk)
        else:
            split_chunks.extend(_split_chunk(chunk))
    chunks = split_chunks

    # Build data block
    data_block, chunk_infos = _build_data_block(chunks, is_character, prop_points_data)

    # Compute totals
    total_verts = sum(len(c['positions']) for c in chunks)
    total_tris = sum(len(c['triangles']) for c in chunks)
    num_chunks = len(chunks)

    # One material per texture slot, so material number = slot number (what skins index)
    materials = [s['name'] for s in slots]
    mat_flags = [s['flags'] for s in slots]
    tex_refs = [(si, s['name']) for si, s in enumerate(slots)]

    # ── Compute bounding box ──
    all_pos = []
    for c in chunks:
        all_pos.extend(c['positions'])
    if all_pos:
        mins = [min(p[i] for p in all_pos) for i in range(3)]
        maxs = [max(p[i] for p in all_pos) for i in range(3)]
        radius = max(math.sqrt(sum(p[i]**2 for i in range(3))) for p in all_pos)
    else:
        mins = maxs = [0, 0, 0]
        radius = 0

    # ═══ ASSEMBLE FILE ═══
    output = bytearray()

    # ── File header (40 bytes) ──
    sig = _V3C_SIG if is_character else _V3M_SIG
    output += struct.pack("<I", sig)
    output += struct.pack("<I", _V3D_VER)
    output += struct.pack("<I", 1)          # num_submeshes
    output += struct.pack("<I", total_verts)
    output += struct.pack("<I", total_tris)
    output += struct.pack("<I", 0)          # unk0
    output += struct.pack("<I", len(materials))
    output += struct.pack("<I", 0)          # unk1
    output += struct.pack("<I", 0)          # unk2
    output += struct.pack("<i", len(cspheres_data))

    # ── SUBM section header (size=0, parsed inline) ──
    output += struct.pack("<I", _SEC_SUBM)
    output += struct.pack("<I", 0)

    # Submesh header: name(24) + parent(24) + version(4) + num_lods(4)
    sm_name_b = (sm_name[:23]).encode('ascii', errors='replace')
    output += sm_name_b + b'\x00' * (24 - len(sm_name_b))
    parent_name = b'\x00' * 24  # empty string (stock convention)
    output += parent_name
    output += struct.pack("<i", 7)  # submesh version
    output += struct.pack("<i", 1)  # num_lods (single LOD)

    # LOD distance
    output += struct.pack("<f", 0.0)

    # Bounding: offset(12) + radius(4) + bboxmin(12) + bboxmax(12)
    output += struct.pack("<3f", 0.0, 0.0, 0.0)  # offset = zero (stock/Redux convention)
    output += struct.pack("<f", radius)
    output += struct.pack("<3f", *mins)
    output += struct.pack("<3f", *maxs)

    # ── LOD 0 ──
    lod_flags = LOD_CHAR if is_character else 0
    output += struct.pack("<I", lod_flags)
    output += struct.pack("<i", total_verts)
    output += struct.pack("<H", num_chunks)
    output += struct.pack("<i", len(data_block))

    # Data block
    output += data_block

    # unk1 after data block (Redux and stock files write -1)
    output += struct.pack("<i", -1)

    # Chunk infos
    for ci_bytes in chunk_infos:
        output += ci_bytes

    # Prop points count + texture count
    output += struct.pack("<i", len(prop_points_data))
    output += struct.pack("<i", len(tex_refs))

    # Texture references: id(1 byte) + null-terminated name
    for tex_id, tex_name in tex_refs:
        output += struct.pack("<B", tex_id)
        output += tex_name.encode('ascii', errors='replace') + b'\x00'

    # ── Materials ──
    output += struct.pack("<i", len(materials))
    for mi, mat_name in enumerate(materials):
        # diffuse texture (32 bytes)
        mat_bytes = mat_name.encode('ascii', errors='replace')[:31]
        output += mat_bytes + b'\x00' * (32 - len(mat_bytes))
        # emissive(4) + specular(4) + glossiness(4) + reflection(4)
        output += struct.pack("<4f", 0.0, 0.0, 0.0, 0.0)
        # reflection map (32 bytes)
        output += b'\x00' * 32
        # material flags
        output += struct.pack("<I", mat_flags[mi] if mi < len(mat_flags) else 0)

    # Unknown section after materials (Redux writes 1 entry: name + float)
    output += struct.pack("<i", 1)
    sm_name_unk = (sm_name[:23]).encode('ascii', errors='replace')
    output += sm_name_unk + b'\x00' * (24 - len(sm_name_unk))
    output += struct.pack("<f", 0.0)

    # ── CSPH sections (one per sphere) ──
    for cs in cspheres_data:
        output += struct.pack("<I", _SEC_CSPH)
        output += struct.pack("<I", 44)  # section size = one sphere
        cs_name = cs['name'].encode('ascii', errors='replace')[:23]
        output += cs_name + b'\x00' * (24 - len(cs_name))
        output += struct.pack("<i", cs['parent_bone'])
        output += struct.pack("<3f", *cs['pos'])
        output += struct.pack("<f", cs['radius'])

    # ── BONE section ──
    # Write the original V3C bone data (stored during import)
    # These MUST match what the RFA animations expect
    if bones_data and arm_obj:
        bone_data_size = 4 + len(bones_data) * (24 + 16 + 12 + 4)
        output += struct.pack("<I", _SEC_BONE)
        output += struct.pack("<I", bone_data_size)
        output += struct.pack("<I", len(bones_data))
        for b in bones_data:
            b_name = b['name'].encode('ascii', errors='replace')[:23]
            output += b_name + b'\x00' * (24 - len(b_name))
            output += struct.pack("<4f", *b['inv_bind_quat'])
            output += struct.pack("<3f", *b['inv_bind_pos'])
            output += struct.pack("<i", b['parent_index'])

    # ── End section marker ──
    output += struct.pack("<I", 0)  # section type = 0 (end)
    output += struct.pack("<I", 0)  # section size = 0

    with open(filepath, 'wb') as f:
        f.write(output)

    return total_verts, total_tris, unweighted


# ═══════════════════════════════════════════════════════════════════════════════
#  BLENDER OPERATORS
# ═══════════════════════════════════════════════════════════════════════════════

class RFCHAR_OT_ImportV3C(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.rf_v3c"
    bl_label = "Import RF Character Mesh"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".v3c"
    filter_glob: StringProperty(default="*.v3c;*.v3m", options={'HIDDEN'})

    import_armature: BoolProperty(name="Import Armature", default=True)
    import_cspheres: BoolProperty(name="Import Collision Spheres", default=True,
        description="Import hitbox collision spheres as empty objects parented to bones")
    import_prop_points: BoolProperty(name="Import Prop Points", default=True,
        description="Import attachment points (weapon, eye, flag, etc.) as empties")
    import_lod: EnumProperty(
        name="LOD",
        items=[('0', "LOD 0 (Highest)", ""), ('1', "LOD 1", ""), ('2', "LOD 2 (Lowest)", "")],
        default='0'
    )

    def execute(self, context):
        # Ensure we're in Object mode before importing (prevents crashes)
        try:
            if context.active_object and context.active_object.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
        except Exception:
            pass
        # Deselect all to prevent context conflicts
        try:
            bpy.ops.object.select_all(action='DESELECT')
        except Exception:
            pass

        try:
            v3c = parse_v3c(self.filepath)
        except Exception as e:
            self.report({'ERROR'}, f"V3C parse failed: {e}")
            return {'CANCELLED'}

        arm_obj = None
        bone_names = []
        if self.import_armature and v3c['is_character'] and v3c['bones']:
            arm_obj, bone_names = _import_armature(v3c)
            # Store bone data on armature for RFA import
            arm_obj['rf_bones'] = json.dumps([{
                'name': b['name'],
                'inv_bind_quat': list(b['inv_bind_quat']),
                'inv_bind_pos': list(b['inv_bind_pos']),
                'parent_index': b['parent_index']
            } for b in v3c['bones']])

        # Import LOD 0 mesh only (user works with this)
        _import_mesh(v3c, arm_obj, bone_names, lod_index=0)

        # Store lower LOD data on armature for round-trip export
        sm = v3c['submeshes'][0]
        num_lods = len(sm['lods'])
        if arm_obj and num_lods > 1:
            arm_obj['rf_lod_distances'] = json.dumps([l['distance'] for l in sm['lods']])
            # Store lower LOD raw chunk data for verbatim re-export
            lod_data = []
            for li in range(1, num_lods):
                lod = sm['lods'][li]
                lod_data.append({
                    'distance': lod['distance'],
                    'chunks': [{
                        'positions': c['positions'],
                        'normals': c['normals'],
                        'uvs': c['uvs'],
                        'triangles': c['triangles'],
                        'bone_links': [list(w) + list(b) for w, b in c['bone_links']],
                        'texture_index': c['texture_index'],
                    } for c in lod['chunks']],
                })
            arm_obj['rf_lower_lods'] = json.dumps(lod_data)

        # Collision spheres
        cs_count = 0
        if self.import_cspheres and arm_obj and v3c.get('cspheres'):
            cs_objs = _import_cspheres(v3c, arm_obj, bone_names)
            cs_count = len(cs_objs)
            # Store for future V3C export
            arm_obj['rf_cspheres'] = json.dumps([{
                'name': cs['name'], 'parent_bone': cs['parent_bone'],
                'pos': list(cs['pos']), 'radius': cs['radius']
            } for cs in v3c['cspheres']])

        # Prop points (dummies)
        pp_count = 0
        if self.import_prop_points and arm_obj:
            pp_objs = _import_prop_points(v3c, arm_obj, bone_names)
            pp_count = len(pp_objs)
            # Store for V3C export
            sm = v3c['submeshes'][0]
            lod = sm['lods'][0]
            pps = lod.get('prop_points', [])
            if pps:
                arm_obj['rf_prop_points'] = json.dumps([{
                    'name': pp['name'], 'pos': list(pp['pos']),
                    'quat': list(pp['quat']), 'parent_bone': pp['parent_bone']
                } for pp in pps])

        sm = v3c['submeshes'][0]
        lod = sm['lods'][0]
        tv = sum(len(c['positions']) for c in lod['chunks'])
        tt = sum(len(c['triangles']) for c in lod['chunks'])

        # Look up required animations from stock database
        auto_loaded = 0
        if arm_obj:
            req_anims = _lookup_required_anims(self.filepath)
            if req_anims:
                arm_obj['rf_required_anims'] = json.dumps(req_anims)
            # Store source filename for export default
            arm_obj['rf_source_file'] = os.path.basename(self.filepath)

            # Auto-load required animations from master folder (if configured)
            try:
                if _get_auto_load_enabled(context) and req_anims:
                    master_abs = _get_master_folder(context)
                    if master_abs and os.path.isdir(master_abs):
                        auto_loaded = _auto_load_anims_from_folder(
                            arm_obj, req_anims, master_abs)
                        if auto_loaded > 0:
                            arm_obj['rf_anim_folder'] = master_abs
                            context.scene['rf_last_anim_folder'] = master_abs
                            # Leave armature in rest pose — no active animation
                            if arm_obj.animation_data:
                                arm_obj.animation_data.action = None
            except Exception as e:
                print(f"[RF Character] Auto-load skipped: {e}")

        info = f"Imported '{sm['name']}': {tv} verts, {tt} tris, {len(v3c['bones'])} bones, {num_lods} LOD{'s' if num_lods > 1 else ''}"
        if cs_count:
            info += f", {cs_count} hitboxes"
        if pp_count:
            info += f", {pp_count} props"
        if arm_obj and arm_obj.get('rf_required_anims'):
            req = json.loads(arm_obj['rf_required_anims'])
            info += f", {len(req)} required anims"
        if auto_loaded:
            info += f"  ·  auto-loaded {auto_loaded} anims"
        self.report({'INFO'}, info)

        # Track recent files (scene-level, up to 10)
        try:
            recent = list(context.scene.get('rf_recent_v3c', []))
            abs_path = os.path.abspath(self.filepath)
            if abs_path in recent:
                recent.remove(abs_path)
            recent.insert(0, abs_path)
            context.scene['rf_recent_v3c'] = recent[:10]
        except Exception:
            pass

        return {'FINISHED'}


class RFCHAR_OT_ImportRFA(bpy.types.Operator, ImportHelper):
    bl_idname = "import_scene.rf_rfa"
    bl_label = "Import RF Animation (.rfa/.mvf)"
    bl_description = "Import one or more RF animation files. Hold Shift/Ctrl to multi-select"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".rfa"
    filter_glob: StringProperty(default="*.rfa;*.mvf", options={'HIDDEN'})

    files: CollectionProperty(type=bpy.types.OperatorFileListElement)
    directory: StringProperty(subtype='DIR_PATH')

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            self.report({'ERROR'}, "No RF armature found. Import V3C first.")
            return {'CANCELLED'}

        rf_bones_json = arm_obj.get('rf_bones')
        if not rf_bones_json:
            self.report({'ERROR'}, "No RF bone data found on armature. Import V3C first.")
            return {'CANCELLED'}
        bones_data = json.loads(rf_bones_json)
        for b in bones_data:
            b['inv_bind_quat'] = tuple(b['inv_bind_quat'])
            b['inv_bind_pos'] = tuple(b['inv_bind_pos'])

        # Build file list (single or multi-select)
        if self.files:
            filepaths = [os.path.join(self.directory, f.name) for f in self.files if f.name]
        else:
            filepaths = [self.filepath]

        imported = 0
        failed = 0
        for fp in filepaths:
            anim_name = os.path.splitext(os.path.basename(fp))[0]
            try:
                rfa = parse_rfa(fp)
                _import_rfa(rfa, arm_obj, bones_data, anim_name)
                # Always stash to NLA so animations persist through Rest Pose
                action = arm_obj.animation_data.action
                if action:
                    track = arm_obj.animation_data.nla_tracks.new()
                    track.name = action.name
                    start = int(action.frame_range[0])
                    strip = track.strips.new(action.name, start, action)
                    track.mute = True
                    arm_obj.animation_data.action = None
                imported += 1
            except Exception as e:
                self.report({'WARNING'}, f"Failed '{anim_name}': {e}")
                failed += 1

        # Leave armature in rest pose after loading — don't auto-activate any anim
        if imported > 0 and arm_obj.animation_data:
            try:
                arm_obj.animation_data.action = None
                for track in arm_obj.animation_data.nla_tracks:
                    track.mute = True
                for pb in arm_obj.pose.bones:
                    pb.rotation_quaternion = (1, 0, 0, 0)
                    pb.location = (0, 0, 0)
                    pb.scale = (1, 1, 1)
                context.scene.frame_set(context.scene.frame_current)
            except Exception:
                pass

        if imported == 1:
            self.report({'INFO'}, f"Imported '{os.path.splitext(os.path.basename(filepaths[0]))[0]}'")
        else:
            msg = f"Imported {imported} animation{'s' if imported != 1 else ''}"
            if failed:
                msg += f", {failed} failed"
            self.report({'INFO'}, msg)
        return {'FINISHED'}


# ═══════════════════════════════════════════════════════════════════════════════
#  PANEL: ANIMATION FILE LIST ITEM
# ═══════════════════════════════════════════════════════════════════════════════

class RFCHAR_AnimFileItem(bpy.types.PropertyGroup):
    name: StringProperty(name="Name")
    filepath: StringProperty(name="Path")
    selected: BoolProperty(name="Import", default=True)


class RFCHAR_UL_AnimList(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_property, index):
        row = layout.row(align=True)
        row.prop(item, "selected", text="")
        row.label(text=item.name)


# ═══════════════════════════════════════════════════════════════════════════════
#  PANEL: OPERATORS
# ═══════════════════════════════════════════════════════════════════════════════

def _auto_scan_dir(self, context):
    """Called when animation directory changes — auto-scan for files."""
    scn = context.scene
    anim_dir = bpy.path.abspath(scn.rfchar_anim_dir)
    scn.rfchar_anim_files.clear()
    if not anim_dir or not os.path.isdir(anim_dir):
        return
    for fn in sorted(os.listdir(anim_dir)):
        if fn.lower().endswith(('.rfa', '.mvf')):
            item = scn.rfchar_anim_files.add()
            item.name = os.path.splitext(fn)[0]
            item.filepath = os.path.join(anim_dir, fn)
            item.selected = True


class RFCHAR_OT_BrowseAnimFolder(bpy.types.Operator):
    bl_idname = "rfchar.browse_anim_folder"
    bl_label = "Batch Import Anims"
    bl_description = "Browse for a folder of .rfa/.mvf animation files to batch import"

    directory: StringProperty(subtype='DIR_PATH')

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        scn = context.scene
        scn.rfchar_anim_dir = self.directory
        # Auto-scan is triggered by the property update callback
        return {'FINISHED'}


class RFCHAR_OT_ImportSelectedAnims(bpy.types.Operator):
    bl_idname = "rfchar.import_selected_anims"
    bl_label = "Import Selected"
    bl_description = "Import checked animations onto the active armature"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        scn = context.scene
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            self.report({'ERROR'}, "No RF armature found. Import a V3C first.")
            return {'CANCELLED'}

        rf_bones_json = arm_obj.get('rf_bones')
        if not rf_bones_json:
            self.report({'ERROR'}, "No RF bone data. Import V3C first.")
            return {'CANCELLED'}
        bones_data = json.loads(rf_bones_json)
        for b in bones_data:
            b['inv_bind_quat'] = tuple(b['inv_bind_quat'])
            b['inv_bind_pos'] = tuple(b['inv_bind_pos'])

        imported = 0
        failed = 0
        for item in scn.rfchar_anim_files:
            if not item.selected:
                continue
            try:
                rfa = parse_rfa(item.filepath)
                _import_rfa(rfa, arm_obj, bones_data, item.name)
                action = arm_obj.animation_data.action
                if action:
                    track = arm_obj.animation_data.nla_tracks.new()
                    track.name = action.name
                    start = int(action.frame_range[0])
                    strip = track.strips.new(action.name, start, action)
                    track.mute = True
                    arm_obj.animation_data.action = None
                imported += 1
            except Exception as e:
                self.report({'WARNING'}, f"Failed '{item.name}': {e}")
                failed += 1

        # Leave armature in rest pose after loading — don't auto-activate any anim
        if imported > 0 and arm_obj.animation_data:
            try:
                arm_obj.animation_data.action = None
                for track in arm_obj.animation_data.nla_tracks:
                    track.mute = True
                for pb in arm_obj.pose.bones:
                    pb.rotation_quaternion = (1, 0, 0, 0)
                    pb.location = (0, 0, 0)
                    pb.scale = (1, 1, 1)
                context.scene.frame_set(context.scene.frame_current)
            except Exception:
                pass

        msg = f"Imported {imported} animation{'s' if imported != 1 else ''}"
        if failed:
            msg += f", {failed} failed"
        self.report({'INFO'}, msg)

        # Remember folder for future auto-loads
        if imported > 0:
            try:
                first_fp = next((i.filepath for i in scn.rfchar_anim_files if i.selected), None)
                if first_fp:
                    folder = os.path.dirname(first_fp)
                    if os.path.isdir(folder):
                        arm_obj['rf_anim_folder'] = folder
                        context.scene['rf_last_anim_folder'] = folder
            except Exception:
                pass

        return {'FINISHED'}


class RFCHAR_OT_SelectAllAnims(bpy.types.Operator):
    bl_idname = "rfchar.select_all_anims"
    bl_label = "All"
    bl_description = "Select all"

    def execute(self, context):
        for item in context.scene.rfchar_anim_files:
            item.selected = True
        return {'FINISHED'}


class RFCHAR_OT_DeselectAllAnims(bpy.types.Operator):
    bl_idname = "rfchar.deselect_all_anims"
    bl_label = "None"
    bl_description = "Deselect all"

    def execute(self, context):
        for item in context.scene.rfchar_anim_files:
            item.selected = False
        return {'FINISHED'}


class RFCHAR_OT_ClearAnimList(bpy.types.Operator):
    bl_idname = "rfchar.clear_anim_list"
    bl_label = "Clear"
    bl_description = "Clear the file list"

    def execute(self, context):
        context.scene.rfchar_anim_files.clear()
        context.scene.rfchar_anim_dir = ""
        return {'FINISHED'}


class RFCHAR_OT_SetActiveAction(bpy.types.Operator):
    bl_idname = "rfchar.set_active_action"
    bl_label = "Set Active Animation"
    bl_description = "Switch to this animation"

    action_name: StringProperty()

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            self.report({'ERROR'}, "No RF armature found. Import a V3C first.")
            return {'CANCELLED'}

        action = bpy.data.actions.get(self.action_name)
        if not action:
            self.report({'ERROR'}, f"Action '{self.action_name}' not found")
            return {'CANCELLED'}

        if not arm_obj.animation_data:
            arm_obj.animation_data_create()
        arm_obj.animation_data.action = action

        if hasattr(arm_obj.animation_data, 'action_slot') and hasattr(action, 'slots') and len(action.slots) > 0:
            arm_obj.animation_data.action_slot = action.slots[0]

        fr = action.frame_range
        context.scene.frame_start = int(fr[0])
        context.scene.frame_end = int(fr[1])
        context.scene.frame_set(int(fr[0]))
        return {'FINISHED'}


def _import_dae(filepath):
    """Import a COLLADA .dae (Blender 5 has no built-in importer).

    Each placed mesh becomes an object: node transforms (or a skin's bind shape),
    units and up axis are applied to the vertices, so objects come in upright in
    metres with no transform. UVs (first set), normals and textured materials
    (diffuse image, else diffuse colour) come along. Returns the new objects."""
    import xml.etree.ElementTree as ET
    from urllib.parse import unquote

    root = ET.parse(filepath).getroot()
    ns = root.tag.split('}')[0] + '}' if root.tag.startswith('{') else ''
    dae_dir = os.path.dirname(filepath)

    def q(tag):
        return ns + tag

    def ref(url):
        return (url or '').strip().lstrip('#')

    def floats(elem):
        return [float(v) for v in (elem.text or '').split()] if elem is not None else []

    by_id = {e.get('id'): e for e in root.iter() if e.get('id')}

    # COLLADA space -> Blender (Z up, metres)
    up, meter = 'Y_UP', 1.0
    asset = root.find(q('asset'))
    if asset is not None:
        ua = asset.find(q('up_axis'))
        if ua is not None and ua.text:
            up = ua.text.strip()
        un = asset.find(q('unit'))
        if un is not None:
            try:
                meter = float(un.get('meter', '1') or 1.0)
            except ValueError:
                meter = 1.0
    if up == 'Y_UP':
        axis = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
    elif up == 'X_UP':
        axis = Matrix(((0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 0), (0, 0, 0, 1)))
    else:
        axis = Matrix.Identity(4)
    to_blender = axis @ Matrix.Scale(meter, 4)

    def node_matrix(node):
        m = Matrix.Identity(4)
        for child in node:
            tag = child.tag[len(ns):]
            vals = floats(child)
            if tag == 'matrix' and len(vals) == 16:
                m = m @ Matrix((vals[0:4], vals[4:8], vals[8:12], vals[12:16]))
            elif tag == 'translate' and len(vals) == 3:
                m = m @ Matrix.Translation(vals)
            elif tag == 'rotate' and len(vals) == 4:
                m = m @ Matrix.Rotation(math.radians(vals[3]), 4, Vector(vals[:3]))
            elif tag == 'scale' and len(vals) == 3:
                m = m @ Matrix.Diagonal((vals[0], vals[1], vals[2], 1.0))
        return m

    def bound_materials(inst):
        out = {}
        for im in inst.iter(q('instance_material')):
            out[im.get('symbol')] = ref(im.get('target'))
        return out

    # Placed meshes: (geometry, matrix, symbol -> material id, name); skinned ones
    # get their matrix once every joint's place in the scene is known
    instances = []
    skinned = []
    node_world = {}   # node sid / id / name -> world matrix

    def walk(node, parent):
        world = parent @ node_matrix(node)
        for key in (node.get('sid'), node.get('id'), node.get('name')):
            if key and key not in node_world:
                node_world[key] = world
        name = node.get('name') or node.get('id') or 'DAE_Mesh'
        for child in node:
            tag = child.tag[len(ns):]
            if tag == 'instance_geometry':
                geom = by_id.get(ref(child.get('url')))
                if geom is not None:
                    instances.append((geom, world, bound_materials(child), name))
            elif tag == 'instance_controller':
                ctrl = by_id.get(ref(child.get('url')))
                skin = ctrl.find(q('skin')) if ctrl is not None else None
                if skin is not None:
                    geom = by_id.get(ref(skin.get('source')))
                    if geom is not None:
                        skinned.append((geom, skin, bound_materials(child), name))
            elif tag == 'instance_node':
                target = by_id.get(ref(child.get('url')))
                if target is not None:
                    walk(target, world)
            elif tag == 'node':
                walk(child, world)

    scene = root.find(q('scene'))
    ivs = scene.find(q('instance_visual_scene')) if scene is not None else None
    vscene = by_id.get(ref(ivs.get('url'))) if ivs is not None else None
    if vscene is None:
        lib = root.find(q('library_visual_scenes'))
        vscene = lib.find(q('visual_scene')) if lib is not None else None
    if vscene is not None:
        for node in vscene.findall(q('node')):
            walk(node, Matrix.Identity(4))

    def skin_matrix(skin):
        """Where a skinned mesh sits in its bind pose: a joint's scene transform times
        its inverse bind matrix, times the bind shape (the node holding the
        controller doesn't move it)."""
        bsm = floats(skin.find(q('bind_shape_matrix')))
        bind_shape = Matrix((bsm[0:4], bsm[4:8], bsm[8:12], bsm[12:16])) if len(bsm) == 16 else Matrix.Identity(4)
        joints = skin.find(q('joints'))
        names, inv_bind = [], []
        if joints is not None:
            for inp in joints.findall(q('input')):
                src = by_id.get(ref(inp.get('source')))
                if src is None:
                    continue
                if inp.get('semantic') == 'JOINT':
                    arr = src.find(q('Name_array'))
                    if arr is None:
                        arr = src.find(q('IDREF_array'))
                    names = (arr.text or '').split() if arr is not None else []
                elif inp.get('semantic') == 'INV_BIND_MATRIX':
                    inv_bind = floats(src.find(q('float_array')))
        for i, jname in enumerate(names):
            jw = node_world.get(jname)
            if jw is not None and len(inv_bind) >= 16 * (i + 1):
                v = inv_bind[16 * i:16 * i + 16]
                return jw @ Matrix((v[0:4], v[4:8], v[8:12], v[12:16])) @ bind_shape
        return bind_shape

    for geom, skin, symbols, name in skinned:
        instances.append((geom, skin_matrix(skin), symbols, name))
    if not instances:
        lib = root.find(q('library_geometries'))
        for geom in (lib.findall(q('geometry')) if lib is not None else []):
            instances.append((geom, Matrix.Identity(4), {}, geom.get('name') or geom.get('id') or 'DAE_Mesh'))

    # ── materials ──
    def image_path(img_id):
        img = by_id.get(img_id)
        if img is None:
            return None
        init = img.find(q('init_from'))
        if init is None:
            return None
        inner = init.find(q('ref'))  # COLLADA 1.5
        text = (inner.text if inner is not None else init.text) or ''
        text = unquote(text.strip())
        for prefix in ('file:///', 'file://'):
            if text.lower().startswith(prefix):
                text = text[len(prefix):]
        candidates = [text, os.path.join(dae_dir, text), os.path.join(dae_dir, os.path.basename(text))]
        base = os.path.splitext(os.path.basename(text))[0]
        for ext in ('.png', '.tga', '.jpg', '.jpeg', '.dds', '.bmp'):
            candidates.append(os.path.join(dae_dir, base + ext))
        for c in candidates:
            if c and os.path.isfile(c):
                return c
        return text or None

    def effect_texture(mat_id):
        """(image path or None, diffuse colour or None) of a COLLADA material."""
        mat = by_id.get(mat_id)
        ie = mat.find(q('instance_effect')) if mat is not None else None
        eff = by_id.get(ref(ie.get('url'))) if ie is not None else None
        if eff is None:
            return None, None
        params = {p.get('sid'): p for p in eff.iter(q('newparam'))}
        slot = None
        for elem in eff.iter():
            if elem.tag in (q('phong'), q('lambert'), q('blinn'), q('constant')):
                slot = elem.find(q('diffuse'))
                if slot is None:
                    slot = elem.find(q('emission'))
                break
        if slot is None:
            return None, None
        colour = floats(slot.find(q('color'))) or None
        tex = slot.find(q('texture'))
        if tex is None:
            return None, colour
        img_id = tex.get('texture')
        sampler = params.get(img_id)
        if sampler is not None:
            src = sampler.find('.//' + q('source'))
            surface = params.get(src.text.strip()) if src is not None and src.text else None
            init = surface.find('.//' + q('init_from')) if surface is not None else None
            if init is not None and init.text:
                img_id = init.text.strip()
        return image_path(img_id), colour

    made_materials = {}

    def blender_material(mat_id, symbol):
        key = mat_id or symbol or 'default'
        if key in made_materials:
            return made_materials[key]
        elem = by_id.get(mat_id) if mat_id else None
        name = (elem.get('name') if elem is not None else None) or mat_id or symbol or 'DAE_Material'
        path, colour = effect_texture(mat_id) if mat_id else (None, None)
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        mat.use_backface_culling = False
        bsdf = mat.node_tree.nodes.get('Principled BSDF')
        if path:
            tex = mat.node_tree.nodes.new('ShaderNodeTexImage')
            tex.location = (-300, 300)
            try:
                tex.image = bpy.data.images.load(path, check_existing=True)
            except Exception:
                img = bpy.data.images.new(os.path.basename(path), 1, 1)
                img.filepath = path
                img.source = 'FILE'
                tex.image = img
            if bsdf:
                mat.node_tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
        elif colour and bsdf:
            bsdf.inputs['Base Color'].default_value = (colour + [1.0, 1.0, 1.0, 1.0])[:4]
        made_materials[key] = mat
        return mat

    # ── geometry ──
    def read_sources(mesh_elem):
        sources = {}
        for source in mesh_elem.findall(q('source')):
            fa = source.find(q('float_array'))
            if fa is None or not fa.text:
                continue
            stride = 3
            acc = source.find('.//' + q('accessor'))
            if acc is not None:
                stride = int(acc.get('stride', '3') or 3)
            sources[source.get('id', '')] = (floats(fa), stride)
        return sources

    created = []
    for geom, matrix, symbols, obj_name in instances:
        mesh_elem = geom.find(q('mesh'))
        if mesh_elem is None:
            continue
        sources = read_sources(mesh_elem)
        vert_inputs = {}
        vert_elem = mesh_elem.find(q('vertices'))
        if vert_elem is not None:
            for inp in vert_elem.findall(q('input')):
                vert_inputs[inp.get('semantic')] = ref(inp.get('source'))

        verts, normals, uvs, faces, face_mats = [], [], [], [], []
        mats = []
        vert_map = {}
        for prim in mesh_elem:
            kind = prim.tag[len(ns):]
            if kind not in ('triangles', 'polylist', 'polygons'):
                continue
            inputs = []
            uv_set = None
            for inp in prim.findall(q('input')):
                sem, off = inp.get('semantic'), int(inp.get('offset', '0'))
                src = ref(inp.get('source'))
                if sem == 'TEXCOORD':
                    s = int(inp.get('set', '0') or 0)
                    if uv_set is not None and s >= uv_set:
                        continue
                    uv_set = s
                    inputs = [i for i in inputs if i[0] != 'TEXCOORD']
                inputs.append((sem, src, off))
            stride = max((off for _, _, off in inputs), default=0) + 1
            pos = norm = uv = None
            for sem, src, off in inputs:
                if sem == 'VERTEX':
                    pos = (sources.get(vert_inputs.get('POSITION')), off)
                    if 'NORMAL' in vert_inputs and norm is None:
                        norm = (sources.get(vert_inputs['NORMAL']), off)
                    if 'TEXCOORD' in vert_inputs and uv is None:
                        uv = (sources.get(vert_inputs['TEXCOORD']), off)
                elif sem == 'NORMAL':
                    norm = (sources.get(src), off)
                elif sem == 'TEXCOORD':
                    uv = (sources.get(src), off)
            if pos is None or pos[0] is None:
                continue

            if kind == 'polygons':
                polys = [[int(v) for v in (p.text or '').split()] for p in prim.findall(q('p'))]
                polys += [[int(v) for v in (ph.find(q('p')).text or '').split()]
                          for ph in prim.findall(q('ph')) if ph.find(q('p')) is not None]
                counts = [len(p) // stride for p in polys]
                indices = [i for p in polys for i in p]
            else:
                indices = [int(v) for v in ' '.join(p.text or '' for p in prim.findall(q('p'))).split()]
                if kind == 'polylist':
                    counts = [int(v) for v in (prim.find(q('vcount')).text or '').split()]
                else:
                    counts = [3] * (len(indices) // (3 * stride))

            mat = blender_material(symbols.get(prim.get('material'), prim.get('material')), prim.get('material'))
            if mat not in mats:
                mats.append(mat)
            mi = mats.index(mat)

            ptr = 0
            for count in counts:
                face = []
                for _ in range(count):
                    pi = indices[ptr + pos[1]]
                    ni = indices[ptr + norm[1]] if norm and norm[0] else -1
                    ti = indices[ptr + uv[1]] if uv and uv[0] else -1
                    ptr += stride
                    key = (pi, ni, ti)
                    if key not in vert_map:
                        vert_map[key] = len(verts)
                        data, st = pos[0]
                        verts.append(Vector(data[pi * st:pi * st + 3]))
                        if ni >= 0:
                            data, st = norm[0]
                            normals.append(Vector(data[ni * st:ni * st + 3]))
                        if ti >= 0:
                            data, st = uv[0]
                            uvs.append((data[ti * st], data[ti * st + 1]))
                    face.append(vert_map[key])
                if len(set(face)) >= 3:
                    faces.append(face)
                    face_mats.append(mi)

        if not verts or not faces:
            continue

        m = to_blender @ matrix
        nm = m.to_3x3().inverted_safe().transposed()
        mirrored = m.determinant() < 0
        verts = [m @ v for v in verts]
        if mirrored:
            faces = [list(reversed(f)) for f in faces]

        mesh = bpy.data.meshes.new(obj_name)
        mesh.from_pydata([tuple(v) for v in verts], [], faces)
        for mat in mats:
            mesh.materials.append(mat)
        mesh.polygons.foreach_set('material_index', face_mats)
        mesh.polygons.foreach_set('use_smooth', [True] * len(mesh.polygons))
        if uvs and len(uvs) == len(verts):
            uv_layer = mesh.uv_layers.new(name="UVMap")
            uv_layer.data.foreach_set('uv', [c for l in mesh.loops for c in uvs[l.vertex_index]])
        if normals and len(normals) == len(verts):
            try:
                if hasattr(mesh, 'use_auto_smooth'):
                    mesh.use_auto_smooth = True
                mesh.normals_split_custom_set(
                    [tuple((nm @ normals[l.vertex_index]).normalized()) for l in mesh.loops])
            except Exception:
                pass
        mesh.validate(clean_customdata=False)
        mesh.update()

        obj = bpy.data.objects.new(obj_name, mesh)
        bpy.context.collection.objects.link(obj)
        created.append(obj)

    if not created:
        raise ValueError("No mesh geometry found in DAE file")
    return created


def _import_glm(filepath):
    """Import a Ghoul 2 .glm mesh file (Jedi Academy/Jedi Outcast) — mesh only, no skeleton required."""
    with open(filepath, 'rb') as f:
        data = f.read()

    # Header: ident(4) + version(4) + name(64) + animName(64) + animIndex(4) +
    #         numBones(4) + numLODs(4) + ofsLODs(4) + numSurfaces(4) +
    #         ofsSurfHierarchy(4) + ofsEnd(4) = 164 bytes
    HEADER_SIZE = 164

    ident = data[0:4]
    if ident != b'2LGM':
        raise ValueError(f"Not a GLM file (ident={ident})")

    num_bones = struct.unpack_from("<i", data, 140)[0]
    num_lods = struct.unpack_from("<i", data, 144)[0]
    ofs_lods = struct.unpack_from("<i", data, 148)[0]
    num_surfaces = struct.unpack_from("<i", data, 152)[0]
    ofs_end = struct.unpack_from("<i", data, 160)[0]

    # Surface data offsets table (starts right after header, one int per surface)
    # Values are relative to HEADER_SIZE (byte 164)
    sd_offsets = []
    for si in range(num_surfaces):
        sd_offsets.append(struct.unpack_from("<i", data, HEADER_SIZE + si * 4)[0])

    # Read surface hierarchy: name(64) + flags(4) + shader(64) + shaderIndex(4) + parent(4) + numChildren(4) + children(4*n)
    surf_names = []
    surf_shaders = []
    surf_flags = []
    for si in range(num_surfaces):
        pos = HEADER_SIZE + sd_offsets[si]
        s_name = data[pos:pos+64].split(b'\x00')[0].decode('ascii', errors='replace')
        s_flags = struct.unpack_from("<I", data, pos + 64)[0]
        s_shader = data[pos+68:pos+68+64].split(b'\x00')[0].decode('ascii', errors='replace')
        surf_names.append(s_name)
        surf_shaders.append(s_shader)
        surf_flags.append(s_flags)

    # Try to auto-load .skin file for texture mapping (surface_name → texture_path)
    skin_textures = {}
    glm_dir = os.path.dirname(filepath)

    # Search for any .skin file in the directory
    skin_files = []
    try:
        for f in os.listdir(glm_dir):
            if f.lower().endswith('.skin'):
                skin_files.append(f)
    except Exception:
        pass

    # Prefer model_default.skin, then any other
    skin_files.sort(key=lambda f: (0 if 'default' in f.lower() else 1, f))

    for skin_name in skin_files:
        skin_path = os.path.join(glm_dir, skin_name)
        try:
            with open(skin_path, 'r') as sf:
                for line in sf:
                    line = line.strip()
                    if ',' in line and not line.startswith('//'):
                        parts = line.split(',', 1)
                        surf = parts[0].strip()
                        tex = parts[1].strip()
                        if surf and tex:
                            skin_textures[surf] = tex
        except Exception:
            pass
        if skin_textures:
            break

    # Build a map of available texture files in the GLM directory
    dir_textures = {}  # lowercase basename (no ext) → full path
    try:
        for f in os.listdir(glm_dir):
            fl = f.lower()
            if fl.endswith(('.jpg', '.jpeg', '.png', '.tga', '.dds', '.bmp')):
                base = os.path.splitext(f)[0].lower()
                dir_textures[base] = os.path.join(glm_dir, f)
    except Exception:
        pass

    # Read LOD 0 surfaces
    lod_start = ofs_lods
    lod_ofs_end = struct.unpack_from("<i", data, lod_start)[0]

    # Surface offsets table: numSurfaces ints, right after ofsEnd
    # Offsets are relative to (lod_start + 4), i.e. after the ofsEnd field
    surf_offsets = []
    for si in range(num_surfaces):
        soff = struct.unpack_from("<i", data, lod_start + 4 + si * 4)[0]
        surf_offsets.append(soff)

    created_objects = []

    for si in range(num_surfaces):
      try:
        # Surface position: lod_start + 4 + surf_offsets[si]
        surf_start = lod_start + 4 + surf_offsets[si]

        # Bounds check
        if surf_start + 40 > len(data):
            continue

        # Surface header: ident(4) + index(4) + ofsHeader(4) + numVerts(4) + ofsVerts(4) +
        #   numTris(4) + ofsTris(4) + numBoneRefs(4) + ofsBoneRefs(4) + ofsEnd(4) = 40 bytes
        _ident = struct.unpack_from("<i", data, surf_start)[0]
        s_index = struct.unpack_from("<i", data, surf_start + 4)[0]
        s_num_verts = struct.unpack_from("<i", data, surf_start + 12)[0]
        s_ofs_verts = struct.unpack_from("<i", data, surf_start + 16)[0]
        s_num_tris = struct.unpack_from("<i", data, surf_start + 20)[0]
        s_ofs_tris = struct.unpack_from("<i", data, surf_start + 24)[0]
        s_ofs_end = struct.unpack_from("<i", data, surf_start + 36)[0]

        # Skip empty surfaces, tags (*prefix), stubs (3 verts), and placeholders
        s_name = surf_names[si] if si < len(surf_names) else f"surface_{si}"
        if s_num_verts <= 3 or s_num_tris <= 0:
            continue
        if s_name.startswith('*'):
            continue
        if 'stupidtriangle' in s_name.lower():
            continue

        # Vertices: normal(3f) + position(3f) + packed(I) + weights(4B) = 32 bytes each
        verts = []
        norms = []
        v_off = surf_start + s_ofs_verts
        if v_off + s_num_verts * 32 > len(data):
            continue  # vertex data out of bounds
        for vi in range(s_num_verts):
            nx, ny, nz = struct.unpack_from("<3f", data, v_off); v_off += 12
            px, py, pz = struct.unpack_from("<3f", data, v_off); v_off += 12
            v_off += 8  # skip packed bone data + weight bytes
            verts.append((px, py, pz))
            norms.append((nx, ny, nz))

        # UVs follow all vertices: 2f per vert
        uvs = []
        if v_off + s_num_verts * 8 <= len(data):
            for vi in range(s_num_verts):
                u, v = struct.unpack_from("<2f", data, v_off); v_off += 8
                uvs.append((u, v))

        # Triangles: 3 ints each
        faces = []
        t_off = surf_start + s_ofs_tris
        if t_off + s_num_tris * 12 <= len(data):
            for ti in range(s_num_tris):
                i0, i1, i2 = struct.unpack_from("<3i", data, t_off); t_off += 12
                faces.append((i2, i1, i0))  # flip winding CW→CCW

        if not verts or not faces:
            continue

        # Create Blender mesh
        mesh = bpy.data.meshes.new(s_name)
        mesh.from_pydata(verts, [], faces)
        mesh.validate(clean_customdata=False)

        # UVs
        if uvs:
            uv_layer = mesh.uv_layers.new(name="UVMap")
            for li, loop in enumerate(mesh.loops):
                vi = loop.vertex_index
                if vi < len(uvs):
                    u, v = uvs[vi]
                    uv_layer.data[li].uv = (u, 1.0 - v)

        # The file's normals on smooth faces (otherwise every face would be flat,
        # and export keeps flat faces as hard edges)
        mesh.polygons.foreach_set('use_smooth', [True] * len(mesh.polygons))
        try:
            if hasattr(mesh, 'use_auto_smooth'):
                mesh.use_auto_smooth = True
            mesh.normals_split_custom_set([norms[l.vertex_index] for l in mesh.loops])
        except Exception:
            pass

        # Material: prefer skin file texture, then shader, then directory texture match
        shader = ''
        if s_name in skin_textures:
            shader = skin_textures[s_name]
        elif si < len(surf_shaders) and surf_shaders[si] and surf_shaders[si] != '[nomaterial]':
            shader = surf_shaders[si]

        # Resolve texture path
        tex_path = None
        tex_display_name = s_name

        if shader:
            tex_display_name = os.path.splitext(os.path.basename(shader))[0]
            # Check if the shader path itself exists relative to GLM dir
            shader_basename = os.path.basename(shader)
            shader_no_ext = os.path.splitext(shader_basename)[0].lower()
            if shader_no_ext in dir_textures:
                tex_path = dir_textures[shader_no_ext]
            else:
                # Try full shader path relative to GLM dir
                for ext in ('.jpg', '.tga', '.png', '.dds', ''):
                    check = os.path.join(glm_dir, shader_basename if not ext else os.path.splitext(shader_basename)[0] + ext)
                    if os.path.exists(check):
                        tex_path = check
                        break

        # If no texture found from shader/skin, try matching surface name to files in directory
        if not tex_path:
            s_lower = s_name.lower()
            if s_lower in dir_textures:
                tex_path = dir_textures[s_lower]
                tex_display_name = os.path.splitext(os.path.basename(tex_path))[0]

        # Create material
        mat = bpy.data.materials.get(tex_display_name)
        if not mat:
            mat = bpy.data.materials.new(tex_display_name)
            mat.use_nodes = True
            nodes = mat.node_tree.nodes
            bsdf = nodes.get('Principled BSDF')
            if not bsdf:
                bsdf = nodes.new('ShaderNodeBsdfPrincipled')

            if tex_path or shader:
                tex_node = nodes.new('ShaderNodeTexImage')
                tex_node.location = (-300, 300)
                img = None
                if tex_path:
                    try:
                        img = bpy.data.images.load(tex_path)
                    except Exception:
                        pass
                if not img:
                    # Try finding in Blender's loaded images
                    for ext in ('.jpg', '.tga', '.png', '.dds', ''):
                        check_name = tex_display_name + ext if ext else tex_display_name
                        img = bpy.data.images.get(check_name)
                        if img:
                            break
                if not img:
                    fname = tex_display_name + '.jpg'
                    img = bpy.data.images.new(fname, width=1, height=1)
                    img.filepath = fname
                    img.source = 'FILE'
                tex_node.image = img
                mat.node_tree.links.new(tex_node.outputs['Color'], bsdf.inputs['Base Color'])
            mat.use_backface_culling = False
        mesh.materials.append(mat)

        mesh.update()

        obj = bpy.data.objects.new(s_name, mesh)
        bpy.context.collection.objects.link(obj)
        created_objects.append(obj)
      except Exception:
        continue

    if not created_objects:
        raise ValueError("No mesh surfaces found in GLM file")

    return created_objects


class RFCHAR_OT_ImportCustomMesh(bpy.types.Operator, ImportHelper):
    bl_idname = "rfchar.import_custom_mesh"
    bl_label = "Import Custom Mesh"
    bl_description = "Import a mesh file into the scene for binding to the RF armature"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".obj"
    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(
        default="*.obj;*.fbx;*.gltf;*.glb;*.stl;*.ply;*.dae;*.glm",
        options={'HIDDEN'}
    )

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        filepath = self.filepath
        if not filepath or not os.path.isfile(filepath):
            self.report({'ERROR'}, "No file selected")
            return {'CANCELLED'}
        ext = os.path.splitext(filepath)[1].lower()
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        before = set(context.scene.objects)

        try:
            if ext == '.obj':
                if hasattr(bpy.ops.wm, 'obj_import'):
                    bpy.ops.wm.obj_import(filepath=filepath)
                else:
                    bpy.ops.import_scene.obj(filepath=filepath)
            elif ext == '.fbx':
                bpy.ops.import_scene.fbx(filepath=filepath)
            elif ext in ('.gltf', '.glb'):
                bpy.ops.import_scene.gltf(filepath=filepath)
            elif ext == '.stl':
                if hasattr(bpy.ops.wm, 'stl_import'):
                    bpy.ops.wm.stl_import(filepath=filepath)
                else:
                    bpy.ops.import_mesh.stl(filepath=filepath)
            elif ext == '.ply':
                if hasattr(bpy.ops.wm, 'ply_import'):
                    bpy.ops.wm.ply_import(filepath=filepath)
                else:
                    bpy.ops.import_mesh.ply(filepath=filepath)
            elif ext == '.dae':
                # Try Blender's built-in first (Blender < 5.0), fall back to our parser
                try:
                    bpy.ops.wm.collada_import(filepath=filepath)
                except (AttributeError, RuntimeError):
                    _import_dae(filepath)
            elif ext == '.glm':
                _import_glm(filepath)
            else:
                self.report({'ERROR'}, f"Unsupported format: {ext}")
                return {'CANCELLED'}
        except Exception as e:
            self.report({'ERROR'}, f"Import failed: {e}")
            return {'CANCELLED'}

        # Leave just the new mesh parts selected, ready for Fit and Copy Weights
        new_meshes = sorted((o for o in context.scene.objects
                             if o not in before and o.type == 'MESH'), key=lambda o: o.name)
        if new_meshes:
            _select_only(context, new_meshes, new_meshes[0])
        self.report({'INFO'}, f"Imported '{os.path.basename(filepath)}': {len(new_meshes)} part"
                              f"{'s' if len(new_meshes) != 1 else ''} selected. Next: Auto Setup")
        return {'FINISHED'}


class RFCHAR_OT_FitToRFMesh(bpy.types.Operator):
    bl_idname = "rfchar.fit_to_rf_mesh"
    bl_label = "Fit to RF Mesh"
    bl_description = ("Only scale the selected parts to the RF character's height and stand them on "
                      "its spot, without turning them (Auto Align also turns them)")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        import numpy as np
        arm_obj = _find_rf_armature(context)
        original = _rf_original_mesh(arm_obj)
        if not original:
            self.report({'ERROR'}, "The RF mesh isn't in the scene. Import the V3C first")
            return {'CANCELLED'}
        targets = _custom_mesh_targets(context)
        if not targets:
            self.report({'ERROR'}, "Select your mesh parts first")
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        def bounds(objs):
            pts = []
            for o in objs:
                me = o.data
                if not me.vertices:
                    continue
                co = np.empty(len(me.vertices) * 3, dtype=np.float64)
                me.vertices.foreach_get('co', co)
                m = np.array(o.matrix_world)
                pts.append(co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3])
            if not pts:
                return None
            allp = np.vstack(pts)
            return Vector(allp.min(axis=0)), Vector(allp.max(axis=0))

        rf, mine = bounds([original]), bounds(targets)
        if not rf or not mine or mine[1].z - mine[0].z < 1e-6:
            self.report({'ERROR'}, "Your mesh has no height to fit")
            return {'CANCELLED'}
        scale = (rf[1].z - rf[0].z) / (mine[1].z - mine[0].z)
        foot = lambda b: Vector(((b[0].x + b[1].x) / 2, (b[0].y + b[1].y) / 2, b[0].z))
        fit = Matrix.Translation(foot(rf)) @ Matrix.Scale(scale, 4) @ Matrix.Translation(-foot(mine))
        # Parts whose parent is also selected follow their parent
        for o in [o for o in targets if o.parent not in targets]:
            o.matrix_world = fit @ o.matrix_world
        self.report({'INFO'}, f"Scaled by {scale:.3f} and stood on the RF character's spot")
        return {'FINISHED'}


def _custom_mesh_targets(context):
    """Meshes the weight tools work on: the selected meshes that aren't the
    imported RF ones, or the active one."""
    objs = [o for o in context.selected_objects
            if o.type == 'MESH' and not o.get('rf_original_mesh')]
    active = context.active_object
    if not objs and active and active.type == 'MESH' and not active.get('rf_original_mesh'):
        objs = [active]
    return objs


class _RestPose:
    """Show the armature in its rest pose for the duration, so weights are copied
    and computed against the bind shape rather than whatever pose is on screen."""

    def __init__(self, arm_obj):
        self.arm = arm_obj.data
        self.prev = arm_obj.data.pose_position

    def __enter__(self):
        if self.prev != 'REST':
            self.arm.pose_position = 'REST'
            bpy.context.view_layer.update()
        return self

    def __exit__(self, *exc):
        if self.prev != 'REST':
            self.arm.pose_position = self.prev
            bpy.context.view_layer.update()
        return False


def _bind_to_armature(obj, arm_obj, clean_old_rig=True):
    """Parent obj to the RF armature without moving it and leave it exactly one
    Armature modifier on that armature. With clean_old_rig, Armature modifiers for
    other rigs and vertex groups that aren't RF bones are removed. Returns the
    number of vertex groups removed."""
    if obj.parent != arm_obj:
        mw = obj.matrix_world.copy()
        obj.parent = arm_obj
        obj.parent_type = 'OBJECT'
        obj.matrix_parent_inverse.identity()
        obj.matrix_world = mw

    keep = None
    for m in [m for m in obj.modifiers if m.type == 'ARMATURE']:
        if m.object == arm_obj and keep is None:
            keep = m
        elif m.object == arm_obj or clean_old_rig:
            obj.modifiers.remove(m)
    if keep is None:
        keep = obj.modifiers.new(name='Armature', type='ARMATURE')
        keep.object = arm_obj
    keep.use_vertex_groups = True

    removed = 0
    if clean_old_rig:
        bone_names = {b.name for b in arm_obj.data.bones}
        for vg in list(obj.vertex_groups):
            if vg.name not in bone_names:
                obj.vertex_groups.remove(vg)
                removed += 1
    return removed


def _clean_rf_weights(obj, bone_names, max_influences=4, min_weight=0.001):
    """Make the viewport match the game: at most 4 RF-bone influences per vertex,
    normalized to 1, near-zero weights dropped. Returns (vertices changed,
    vertices with no RF bone weight). Object mode only."""
    bone_groups = {vg.index: vg for vg in obj.vertex_groups if vg.name in bone_names}
    changed = 0
    empty = 0
    for v in obj.data.vertices:
        ws = sorted(((g.group, g.weight) for g in v.groups if g.group in bone_groups),
                    key=lambda x: -x[1])
        keep = [(gi, w) for gi, w in ws[:max_influences] if w > min_weight]
        if not keep:
            if ws and ws[0][1] > 0.0:
                keep = [ws[0]]
            else:
                empty += 1
                continue
        total = sum(w for _, w in keep)
        new = {gi: w / total for gi, w in keep}
        old = dict(ws)
        if len(old) == len(new) and all(abs(old[gi] - w) < 1e-4 for gi, w in new.items()):
            continue
        for gi in old:
            if gi not in new:
                bone_groups[gi].remove([v.index])
        for gi, w in new.items():
            bone_groups[gi].add([v.index], w, 'REPLACE')
        changed += 1
    return changed, empty


def _select_only(context, objs, active):
    for o in context.selected_objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    context.view_layer.objects.active = active


class RFCHAR_OT_BindToArmature(bpy.types.Operator):
    bl_idname = "rfchar.bind_to_armature"
    bl_label = "Bind with Auto Weights"
    bl_description = (
        "Parent the selected meshes to the RF armature using Blender's automatic bone heat weights. "
        "Approximate, and it can fail on meshes made of separate pieces. Copy Weights from RF Mesh "
        "is the better choice when your mesh lines up with the RF character"
    )
    bl_options = {'REGISTER', 'UNDO'}

    clean_old_rig: BoolProperty(
        name="Remove old rig",
        description="Remove Armature modifiers for other rigs and vertex groups that aren't RF bones "
                    "(e.g. left over from an FBX)",
        default=True,
    )
    limit_weights: BoolProperty(
        name="Limit to 4 bones",
        description="Keep the 4 strongest RF bones per vertex and normalize, the way the game uses them",
        default=True,
    )

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            self.report({'ERROR'}, "No RF armature found. Import a V3C first.")
            return {'CANCELLED'}
        targets = _custom_mesh_targets(context)
        if not targets:
            self.report({'ERROR'}, "Select your mesh first (the RF mesh itself can't be bound again)")
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        bone_names = {b.name for b in arm_obj.data.bones}
        empty = 0
        with _RestPose(arm_obj):
            for t in targets:
                # Start from a clean slate so parent_set adds exactly one modifier
                if self.clean_old_rig:
                    for m in [m for m in t.modifiers if m.type == 'ARMATURE']:
                        t.modifiers.remove(m)
                if t.parent:
                    mw = t.matrix_world.copy()
                    t.parent = None
                    t.matrix_world = mw
            _select_only(context, targets + [arm_obj], arm_obj)
            bpy.ops.object.parent_set(type='ARMATURE_AUTO')
            for t in targets:
                _bind_to_armature(t, arm_obj, self.clean_old_rig)
                if self.limit_weights:
                    empty += _clean_rf_weights(t, bone_names)[1]
        _select_only(context, targets, targets[-1])

        names = ", ".join(t.name for t in targets[:3]) + ("..." if len(targets) > 3 else "")
        self.report({'INFO'}, f"Bound {names} to '{arm_obj.name}' with automatic weights")
        if empty:
            self.report({'WARNING'}, f"{empty} vertices got no weight. Use Check Weights")
        return {'FINISHED'}


# ═══════════════════════════════════════════════════════════════════════════════
#  AUTO SETUP: align, pose, weights and repair for a mesh of yours
#  (the math lives in rf_fit.py; this part reads and writes Blender data)
# ═══════════════════════════════════════════════════════════════════════════════

def _np_matrix(m):
    import numpy as np
    return np.array([list(row) for row in m], dtype=np.float64)


def _to_arm_space(arm_obj, obj):
    """Matrix taking obj's local coordinates into the armature's space."""
    return arm_obj.matrix_world.inverted_safe() @ obj.matrix_world


def _mesh_arrays(mesh, matrix):
    """(vertices, triangles, vertex normals, edges) of a mesh, with vertices and
    normals moved by matrix."""
    import numpy as np
    n = len(mesh.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get('co', co)
    nrm = np.empty(n * 3, dtype=np.float32)
    mesh.vertices.foreach_get('normal', nrm)
    mesh.calc_loop_triangles()
    tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get('vertices', tris)
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get('vertices', edges)
    M = _np_matrix(matrix)
    verts = co.astype(np.float64).reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
    N = np.linalg.inv(M[:3, :3]).T
    normals = nrm.astype(np.float64).reshape(-1, 3) @ N.T
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return (verts, tris.astype(np.int64).reshape(-1, 3), normals,
            edges.astype(np.int64).reshape(-1, 2))


def _open_edges(mesh):
    """Indices of the mesh's open edges: edges with a face on one side only."""
    import numpy as np
    if not len(mesh.edges) or not len(mesh.loops):
        return np.zeros(0, dtype=np.int64)
    li = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get('edge_index', li)
    return np.flatnonzero(np.bincount(li, minlength=len(mesh.edges)) == 1)


def _border_vertices(mesh):
    """Indices of the vertices on the mesh's open edges."""
    import numpy as np
    open_edges = _open_edges(mesh)
    if not len(open_edges):
        return open_edges
    ev = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get('vertices', ev)
    return np.unique(ev.reshape(-1, 2)[open_edges])


_ICONS = None


def _icon(name, fallback='NONE'):
    """name if this Blender has that icon, else fallback (a wrong icon name stops
    a whole panel from drawing)."""
    global _ICONS
    if _ICONS is None:
        try:
            _ICONS = set(bpy.types.UILayout.bl_rna.functions['operator'].parameters['icon']
                         .enum_items.keys())
        except Exception:
            _ICONS = set()
    return name if (not _ICONS or name in _ICONS) else fallback


def _read_rf_weights(obj, bone_names):
    """Dense (vertices, bones) weights of obj for the RF bones, in bone_names order."""
    import numpy as np
    col = {name: i for i, name in enumerate(bone_names)}
    gmap = {vg.index: col[vg.name] for vg in obj.vertex_groups if vg.name in col}
    W = np.zeros((len(obj.data.vertices), len(bone_names)))
    for v in obj.data.vertices:
        for g in v.groups:
            c = gmap.get(g.group)
            if c is not None:
                W[v.index, c] += g.weight
    return W


def _write_rf_weights(obj, W, bone_names, rows=None):
    """Write dense weights into obj's RF bone vertex groups. With rows, only those
    vertices change; otherwise every RF bone group is rebuilt."""
    import numpy as np
    if rows is None:
        for name in bone_names:
            vg = obj.vertex_groups.get(name)
            if vg is not None:
                obj.vertex_groups.remove(vg)
        groups = [obj.vertex_groups.new(name=name) for name in bone_names]
        rows = np.arange(len(W))
    else:
        groups = [obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
                  for name in bone_names]
        rows = np.asarray(rows)
        idx = [int(r) for r in rows]
        for vg in groups:
            vg.remove(idx)
    sub = W[rows]
    r, c = np.nonzero(sub > 0)
    for ri, ci in zip(r, c):
        groups[ci].add([int(rows[ri])], float(sub[ri, ci]), 'REPLACE')


class _RFRig:
    """The RF armature's bones and its imported mesh, in armature space."""

    def __init__(self, arm_obj, original):
        import numpy as np
        self.arm = arm_obj
        self.original = original
        bones = list(arm_obj.data.bones)
        self.bone_names = [b.name for b in bones]
        index = {b.name: i for i, b in enumerate(bones)}
        self.parents = np.array([index[b.parent.name] if b.parent else -1 for b in bones])
        self.heads = np.array([list(b.head_local) for b in bones], dtype=np.float64)
        self.tails = np.array([list(b.tail_local) for b in bones], dtype=np.float64)
        self.W = _read_rf_weights(original, self.bone_names)
        self.verts, self.tris, self.normals, _ = _mesh_arrays(
            original.data, _to_arm_space(arm_obj, original))
        self.h = rf_fit.height(self.verts)


def _parts_points(arm_obj, objs, count=4000):
    """Surface samples of all parts together, in armature space."""
    import numpy as np
    pts = []
    total = sum(max(len(o.data.polygons), 1) for o in objs)
    for o in objs:
        v, t, _, _ = _mesh_arrays(o.data, _to_arm_space(arm_obj, o))
        if not len(v):
            continue
        k = max(200, int(count * max(len(o.data.polygons), 1) / total))
        pts.append(rf_fit.sample_surface(v, t, k, seed=len(pts))[0] if len(t) else v)
    return np.vstack(pts) if pts else np.zeros((0, 3))


def _source_armatures(objs, rf_arm):
    """Armatures the parts came with (an FBX or glTF character's own rig)."""
    out = []
    for o in objs:
        found = [m.object for m in o.modifiers if m.type == 'ARMATURE' and m.object]
        p = o.parent
        while p:
            if p.type == 'ARMATURE':
                found.append(p)
            p = p.parent
        for a in found:
            if a != rf_arm and not a.get('rf_bones') and a not in out:
                out.append(a)
    return out


def _hide_unused_rigs(context, rigs):
    """Hide the rigs the parts came with once nothing uses them. Returns their names."""
    hidden = []
    for a in rigs:
        used = any(o.parent == a or any(m.type == 'ARMATURE' and m.object == a for m in o.modifiers)
                   for o in context.scene.objects if o.type == 'MESH')
        if used:
            continue
        try:
            a.hide_set(True)
            hidden.append(a.name)
        except RuntimeError:
            pass
    return hidden


def _move_parts(arm_obj, objs, M):
    """Apply an armature-space 4x4 (numpy) to the parts and to the rig they came
    with; whatever hangs under another moved object follows it."""
    A = arm_obj.matrix_world
    Mm = Matrix([list(row) for row in M])
    world = A @ Mm @ A.inverted_safe()
    movers = list(objs) + _source_armatures(objs, arm_obj)

    def follows(o):
        p = o.parent
        while p:
            if p in movers:
                return True
            p = p.parent
        return False

    for o in [o for o in movers if not follows(o)]:
        o.matrix_world = world @ o.matrix_world


def _fit_note(res):
    q = res['quality']
    note = f"Fit: {round(q['mesh_close'] * 100)}% of your mesh on the RF one"
    if res.get('ambiguous'):
        note += ". Check it faces forward (-Y)"
    return note


def _auto_align(context, rig, objs):
    pts = _parts_points(rig.arm, objs)
    if len(pts) == 0:
        raise ValueError("Your mesh has no vertices")
    rf_pts = rf_fit.sample_surface(rig.verts, rig.tris, 4000)[0]
    res = rf_fit.fit_rigid(pts, rf_pts)
    _move_parts(rig.arm, objs, res['matrix'])
    context.view_layer.update()
    rig.arm['rf_fit_note'] = _fit_note(res)
    return res


def _armature_is_posed(arm_obj):
    ident = Matrix.Identity(4)
    for pb in arm_obj.pose.bones:
        m = pb.matrix_basis
        if any(abs(m[i][j] - ident[i][j]) > 1e-5 for i in range(4) for j in range(4)):
            return True
    return False


def _clear_pose(arm_obj):
    for pb in arm_obj.pose.bones:
        pb.matrix_basis = Matrix.Identity(4)


def _pose_transforms(rig):
    """Per bone (A, c) of the armature's current pose, in armature space."""
    import numpy as np
    nb = len(rig.bone_names)
    A = np.zeros((nb, 3, 3))
    c = np.zeros((nb, 3))
    for i, name in enumerate(rig.bone_names):
        pb = rig.arm.pose.bones[name]
        T = _np_matrix(pb.matrix @ rig.arm.data.bones[name].matrix_local.inverted())
        A[i], c[i] = T[:3, :3], T[:3, 3]
    return A, c


def _apply_pose(context, rig, A, c):
    """Pose the armature so each bone deforms by (A, c)."""
    for i in rf_fit._bfs_order(rig.parents):
        name = rig.bone_names[i]
        T = Matrix.Identity(4)
        for r in range(3):
            for k in range(3):
                T[r][k] = A[i][r][k]
            T[r][3] = c[i][r]
        pb = rig.arm.pose.bones[name]
        pb.matrix = T @ rig.arm.data.bones[name].matrix_local
        context.view_layer.update()


def _match_pose(context, rig, objs, progress=None):
    """Bend the RF armature's limbs to the parts' pose. Returns the bent bones."""
    pts = _parts_points(rig.arm, objs, 6000)
    fp = rf_fit.fit_pose(rig.heads, rig.tails, rig.parents, rig.verts, rig.W, pts, rig.h,
                         rf_tris=rig.tris, stretch=False, progress=progress)
    if fp['moved']:
        A, c = rf_fit.bone_transforms(rig.heads, rig.parents, fp['deltas'])
        if rig.arm.data.pose_position != 'POSE':
            rig.arm.data.pose_position = 'POSE'
        _apply_pose(context, rig, A, c)
    return [(rig.bone_names[b], a) for b, a in fp['moved']]


def _parts_vertices(arm_obj, objs):
    """Every vertex of the parts, in armature space."""
    import numpy as np
    out = [_mesh_arrays(o.data, _to_arm_space(arm_obj, o))[0] for o in objs]
    out = [v for v in out if len(v)]
    return np.vstack(out) if out else np.zeros((0, 3))


def _fit_limbs(rig, objs, adjust=True, progress=None):
    """Work out how the RF skeleton has to change to lie in the parts: limbs bent
    to their pose and, with adjust, arms made longer or shorter to end where the
    parts' arms end and legs to stand where the parts stand. Nothing in the scene
    changes; Copy Weights uses the result and then brings your mesh back onto
    the real skeleton, which is what changes your mesh's proportions.

    Returns (bent [(bone, degrees)], lengths [(bone, factor for your mesh)],
    (A, c) or None)."""
    pts = _parts_points(rig.arm, objs, 20000)
    verts = _parts_vertices(rig.arm, objs)
    stance = rf_fit.leg_stance(verts, rig.verts, rig.h) if adjust and len(verts) else None
    fp = rf_fit.fit_pose(rig.heads, rig.tails, rig.parents, rig.verts, rig.W, pts, rig.h,
                         rf_tris=rig.tris, stretch=adjust, stance=stance,
                         target_verts=verts if len(verts) else None, progress=progress)
    bent = [(rig.bone_names[b], a) for b, a in fp['moved']]
    # The RF limb was stretched by f to reach your mesh's, so your mesh's limb
    # changes by 1/f when it is brought back to the real skeleton
    lengths = [(rig.bone_names[b], 1.0 / f) for b, f in fp['stretched']]
    if not bent and not lengths:
        return bent, lengths, None
    return bent, lengths, rf_fit.bone_transforms(
        rig.heads, rig.parents, fp['deltas'], fp['scales'], fp['axes'], fp['shift'])


def _nearest_on_surface(verts, tris, points):
    """(closest points, triangle index, surface normals) from a BVH of the surface."""
    import numpy as np
    from mathutils.bvhtree import BVHTree
    bvh = BVHTree.FromPolygons([tuple(p) for p in verts], [tuple(int(i) for i in t) for t in tris],
                               all_triangles=True)
    n = len(points)
    closest = np.zeros((n, 3))
    tri = np.zeros(n, dtype=np.int64)
    normal = np.zeros((n, 3))
    for i, p in enumerate(points):
        hit = bvh.find_nearest(Vector(p))
        if hit[0] is None:
            continue
        closest[i] = hit[0]
        normal[i] = hit[1]
        tri[i] = hit[2]
    return closest, tri, normal


def _set_part_coords(arm_obj, obj, fn):
    """Move obj's vertices (and every shape key) through fn, which takes and
    returns armature-space points."""
    import numpy as np
    M = _np_matrix(_to_arm_space(arm_obj, obj))
    Minv = np.linalg.inv(M)
    me = obj.data

    def through(co):
        p = co.astype(np.float64).reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        q = fn(p)
        return (q @ Minv[:3, :3].T + Minv[:3, 3]).ravel().astype(np.float32)

    n = len(me.vertices)
    if me.shape_keys:
        for kb in me.shape_keys.key_blocks:
            co = np.empty(n * 3, dtype=np.float32)
            kb.data.foreach_get('co', co)
            kb.data.foreach_set('co', through(co))
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get('co', co)
    me.vertices.foreach_set('co', through(co))
    me.update()


def _offset_part_coords(arm_obj, obj, idx, delta):
    """Shift the vertices idx of obj (and of its shape keys) by delta, given in
    armature space."""
    import numpy as np
    M = _np_matrix(_to_arm_space(arm_obj, obj))
    local = (np.asarray(delta) @ np.linalg.inv(M[:3, :3]).T).astype(np.float32)
    me = obj.data
    n = len(me.vertices)
    blocks = list(me.shape_keys.key_blocks) if me.shape_keys else []
    for data in [kb.data for kb in blocks] + [me.vertices]:
        co = np.empty(n * 3, dtype=np.float32)
        data.foreach_get('co', co)
        co = co.reshape(-1, 3)
        co[idx] += local
        data.foreach_set('co', co.ravel())
    me.update()


def _copy_weights(context, rig, objs, transforms=None, max_gap=0.05, rigid_small_parts=True,
                  clean_old_rig=True, progress=None):
    """Bind the parts and give them weights from the RF mesh's surface.

    All parts are handled as one mesh, with vertices that sit on each other
    counted as one, so both sides of every seam (between parts, or along split UV
    edges) get the same weights and can't come apart in game. With transforms
    (per bone (A, c): the RF skeleton bent or stretched to your mesh), the RF
    mesh is read in that shape and your parts are then moved back onto the real
    skeleton. Returns totals: matched, filled, rigid parts, old groups removed."""
    import numpy as np
    totals = {'matched': 0, 'filled': 0, 'rigid_parts': 0, 'removed_groups': 0, 'verts': 0}
    src = rig.verts
    A = c = None
    if transforms is not None:
        A, c = transforms
        src = rf_fit.deform(rig.verts, rig.W, A, c)
    parts = []
    offset = 0
    for o in objs:
        if o.data.users > 1:
            o.data = o.data.copy()
        totals['removed_groups'] += _bind_to_armature(o, rig.arm, clean_old_rig)
        v, _, nrm, edges = _mesh_arrays(o.data, _to_arm_space(rig.arm, o))
        if len(v):
            parts.append((o, v, nrm, edges + offset))
            offset += len(v)
    if not parts:
        return totals
    if progress:
        progress(1, 4)
    V = np.vstack([p[1] for p in parts])
    labels, Vw, Nw, Ew = rf_fit.weld(V, np.vstack([p[2] for p in parts]),
                                     np.vstack([p[3] for p in parts]), 1e-4 * rig.h)
    closest, tri, snrm = _nearest_on_surface(src, rig.tris, Vw)
    if progress:
        progress(2, 4)
    Ww, _, st = rf_fit.transfer_weights(
        rig.W, src, rig.tris, tri, closest, snrm, Vw, Nw, Ew, rig.h,
        max_gap=max_gap, rigid_size=0.05 if rigid_small_parts else 0.0)
    W = Ww[labels]
    if progress:
        progress(3, 4)
    offset = 0
    for o, v, _, _ in parts:
        Wo = W[offset:offset + len(v)]
        offset += len(v)
        _write_rf_weights(o, Wo, rig.bone_names)
        if A is not None:
            _set_part_coords(rig.arm, o, lambda p, Wo=Wo: rf_fit.undeform(p, Wo, A, c))
    totals['matched'] = st['matched']
    totals['filled'] = st['filled'] + st['unmatched_parts_vertices']
    totals['rigid_parts'] = st['rigid_parts']
    totals['verts'] = len(V)
    return totals


def _seal_parts(context, rig, objs, gap=0.0025, join=True, fill_sides=0):
    """Close the gaps between and inside the parts: vertices on open borders that
    lie within gap (share of the character's height) of each other become one.
    With join the parts are first made one mesh, so borders of different parts
    merge too (and shade smoothly); otherwise they are moved onto each other.
    With fill_sides, holes of up to that many edges get a face.
    Returns (parts, counts)."""
    import bmesh
    import numpy as np
    stats = {'joined': 0, 'welded': 0, 'snapped': 0, 'filled': 0, 'open_edges': 0}
    objs = list(objs)
    tol = gap * rig.h
    if join and len(objs) > 1:
        keep = max(objs, key=lambda o: len(o.data.vertices))
        count = len(objs)
        try:
            _select_only(context, objs, keep)
            if 'FINISHED' in bpy.ops.object.join():
                stats['joined'] = count
                objs = [keep]
        except RuntimeError:
            pass
    for o in objs:
        M = _np_matrix(_to_arm_space(rig.arm, o))
        scale = abs(float(np.linalg.det(M[:3, :3]))) ** (1.0 / 3.0) or 1.0
        me = o.data
        bm = bmesh.new()
        bm.from_mesh(me)
        changed = False
        border = [v for v in bm.verts if any(e.is_boundary for e in v.link_edges)]
        before = len(bm.verts)
        if len(border) > 1:
            bmesh.ops.remove_doubles(bm, verts=border, dist=tol / scale)
            if len(bm.verts) != before:
                stats['welded'] += before - len(bm.verts)
                changed = True
        if fill_sides:
            edges = [e for e in bm.edges if e.is_boundary]
            faces = len(bm.faces)
            if edges:
                bmesh.ops.holes_fill(bm, edges=edges, sides=fill_sides)
            if len(bm.faces) != faces:
                stats['filled'] += len(bm.faces) - faces
                changed = True
        if changed:
            bm.to_mesh(me)
            me.update()
        bm.free()

    if len(objs) > 1:
        # Parts kept apart: put the borders that meet exactly on each other
        chunks = []
        for o in objs:
            b = _border_vertices(o.data)
            if len(b):
                chunks.append((o, b, _mesh_arrays(o.data, _to_arm_space(rig.arm, o))[0][b]))
        if len(chunks) > 1:
            P = np.vstack([ch[2] for ch in chunks])
            labels = rf_fit.coincident_groups(P, tol)
            k = int(labels.max()) + 1
            cnt = np.bincount(labels, minlength=k)
            mean = np.stack([np.bincount(labels, weights=P[:, a], minlength=k)
                             for a in range(3)], axis=1) / cnt[:, None]
            target = mean[labels]
            move = (cnt[labels] > 1) & (np.linalg.norm(target - P, axis=1) > 1e-7 * rig.h)
            off = 0
            for o, b, v in chunks:
                m = move[off:off + len(b)]
                if m.any():
                    _offset_part_coords(rig.arm, o, b[m], (target[off:off + len(b)] - v)[m])
                    stats['snapped'] += int(m.sum())
                off += len(b)
    stats['open_edges'] = int(sum(len(_open_edges(o.data)) for o in objs))
    return objs, stats


def _seal_note(st):
    bits = []
    if st['joined']:
        bits.append(f"joined {st['joined']} parts")
    if st['welded']:
        bits.append(f"merged {st['welded']} border vertices")
    if st['snapped']:
        bits.append(f"moved {st['snapped']} border vertices onto each other")
    if st['filled']:
        bits.append(f"filled {st['filled']} holes")
    note = "Sealed: " + (", ".join(bits) if bits else "no gaps within reach")
    if st['open_edges']:
        note += f". {st['open_edges']} open edges left"
    return note


def _unify_seam_weights(rig, objs):
    """Give vertices that sit on each other the same weights (their average), so
    seams between parts and along split edges can't open when the character
    moves. Returns the number of vertices changed."""
    import numpy as np
    parts = []
    for o in objs:
        W = _read_rf_weights(o, rig.bone_names)
        if len(W) and W.any():
            parts.append((o, W, _mesh_arrays(o.data, _to_arm_space(rig.arm, o))[0]))
    if not parts:
        return 0
    V = np.vstack([p[2] for p in parts])
    W = np.vstack([p[1] for p in parts])
    labels = rf_fit.coincident_groups(V, 1e-4 * rig.h)
    k = int(labels.max()) + 1
    cnt = np.bincount(labels, minlength=k)
    if (cnt <= 1).all():
        return 0
    mean = np.zeros((k, W.shape[1]))
    np.add.at(mean, labels, W)
    mean = rf_fit.limit_weights(mean / cnt[:, None])
    target = mean[labels]
    differ = (cnt[labels] > 1) & (np.abs(target - W).max(axis=1) > 2e-3)
    fixed = 0
    off = 0
    for o, Wo, v in parts:
        rows = np.flatnonzero(differ[off:off + len(v)])
        if len(rows):
            _write_rf_weights(o, target[off:off + len(v)], rig.bone_names, rows=rows)
            fixed += len(rows)
        off += len(v)
    return fixed


def _flip_inside_out(context, rig, objs, h):
    """Flip the faces of loose parts whose faces point into the RF mesh instead of
    out of it. Returns the parts flipped."""
    import numpy as np
    flipped = []
    for o in objs:
        me = o.data
        v, t, _, edges = _mesh_arrays(me, _to_arm_space(rig.arm, o))
        if not len(me.polygons):
            continue
        labels = rf_fit.islands(len(v), edges)
        n = len(me.polygons)
        centers = np.empty(n * 3, dtype=np.float32)
        me.polygons.foreach_get('center', centers)
        pn = np.empty(n * 3, dtype=np.float32)
        me.polygons.foreach_get('normal', pn)
        centers, pn = centers.astype(np.float64), pn.astype(np.float64)
        M = _np_matrix(_to_arm_space(rig.arm, o))
        centers = centers.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        pn = pn.reshape(-1, 3) @ np.linalg.inv(M[:3, :3])
        pn /= np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-12)
        closest, _, snrm = _nearest_on_surface(rig.verts, rig.tris, centers)
        snrm /= np.maximum(np.linalg.norm(snrm, axis=1, keepdims=True), 1e-12)
        near = np.linalg.norm(centers - closest, axis=1) <= 0.05 * h
        opposite = np.einsum('ij,ij->i', pn, snrm) < -0.2
        first_vert = np.array([p.vertices[0] for p in me.polygons])
        face_island = labels[first_vert]
        flip = np.zeros(n, dtype=bool)
        for lab in np.unique(face_island):
            f = face_island == lab
            close = f & near
            if close.sum() >= 10 and opposite[close].mean() >= 0.7:
                flip |= f
        if not flip.any():
            continue
        # Select just the faces to flip (their vertices and edges too, so Edit Mode
        # doesn't widen or drop the selection)
        vsel = np.zeros(len(me.vertices), dtype=bool)
        for p in np.flatnonzero(flip):
            vsel[list(me.polygons[int(p)].vertices)] = True
        ev = np.empty(len(me.edges) * 2, dtype=np.int32)
        me.edges.foreach_get('vertices', ev)
        ev = ev.reshape(-1, 2)
        me.vertices.foreach_set('select', vsel.tolist())
        me.edges.foreach_set('select', (vsel[ev[:, 0]] & vsel[ev[:, 1]]).tolist())
        me.polygons.foreach_set('select', flip.tolist())
        _select_only(context, [o], o)
        bpy.ops.object.mode_set(mode='EDIT')
        context.tool_settings.mesh_select_mode = (False, False, True)
        bpy.ops.mesh.flip_normals()
        bpy.ops.mesh.select_all(action='DESELECT')
        bpy.ops.object.mode_set(mode='OBJECT')
        flipped.append(o.name)
    return flipped


def _clean_geometry(objs, h):
    """Delete loose vertices and edges (no faces) and collapse zero-size faces.
    Returns (loose removed, degenerate collapsed)."""
    import bmesh
    loose = degenerate = 0
    for o in objs:
        me = o.data
        bm = bmesh.new()
        bm.from_mesh(me)
        lv = [v for v in bm.verts if not v.link_faces]
        le = [e for e in bm.edges if not e.link_faces]
        changed = False
        if le:
            bmesh.ops.delete(bm, geom=le, context='EDGES')
            changed = True
        lv = [v for v in bm.verts if v.is_valid and not v.link_faces]
        if lv:
            bmesh.ops.delete(bm, geom=lv, context='VERTS')
            changed = True
        loose += len(lv) + len(le)
        tiny = [f for f in bm.faces if f.calc_area() < (1e-5 * h) ** 2]
        if tiny:
            before = len(bm.faces)
            bmesh.ops.dissolve_degenerate(bm, dist=1e-5 * h, edges=list(bm.edges))
            degenerate += max(0, before - len(bm.faces))
            changed = True
        if changed:
            bm.to_mesh(me)
            me.update()
        bm.free()
    return loose, degenerate


def _repair_weights(rig, objs):
    """Fill vertices with no weight from their neighbours, keep 4 bones each, and
    give vertices that sit on each other the same weights.
    Returns (filled, limited, seam vertices matched)."""
    import numpy as np
    filled = limited = 0
    names = set(rig.bone_names)
    for o in objs:
        W = _read_rf_weights(o, rig.bone_names)
        if not W.any():
            continue
        v, _, _, edges = _mesh_arrays(o.data, _to_arm_space(rig.arm, o))
        W2, n = rf_fit.fill_unweighted(W, v, edges)
        if n:
            rows = np.flatnonzero(W.sum(axis=1) <= 1e-6)
            _write_rf_weights(o, W2, rig.bone_names, rows=rows)
            filled += n
        limited += _clean_rf_weights(o, names)[0]
    return filled, limited, _unify_seam_weights(rig, objs)


def _mesh_report(rig, objs):
    """Problems left after the repairs: list of (level, text), and the vertices to
    select per part."""
    import numpy as np
    out = []
    select = {}
    for o in objs:
        o.data.calc_loop_triangles()
    tris = sum(len(o.data.loop_triangles) for o in objs)
    out.append(('INFO', f"{len(objs)} part{'s' if len(objs) != 1 else ''}, "
                        f"{sum(len(o.data.vertices) for o in objs)} vertices, {tris} triangles"))
    no_uv = [o.name for o in objs if not o.data.uv_layers]
    if no_uv:
        out.append(('ERROR', f"No UV map on {', '.join(no_uv[:3])}: textures can't map"))
    keys = [o.name for o in objs if o.data.shape_keys]
    if keys:
        out.append(('INFO', f"Shape keys on {', '.join(keys[:3])}: the current mix is exported"))
    empty = bleed = 0
    for o in objs:
        W = _read_rf_weights(o, rig.bone_names)
        v, _, _, _ = _mesh_arrays(o.data, _to_arm_space(rig.arm, o))
        none = W.sum(axis=1) <= 1e-6
        bad = rf_fit.weight_bleed(W, v, rig.heads, rig.tails, rig.h) if W.any() else none & False
        empty += int(none.sum())
        bleed += int(bad.sum())
        sel = np.flatnonzero(none | bad)
        if len(sel):
            select[o] = sel
    open_edges = int(sum(len(_open_edges(o.data)) for o in objs))
    if open_edges:
        out.append(('INFO', f"{open_edges} open edges (borders with nothing joined on). Seal Gaps "
                            "closes gaps between parts; hair cards and open sleeves are fine"))
    if empty:
        out.append(('ERROR', f"{empty} vertices still have no bone weight"))
    if bleed:
        out.append(('WARNING', f"{bleed} vertices follow a bone far from them (e.g. a leg "
                               "pulling the other leg). Selected: paint them in Weight Paint"))
    return out, select


def _select_vertices(context, select):
    if not select:
        return
    for o, idx in select.items():
        me = o.data
        me.vertices.foreach_set('select', [False] * len(me.vertices))
        me.edges.foreach_set('select', [False] * len(me.edges))
        me.polygons.foreach_set('select', [False] * len(me.polygons))
        for i in idx:
            me.vertices[int(i)].select = True
        me.update()
    objs = list(select)
    _select_only(context, objs, objs[0])
    try:
        bpy.ops.object.mode_set(mode='EDIT')
        context.tool_settings.mesh_select_mode = (True, False, False)
    except Exception:
        pass


def _setup_context(op, context):
    """(rig, parts) for the auto-setup operators, or None after reporting why."""
    arm_obj = _find_rf_armature(context)
    original = _rf_original_mesh(arm_obj)
    if not arm_obj or not original:
        op.report({'ERROR'}, "The RF mesh isn't in the scene. Import the V3C first")
        return None
    targets = _custom_mesh_targets(context)
    if not targets:
        op.report({'ERROR'}, "Select your mesh parts first (not the RF mesh)")
        return None
    if context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    # A rig the mesh came with may hold it in a pose (an imported animation). The
    # mesh's own vertices are in its bind pose, and that is what gets fitted, so
    # show it that way
    own_rigs = [a for a in _source_armatures(targets, arm_obj) if a.data.pose_position != 'REST']
    for a in own_rigs:
        a.data.pose_position = 'REST'
    if own_rigs:
        context.view_layer.update()
    return _RFRig(arm_obj, original), targets


class _Progress:
    def __init__(self, context, steps):
        self.wm = context.window_manager
        self.steps = max(steps, 1)
        self.wm.progress_begin(0, 100)
        self.step = 0

    def stage(self, i):
        self.step = i
        self.wm.progress_update(int(100 * i / self.steps))

    def sub(self, k, n):
        self.wm.progress_update(int(100 * (self.step + k / max(n, 1)) / self.steps))

    def end(self):
        self.wm.progress_end()


class _AnimationOff:
    """Take the active animation off the armature for the duration, so a pose set
    by hand or by Match Pose isn't overwritten."""

    def __init__(self, arm_obj):
        self.ad = arm_obj.animation_data
        self.action = self.ad.action if self.ad else None

    def __enter__(self):
        if self.action:
            self.ad.action = None
        return self

    def __exit__(self, *exc):
        if self.action:
            self.ad.action = self.action
        return False


class RFCHAR_OT_AutoAlign(bpy.types.Operator):
    bl_idname = "rfchar.auto_align"
    bl_label = "Auto Align"
    bl_description = ("Turn, scale and move the selected parts so they sit on the RF character: "
                      "finds which way is up and which way it faces, even if it was lying down "
                      "or made in centimetres or inches")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        setup = _setup_context(self, context)
        if not setup:
            return {'CANCELLED'}
        rig, targets = setup
        try:
            with _RestPose(rig.arm):
                res = _auto_align(context, rig, targets)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        self.report({'WARNING'} if res['ambiguous'] else {'INFO'},
                    f"Scaled by {res['scale']:.3f}. {_fit_note(res)}")
        return {'FINISHED'}


class RFCHAR_OT_TurnParts(bpy.types.Operator):
    bl_idname = "rfchar.turn_parts"
    bl_label = "Turn"
    bl_description = "Turn the selected parts about the RF character's spot"
    bl_options = {'REGISTER', 'UNDO'}

    angle: bpy.props.FloatProperty(name="Angle", default=180.0)

    def execute(self, context):
        import numpy as np
        setup = _setup_context(self, context)
        if not setup:
            return {'CANCELLED'}
        rig, targets = setup
        lo, hi = rig.verts.min(axis=0), rig.verts.max(axis=0)
        spot = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, 0.0])
        M = np.eye(4)
        M[:3, :3] = rf_fit.rot_z(math.radians(self.angle))
        M[:3, 3] = spot - M[:3, :3] @ spot
        _move_parts(rig.arm, targets, M)
        return {'FINISHED'}


class RFCHAR_OT_MatchPose(bpy.types.Operator):
    bl_idname = "rfchar.match_pose"
    bl_label = "Match Pose"
    bl_description = ("Bend the RF armature's arms, legs and head to your mesh's pose (T-pose, "
                      "arms down...). Align first. Fix any limb by hand in Pose Mode, then Copy "
                      "Weights: it moves your mesh into the RF pose")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        setup = _setup_context(self, context)
        if not setup:
            return {'CANCELLED'}
        rig, targets = setup
        prog = _Progress(context, 1)
        try:
            with _AnimationOff(rig.arm):
                rig.arm.data.pose_position = 'POSE'
                _clear_pose(rig.arm)
                context.view_layer.update()
                moved = _match_pose(context, rig, targets, progress=prog.sub)
            if rig.arm.animation_data and rig.arm.animation_data.action:
                # The pose has to stay; the animation would replace it
                rig.arm.animation_data.action = None
        finally:
            prog.end()
        if not moved:
            self.report({'INFO'}, "Your mesh's pose already matches the RF one")
        else:
            bent = ", ".join(f"{n} {round(a)}°" for n, a in moved[:6])
            self.report({'INFO'}, f"Bent {bent}. Check it, then Copy Weights from RF Mesh")
        return {'FINISHED'}


_POSE_ITEMS = [
    ('AUTO', "Auto", "Use the armature's pose if you posed it (Match Pose), else the rest pose"),
    ('REST', "Rest pose", "Your mesh matches the RF character's rest pose"),
    ('CURRENT', "Current pose", "Your mesh matches the armature's current pose; it is moved into the "
                                "RF rest pose afterwards"),
]


class RFCHAR_OT_TransferWeights(bpy.types.Operator):
    bl_idname = "rfchar.transfer_weights"
    bl_label = "Copy Weights from RF Mesh"
    bl_description = (
        "Bind the selected meshes to the RF armature and copy the RF character's bone weights onto "
        "them from the nearest matching point of its surface. Spots far from the RF mesh (capes, "
        "coats) or facing away from it (inside of an arm) take weights from the nearest attached "
        "spot of your mesh instead. Works with shape keys, and on several parts at once"
    )
    bl_options = {'REGISTER', 'UNDO'}

    clean_old_rig: BoolProperty(
        name="Remove old rig",
        description="Remove Armature modifiers for other rigs and vertex groups that aren't RF bones "
                    "(e.g. left over from an FBX)",
        default=True,
    )
    limit_weights: BoolProperty(
        name="Limit to 4 bones",
        description="Keep the 4 strongest RF bones per vertex and normalize, the way the game uses them",
        default=True,
        options={'HIDDEN'},
    )
    max_gap: bpy.props.FloatProperty(
        name="Max gap", subtype='PERCENTAGE', min=0.5, max=50.0, default=5.0,
        description="How far (share of the character's height) a spot of your mesh may be from the "
                    "RF surface and still copy from it directly",
    )
    rigid_small_parts: BoolProperty(
        name="Rigid small parts",
        description="Loose pieces smaller than 5% of the height (buttons, eyes, armour plates) move "
                    "with a single bone instead of bending",
        default=True,
    )
    pose: EnumProperty(name="Pose", items=_POSE_ITEMS, default='AUTO')

    def execute(self, context):
        setup = _setup_context(self, context)
        if not setup:
            return {'CANCELLED'}
        rig, targets = setup
        posed = self.pose == 'CURRENT' or (
            self.pose == 'AUTO' and rig.arm.data.pose_position == 'POSE'
            and not (rig.arm.animation_data and rig.arm.animation_data.action)
            and _armature_is_posed(rig.arm))
        prog = _Progress(context, 1)
        old_rigs = _source_armatures(targets, rig.arm) if self.clean_old_rig else []
        try:
            with _AnimationOff(rig.arm):
                context.view_layer.update()
                t = _copy_weights(context, rig, targets,
                                  transforms=_pose_transforms(rig) if posed else None,
                                  max_gap=self.max_gap / 100.0,
                                  rigid_small_parts=self.rigid_small_parts,
                                  clean_old_rig=self.clean_old_rig, progress=prog.sub)
                if posed:
                    _clear_pose(rig.arm)
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        finally:
            prog.end()
        _hide_unused_rigs(context, old_rigs)
        context.view_layer.update()
        _select_only(context, targets, targets[-1])

        names = ", ".join(o.name for o in targets[:3]) + ("..." if len(targets) > 3 else "")
        msg = f"Copied RF weights onto {names}"
        if t['filled']:
            msg += f"; {t['filled']} vertices took them from nearby spots"
        if t['rigid_parts']:
            msg += f"; {t['rigid_parts']} small parts made rigid"
        if t['removed_groups']:
            msg += f"; removed {t['removed_groups']} old vertex groups"
        if posed:
            msg += ". Your mesh is now in the RF rest pose"
        self.report({'INFO'}, msg)
        return {'FINISHED'}


class RFCHAR_OT_RepairMesh(bpy.types.Operator):
    bl_idname = "rfchar.repair_mesh"
    bl_label = "Check & Repair"
    bl_description = ("Check your parts and fix what can be fixed: loose vertices, zero-size faces, "
                      "parts that are inside out, vertices with no weight, more than 4 bones. "
                      "What's left is reported and selected")
    bl_options = {'REGISTER', 'UNDO'}

    clean_geometry: BoolProperty(name="Remove loose and zero-size geometry", default=True)
    fix_inside_out: BoolProperty(name="Flip inside-out parts", default=True,
                                 description="Flip loose parts whose faces point into the body. "
                                             "Line your mesh up with the RF mesh first")
    fix_weights: BoolProperty(name="Fill missing weights, limit to 4 bones", default=True)

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        original = _rf_original_mesh(arm_obj)
        if not arm_obj or not original:
            self.report({'ERROR'}, "The RF mesh isn't in the scene. Import the V3C first")
            return {'CANCELLED'}
        targets = [o for o in _weight_check_meshes(context, arm_obj) if not o.get('rf_original_mesh')]
        if not targets:
            self.report({'ERROR'}, "Select your mesh parts first")
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        rig = _RFRig(arm_obj, original)
        lines = _repair(context, rig, targets, self.clean_geometry, self.fix_inside_out,
                        self.fix_weights)
        _report_lines(self, lines)
        return {'FINISHED'}


def _repair(context, rig, targets, clean_geometry=True, fix_inside_out=True, fix_weights=True):
    lines = []
    with _RestPose(rig.arm):
        if clean_geometry:
            loose, deg = _clean_geometry(targets, rig.h)
            if loose or deg:
                lines.append(('INFO', f"Removed {loose} loose vertices/edges, {deg} zero-size faces"))
        if fix_inside_out:
            flipped = _flip_inside_out(context, rig, targets, rig.h)
            if flipped:
                lines.append(('INFO', f"Flipped inside-out parts on {', '.join(flipped[:3])}"))
        if fix_weights:
            filled, limited, seams = _repair_weights(rig, targets)
            if filled or limited:
                lines.append(('INFO', f"Filled {filled} unweighted vertices, limited {limited} to 4 bones"))
            if seams:
                lines.append(('INFO', f"Gave {seams} seam vertices matching weights (no cracks in game)"))
        report, select = _mesh_report(rig, targets)
    lines += report
    _select_only(context, targets, targets[-1])
    _select_vertices(context, select)
    return lines


def _report_lines(op, lines):
    worst = 'INFO'
    for level, _ in lines:
        if level == 'ERROR' or (level == 'WARNING' and worst == 'INFO'):
            worst = level
    print("\n=== RF Character: your mesh ===")
    for level, text in lines:
        print(f"  {level:7s} {text}")
    for level, text in lines:
        op.report({level}, text)
    errors = sum(1 for level, _ in lines if level == 'ERROR')
    warnings = sum(1 for level, _ in lines if level == 'WARNING')
    if worst == 'INFO':
        op.report({'INFO'}, "Done: your mesh is ready to export")
    else:
        op.report({worst}, f"Done: {errors} problem{'s' if errors != 1 else ''}, "
                           f"{warnings} warning{'s' if warnings != 1 else ''} (see Info log). "
                           "Problem vertices are selected")


def _percent(factor):
    return f"{(factor - 1.0) * 100:+.0f}%"


class RFCHAR_OT_SealGaps(bpy.types.Operator):
    bl_idname = "rfchar.seal_gaps"
    bl_label = "Seal Gaps"
    bl_description = ("Close the gaps of the selected parts: vertices on open borders that lie close "
                      "together become one, between parts too, so nothing opens up when the "
                      "character moves. Open edges that are left get selected")
    bl_options = {'REGISTER', 'UNDO'}

    gap: bpy.props.FloatProperty(
        name="Gap", subtype='PERCENTAGE', min=0.01, max=5.0, default=0.25, precision=2,
        description="Border vertices closer together than this (share of the character's height) "
                    "are merged. Raise it for wider gaps; too high closes real openings",
    )
    join_parts: BoolProperty(
        name="Join parts into one mesh", default=True,
        description="Join the selected parts first, so the borders between them become shared "
                    "vertices and shade smoothly. Off: parts stay separate and their borders are "
                    "only moved onto each other",
    )
    fill_holes: BoolProperty(
        name="Fill small holes", default=False,
        description="Put a face over holes that are left. The new faces have no useful UVs, so "
                    "check where they ended up",
    )
    fill_sides: IntProperty(
        name="Up to", min=3, max=64, default=8,
        description="Largest hole to fill, in edges",
    )

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=320)

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "gap")
        col.prop(self, "join_parts")
        row = col.row(align=True)
        row.prop(self, "fill_holes")
        sub = row.row()
        sub.enabled = self.fill_holes
        sub.prop(self, "fill_sides")

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        original = _rf_original_mesh(arm_obj)
        if not arm_obj or not original:
            self.report({'ERROR'}, "The RF mesh isn't in the scene. Import the V3C first")
            return {'CANCELLED'}
        targets = _custom_mesh_targets(context)
        if not targets:
            self.report({'ERROR'}, "Select your mesh parts first (not the RF mesh)")
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        rig = _RFRig(arm_obj, original)
        targets, st = _seal_parts(context, rig, targets, self.gap / 100.0, self.join_parts,
                                  self.fill_sides if self.fill_holes else 0)
        seams = _unify_seam_weights(rig, targets)
        note = _seal_note(st)
        if seams:
            note += f". {seams} seam vertices given matching weights"
        _select_only(context, targets, targets[-1])
        if st['open_edges']:
            select = {}
            for o in targets:
                b = _border_vertices(o.data)
                if len(b):
                    select[o] = b
            _select_vertices(context, select)
            note += " (selected)"
        self.report({'INFO'}, note)
        return {'FINISHED'}


class RFCHAR_OT_AutoSetup(bpy.types.Operator):
    bl_idname = "rfchar.auto_setup"
    bl_label = "Auto Setup"
    bl_description = ("Do it all for the selected parts: line them up with the RF character, seal "
                      "their gaps, fit them to the RF skeleton's pose and proportions, copy its "
                      "weights, fix what can be fixed and report the rest")
    bl_options = {'REGISTER', 'UNDO'}

    align: BoolProperty(name="Line up with the RF mesh", default=True,
                        description="Turn, scale and move your mesh onto the RF character")
    seal: BoolProperty(name="Seal gaps", default=True,
                       description="Merge border vertices that lie close together, so seams between "
                                   "parts can't open in game")
    join_parts: BoolProperty(name="Join parts into one mesh", default=True,
                             description="Join the selected parts, so the borders between them "
                                         "become shared vertices and shade smoothly")
    gap: bpy.props.FloatProperty(
        name="Gap", subtype='PERCENTAGE', min=0.01, max=5.0, default=0.25, precision=2,
        description="Border vertices closer together than this (share of the character's height) "
                    "are merged")
    match_pose: BoolProperty(name="Fit to the RF skeleton's pose", default=True,
                             description="For a mesh made in another pose (T-pose, arms down): find "
                                         "its pose, copy weights in it, then move it into the RF pose")
    adjust: BoolProperty(name="Adjust proportions", default=True,
                         description="Resize just the limbs that don't fit the RF skeleton: arms "
                                     "that end 10% or more short of or past the RF hands, and legs "
                                     "that leave the feet above or below the floor. Hands, feet, "
                                     "head and body keep their size; each change is reported")
    weights: BoolProperty(name="Copy weights", default=True)
    rigid_small_parts: BoolProperty(
        name="Rigid small parts", default=True,
        description="Loose pieces smaller than 5% of the height move with a single bone")
    repair: BoolProperty(name="Check and repair", default=True)

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=320)

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "align")
        col.prop(self, "seal")
        sub = col.column()
        sub.enabled = self.seal
        row = sub.row(align=True)
        row.prop(self, "join_parts")
        row.prop(self, "gap")
        col.prop(self, "weights")
        sub = col.column()
        sub.enabled = self.weights
        sub.prop(self, "match_pose")
        row = sub.row()
        row.enabled = self.match_pose
        row.prop(self, "adjust")
        sub.prop(self, "rigid_small_parts")
        col.prop(self, "repair")

    def execute(self, context):
        setup = _setup_context(self, context)
        if not setup:
            return {'CANCELLED'}
        rig, targets = setup
        lines = []
        prog = _Progress(context, 5)
        old_rigs = _source_armatures(targets, rig.arm)
        try:
            with _AnimationOff(rig.arm):
                _clear_pose(rig.arm)
                context.view_layer.update()
                if self.align:
                    prog.stage(0)
                    res = _auto_align(context, rig, targets)
                    lines.append(('WARNING' if res['ambiguous'] else 'INFO',
                                  f"Scaled by {res['scale']:.3f}. {_fit_note(res)}"))
                if self.repair:
                    loose, deg = _clean_geometry(targets, rig.h)
                    if loose or deg:
                        lines.append(('INFO', f"Removed {loose} loose vertices/edges, {deg} zero-size faces"))
                if self.seal:
                    prog.stage(1)
                    targets, st = _seal_parts(context, rig, targets, self.gap / 100.0, self.join_parts)
                    lines.append(('INFO', _seal_note(st)))
                if self.repair:
                    flipped = _flip_inside_out(context, rig, targets, rig.h)
                    if flipped:
                        lines.append(('INFO', f"Flipped inside-out parts on {', '.join(flipped[:3])}"))
                transforms = None
                if self.weights and self.match_pose:
                    prog.stage(2)
                    bent, lengths, transforms = _fit_limbs(rig, targets, self.adjust, prog.sub)
                    if bent:
                        lines.append(('INFO', "Pose matched at " + ", ".join(
                            f"{n} {round(a)}°" for n, a in bent[:6])))
                    if lengths:
                        lines.append(('INFO', "Proportions: length of the limb from " + ", ".join(
                            f"{n} {_percent(f)}" for n, f in lengths[:6])))
                if self.weights:
                    prog.stage(3)
                    t = _copy_weights(context, rig, targets, transforms=transforms,
                                      rigid_small_parts=self.rigid_small_parts, progress=prog.sub)
                    lines.append(('INFO', f"Copied weights onto {t['verts']} vertices "
                                          f"({t['filled']} from nearby spots, {t['rigid_parts']} rigid parts)"))
                    hidden = _hide_unused_rigs(context, old_rigs)
                    if hidden:
                        lines.append(('INFO', f"Hid the rig it came with ({', '.join(hidden[:2])})"))
                context.view_layer.update()
                if self.repair:
                    prog.stage(4)
                    lines += _repair(context, rig, targets, clean_geometry=False,
                                     fix_inside_out=False, fix_weights=self.weights)
                else:
                    _select_only(context, targets, targets[-1])
        except ValueError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        finally:
            prog.end()
        _report_lines(self, lines)
        return {'FINISHED'}


class RFCHAR_OT_ToggleRFMesh(bpy.types.Operator):
    bl_idname = "rfchar.toggle_rf_mesh"
    bl_label = "Toggle RF Mesh"
    bl_description = "Show/hide the original RF mesh (LOD 0 only, does not affect custom meshes)"

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            return {'CANCELLED'}

        rf_meshes = [c for c in arm_obj.children
                     if c.type == 'MESH' and c.get('rf_original_mesh')
                     and c.get('rf_lod_level', 0) == 0]
        if not rf_meshes:
            self.report({'INFO'}, "No original RF mesh found")
            return {'CANCELLED'}

        for c in rf_meshes:
            c.hide_viewport = not c.hide_viewport
            c.hide_render = c.hide_viewport
        state = "hidden" if rf_meshes[0].hide_viewport else "visible"
        self.report({'INFO'}, f"RF mesh: {state}")
        return {'FINISHED'}


class RFCHAR_OT_ToggleHitboxes(bpy.types.Operator):
    bl_idname = "rfchar.toggle_hitboxes"
    bl_label = "Toggle Hitboxes"
    bl_description = "Show/hide collision sphere hitboxes"

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            return {'CANCELLED'}

        cs_objs = [c for c in arm_obj.children if c.type == 'EMPTY' and c.name.startswith('CS_')]
        if not cs_objs:
            self.report({'INFO'}, "No hitboxes found")
            return {'CANCELLED'}

        # Toggle based on first one's state
        new_state = not cs_objs[0].hide_viewport
        for c in cs_objs:
            c.hide_viewport = new_state
            c.hide_render = new_state

        state = "hidden" if new_state else "visible"
        self.report({'INFO'}, f"{len(cs_objs)} hitboxes: {state}")
        return {'FINISHED'}


class RFCHAR_OT_TogglePropPoints(bpy.types.Operator):
    bl_idname = "rfchar.toggle_prop_points"
    bl_label = "Toggle Prop Points"
    bl_description = "Show/hide prop point empties (weapon, eye, flag, etc.)"

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            return {'CANCELLED'}

        pp_objs = [c for c in arm_obj.children if c.type == 'EMPTY' and c.get('rf_prop_point')]
        if not pp_objs:
            self.report({'INFO'}, "No prop points found")
            return {'CANCELLED'}

        new_state = not pp_objs[0].hide_viewport
        for c in pp_objs:
            c.hide_viewport = new_state
            c.hide_render = new_state

        state = "hidden" if new_state else "visible"
        self.report({'INFO'}, f"{len(pp_objs)} prop points: {state}")
        return {'FINISHED'}


class RFCHAR_OT_ToggleLODs(bpy.types.Operator):
    bl_idname = "rfchar.toggle_lods"
    bl_label = "Toggle LODs"
    bl_description = "Show/hide lower detail LOD meshes. First click imports them from stored data"

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            return {'CANCELLED'}

        # Check if LOD meshes already exist
        lod_meshes = [c for c in arm_obj.children
                      if c.type == 'MESH' and c.get('rf_original_mesh') and c.get('rf_lod_level', 0) > 0]

        if lod_meshes:
            # Toggle visibility
            new_state = not lod_meshes[0].hide_viewport
            for c in lod_meshes:
                c.hide_viewport = new_state
                c.hide_render = new_state
            state = "hidden" if new_state else "visible"
            self.report({'INFO'}, f"{len(lod_meshes)} LOD meshes: {state}")
        else:
            # First time: create LOD meshes from stored data
            lod_json = arm_obj.get('rf_lower_lods')
            if not lod_json:
                self.report({'INFO'}, "No LOD data stored (single-LOD model)")
                return {'CANCELLED'}

            stored_lods = json.loads(lod_json)
            bones_json = arm_obj.get('rf_bones', '[]')
            bones_data = json.loads(bones_json)
            bone_names = [b['name'] for b in bones_data]
            num_bones = len(bone_names)
            sm_name = ""
            for c in arm_obj.children:
                if c.type == 'MESH' and c.get('rf_lod_level', 0) == 0:
                    sm_name = c.name
                    break

            created = 0
            for li, lod_info in enumerate(stored_lods):
                lod_level = li + 1
                mesh_name = f"{sm_name}_LOD{lod_level}"

                all_verts = []
                all_faces = []
                all_uvs = []
                all_bone_links = []
                all_mat_indices = []
                vert_offset = 0

                for chunk in lod_info['chunks']:
                    for p in chunk['positions']:
                        all_verts.append(rf_to_bl_pos(*p))
                    for u, v in chunk['uvs']:
                        all_uvs.append((u, 1.0 - v))
                    for tri in chunk['triangles']:
                        all_faces.append((tri[0]+vert_offset, tri[2]+vert_offset, tri[1]+vert_offset))
                        all_mat_indices.append(chunk['texture_index'])
                    for bl_entry in chunk['bone_links']:
                        w = tuple(bl_entry[:4])
                        b = tuple(bl_entry[4:])
                        cj = tuple(bi if bi < num_bones else 0 for bi in b)
                        cw = tuple(wi if bi < num_bones else 0 for wi, bi in zip(w, b))
                        all_bone_links.append((cw, cj))
                    vert_offset += len(chunk['positions'])

                mesh = bpy.data.meshes.new(mesh_name)
                mesh.from_pydata([tuple(v) for v in all_verts], [], all_faces)

                # UVs
                if all_uvs:
                    uv_layer = mesh.uv_layers.new(name="UVMap")
                    for loop_i, loop in enumerate(mesh.loops):
                        vi = loop.vertex_index
                        if vi < len(all_uvs):
                            uv_layer.data[loop_i].uv = all_uvs[vi]

                mesh.update()

                obj = bpy.data.objects.new(mesh_name, mesh)
                obj['rf_original_mesh'] = True
                obj['rf_lod_level'] = lod_level
                obj['rf_lod_distance'] = lod_info['distance']
                obj.hide_viewport = False
                bpy.context.collection.objects.link(obj)

                # Vertex groups and weights
                if bone_names and all_bone_links:
                    for bname in bone_names:
                        obj.vertex_groups.new(name=bname)
                    for vi, (weights, bone_ids) in enumerate(all_bone_links):
                        w_sum = sum(weights)
                        for wi in range(4):
                            if weights[wi] > 0 and bone_ids[wi] < num_bones:
                                w_norm = weights[wi] / w_sum if w_sum > 0 else 0
                                if w_norm > 0:
                                    obj.vertex_groups[bone_names[bone_ids[wi]]].add([vi], w_norm, 'REPLACE')

                # Parent to armature
                obj.parent = arm_obj
                mod = obj.modifiers.new(name='Armature', type='ARMATURE')
                mod.object = arm_obj

                created += 1

            self.report({'INFO'}, f"Imported {created} LOD mesh{'es' if created > 1 else ''}")

        return {'FINISHED'}


class RFCHAR_OT_RestPose(bpy.types.Operator):
    bl_idname = "rfchar.rest_pose"
    bl_label = "Rest Pose"
    bl_description = "Clear animation and return to rest/bind pose"

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj or not arm_obj.animation_data:
            return {'CANCELLED'}
        arm_obj.animation_data.action = None
        for pb in arm_obj.pose.bones:
            pb.rotation_quaternion = (1, 0, 0, 0)
            pb.location = (0, 0, 0)
            pb.scale = (1, 1, 1)
        context.scene.frame_set(context.scene.frame_current)
        return {'FINISHED'}


class RFCHAR_OT_DeleteAnimation(bpy.types.Operator):
    bl_idname = "rfchar.delete_animation"
    bl_label = "Delete Animation"
    bl_description = "Remove this animation from the armature"
    bl_options = {'UNDO'}

    action_name: StringProperty()

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj or not arm_obj.animation_data:
            return {'CANCELLED'}

        # Find and remove the NLA track containing this action
        action = bpy.data.actions.get(self.action_name)
        if not action:
            return {'CANCELLED'}

        # Clear active action if it matches
        if arm_obj.animation_data.action == action:
            arm_obj.animation_data.action = None
            for pb in arm_obj.pose.bones:
                pb.rotation_quaternion = (1, 0, 0, 0)
                pb.location = (0, 0, 0)

        # Remove NLA tracks that use this action
        tracks_to_remove = []
        for track in arm_obj.animation_data.nla_tracks:
            for strip in track.strips:
                if strip.action == action:
                    tracks_to_remove.append(track)
                    break
        for track in tracks_to_remove:
            arm_obj.animation_data.nla_tracks.remove(track)

        # Remove the action (mark fake user false so it gets cleaned up)
        action.use_fake_user = False
        if action.users == 0:
            bpy.data.actions.remove(action)

        self.report({'INFO'}, f"Deleted '{self.action_name}'")
        return {'FINISHED'}


class RFCHAR_OT_DeleteAllAnimations(bpy.types.Operator):
    bl_idname = "rfchar.delete_all_animations"
    bl_label = "Delete All Animations"
    bl_description = "Remove all imported animations from the armature"
    bl_options = {'UNDO'}

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj or not arm_obj.animation_data:
            return {'CANCELLED'}

        # Collect all RF actions
        rf_actions = _get_rf_actions(arm_obj)

        # Clear active action
        arm_obj.animation_data.action = None
        for pb in arm_obj.pose.bones:
            pb.rotation_quaternion = (1, 0, 0, 0)
            pb.location = (0, 0, 0)

        # Remove all NLA tracks
        while arm_obj.animation_data.nla_tracks:
            arm_obj.animation_data.nla_tracks.remove(arm_obj.animation_data.nla_tracks[0])

        # Remove the actions
        count = 0
        for aname, action in rf_actions.items():
            action.use_fake_user = False
            if action.users == 0:
                bpy.data.actions.remove(action)
            count += 1

        context.scene.frame_set(context.scene.frame_current)
        self.report({'INFO'}, f"Deleted {count} animations")
        return {'FINISHED'}


def _weight_check_meshes(context, arm_obj):
    """Meshes Check Weights looks at: the selected parts, else every visible part
    bound to the armature, else the RF mesh."""
    objs = _custom_mesh_targets(context)
    if objs:
        return objs
    objs = [o for o in _bound_custom_meshes(context, arm_obj) if o.visible_get()]
    if objs:
        return objs
    original = _rf_original_mesh(arm_obj)
    return [original] if original and original.visible_get() else []


class RFCHAR_OT_CheckWeights(bpy.types.Operator):
    bl_idname = "rfchar.check_weights"
    bl_label = "Check Weights"
    bl_description = ("Find vertices with no bone weights on your parts and select them in Edit Mode "
                      "so you can fix them")
    bl_options = {'UNDO'}

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            self.report({'ERROR'}, "No RF armature found")
            return {'CANCELLED'}

        meshes = _weight_check_meshes(context, arm_obj)
        if not meshes:
            self.report({'ERROR'}, "No visible mesh found")
            return {'CANCELLED'}
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        bone_names = {b.name for b in arm_obj.data.bones}
        problems = {}
        total_verts = 0
        for mesh_obj in meshes:
            mesh = mesh_obj.data
            total_verts += len(mesh.vertices)
            bone_groups = {vg.index for vg in mesh_obj.vertex_groups if vg.name in bone_names}
            bad = [vi for vi, vert in enumerate(mesh.vertices)
                   if sum(g.weight for g in vert.groups if g.group in bone_groups) < 0.001]
            if bad:
                problems[mesh_obj] = bad

        if not problems:
            self.report({'INFO'}, f"All {total_verts} vertices on {len(meshes)} part"
                                  f"{'s' if len(meshes) != 1 else ''} have bone weights")
            return {'FINISHED'}

        # Select the problem vertices and open Edit Mode on every part that has some
        for mesh_obj, bad in problems.items():
            mesh = mesh_obj.data
            mesh.vertices.foreach_set('select', [False] * len(mesh.vertices))
            mesh.edges.foreach_set('select', [False] * len(mesh.edges))
            mesh.polygons.foreach_set('select', [False] * len(mesh.polygons))
            for vi in bad:
                mesh.vertices[vi].select = True
            mesh.update()
        objs = list(problems)
        _select_only(context, objs, objs[0])
        try:
            bpy.ops.object.mode_set(mode='EDIT')
            context.tool_settings.mesh_select_mode = (True, False, False)
        except Exception:
            pass

        total_bad = sum(len(b) for b in problems.values())
        parts = ", ".join(f"{o.name}: {len(b)}" for o, b in problems.items())
        self.report({'WARNING'}, f"{total_bad} vertices without bone weights selected ({parts})")
        return {'FINISHED'}


class RFCHAR_OT_CleanWeights(bpy.types.Operator):
    bl_idname = "rfchar.clean_weights"
    bl_label = "Limit to 4 Bones"
    bl_description = ("Keep the 4 strongest RF bones per vertex and normalize the rest, so the viewport "
                      "shows what the game will. Run it after weight painting")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            self.report({'ERROR'}, "No RF armature found")
            return {'CANCELLED'}
        meshes = _weight_check_meshes(context, arm_obj)
        meshes = [m for m in meshes if not m.get('rf_original_mesh')]
        if not meshes:
            self.report({'ERROR'}, "Select your mesh first")
            return {'CANCELLED'}
        prev_mode = context.mode
        if prev_mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        bone_names = {b.name for b in arm_obj.data.bones}
        changed = empty = 0
        for m in meshes:
            c, e = _clean_rf_weights(m, bone_names)
            changed += c
            empty += e
        if prev_mode == 'PAINT_WEIGHT':
            bpy.ops.object.mode_set(mode='WEIGHT_PAINT')
        self.report({'INFO'}, f"Cleaned {changed} vertices on {len(meshes)} part{'s' if len(meshes) != 1 else ''}")
        if empty:
            self.report({'WARNING'}, f"{empty} vertices have no bone weight. Use Check Weights")
        return {'FINISHED'}


class RFCHAR_OT_FindTextures(bpy.types.Operator):
    bl_idname = "rfchar.find_textures"
    bl_label = "Find Missing Textures"
    bl_description = "Browse for a folder to locate missing texture files"

    directory: StringProperty(subtype='DIR_PATH')

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        # Use Blender's built-in missing files resolver
        bpy.ops.file.find_missing_files(directory=self.directory)
        self.report({'INFO'}, "Searched for missing textures")
        return {'FINISHED'}


# ═══════════════════════════════════════════════════════════════════════════════
#  REQUIRED ANIMATIONS LOADER
# ═══════════════════════════════════════════════════════════════════════════════

def _auto_load_anims_from_folder(arm_obj, required, folder):
    """Import required animations from a folder into the armature. Returns count imported."""
    rf_bones_json = arm_obj.get('rf_bones')
    if not rf_bones_json:
        return 0
    bones_data = json.loads(rf_bones_json)
    for b in bones_data:
        b['inv_bind_quat'] = tuple(b['inv_bind_quat'])
        b['inv_bind_pos'] = tuple(b['inv_bind_pos'])

    # Already-loaded action names
    rf_actions = _get_rf_actions(arm_obj)
    loaded_names = set()
    for aname in rf_actions.keys():
        loaded_names.add(aname.lower())
        loaded_names.add(aname.lower() + '.rfa')
        if aname.lower().endswith('.rfa'):
            loaded_names.add(aname.lower()[:-4])

    # Build lowercase filename map of the folder
    folder_files = {}
    try:
        for fn in os.listdir(folder):
            if fn.lower().endswith(('.rfa', '.mvf')):
                folder_files[fn.lower()] = fn
                folder_files[os.path.splitext(fn)[0].lower()] = fn
    except Exception:
        return 0

    # Find matching files and import
    imported = 0
    for rfa in required:
        name_lc = rfa.lower()
        name_no_ext = os.path.splitext(rfa)[0].lower()
        if name_lc in loaded_names or name_no_ext in loaded_names:
            continue
        actual = folder_files.get(name_lc) or folder_files.get(name_no_ext)
        if not actual:
            actual = folder_files.get(name_no_ext + '.mvf')
        if not actual:
            continue
        fp = os.path.join(folder, actual)
        anim_name = os.path.splitext(os.path.basename(fp))[0]
        try:
            rfa_data = parse_rfa(fp)
            _import_rfa(rfa_data, arm_obj, bones_data, anim_name)
            action = arm_obj.animation_data.action
            if action:
                track = arm_obj.animation_data.nla_tracks.new()
                track.name = action.name
                start = int(action.frame_range[0])
                track.strips.new(action.name, start, action)
                track.mute = True
                arm_obj.animation_data.action = None
            imported += 1
        except Exception as e:
            print(f"[RF Character] Failed to auto-load '{anim_name}': {e}")

    # Force rest pose after all imports: clear action, reset pose bones, mute all tracks
    if imported > 0 and arm_obj.animation_data:
        try:
            arm_obj.animation_data.action = None
            for track in arm_obj.animation_data.nla_tracks:
                track.mute = True
            for pb in arm_obj.pose.bones:
                pb.rotation_quaternion = (1, 0, 0, 0)
                pb.location = (0, 0, 0)
                pb.scale = (1, 1, 1)
            try:
                bpy.context.scene.frame_set(bpy.context.scene.frame_current)
            except Exception:
                pass
        except Exception as e:
            print(f"[RF Character] Could not set rest pose: {e}")

    return imported


def _get_master_config_path():
    """Path to the master folder config file (persists across sessions)."""
    try:
        config_dir = bpy.utils.user_resource('CONFIG')
        return os.path.join(config_dir, 'rf_character_master.txt')
    except Exception:
        return None


def _save_master_folder(path):
    """Save master folder path to config file."""
    cfg = _get_master_config_path()
    if not cfg:
        return False
    try:
        os.makedirs(os.path.dirname(cfg), exist_ok=True)
        with open(cfg, 'w', encoding='utf-8') as f:
            f.write(path or '')
        return True
    except Exception as e:
        print(f"[RF Character] Could not save master folder: {e}")
        return False


def _load_master_folder():
    """Load master folder path from config file."""
    cfg = _get_master_config_path()
    if not cfg or not os.path.isfile(cfg):
        return ''
    try:
        with open(cfg, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except Exception:
        return ''


def _get_master_folder(context=None):
    """Get master folder path from saved config."""
    saved = _load_master_folder()
    if saved:
        try:
            return bpy.path.abspath(saved)
        except Exception:
            return saved
    return ''


def _get_auto_load_enabled(context=None):
    """Get auto-load setting - always on unless explicitly disabled."""
    if context is None:
        context = bpy.context
    try:
        return getattr(context.scene, 'rfchar_auto_load_anims', True)
    except Exception:
        return True


class RFCHAR_OT_SetMasterFolder(bpy.types.Operator):
    bl_idname = "rfchar.set_master_folder"
    bl_label = "Set Master Animation Folder"
    bl_description = "Choose the folder containing all your RF .rfa animation files. Required animations will be auto-loaded from here whenever a V3C is imported"
    bl_options = {'REGISTER'}

    directory: StringProperty(subtype='DIR_PATH')

    def invoke(self, context, event):
        # Pre-fill with current saved folder
        current = _get_master_folder(context)
        if current and os.path.isdir(current):
            self.directory = current
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        folder = bpy.path.abspath(self.directory) if self.directory else ''
        if not folder or not os.path.isdir(folder):
            self.report({'ERROR'}, "Not a valid folder")
            return {'CANCELLED'}
        if _save_master_folder(folder):
            try:
                count = sum(1 for f in os.listdir(folder)
                           if f.lower().endswith(('.rfa', '.mvf')))
                self.report({'INFO'}, f"Master folder set: {count} animation files found")
            except Exception:
                self.report({'INFO'}, f"Master folder set: {folder}")
        else:
            self.report({'WARNING'}, "Folder set but could not save to config")
        return {'FINISHED'}


class RFCHAR_OT_ClearMasterFolder(bpy.types.Operator):
    bl_idname = "rfchar.clear_master_folder"
    bl_label = "Clear Master Folder"
    bl_description = "Remove the saved master animation folder"
    bl_options = {'REGISTER'}

    def execute(self, context):
        _save_master_folder('')
        self.report({'INFO'}, "Master folder cleared")
        return {'FINISHED'}


class RFCHAR_OT_AutoLoadFromMaster(bpy.types.Operator):
    bl_idname = "rfchar.autoload_from_master"
    bl_label = "Auto-Load from Master Folder"
    bl_description = "Load required animations from the master folder set in Preferences"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            self.report({'ERROR'}, "No RF armature found")
            return {'CANCELLED'}

        master_abs = _get_master_folder(context)
        if not master_abs:
            self.report({'ERROR'}, "No master folder set. Set it in the Animations panel")
            return {'CANCELLED'}
        if not os.path.isdir(master_abs):
            self.report({'ERROR'}, f"Master folder doesn't exist: {master_abs}")
            return {'CANCELLED'}

        req_json = arm_obj.get('rf_required_anims', '[]')
        required = json.loads(req_json) if isinstance(req_json, str) else []
        if not required:
            self.report({'INFO'}, "No required animations for this character")
            return {'CANCELLED'}

        loaded = _auto_load_anims_from_folder(arm_obj, required, master_abs)
        if loaded > 0:
            arm_obj['rf_anim_folder'] = master_abs
            context.scene['rf_last_anim_folder'] = master_abs
            self.report({'INFO'}, f"Loaded {loaded} animation{'s' if loaded != 1 else ''} from master folder")
        else:
            self.report({'INFO'}, "All required animations already loaded (or none found in folder)")
        return {'FINISHED'}


class RFCHAR_OT_LoadRequiredAnims(bpy.types.Operator):
    bl_idname = "rfchar.load_required_anims"
    bl_label = "Load Required Animations"
    bl_description = "Import all missing required animations from your RF data folder"
    bl_options = {'REGISTER', 'UNDO'}

    directory: StringProperty(subtype='DIR_PATH')
    load_all: BoolProperty(name="Load All", default=True,
        description="Load all missing animations. If False, only loads checked ones")
    force_browse: BoolProperty(default=False, options={'HIDDEN'})

    def invoke(self, context, event):
        # Try to auto-use the remembered folder if one exists
        if not self.force_browse:
            arm_obj = _find_rf_armature(context)
            remembered = None
            if arm_obj:
                remembered = arm_obj.get('rf_anim_folder')
            if not remembered:
                remembered = context.scene.get('rf_last_anim_folder')
            if not remembered:
                # Fall back to master folder
                master = _get_master_folder(context)
                if master:
                    remembered = master
            if remembered and os.path.isdir(remembered):
                self.directory = remembered
                return self.execute(context)
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            self.report({'ERROR'}, "No RF armature found")
            return {'CANCELLED'}

        rf_bones_json = arm_obj.get('rf_bones')
        if not rf_bones_json:
            self.report({'ERROR'}, "No RF bone data on armature")
            return {'CANCELLED'}
        bones_data = json.loads(rf_bones_json)
        for b in bones_data:
            b['inv_bind_quat'] = tuple(b['inv_bind_quat'])
            b['inv_bind_pos'] = tuple(b['inv_bind_pos'])

        req_json = arm_obj.get('rf_required_anims', '[]')
        required = json.loads(req_json) if isinstance(req_json, str) else []
        if not required:
            self.report({'ERROR'}, "No required animations list")
            return {'CANCELLED'}

        # Get already-loaded action names
        rf_actions = _get_rf_actions(arm_obj)
        loaded_names = set()
        for aname in rf_actions.keys():
            loaded_names.add(aname.lower())
            loaded_names.add(aname.lower() + '.rfa')
            if aname.lower().endswith('.rfa'):
                loaded_names.add(aname.lower()[:-4])

        # Scan folder for matching files (case-insensitive)
        folder = bpy.path.abspath(self.directory)
        if not os.path.isdir(folder):
            self.report({'ERROR'}, f"Folder not found: {folder}")
            return {'CANCELLED'}

        # Build lowercase→actual filename map for the folder
        folder_files = {}
        for fn in os.listdir(folder):
            if fn.lower().endswith(('.rfa', '.mvf')):
                folder_files[fn.lower()] = fn
                # Also map without extension
                folder_files[os.path.splitext(fn)[0].lower()] = fn

        # Find which required anims are missing and available in folder
        to_import = []
        for rfa in required:
            name_lower = rfa.lower()
            name_no_ext = os.path.splitext(rfa)[0].lower()

            # Skip if already loaded
            if name_lower in loaded_names or name_no_ext in loaded_names:
                continue

            # Check folder (try .rfa then .mvf)
            actual = folder_files.get(name_lower)
            if not actual:
                actual = folder_files.get(name_no_ext)
            if not actual:
                mvf_name = name_no_ext + '.mvf'
                actual = folder_files.get(mvf_name)
            if actual:
                to_import.append(os.path.join(folder, actual))

        if not to_import:
            missing_count = sum(1 for r in required
                              if r.lower() not in loaded_names
                              and os.path.splitext(r)[0].lower() not in loaded_names)
            if missing_count == 0:
                self.report({'INFO'}, "All required animations already loaded")
            else:
                self.report({'WARNING'}, f"{missing_count} animations still missing (not found in folder)")
            return {'FINISHED'}

        # Import them
        imported = 0
        failed = 0
        for fp in to_import:
            anim_name = os.path.splitext(os.path.basename(fp))[0]
            try:
                rfa = parse_rfa(fp)
                _import_rfa(rfa, arm_obj, bones_data, anim_name)
                action = arm_obj.animation_data.action
                if action:
                    track = arm_obj.animation_data.nla_tracks.new()
                    track.name = action.name
                    start = int(action.frame_range[0])
                    strip = track.strips.new(action.name, start, action)
                    track.mute = True
                    arm_obj.animation_data.action = None
                imported += 1
            except Exception as e:
                self.report({'WARNING'}, f"Failed '{anim_name}': {e}")
                failed += 1

        # Recount missing
        rf_actions = _get_rf_actions(arm_obj)
        loaded_names = set()
        for aname in rf_actions.keys():
            loaded_names.add(aname.lower())
            loaded_names.add(aname.lower() + '.rfa')
            if aname.lower().endswith('.rfa'):
                loaded_names.add(aname.lower()[:-4])
        still_missing = sum(1 for r in required
                           if r.lower() not in loaded_names
                           and os.path.splitext(r)[0].lower() not in loaded_names)

        # Force rest pose after loading
        if imported > 0 and arm_obj.animation_data:
            try:
                arm_obj.animation_data.action = None
                for track in arm_obj.animation_data.nla_tracks:
                    track.mute = True
                for pb in arm_obj.pose.bones:
                    pb.rotation_quaternion = (1, 0, 0, 0)
                    pb.location = (0, 0, 0)
                    pb.scale = (1, 1, 1)
                context.scene.frame_set(context.scene.frame_current)
            except Exception:
                pass

        msg = f"Imported {imported} animation{'s' if imported != 1 else ''}"
        if failed:
            msg += f", {failed} failed"
        if still_missing:
            msg += f", {still_missing} still missing"
        else:
            msg += " — all required animations loaded"
        self.report({'INFO'}, msg)

        # Remember this folder for future loads
        if imported > 0:
            arm_obj['rf_anim_folder'] = folder
            context.scene['rf_last_anim_folder'] = folder

        return {'FINISHED'}


# ═══════════════════════════════════════════════════════════════════════════════
#  EXPORT OPERATORS
# ═══════════════════════════════════════════════════════════════════════════════

class RFCHAR_OT_ExportRFA(bpy.types.Operator, ExportHelper):
    bl_idname = "export_scene.rf_rfa"
    bl_label = "Export RF Animation (.rfa)"
    bl_description = "Export the active animation as an RFA file"
    bl_options = {'REGISTER'}

    filename_ext = ".rfa"
    filter_glob: StringProperty(default="*.rfa", options={'HIDDEN'})

    def invoke(self, context, event):
        arm_obj = _find_rf_armature(context)
        if arm_obj and arm_obj.animation_data and arm_obj.animation_data.action:
            self.filepath = arm_obj.animation_data.action.name + ".rfa"
        return super().invoke(context, event)

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            self.report({'ERROR'}, "No RF armature found")
            return {'CANCELLED'}

        rf_bones_json = arm_obj.get('rf_bones')
        if not rf_bones_json:
            self.report({'ERROR'}, "No RF bone data on armature. Import a V3C first.")
            return {'CANCELLED'}
        bones_data = json.loads(rf_bones_json)
        for b in bones_data:
            b['inv_bind_quat'] = tuple(b['inv_bind_quat'])
            b['inv_bind_pos'] = tuple(b['inv_bind_pos'])

        if not arm_obj.animation_data or not arm_obj.animation_data.action:
            self.report({'ERROR'}, "No active animation on armature")
            return {'CANCELLED'}

        action = arm_obj.animation_data.action
        try:
            st, et = _export_rfa(arm_obj, action, self.filepath, bones_data)
            dur = (et - st) / RFA_TPS
            self.report({'INFO'}, f"Exported '{action.name}' ({dur:.2f}s, {len(bones_data)} bones)")
        except Exception as e:
            self.report({'ERROR'}, f"Export failed: {e}")
            traceback.print_exc()
            return {'CANCELLED'}

        return {'FINISHED'}


class RFCHAR_OT_ExportAllRFA(bpy.types.Operator):
    bl_idname = "rfchar.export_all_rfa"
    bl_label = "Export All Animations"
    bl_description = "Export all loaded animations as .rfa files to a chosen folder"
    bl_options = {'REGISTER'}

    directory: StringProperty(subtype='DIR_PATH')

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            self.report({'ERROR'}, "No RF armature found")
            return {'CANCELLED'}

        rf_bones_json = arm_obj.get('rf_bones')
        if not rf_bones_json:
            self.report({'ERROR'}, "No RF bone data on armature")
            return {'CANCELLED'}
        bones_data = json.loads(rf_bones_json)
        for b in bones_data:
            b['inv_bind_quat'] = tuple(b['inv_bind_quat'])
            b['inv_bind_pos'] = tuple(b['inv_bind_pos'])

        rf_actions = _get_rf_actions(arm_obj)
        if not rf_actions:
            self.report({'ERROR'}, "No animations loaded")
            return {'CANCELLED'}

        exported = 0
        failed = 0
        for aname, action in sorted(rf_actions.items()):
            filepath = os.path.join(self.directory, aname + ".rfa")
            try:
                _export_rfa(arm_obj, action, filepath, bones_data)
                exported += 1
            except Exception as e:
                self.report({'WARNING'}, f"Failed '{aname}': {e}")
                failed += 1

        msg = f"Exported {exported} animation{'s' if exported != 1 else ''}"
        if failed:
            msg += f", {failed} failed"
        self.report({'INFO'}, msg)
        return {'FINISHED'}


def _material_base_color_image(mat):
    """Return the image used by a material's Base Color (or first image node), or None."""
    if not mat or not mat.use_nodes or not mat.node_tree:
        return None
    bsdf = mat.node_tree.nodes.get('Principled BSDF')
    if bsdf and 'Base Color' in bsdf.inputs:
        for link in bsdf.inputs['Base Color'].links:
            if link.from_node.type == 'TEX_IMAGE' and link.from_node.image:
                return link.from_node.image
    for node in mat.node_tree.nodes:
        if node.type == 'TEX_IMAGE' and node.image:
            return node.image
    return None


# Image extensions Blender or our own pipeline might leave on an image
# datablock name. Used by _normalize_tex_name to produce a clean '<base>.tga'.
_KNOWN_IMG_EXTS = ('.png', '.jpg', '.jpeg', '.dds', '.bmp', '.tif', '.tiff',
                   '.exr', '.psd', '.gif', '.tga')


def _normalize_tex_name(name):
    """Return '<base>.tga' for any image datablock name, iteratively stripping
    every known image extension and Blender's '.001' duplicate suffix, so
    'foo.png.tga' and 'foo.png.001' both become 'foo.tga'. Empty input becomes
    'default.tga'."""
    if not name:
        return 'default.tga'
    base = name
    while True:
        low = base.lower()
        stripped = False
        if len(base) > 4 and base[-4] == '.' and base[-3:].isdigit():
            base = base[:-4]
            continue
        for ext in _KNOWN_IMG_EXTS:
            if low.endswith(ext):
                base = base[:-len(ext)]
                stripped = True
                break
        if not stripped:
            break
    base = base.rstrip('. ')
    return (base or 'default') + '.tga'


def _sync_material_names_to_textures(mesh_obj):
    """Rename each material on mesh_obj to match its image texture's base name (no extension).

    Used by the V3C exporter's 'Rename materials to texture names' option.
    Materials with no image texture are left untouched. Returns a list of
    (old_name, new_name) tuples for materials that were actually renamed,
    plus a list of conflict messages for materials that could not be renamed.
    """
    renamed = []
    conflicts = []
    seen = set()
    for slot in mesh_obj.material_slots:
        mat = slot.material
        if not mat or mat.name in seen:
            continue
        seen.add(mat.name)

        img = _material_base_color_image(mat)
        if not img:
            continue

        # Strip every known image extension, then drop the trailing '.tga' we
        # just added back, so 'foo.png.tga' yields 'foo' (not 'foo.png').
        base_name = _normalize_tex_name(img.name)[:-4]
        if not base_name or mat.name == base_name:
            continue

        existing = bpy.data.materials.get(base_name)
        if existing and existing is not mat:
            conflicts.append(f"'{mat.name}' → '{base_name}' (name in use)")
            continue

        old_name = mat.name
        mat.name = base_name
        renamed.append((old_name, mat.name))
    return renamed, conflicts


def _rf_bones_data(arm_obj):
    """The V3C bone records stored on an imported RF armature, or None."""
    rf_bones_json = arm_obj.get('rf_bones') if arm_obj else None
    if not rf_bones_json:
        return None
    bones_data = json.loads(rf_bones_json)
    for b in bones_data:
        b['inv_bind_quat'] = tuple(b['inv_bind_quat'])
        b['inv_bind_pos'] = tuple(b['inv_bind_pos'])
    return bones_data


def _rf_original_mesh(arm_obj):
    """The imported RF mesh (LOD 0) under this armature, or None."""
    if not arm_obj:
        return None
    for c in arm_obj.children:
        if c.type == 'MESH' and c.get('rf_original_mesh') and c.get('rf_lod_level', 0) == 0:
            return c
    return None


def _bound_custom_meshes(context, arm_obj):
    """Your meshes bound to this armature (parented to it, or with an Armature
    modifier on it), sorted by name. Never the imported RF meshes."""
    out = []
    for o in context.scene.objects:
        if o.type != 'MESH' or o.get('rf_original_mesh'):
            continue
        if o.parent == arm_obj or any(m.type == 'ARMATURE' and m.object == arm_obj
                                      for m in o.modifiers):
            out.append(o)
    return sorted(out, key=lambda o: o.name)


def _export_mesh_objects(context, arm_obj, selected_only=False):
    """(meshes an export writes, note). Every visible bound part is merged into one
    V3C. With none, the visible RF original is written (an edited stock mesh),
    unless a mesh of yours is in view but not bound yet."""
    bound = _bound_custom_meshes(context, arm_obj)
    parts = [o for o in bound if o.visible_get()]
    if selected_only:
        parts = [o for o in parts if o.select_get()]
    if parts:
        return parts, ""
    if selected_only:
        return [], "None of the selected meshes is bound to the RF armature"
    unbound = [o for o in context.view_layer.objects
               if o.type == 'MESH' and not o.get('rf_original_mesh')
               and o.visible_get() and o not in bound]
    if unbound:
        return [], (f"'{unbound[0].name}' isn't bound to the RF armature yet. "
                    "Select it and run Copy Weights from RF Mesh first")
    original = _rf_original_mesh(arm_obj)
    if original and original.visible_get():
        return [original], "No custom parts bound, so the RF mesh itself was written"
    return [], "No visible mesh is bound to the RF armature"


def _submesh_name(arm_obj, objs):
    """Name written into the V3C submesh header."""
    if len(objs) == 1:
        return objs[0].name
    original = _rf_original_mesh(arm_obj)
    if original:
        return original.name
    source = arm_obj.get('rf_source_file', '')
    return os.path.splitext(source)[0] if source else objs[0].name


class _ExportParts:
    """Context manager giving (obj, mesh, matrix) per part in armature space.

    With apply_modifiers each part is its evaluated mesh, read with its Armature
    modifiers switched off (the rest shape plus Mirror, Subdivision and so on).
    Nothing in the scene changes: transforms are applied to the written vertices,
    not to the objects."""

    def __init__(self, context, arm_obj, objs, apply_modifiers=True):
        self.context = context
        self.arm_obj = arm_obj
        self.objs = objs
        self.apply_modifiers = apply_modifiers
        self._muted = []
        self._evaluated = []

    def __enter__(self):
        arm_inv = self.arm_obj.matrix_world.inverted_safe()
        parts = []
        if not self.apply_modifiers:
            for o in self.objs:
                parts.append((o, o.data, arm_inv @ o.matrix_world))
            return parts
        for o in self.objs:
            for m in o.modifiers:
                if m.type == 'ARMATURE' and m.show_viewport:
                    m.show_viewport = False
                    self._muted.append(m)
        self.context.view_layer.update()
        deps = self.context.evaluated_depsgraph_get()
        for o in self.objs:
            oe = o.evaluated_get(deps)
            me = oe.to_mesh(preserve_all_data_layers=True, depsgraph=deps)
            self._evaluated.append(oe)
            parts.append((o, me, arm_inv @ o.matrix_world))
        return parts

    def __exit__(self, *exc):
        for oe in self._evaluated:
            try:
                oe.to_mesh_clear()
            except Exception:
                pass
        for m in self._muted:
            m.show_viewport = True
        if self._muted:
            self.context.view_layer.update()
        return False


def _nearest_pow2(n):
    return 1 << max(0, round(math.log2(max(n, 1))))


def _save_slot_texture(slot, path, resize_pow2=True):
    """Write a texture slot's image as an uncompressed TGA at path.
    24-bit unless the slot uses alpha (RF alpha-tests every texture, so stray alpha
    in an opaque texture would cut holes). Returns an error string or None."""
    if slot['image'] is None:
        return "no image"
    return _write_tga(slot['image'], path, bool(slot['flags'] & RF_MAT_ALPHA), resize_pow2)


def _image_rgba(img):
    """A Blender image as an (h, w, 4) float array in sRGB (as stored in a TGA),
    or None when it has no pixels (file missing)."""
    import numpy as np
    try:
        if img.source == 'FILE' and not img.has_data:
            img.reload()
    except Exception:
        pass
    w, h = img.size[0], img.size[1]
    if not w or not h:
        return None
    ch = img.channels
    buf = np.empty(w * h * ch, dtype=np.float32)
    img.pixels.foreach_get(buf)
    buf = buf.reshape(h, w, ch)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    if ch >= 3:
        rgba[..., :3] = buf[..., :3]
    else:
        rgba[..., :3] = buf[..., :1]
    if ch in (2, 4):
        rgba[..., 3] = buf[..., ch - 1]
    if img.is_float:
        # Float images are held in linear light; TGA wants sRGB
        c = np.clip(rgba[..., :3], 0.0, 1.0)
        rgba[..., :3] = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
    return rgba


def _resize_rgba(rgba, w, h):
    """Scale an (h, w, 4) float array with Blender's image scaler."""
    import numpy as np
    sh, sw = rgba.shape[0], rgba.shape[1]
    if (sw, sh) == (w, h):
        return rgba
    tmp = bpy.data.images.new("__rf_resize", sw, sh, alpha=True, float_buffer=True)
    try:
        tmp.pixels.foreach_set(rgba.ravel())
        tmp.scale(w, h)
        out = np.empty(w * h * 4, dtype=np.float32)
        tmp.pixels.foreach_get(out)
        return out.reshape(h, w, 4)
    finally:
        bpy.data.images.remove(tmp)


def _write_tga(img, path, use_alpha, resize_pow2=True, max_size=0):
    """Write a Blender image as an uncompressed TGA (24-bit, or 32-bit with
    use_alpha), optionally resized to powers of two and capped at max_size.
    Returns an error string or None."""
    rgba = _image_rgba(img)
    if rgba is None:
        return "image not loaded (file missing?)"
    return _write_rgba_tga(rgba, path, use_alpha, resize_pow2, max_size)


def _write_rgba_tga(rgba, path, use_alpha, resize_pow2=True, max_size=0, file_format='TARGA_RAW'):
    """Write an (h, w, 4) sRGB float array as an uncompressed TGA (or PNG)."""
    h, w = rgba.shape[0], rgba.shape[1]
    out = bpy.data.images.new("__rf_texture_export", w, h, alpha=use_alpha)
    try:
        out.pixels.foreach_set(rgba.ravel())
        size = (_nearest_pow2(w), _nearest_pow2(h)) if resize_pow2 else (w, h)
        if max_size:
            size = (min(size[0], max_size), min(size[1], max_size))
        if size != (w, h):
            out.scale(*size)
        out.filepath_raw = path
        out.file_format = file_format
        out.save()
    except Exception as e:
        return str(e)
    finally:
        bpy.data.images.remove(out)
    return None


def _pack_pow2_squares(sizes, atlas_size):
    """Place power-of-two squares, largest first, in a power-of-two atlas by
    splitting free cells in four. Returns {key: (x, y)} from the bottom-left;
    everything fits whenever the total area does."""
    free = [(0, 0, atlas_size)]
    placed = {}
    for key in sorted(sizes, key=lambda k: -sizes[k]):
        s = sizes[key]
        free.sort(key=lambda c: (c[2], c[1], c[0]))
        i = next(i for i, c in enumerate(free) if c[2] >= s)
        x, y, c = free.pop(i)
        while c > s:
            c //= 2
            free += [(x + c, y, c), (x, y + c, c), (x + c, y + c, c)]
        placed[key] = (x, y)
    return placed


def _texture_folder_config_path():
    """Config file remembering the last texture output folder (Convert, Combine)."""
    try:
        return os.path.join(bpy.utils.user_resource('CONFIG'), 'rf_character_texture_folder.txt')
    except Exception:
        return None


def _save_texture_folder(path):
    cfg = _texture_folder_config_path()
    if not cfg or not path:
        return
    try:
        os.makedirs(os.path.dirname(cfg), exist_ok=True)
        with open(cfg, 'w', encoding='utf-8') as f:
            f.write(path)
    except Exception as e:
        print(f"[RF Character] Could not save texture folder: {e}")


def _load_texture_folder():
    cfg = _texture_folder_config_path()
    if not cfg or not os.path.isfile(cfg):
        return ''
    try:
        with open(cfg, 'r', encoding='utf-8') as f:
            return f.read().strip()
    except Exception:
        return ''


def _save_slot_textures(slots, folder, resize_pow2=True):
    """Save every slot's image into folder under the name the V3C uses.
    Returns (saved names, [(name, reason)] skipped)."""
    saved, skipped = [], []
    for s in slots:
        err = _save_slot_texture(s, os.path.join(folder, s['name']), resize_pow2)
        if err:
            skipped.append((s['name'], err))
        else:
            saved.append(s['name'])
    return saved, skipped


class RFCHAR_OT_ExportV3C(bpy.types.Operator, ExportHelper):
    bl_idname = "export_scene.rf_v3c"
    bl_label = "Export RF Character Mesh (.v3c)"
    bl_description = ("Export every visible part bound to the RF armature as one V3C, "
                      "with the skeleton, hitboxes, prop points and textures")
    bl_options = {'REGISTER'}

    filename_ext = ".v3c"
    filter_glob: StringProperty(default="*.v3c;*.v3m", options={'HIDDEN'})

    selected_only: BoolProperty(
        name="Selected parts only",
        description="Export only the selected parts instead of every visible part bound to the armature",
        default=False,
    )
    apply_modifiers: BoolProperty(
        name="Apply modifiers",
        description="Write Mirror, Subdivision and other modifiers as they look in the viewport. "
                    "The Armature modifier is always left out",
        default=True,
    )
    smooth_normals: BoolProperty(
        name="Smooth all normals",
        description="Ignore hard edges and flat faces and smooth every vertex (what version 1.9 did)",
        default=False,
    )
    save_textures: BoolProperty(
        name="Save textures next to the V3C",
        description="Write each texture slot as an uncompressed .tga named the way the V3C refers to it",
        default=True,
    )
    resize_pow2: BoolProperty(
        name="Resize textures to power of two",
        description="Scale saved textures to the nearest power-of-two size (64, 128, 256, ...)",
        default=True,
    )
    sync_material_names: BoolProperty(
        name="Rename materials to texture names",
        description="Rename each material to match its image texture's base filename "
                    "(e.g. 'RMK_RedWall01.tga' → material 'RMK_RedWall01'). "
                    "Materials with no image texture are left alone",
        default=True,
    )

    def invoke(self, context, event):
        arm_obj = _find_rf_armature(context)
        if arm_obj:
            source = arm_obj.get('rf_source_file', '')
            if source:
                self.filepath = source
        return super().invoke(context, event)

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            self.report({'ERROR'}, "No RF armature found")
            return {'CANCELLED'}

        bones_data = _rf_bones_data(arm_obj)
        if not bones_data:
            self.report({'ERROR'}, "No RF bone data on armature. Import a V3C first.")
            return {'CANCELLED'}

        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        objs, note = _export_mesh_objects(context, arm_obj, self.selected_only)
        if not objs:
            self.report({'ERROR'}, note)
            return {'CANCELLED'}

        # Optionally rename materials to match their texture's base filename
        # (e.g. material 'Mat.001' with image 'RMK_RedWall01.tga' → material 'RMK_RedWall01').
        if self.sync_material_names:
            for mesh_obj in objs:
                try:
                    renamed, conflicts = _sync_material_names_to_textures(mesh_obj)
                    for c in conflicts:
                        self.report({'WARNING'}, f"Material rename skipped: {c}")
                except Exception as e:
                    self.report({'WARNING'}, f"Material rename failed: {e}")

        slots, slot_of = _texture_slots(objs)
        errors = _texture_slot_errors(slots)
        if errors:
            for e in errors:
                self.report({'ERROR'}, e)
            return {'CANCELLED'}

        # Gather collision spheres and prop points from live scene empties
        bone_names = [b['name'] for b in bones_data]
        cspheres = _gather_scene_cspheres(arm_obj, bone_names)
        prop_points = _gather_scene_prop_points(arm_obj, bone_names)

        try:
            with _ExportParts(context, arm_obj, objs, self.apply_modifiers) as parts:
                nv, nt, unweighted = _export_v3c(
                    parts, slots, slot_of, _submesh_name(arm_obj, objs), arm_obj,
                    self.filepath, bones_data, cspheres, prop_points, self.smooth_normals)
        except Exception as e:
            self.report({'ERROR'}, f"Export failed: {e}")
            traceback.print_exc()
            return {'CANCELLED'}

        tex_note = ""
        if self.save_textures:
            saved, skipped = _save_slot_textures(slots, os.path.dirname(os.path.abspath(self.filepath)),
                                                 self.resize_pow2)
            tex_note = f", {len(saved)} texture{'s' if len(saved) != 1 else ''} saved"
            for name, why in skipped:
                self.report({'WARNING'}, f"Texture '{name}' not saved: {why}")

        if note:
            self.report({'WARNING'}, note)
        if unweighted:
            self.report({'WARNING'},
                f"{unweighted} vertices have no bone weights and will collapse in game. Use Check Weights")
        parts_txt = f"{len(objs)} part{'s' if len(objs) != 1 else ''}"
        self.report({'INFO'},
            f"Exported {parts_txt}: {nv} verts, {nt} tris, {len(slots)} texture slot"
            f"{'s' if len(slots) != 1 else ''}, {len(cspheres)} hitboxes, {len(prop_points)} props{tex_note}")
        return {'FINISHED'}


# ═══════════════════════════════════════════════════════════════════════════════
#  PANEL: HELPER
# ═══════════════════════════════════════════════════════════════════════════════

def _get_armature(context):
    """Get RF armature from selection."""
    obj = context.active_object
    if obj and obj.type == 'ARMATURE' and obj.get('rf_bones'):
        return obj
    if obj and obj.type == 'MESH' and obj.parent and obj.parent.type == 'ARMATURE':
        return obj.parent
    return None


def _find_rf_armature(context):
    """Find any RF armature in the scene (for when custom mesh is selected)."""
    arm = _get_armature(context)
    if arm:
        return arm
    for o in context.scene.objects:
        if o.type == 'ARMATURE' and o.get('rf_bones'):
            return o
    return None


def _get_rf_actions(arm_obj):
    """Collect all actions associated with this armature (from NLA + active)."""
    actions = {}
    if not arm_obj or not arm_obj.animation_data:
        return actions
    for track in (arm_obj.animation_data.nla_tracks or []):
        for strip in track.strips:
            if strip.action:
                actions[strip.action.name] = strip.action
    active = arm_obj.animation_data.action
    if active:
        actions[active.name] = active
    return actions


# ═══════════════════════════════════════════════════════════════════════════════
#  PANEL: UI
# ═══════════════════════════════════════════════════════════════════════════════

class RFCHAR_PT_WorkflowPanel(bpy.types.Panel):
    bl_label = "How It Works"
    bl_idname = "RFCHAR_PT_workflow"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "RF Character"
    bl_order = 0
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.label(text="1. Import the RF character (V3C)")
        col.label(text="2. Import your mesh, select it, Auto Setup")
        col.label(text="    (or Auto Align, Seal Gaps, Match Pose,")
        col.label(text="    Copy Weights)")
        col.label(text="3. Paint any spots it selects")
        col.label(text="    in Weight Paint")
        col.label(text="4. Check textures: 7 at most,")
        col.label(text="    names up to 31 characters")
        col.label(text="5. Export V3C (saves the textures too)")


class RFCHAR_OT_ImportRecent(bpy.types.Operator):
    bl_idname = "rfchar.import_recent"
    bl_label = "Import Recent V3C"
    bl_description = "Re-import a recently used V3C file"
    bl_options = {'REGISTER', 'UNDO'}

    filepath: StringProperty()

    def execute(self, context):
        if not self.filepath or not os.path.isfile(self.filepath):
            self.report({'ERROR'}, "File no longer exists")
            # Remove from recent list
            recent = list(context.scene.get('rf_recent_v3c', []))
            if self.filepath in recent:
                recent.remove(self.filepath)
                context.scene['rf_recent_v3c'] = recent
            return {'CANCELLED'}
        bpy.ops.import_scene.rf_v3c(filepath=self.filepath)
        return {'FINISHED'}


class RFCHAR_OT_ClearRecent(bpy.types.Operator):
    bl_idname = "rfchar.clear_recent"
    bl_label = "Clear Recent Files"
    bl_options = {'REGISTER'}

    def execute(self, context):
        context.scene['rf_recent_v3c'] = []
        return {'FINISHED'}


class RFCHAR_OT_ValidateExport(bpy.types.Operator):
    bl_idname = "rfchar.validate_export"
    bl_label = "Validate for Export"
    bl_description = "Check the current character for export problems before you export"
    bl_options = {'REGISTER'}

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            self.report({'ERROR'}, "No RF armature")
            return {'CANCELLED'}

        issues = []
        warnings = []
        info = []

        bones_data = _rf_bones_data(arm_obj)
        if not bones_data:
            issues.append("No RF bone data on armature (import a V3C first)")
        rf_bone_names = {b['name'] for b in bones_data} if bones_data else set()

        objs, note = _export_mesh_objects(context, arm_obj)
        if not objs:
            issues.append(note)
        else:
            if note:
                warnings.append(note)
            info.append("Parts: " + ", ".join(o.name for o in objs))

            slots, _ = _texture_slots(objs)
            issues.extend(_texture_slot_errors(slots))
            for i, s in enumerate(slots):
                p = _slot_problem(s)
                if p and p[0] == 'WARNING':
                    warnings.append(f"Texture {i} '{s['name']}': {p[1]}")
            info.append(f"{len(slots)}/{RF_MAX_TEXTURE_SLOTS} texture slots: "
                        + ", ".join(s['name'] for s in slots))

            unweighted = over_weighted = wrong_bone = flat = 0
            for mesh_obj in objs:
                mesh = mesh_obj.data
                names = [vg.name for vg in mesh_obj.vertex_groups]
                for v in mesh.vertices:
                    valid = [g for g in v.groups if g.group < len(names)
                             and names[g.group] in rf_bone_names and g.weight > 0.001]
                    if not valid:
                        unweighted += 1
                    elif len(valid) > 4:
                        over_weighted += 1
                    if any(g.group < len(names) and names[g.group] not in rf_bone_names
                           and g.weight > 0.001 for g in v.groups):
                        wrong_bone += 1
                if not getattr(mesh, 'has_custom_normals', False):
                    flat += sum(1 for p in mesh.polygons if not p.use_smooth)
            if unweighted:
                issues.append(f"{unweighted} vertices with no bone weights (they collapse in game). "
                              "Use Check Weights")
            if over_weighted:
                warnings.append(f"{over_weighted} vertices with more than 4 bones; export keeps the "
                                "strongest 4 (Limit to 4 Bones shows the result)")
            if wrong_bone:
                info.append(f"{wrong_bone} vertices also weighted to non-RF groups (ignored)")
            if flat:
                info.append(f"{flat} flat-shaded faces will look faceted in game "
                            "(Shade Smooth, or Smooth all normals on export)")

        # Report
        lines = []
        if issues:
            lines.append(f"{len(issues)} ERROR(S):")
            lines.extend([f"  ✗ {i}" for i in issues])
        if warnings:
            lines.append(f"{len(warnings)} WARNING(S):")
            lines.extend([f"  ⚠ {w}" for w in warnings])
        if info:
            lines.extend([f"  · {i}" for i in info])

        if not issues and not warnings:
            self.report({'INFO'}, "Export validation passed — ready to export")
        else:
            for line in lines:
                self.report({'WARNING'} if warnings and not issues else ({'ERROR'} if issues else {'INFO'}), line)
            self.report({'INFO'}, f"Validation: {len(issues)} errors, {len(warnings)} warnings. See System Console for details.")
        print("\n=== RF Character Export Validation ===")
        for line in lines:
            print(line)
        print("======================================")

        return {'FINISHED'} if not issues else {'CANCELLED'}


class RFCHAR_OT_RenameActionsToDB(bpy.types.Operator):
    bl_idname = "rfchar.rename_actions_to_db"
    bl_label = "Rename Actions to DB"
    bl_description = "Match loaded animation names (case-insensitive) to the required animations database and rename them to canonical form"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        arm_obj = _find_rf_armature(context)
        if not arm_obj:
            self.report({'ERROR'}, "No RF armature")
            return {'CANCELLED'}

        req_json = arm_obj.get('rf_required_anims', '[]')
        required = json.loads(req_json) if isinstance(req_json, str) else []
        if not required:
            self.report({'INFO'}, "No required animations list to match against")
            return {'CANCELLED'}

        # Build canonical name map (lowercase no-ext → canonical name w/o ext)
        canonical = {}
        for rfa in required:
            no_ext = os.path.splitext(rfa)[0]
            canonical[no_ext.lower()] = no_ext

        rf_actions = _get_rf_actions(arm_obj)
        renamed = 0
        for aname, action in list(rf_actions.items()):
            lc = aname.lower()
            # Strip .rfa extension if present
            if lc.endswith('.rfa'):
                lc = lc[:-4]
            if lc in canonical and action.name != canonical[lc]:
                action.name = canonical[lc]
                renamed += 1

        self.report({'INFO'}, f"Renamed {renamed} action{'s' if renamed != 1 else ''}")
        return {'FINISHED'}


# ═══════════════════════════════════════════════════════════════════════════════
#  TEXTURE ATLAS — combine multiple material textures into one
# ═══════════════════════════════════════════════════════════════════════════════

def _collect_mesh_images(meshes):
    """Returns OrderedDict: image → list of (mesh_obj, material_index)"""
    from collections import OrderedDict
    result = OrderedDict()
    for obj in meshes:
        for slot_idx, slot in enumerate(obj.material_slots):
            mat = slot.material
            if not mat or not mat.use_nodes or not mat.node_tree:
                continue
            img = None
            # Prefer the image connected to Base Color, else first image node
            bsdf = mat.node_tree.nodes.get('Principled BSDF')
            if bsdf and 'Base Color' in bsdf.inputs:
                for link in bsdf.inputs['Base Color'].links:
                    if link.from_node.type == 'TEX_IMAGE' and link.from_node.image:
                        img = link.from_node.image
                        break
            if not img:
                for node in mat.node_tree.nodes:
                    if node.type == 'TEX_IMAGE' and node.image:
                        img = node.image
                        break
            if img:
                result.setdefault(img, []).append((obj, slot_idx))
    return result


# Custom property on an image: whether Combine Textures puts it into the atlas
ATLAS_TICK = "rf_atlas"


class RFCHAR_AtlasImageItem(bpy.types.PropertyGroup):
    """One texture offered to Generate Texture Atlas; name = image datablock name."""
    name: StringProperty()
    include: BoolProperty(name="Include", default=True,
                          description="Put this texture into the atlas. Unticked textures keep their own material")
    label: StringProperty()


class RFCHAR_OT_GenerateAtlas(bpy.types.Operator):
    bl_idname = "rfchar.generate_atlas"
    bl_label = "Generate Texture Atlas"
    bl_description = ("Combine the ticked textures of the selected meshes into one atlas TGA, remap their UVs "
                      "and give those faces one atlas material. Unticked textures are left as they are")
    bl_options = {'REGISTER', 'UNDO'}

    images: CollectionProperty(type=RFCHAR_AtlasImageItem)

    atlas_size: EnumProperty(
        name="Size",
        items=[
            ('128', "128x128", "128x128 atlas"),
            ('256', "256x256", "256x256 atlas"),
            ('512', "512x512", "512x512 atlas (recommended)"),
            ('1024', "1024x1024", "1024x1024 atlas (high quality)"),
            ('2048', "2048x2048", "2048x2048 atlas (very high quality)"),
        ],
        default='512',
    )

    atlas_name: StringProperty(
        name="Name",
        description="Atlas filename without extension",
        default="atlas",
    )

    output_dir: StringProperty(
        name="Output Folder",
        subtype='DIR_PATH',
        default="",
    )

    file_format: EnumProperty(
        name="Format",
        items=[
            ('TGA', "TGA", "Targa (RF standard)"),
            ('PNG', "PNG", "PNG (lossless)"),
        ],
        default='TGA',
    )

    replace_materials: BoolProperty(
        name="Replace materials with atlas material",
        description="Remove individual material slots and assign single atlas material",
        default=True,
    )

    remap_uvs: BoolProperty(
        name="Remap UVs",
        description="Transform UVs to reference the correct atlas region",
        default=True,
    )

    def invoke(self, context, event):
        # Default name from active object or armature
        arm_obj = _find_rf_armature(context)
        if arm_obj and arm_obj.get('rf_source_file'):
            self.atlas_name = os.path.splitext(arm_obj['rf_source_file'])[0] + "_atlas"
        elif context.active_object:
            self.atlas_name = context.active_object.name + "_atlas"

        # The last texture folder used (remembered across sessions)
        remembered = _load_texture_folder() or context.scene.get('rf_texture_folder')
        if remembered:
            self.output_dir = remembered

        # Offer every texture on the selected meshes. The tick lives on the image
        # itself (edits to an operator's own list in a dialog don't reach execute),
        # so it is also remembered for next time; new textures start ticked
        self.images.clear()
        for img in _collect_mesh_images(self._meshes(context)):
            if ATLAS_TICK not in img:
                img[ATLAS_TICK] = True

        return context.window_manager.invoke_props_dialog(self, width=400)

    @staticmethod
    def _meshes(context):
        """Selected meshes (or the active one), else the parts bound to the RF
        armature; never the imported RF meshes."""
        meshes = [o for o in context.selected_objects
                  if o.type == 'MESH' and not o.get('rf_original_mesh')]
        active = context.active_object
        if not meshes and active and active.type == 'MESH' and not active.get('rf_original_mesh'):
            meshes = [active]
        if not meshes:
            arm_obj = _find_rf_armature(context)
            if arm_obj:
                meshes = [o for o in _export_mesh_objects(context, arm_obj)[0]
                          if not o.get('rf_original_mesh')]
        return meshes

    def _included(self, img):
        """Whether an image goes into the atlas: the tick stored on the image, or,
        when a script passes the images list, that list."""
        if self.images:
            item = self.images.get(img.name)
            return item is None or item.include
        return bool(img.get(ATLAS_TICK, True))

    def draw(self, context):
        layout = self.layout
        meshes = self._meshes(context)
        images = [img for img in _collect_mesh_images(meshes) if ATLAS_TICK in img]
        if not images:
            layout.label(text="No textured materials found on selected mesh(es)", icon='ERROR')
            return

        ticked = sum(1 for img in images if img[ATLAS_TICK])
        box = layout.box()
        box.label(text=f"Textures on {len(meshes)} mesh(es): {ticked} of {len(images)} ticked",
                  icon='IMAGE_DATA')
        col = box.column(align=True)
        for img in images:
            col.prop(img, f'["{ATLAS_TICK}"]', text=f"{img.name}  ({img.size[0]}x{img.size[1]})")

        layout.separator()
        layout.prop(self, "atlas_name")
        layout.prop(self, "atlas_size")
        layout.prop(self, "file_format")
        layout.prop(self, "output_dir")
        layout.separator()
        layout.prop(self, "remap_uvs")
        layout.prop(self, "replace_materials")

    def execute(self, context):
        import numpy as np
        meshes = self._meshes(context)
        if not meshes:
            self.report({'ERROR'}, "Select a mesh (or meshes) to atlas")
            return {'CANCELLED'}

        images_map = _collect_mesh_images(meshes)
        if not images_map:
            self.report({'ERROR'}, "No image textures found on any material")
            return {'CANCELLED'}
        img_list = [img for img in images_map if self._included(img)]
        if not img_list:
            self.report({'ERROR'}, "Tick at least one texture to put into the atlas")
            return {'CANCELLED'}
        if not self.output_dir:
            self.report({'ERROR'}, "Pick an output folder")
            return {'CANCELLED'}
        out_folder = bpy.path.abspath(self.output_dir)
        try:
            os.makedirs(out_folder, exist_ok=True)
        except Exception as e:
            self.report({'ERROR'}, f"Can't create folder: {e}")
            return {'CANCELLED'}

        # Read every ticked texture
        pixels = {}
        skipped = []
        for img in img_list:
            rgba = _image_rgba(img)
            if rgba is None:
                skipped.append(img.name)
            else:
                pixels[img] = rgba
        img_list = [img for img in img_list if img in pixels]
        if not img_list:
            self.report({'ERROR'}, f"No textures could be read (files missing?): {', '.join(skipped[:3])}")
            return {'CANCELLED'}

        # Square power-of-two tiles: bigger textures get more room; halve the
        # biggest until they all fit
        atlas_size = int(self.atlas_size)
        sizes = {img: min(_nearest_pow2(max(a.shape[0], a.shape[1])), atlas_size)
                 for img, a in pixels.items()}
        while sum(s * s for s in sizes.values()) > atlas_size * atlas_size:
            biggest = max(sizes, key=lambda k: sizes[k])
            if sizes[biggest] <= 16:
                self.report({'ERROR'}, f"{len(sizes)} textures don't fit a {atlas_size} atlas. "
                                       "Pick a bigger size")
                return {'CANCELLED'}
            sizes[biggest] //= 2
        positions = _pack_pow2_squares(sizes, atlas_size)

        # Compose. Each tile keeps a border copied from its opposite edge (the
        # texture wraps), so filtering and faces that overhang their tile a
        # little still show the right texture
        atlas = np.zeros((atlas_size, atlas_size, 4), dtype=np.float32)
        atlas[..., 3] = 1.0
        rects = {}   # image -> (u0, v0, uv size of the texture inside its tile, wrap margin)
        for img in img_list:
            s = sizes[img]
            x, y = positions[img]
            pad = max(1, s // 32)
            inner = s - 2 * pad
            tile = _resize_rgba(pixels[img], inner, inner)
            tile = np.pad(tile, ((pad, pad), (pad, pad), (0, 0)), mode='wrap')
            atlas[y:y + s, x:x + s] = tile
            rects[img] = ((x + pad) / atlas_size, (y + pad) / atlas_size, inner / atlas_size, pad / inner)

        uses_alpha = any(_material_uses_alpha(m) for img in img_list
                         for _, m in _image_materials(images_map[img]))
        ext = ".tga" if self.file_format == 'TGA' else ".png"
        atlas_img_name = self.atlas_name + ext
        out_path = os.path.join(out_folder, atlas_img_name)
        err = _write_rgba_tga(atlas, out_path, uses_alpha, resize_pow2=False,
                              file_format='TARGA_RAW' if self.file_format == 'TGA' else 'PNG')
        if err:
            self.report({'ERROR'}, f"Save failed: {err}")
            return {'CANCELLED'}
        atlas_img = bpy.data.images.load(out_path, check_existing=True)
        atlas_img.reload()

        context.scene['rf_texture_folder'] = out_folder
        _save_texture_folder(self.output_dir)

        # Each mesh datablock once, even when several selected objects share it
        unique_meshes = list({id(o.data): o for o in meshes}.values())

        # Remap UVs of the faces whose texture went into the atlas. A face lying
        # outside 0..1 (tiling UVs) is first moved back by whole texture repeats
        overhang = 0
        if self.remap_uvs:
            for obj in unique_meshes:
                mesh = obj.data
                uv_layer = mesh.uv_layers.active
                if not uv_layer:
                    continue
                slot_img = {i: _material_base_color_image(s.material)
                            for i, s in enumerate(obj.material_slots)}
                uvs = [0.0] * (2 * len(mesh.loops))
                uv_layer.data.foreach_get('uv', uvs)
                for poly in mesh.polygons:
                    rect = rects.get(slot_img.get(poly.material_index))
                    if not rect:
                        continue
                    u0, v0, size, margin = rect
                    loops = poly.loop_indices
                    us = [uvs[2 * l] for l in loops]
                    vs = [uvs[2 * l + 1] for l in loops]
                    fu = math.floor(min(us) + 1e-3)
                    fv = math.floor(min(vs) + 1e-3)
                    if max(us) - fu > 1.0 + margin or max(vs) - fv > 1.0 + margin:
                        overhang += 1
                    for l in loops:
                        uvs[2 * l] = u0 + (uvs[2 * l] - fu) * size
                        uvs[2 * l + 1] = v0 + (uvs[2 * l + 1] - fv) * size
                uv_layer.data.foreach_set('uv', uvs)
                mesh.update()

        # Replace the atlased materials with one atlas material; the rest stay
        if self.replace_materials:
            atlased = set(img_list)
            atlas_mat = _atlas_material(self.atlas_name, atlas_img, uses_alpha)
            for obj in unique_meshes:
                mesh = obj.data
                old_mats = list(mesh.materials)
                into_atlas = {i for i, m in enumerate(old_mats)
                              if _material_base_color_image(m) in atlased}
                if not into_atlas:
                    continue
                keep = [i for i in range(len(old_mats)) if i not in into_atlas]
                new_index = {old: new for new, old in enumerate(keep)}
                atlas_index = len(keep)
                for i in into_atlas:
                    new_index[i] = atlas_index
                indices = [0] * len(mesh.polygons)
                mesh.polygons.foreach_get('material_index', indices)
                last = max(len(old_mats) - 1, 0)
                indices = [new_index.get(min(mi, last), atlas_index) for mi in indices]
                mesh.materials.clear()
                for i in keep:
                    mesh.materials.append(old_mats[i])
                mesh.materials.append(atlas_mat)
                mesh.polygons.foreach_set('material_index', indices)
                mesh.update()

        for name in skipped:
            self.report({'WARNING'}, f"Not combined (file missing?): {name}")
        if overhang:
            self.report({'WARNING'}, f"{overhang} faces stretch across a texture repeat and may show "
                                     "a neighbouring texture")
        left = len(images_map) - len(img_list)
        tiles = ", ".join(f"{sizes[i]}" for i in img_list)
        self.report({'INFO'},
            f"Atlas '{atlas_img_name}' saved: {len(img_list)} textures in {atlas_size}x{atlas_size} "
            f"(tiles {tiles})" + (f", {left} left as they were" if left else ""))
        return {'FINISHED'}


def _image_materials(uses):
    """(object, material) pairs for an image's (object, slot index) uses."""
    out = []
    for obj, slot_idx in uses:
        if slot_idx < len(obj.material_slots) and obj.material_slots[slot_idx].material:
            out.append((obj, obj.material_slots[slot_idx].material))
    return out


def _atlas_material(name, atlas_img, uses_alpha):
    """The atlas material, named like the atlas file (so the V3C names the texture
    right). An existing one is rebuilt in place, so meshes already using it keep it."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for node in [n for n in nt.nodes if n.type == 'TEX_IMAGE']:
        nt.nodes.remove(node)
    bsdf = nt.nodes.get('Principled BSDF') or nt.nodes.new('ShaderNodeBsdfPrincipled')
    tex_node = nt.nodes.new('ShaderNodeTexImage')
    tex_node.image = atlas_img
    tex_node.location = (-300, 300)
    nt.links.new(tex_node.outputs['Color'], bsdf.inputs['Base Color'])
    if uses_alpha:
        nt.links.new(tex_node.outputs['Alpha'], bsdf.inputs['Alpha'])
    mat.use_backface_culling = False
    return mat


class RFCHAR_OT_FixTextureNames(bpy.types.Operator):
    bl_idname = "rfchar.fix_texture_names"
    bl_label = "Sync Texture Names"
    bl_description = "Ensure each material's image texture filename ends in .tga and matches what the V3C exporter will write. Renames material to match image filename."
    bl_options = {'REGISTER', 'UNDO'}

    force_tga: BoolProperty(
        name="Force .tga extension",
        description="Change extensions like .png/.jpg/.dds on image names to .tga (filename only, not the actual file)",
        default=True,
    )
    sync_material_names: BoolProperty(
        name="Rename material to match texture",
        description="Rename each material to match its image's base filename (without extension)",
        default=True,
    )

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=400)

    def execute(self, context):
        # Find all mesh objects to process
        meshes = [o for o in context.selected_objects if o.type == 'MESH']
        if not meshes and context.active_object and context.active_object.type == 'MESH':
            meshes = [context.active_object]
        # Also include armature's mesh children if an armature is active
        arm_obj = _find_rf_armature(context)
        if arm_obj:
            for c in arm_obj.children:
                if c.type == 'MESH' and c not in meshes and not c.hide_viewport:
                    meshes.append(c)
        if not meshes:
            self.report({'ERROR'}, "No meshes found — select a mesh or armature")
            return {'CANCELLED'}

        fixed_imgs = 0
        fixed_mats = 0
        scanned_mats = 0
        issues = []

        seen_materials = set()
        for obj in meshes:
            for slot in obj.material_slots:
                mat = slot.material
                if not mat or mat.name in seen_materials:
                    continue
                seen_materials.add(mat.name)
                scanned_mats += 1

                # Find the image in this material
                img = None
                if mat.use_nodes and mat.node_tree:
                    # Prefer Base Color connected image
                    bsdf = mat.node_tree.nodes.get('Principled BSDF')
                    if bsdf and 'Base Color' in bsdf.inputs:
                        for link in bsdf.inputs['Base Color'].links:
                            if link.from_node.type == 'TEX_IMAGE' and link.from_node.image:
                                img = link.from_node.image
                                break
                    if not img:
                        for node in mat.node_tree.nodes:
                            if node.type == 'TEX_IMAGE' and node.image:
                                img = node.image
                                break

                if not img:
                    issues.append(f"'{mat.name}' has no image texture")
                    continue

                # Force a clean .tga extension on the image name (strips any
                # accumulated double extensions like 'foo.png.tga' → 'foo.tga')
                old_img_name = img.name
                if self.force_tga:
                    new_img_name = _normalize_tex_name(img.name)
                    if img.name != new_img_name:
                        img.name = new_img_name
                        fixed_imgs += 1

                # Sync material name to match image (without extension)
                if self.sync_material_names:
                    base_name = _normalize_tex_name(img.name)[:-4]  # drop trailing .tga
                    if mat.name != base_name:
                        # Check for conflicts
                        existing = bpy.data.materials.get(base_name)
                        if existing and existing != mat:
                            issues.append(f"Can't rename '{mat.name}' → '{base_name}' (name taken)")
                        else:
                            mat.name = base_name
                            fixed_mats += 1

        lines = [f"Scanned {scanned_mats} materials"]
        if fixed_imgs:
            lines.append(f"Renamed {fixed_imgs} image(s) to .tga extension")
        if fixed_mats:
            lines.append(f"Renamed {fixed_mats} material(s) to match texture")
        for i in issues:
            lines.append(f"⚠ {i}")

        self.report({'INFO'}, " · ".join(lines))
        return {'FINISHED'}


# Stock multiplayer characters (pc_multi.tbl) by the mesh they use, with the
# entity.tbl skin each one wears: (screen name, skin name, skin textures in
# material order across all LODs). No skin: the game uses the mesh's own names.
_RF_MP_CHARACTERS = {
    'admin_fem.v3c': [
        ('Female Administrator 1', '', None),
    ],
    'admin_male.v3c': [
        ('Gryphon', 'gryphon', ['gryph_limbs.tga', 'gryph_chest.tga', 'gryph_face.tga', 'gryph_limbs-mip2.tga', 'gryph_chest-mip2.tga', 'gryph_face-mip2.tga', 'gryph_limbs-mip3.tga', 'gryph_chest-mip3.tga', 'gryph_face-mip3.tga']),
    ],
    'admin_male2.v3c': [
        ('Big Administrator 2', 'e', ['fat_admin01_P01b.tga', 'fat_admin01_P02b.tga', 'fat_admin01_P03e.tga', 'fat_admin01_P01b-mip2.tga', 'fat_admin01_P02b-mip2.tga', 'fat_admin01_P03e-mip2.tga', 'fat_admin01_P01b-mip3.tga', 'fat_admin01_P02b-mip3.tga', 'fat_admin01_P03e-mip3.tga']),
    ],
    'elite_security_guard.v3c': [
        ('Elite Guard', 'e', ['elite_limbs.tga', 'elite_chest.tga', 'elite_face_e.tga', 'elite_limbs-mip2.tga', 'elite_chest-mip2.tga', 'elite_face_e-mip2.tga', 'elite_limbs-mip3.tga', 'elite_chest-mip3.tga', 'elite_face_e-mip3.tga']),
    ],
    'env_scientist.v3c': [
        ('Envirosuit Scientist 1', '', None),
    ],
    'envirosuit_guard.v3c': [
        ('Envirosuit Guard', 'd', ['enviro_guard_limbs.tga', 'enviro_guard_chest.tga', 'enviro_guard_face_g.tga', 'enviro_guard_glass.tga', 'enviro_guard_limbs_mip1.tga', 'enviro_guard_chest_mip1.tga', 'enviro_guard_face_g-mip1.tga', 'enviro_guard_glass_mip1.tga', 'enviro_guard_limbs_mip2.tga', 'enviro_guard_chest_mip2.tga', 'enviro_guard_face_g-mip2.tga', 'enviro_guard_glass_mip2.tga']),
    ],
    'eos.v3c': [
        ('Eos', '', None),
    ],
    'hendrix.v3c': [
        ('Hendrix', 'hendrix', ['hendrix_1.tga', 'hendrix_2.tga', 'hendrix_3.tga', 'hendrix_1.tga', 'hendrix_1-mip2.tga', 'hendrix_2-mip2.tga', 'hendrix_3-mip2.tga', 'hendrix_1-mip2.tga', 'hendrix_1-mip3.tga', 'hendrix_2-mip3.tga', 'hendrix_3-mip3.tga', 'hendrix_1-mip3.tga']),
    ],
    'masako.v3c': [
        ('Masako', '', None),
    ],
    'medic01.v3c': [
        ('Medic', 'e', ['med_append-bloody.tga', 'med_chest-bloody.tga', 'med_face_e.tga', 'med_append-bloody_mip1.tga', 'med_chest-bloody_mip1.tga', 'med_face_e-mip2.tga', 'med_append-bloody_mip2.tga', 'med_chest-bloody_mip2.tga', 'med_face_e-mip3.tga']),
    ],
    'merc_grunt.v3c': [
        ('Grunt Mercenary', 'd', ['MercGrunt_Parts01d.tga', 'MercGrunt_Parts02d.tga', 'MercGrunt_Parts03d.tga', 'MercGrunt_Parts01d.tga', 'MercGrunt_Parts01d-mip2.tga', 'MercGrunt_Parts02d-mip2.tga', 'MercGrunt_Parts03d-mip2.tga', 'MercGrunt_Parts01d-mip3.tga', 'MercGrunt_Parts02d-mip3.tga', 'MercGrunt_Parts03d-mip3.tga']),
    ],
    'miner.v3c': [
        ('Envirosuit Parker', 'parker', ['Envro_Torso.tga', 'Envro_LegsArms.tga', 'Parker_face.tga', 'Envro_FacePlate.tga', 'Envro_Torso-mip2.tga', 'Envro_LegsArms-mip2.tga', 'Parker_face-mip2.tga', 'Envro_FacePlate.tga', 'Envro_Torso-mip3.tga', 'Envro_LegsArms-mip3.tga', 'Parker_face-mip3.tga', 'Envro_FacePlate.tga']),
    ],
    'multi_guard2.v3c': [
        ('Ultor Guard 2', '', None),
    ],
    'non_env_miner_fem.v3c': [
        ('Female Miner', 'f', ['non_miner_fem01_01b.tga', 'non_miner_fem01_02.tga', 'non_miner_fem01_03f.tga', 'non_miner_fem01_04f.tga', 'non_miner_fem01_01b-mip2.tga', 'non_miner_fem01_02-mip2.tga', 'non_miner_fem01_03-mip2.tga', 'non_miner_fem01_04f-mip2.tga', 'non_miner_fem01_01b-mip3.tga', 'non_miner_fem01_02-mip3.tga', 'non_miner_fem01_03-mip3.tga', 'non_miner_fem01_04f-mip3.tga']),
    ],
    'nurse1.v3c': [
        ('Nurse', 'd', ['nurse02_01.tga', 'nurse02_02.tga', 'nurse02_03.tga', 'nurse02_04c.tga', 'nurse02_01-mip2.tga', 'nurse02_02-mip2.tga', 'nurse01_03-mip2.tga', 'nurse02_04c-mip2.tga', 'nurse02_01-mip3.tga', 'nurse02_02-mip3.tga', 'nurse01_03-mip3.tga', 'nurse02_04c-mip3.tga']),
    ],
    'parker_sci.v3c': [
        ('Scientist Parker', '', None),
    ],
    'parker_suit.v3c': [
        ('Executive Parker', '', None),
    ],
    'riot_guard.v3c': [
        ('Riot Guard', '', None),
    ],
    'tech01.v3c': [
        ('Technician', '', None),
    ],
    'ult_scientist.v3c': [
        ('Scientist', '', None),
    ],
}


def _mp_characters(arm_obj):
    """(mesh file name, stock multiplayer characters using it) for the RF
    character this armature came from."""
    source = (arm_obj.get('rf_source_file', '') or '').lower()
    key = os.path.splitext(source)[0] + '.v3c' if source else ''
    return key, _RF_MP_CHARACTERS.get(key, [])


def _skin_texture_count(arm_obj, skin):
    """How many of a skin's names belong to the full-detail mesh. Skins list every
    LOD in material order; the RF mesh's own texture count is LOD 0's share."""
    original = _rf_original_mesh(arm_obj)
    n = len(original.material_slots) if original else len(skin)
    return min(n, len(skin))


def _active_texture_slot(context, slots):
    """The texture picked in the Textures panel (clamped), or -1 with none."""
    if not slots:
        return -1
    return min(max(context.scene.rfchar_tex_active, 0), len(slots) - 1)


def _texture_panel_state(context):
    """(armature, parts, slots, slot_of, note) for the texture tools."""
    arm_obj = _find_rf_armature(context)
    if not arm_obj:
        return None, [], [], {}, "No RF armature found"
    objs, note = _export_mesh_objects(context, arm_obj)
    if not objs:
        return arm_obj, [], [], {}, note
    slots, slot_of = _texture_slots(objs)
    return arm_obj, objs, slots, slot_of, note


def _set_material_image(mat, old_img, new_img):
    """Point the material's image node(s) showing old_img at new_img; with none,
    add an image node on Base Color."""
    mat.use_nodes = True
    nt = mat.node_tree
    nodes = [n for n in nt.nodes if n.type == 'TEX_IMAGE' and old_img is not None and n.image == old_img]
    if not nodes:
        bsdf = nt.nodes.get('Principled BSDF') or nt.nodes.new('ShaderNodeBsdfPrincipled')
        tex = nt.nodes.new('ShaderNodeTexImage')
        tex.location = (-300, 300)
        nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
        nodes = [tex]
    for n in nodes:
        n.image = new_img


def _material_base_color(mat):
    """The Principled Base Color of a material without a texture (linear RGBA)."""
    if mat and mat.use_nodes and mat.node_tree:
        bsdf = mat.node_tree.nodes.get('Principled BSDF')
        if bsdf and 'Base Color' in bsdf.inputs:
            return tuple(bsdf.inputs['Base Color'].default_value)
    if mat:
        return tuple(mat.diffuse_color)
    return (0.8, 0.8, 0.8, 1.0)


def _rf_safe_tex_name(name, taken):
    """An RF-safe '<name>.tga': ASCII letters, digits, '_' and '-', at most 31
    characters with the extension, unique among taken (lower-case names)."""
    base = _normalize_tex_name(name)[:-4]
    base = ''.join(c if c.isascii() and (c.isalnum() or c in '_-') else '_' for c in base)
    base = base[:RF_MAX_TEX_NAME_LEN - 4] or 'texture'
    cand, n = base, 2
    while (cand + '.tga').lower() in taken:
        suffix = f"_{n}"
        cand = base[:RF_MAX_TEX_NAME_LEN - 4 - len(suffix)] + suffix
        n += 1
    taken.add((cand + '.tga').lower())
    return cand + '.tga'


class RFCHAR_OT_TextureSlotSelect(bpy.types.Operator):
    bl_idname = "rfchar.texture_slot_select"
    bl_label = "Select Texture"
    bl_description = "Pick this texture to rename it, replace its image or select its faces"
    bl_options = {'INTERNAL'}

    index: IntProperty(default=0)

    def execute(self, context):
        context.scene.rfchar_tex_active = self.index
        return {'FINISHED'}


class RFCHAR_OT_SelectTextureFaces(bpy.types.Operator):
    bl_idname = "rfchar.select_texture_faces"
    bl_label = "Select Faces"
    bl_description = "Select the faces that use this texture, in Edit Mode on your parts"
    bl_options = {'REGISTER', 'UNDO'}

    index: IntProperty(default=-1)

    def execute(self, context):
        arm_obj, objs, slots, slot_of, note = _texture_panel_state(context)
        if not slots:
            self.report({'ERROR'}, note or "No textures")
            return {'CANCELLED'}
        si = self.index if 0 <= self.index < len(slots) else _active_texture_slot(context, slots)
        context.scene.rfchar_tex_active = si
        if context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')

        hit = []
        for o in objs:
            mis = {mi for (name, mi), s in slot_of.items() if name == o.name and s == si}
            me = o.data
            idx = [0] * len(me.polygons)
            me.polygons.foreach_get('material_index', idx)
            fsel = [mi in mis for mi in idx]
            vsel = [False] * len(me.vertices)
            for p, on in zip(me.polygons, fsel):
                if on:
                    for v in p.vertices:
                        vsel[v] = True
            me.polygons.foreach_set('select', fsel)
            me.vertices.foreach_set('select', vsel)
            me.edges.foreach_set('select', [vsel[e.vertices[0]] and vsel[e.vertices[1]] for e in me.edges])
            me.update()
            if any(fsel):
                hit.append(o)
        if not hit:
            self.report({'WARNING'}, "No faces use this texture")
            return {'CANCELLED'}
        _select_only(context, hit, hit[0])
        bpy.ops.object.mode_set(mode='EDIT')
        context.tool_settings.mesh_select_mode = (False, False, True)
        self.report({'INFO'}, f"Selected the faces using {slots[si]['name']}")
        return {'FINISHED'}


class RFCHAR_OT_ReplaceTexture(bpy.types.Operator, ImportHelper):
    bl_idname = "rfchar.replace_texture"
    bl_label = "Replace Image"
    bl_description = "Pick a new image file for this texture; every material using it switches to the new image"
    bl_options = {'REGISTER', 'UNDO'}

    filter_glob: StringProperty(default="*.tga;*.png;*.jpg;*.jpeg;*.dds;*.bmp;*.tif;*.tiff;*.psd",
                                options={'HIDDEN'})
    index: IntProperty(default=-1)

    def execute(self, context):
        arm_obj, objs, slots, slot_of, note = _texture_panel_state(context)
        if not slots:
            self.report({'ERROR'}, note or "No textures")
            return {'CANCELLED'}
        si = self.index if 0 <= self.index < len(slots) else _active_texture_slot(context, slots)
        slot = slots[si]
        if not slot['materials']:
            self.report({'ERROR'}, "This texture has no material to change. Give those faces a material first")
            return {'CANCELLED'}
        try:
            img = bpy.data.images.load(self.filepath, check_existing=True)
        except Exception as e:
            self.report({'ERROR'}, f"Can't load the image: {e}")
            return {'CANCELLED'}
        for mat in slot['materials']:
            _set_material_image(mat, slot['image'], img)
        self.report({'INFO'}, f"Texture {si + 1} now uses {img.name}")
        return {'FINISHED'}


class RFCHAR_OT_ConvertTextures(bpy.types.Operator):
    bl_idname = "rfchar.convert_textures"
    bl_label = "Convert Textures for RF"
    bl_description = (
        "Write every texture of your mesh as an RF-ready TGA into one folder (power-of-two size, safe name, "
        "24-bit, or 32-bit when it uses alpha) and switch your materials to those files. A material with "
        "only a colour gets a small texture of that colour. Your original files are not touched"
    )
    bl_options = {'REGISTER', 'UNDO'}

    directory: StringProperty(name="Folder", subtype='DIR_PATH',
                              description="Where the RF textures are written")
    max_size: EnumProperty(
        name="Largest size",
        description="Bigger textures are scaled down to this",
        items=[('256', "256", ""), ('512', "512", ""), ('1024', "1024", ""),
               ('2048', "2048", ""), ('4096', "4096", "")],
        default='1024',
    )
    fp_arms: BoolProperty(
        name="Also make first-person arm textures",
        description="Write the hand, forearm and upper-arm textures of the arms seen in first person, "
                    "repainted in your mesh's colours (see Make First-Person Arms)",
        default=True,
    )

    def invoke(self, context, event):
        if not self.directory:
            # The last texture folder used (remembered across sessions), else
            # an rf_textures folder next to the .blend
            remembered = _load_texture_folder() or context.scene.get('rf_texture_folder')
            if remembered:
                self.directory = remembered
            elif bpy.data.filepath:
                self.directory = os.path.join(os.path.dirname(bpy.data.filepath), 'rf_textures')
        return context.window_manager.invoke_props_dialog(self, width=420)

    def draw(self, context):
        layout = self.layout
        _, _, slots, _, note = _texture_panel_state(context)
        colour_only = sum(1 for s in slots if s['image'] is None and s['materials'])
        layout.label(text=f"{len(slots)} texture{'s' if len(slots) != 1 else ''}"
                          + (f", {colour_only} from a colour only" if colour_only else ""))
        layout.prop(self, "directory")
        layout.prop(self, "max_size")
        arm_obj = _find_rf_armature(context)
        if arm_obj and _fp_arm_sets(arm_obj):
            row = layout.row()
            row.enabled = bool(_find_game_folder(arm_obj))
            row.prop(self, "fp_arms")
            if not row.enabled:
                layout.label(text="Red Faction's folder not found: use Make First-Person Arms", icon='INFO')

    def execute(self, context):
        import numpy as np
        arm_obj, objs, slots, slot_of, note = _texture_panel_state(context)
        if not slots:
            self.report({'ERROR'}, note or "No textures")
            return {'CANCELLED'}
        folder = bpy.path.abspath(self.directory) if self.directory else ""
        if not folder:
            self.report({'ERROR'}, "Pick a folder for the RF textures (save the .blend to get one by default)")
            return {'CANCELLED'}
        os.makedirs(folder, exist_ok=True)

        taken = set()
        done = 0
        problems = []
        for i, s in enumerate(slots):
            mats = s['materials']
            if not mats:
                problems.append(f"{i + 1}: no material")
                continue
            src = s['image']
            name = _rf_safe_tex_name(src.name if src is not None else mats[0].name, taken)
            path = os.path.join(folder, name)
            use_alpha = bool(s['flags'] & RF_MAT_ALPHA)
            if src is not None:
                err = _write_tga(src, path, use_alpha, True, int(self.max_size))
            else:
                r, g, b, a = _material_base_color(mats[0])
                c = np.clip(np.array([r, g, b], dtype=np.float32), 0.0, 1.0)
                c = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
                rgba = np.ones((64, 64, 4), dtype=np.float32)
                rgba[..., :3] = c
                err = _write_rgba_tga(rgba, path, False)
            if err:
                problems.append(f"{i + 1} {s['name']}: {err}")
                continue
            new_img = bpy.data.images.load(path, check_existing=True)
            new_img.reload()
            for mat in mats:
                _set_material_image(mat, src, new_img)
            done += 1

        context.scene['rf_texture_folder'] = folder
        _save_texture_folder(self.directory)
        for p in problems:
            self.report({'WARNING'}, f"Not converted: {p}")
        arms = ""
        game = _find_game_folder(arm_obj) if self.fp_arms and _fp_arm_sets(arm_obj) else ""
        if game:
            try:
                written, arm_problems = _make_fp_arms(arm_obj, objs, folder, game)
            except Exception as e:
                written, arm_problems = [], [str(e)]
            for p in arm_problems:
                self.report({'WARNING'}, f"First-person arms: {p}")
            if written:
                share = _fp_arms_note(arm_obj, written)
                arms = f", and {len(written)} first-person arm textures" + (f". {share}" if share else "")
        self.report({'INFO'}, f"Converted {done} texture{'s' if done != 1 else ''} into {folder}{arms}")
        return {'FINISHED'} if done else {'CANCELLED'}


# ═══════════════════════════════════════════════════════════════════════════════
#  FIRST-PERSON ARMS (the stock table, archive reading and recolouring are in
#  rf_arms.py; this part reads the scene and writes the files)
# ═══════════════════════════════════════════════════════════════════════════════

def _game_folder_config_path():
    """Config file remembering where Red Faction is installed."""
    try:
        return os.path.join(bpy.utils.user_resource('CONFIG'), 'rf_character_game_folder.txt')
    except Exception:
        return None


def _save_game_folder(path):
    cfg = _game_folder_config_path()
    if not cfg or not path:
        return
    try:
        os.makedirs(os.path.dirname(cfg), exist_ok=True)
        with open(cfg, 'w', encoding='utf-8') as f:
            f.write(path)
    except Exception as e:
        print(f"[RF Character] Could not save game folder: {e}")


_GAME_FOLDER_CACHE = None


def _find_game_folder(arm_obj=None):
    """The Red Faction install folder (the one holding maps1.vpp): the remembered
    one, else the first found among the usual places and the folders above
    the files in use. '' when there is none."""
    global _GAME_FOLDER_CACHE
    if _GAME_FOLDER_CACHE and rf_arms.is_game_folder(_GAME_FOLDER_CACHE):
        return _GAME_FOLDER_CACHE
    tries = []
    cfg = _game_folder_config_path()
    if cfg and os.path.isfile(cfg):
        try:
            with open(cfg, 'r', encoding='utf-8') as f:
                tries.append(f.read().strip())
        except Exception:
            pass
    try:
        import winreg
        for key in (r"SOFTWARE\WOW6432Node\Volition\Red Faction", r"SOFTWARE\Volition\Red Faction"):
            for value in ("InstallPath", "Path", "InstallDir"):
                try:
                    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as k:
                        tries.append(str(winreg.QueryValueEx(k, value)[0]))
                except OSError:
                    pass
    except ImportError:
        pass
    for drive in "CDEFG":
        for sub in (r"Red Faction", r"RedFaction", r"Games\Red Faction", r"Games\RedFaction",
                    r"GOG Games\Red Faction", r"Program Files (x86)\Steam\steamapps\common\Red Faction",
                    r"SteamLibrary\steamapps\common\Red Faction", r"Program Files (x86)\THQ\Red Faction",
                    r"Program Files (x86)\Red Faction"):
            tries.append(f"{drive}:\\{sub}")
    starts = [_load_texture_folder(), _load_master_folder(), bpy.data.filepath]
    if arm_obj:
        starts.append(arm_obj.get('rf_anim_folder', ''))
    for start in starts:
        d = bpy.path.abspath(start) if start else ''
        for _ in range(5):
            if not d:
                break
            tries.append(d)
            up = os.path.dirname(d.rstrip("\\/"))
            if up == d:
                break
            d = up
    for t in tries:
        if t and rf_arms.is_game_folder(t):
            _GAME_FOLDER_CACHE = t
            return t
    return ''


def _fp_arm_sets(arm_obj):
    """[(screen name, (hand, forearm, bicep))] for the stock multiplayer characters
    that use this RF character's mesh."""
    _, chars = _mp_characters(arm_obj)
    return [(screen, rf_arms.FP_ARMS[screen]) for screen, _, _ in chars if screen in rf_arms.FP_ARMS]


def _arm_part_colors(arm_obj, objs):
    """{'hand': rgb, 'forearm': rgb, 'bicep': rgb} (sRGB 0..1, None when the part has
    no faces): the main colour of your mesh where it follows the RF hand, forearm
    and upper-arm bones."""
    import numpy as np
    rig = _RFRig(arm_obj, _rf_original_mesh(arm_obj))
    regions = rf_arms.arm_bones(rig.heads, rig.tails, rig.parents, rig.W, rig.verts)
    slots, slot_of = _texture_slots(objs)
    pixels = {}
    colors = {p: [] for p in rf_arms.PARTS}
    weights = {p: [] for p in rf_arms.PARTS}
    for o in objs:
        me = o.data
        W = _read_rf_weights(o, rig.bone_names)
        if not len(W) or not W.any():
            continue
        me.calc_loop_triangles()
        nt = len(me.loop_triangles)
        if not nt:
            continue
        tv = np.empty(nt * 3, dtype=np.int32)
        me.loop_triangles.foreach_get('vertices', tv)
        tl = np.empty(nt * 3, dtype=np.int32)
        me.loop_triangles.foreach_get('loops', tl)
        mi = np.empty(nt, dtype=np.int32)
        me.loop_triangles.foreach_get('material_index', mi)
        area = np.empty(nt, dtype=np.float32)
        me.loop_triangles.foreach_get('area', area)
        part = rf_arms.triangle_parts(W, tv.reshape(-1, 3), regions)
        layer = me.uv_layers.active
        tri_uv = None
        if layer:
            uv = np.empty(len(me.loops) * 2, dtype=np.float32)
            layer.data.foreach_get('uv', uv)
            tri_uv = uv.reshape(-1, 2)[tl.reshape(-1, 3)]
        for m in np.unique(mi[part >= 0]):
            si = slot_of.get((o.name, int(m)))
            slot = slots[si] if si is not None else None
            img = slot['image'] if slot else None
            flat = None
            if img is not None and tri_uv is not None:
                if img.name not in pixels:
                    pixels[img.name] = _image_rgba(img)
                rgba = pixels[img.name]
            else:
                rgba = None
            if rgba is None:
                mat = slot['materials'][0] if slot and slot['materials'] else None
                c = np.clip(np.array(_material_base_color(mat)[:3], dtype=np.float32), 0.0, 1.0)
                flat = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)
            for k, name in enumerate(rf_arms.PARTS):
                sel = (part == k) & (mi == m)
                if not sel.any():
                    continue
                if flat is not None:
                    colors[name].append(np.repeat(flat[None], int(sel.sum()), axis=0))
                    weights[name].append(area[sel])
                else:
                    colors[name].append(rf_arms.triangle_colors(rgba, tri_uv[sel]).reshape(-1, 3))
                    weights[name].append(np.repeat(area[sel], 7))
    out = {}
    for name in rf_arms.PARTS:
        out[name] = (rf_arms.dominant_color(np.vstack(colors[name]), np.concatenate(weights[name]))
                     if colors[name] else None)
    return out


def _make_fp_arms(arm_obj, objs, folder, game_folder, screens=None, team='SAME'):
    """Write first-person arm textures for your character into folder: the stock
    hand, forearm and upper-arm textures of the given stock characters (all that
    use this mesh when None), repainted in your mesh's colours, each with its
    _red and _blue team version. Returns (written file names, problems)."""
    sets = [x for x in _fp_arm_sets(arm_obj) if screens is None or x[0] in screens]
    if not sets:
        return [], ["No stock multiplayer character uses this mesh"]
    if not game_folder or not rf_arms.is_game_folder(game_folder):
        return [], ["Red Faction's folder (the one with maps1.vpp) wasn't found"]
    if not _rf_original_mesh(arm_obj):
        return [], ["The RF mesh isn't in the scene. Import the V3C first"]
    colors = _arm_part_colors(arm_obj, objs)
    if all(c is None for c in colors.values()):
        return [], ["Your mesh has no faces on the arm bones yet. Copy weights first"]
    # A part without faces of its own takes the next part's colour up the arm
    order = list(rf_arms.PARTS)
    for i, name in enumerate(order):
        if colors[name] is None:
            near = [colors[n] for n in order[i + 1:] + order[:i][::-1] if colors[n] is not None]
            colors[name] = near[0]
    jobs = {}
    for _, files in sets:
        for name, fname in zip(order, files):
            jobs.setdefault(fname.lower(), (fname, name))
    wanted = [os.path.splitext(f)[0] + suffix + '.tga' for f, _ in jobs.values()
              for suffix in ('', '_red', '_blue')]
    stock = rf_arms.read_game_files(game_folder, wanted)
    written, problems = [], []
    os.makedirs(folder, exist_ok=True)
    for fname, part in jobs.values():
        stem = os.path.splitext(fname)[0]
        try:
            base = rf_arms.decode_tga(stock[(stem + '.tga').lower()])
            red = stock.get((stem + '_red.tga').lower())
            blue = stock.get((stem + '_blue.tga').lower())
            red = rf_arms.decode_tga(red) if red else None
            blue = rf_arms.decode_tga(blue) if blue else None
            if red is not None and (blue is None or red.shape != base.shape or blue.shape != base.shape):
                red = blue = None
        except (KeyError, ValueError) as e:
            problems.append(f"{fname}: not found in the game's files" if isinstance(e, KeyError)
                            else f"{fname}: {e}")
            continue
        for suffix, img in rf_arms.make_arm_texture(base, red, blue, colors[part], team).items():
            out_name = stem + suffix + '.tga'
            err = _write_rgba_tga(img, os.path.join(folder, out_name), False, resize_pow2=False)
            if err:
                problems.append(f"{out_name}: {err}")
            else:
                written.append(out_name)
    return written, problems


def _fp_arms_note(arm_obj, written):
    """What else the written arm textures change: stock characters on other meshes
    whose arms use the same files."""
    mine = {screen for screen, _ in _fp_arm_sets(arm_obj)}
    others = [c for c in rf_arms.characters_sharing(written) if c not in mine]
    return f"These files are also the arms of {', '.join(others)}" if others else ""


class RFCHAR_OT_MakeFPArms(bpy.types.Operator):
    bl_idname = "rfchar.make_fp_arms"
    bl_label = "Make First-Person Arms"
    bl_description = (
        "Write the textures of the arms you see in first person for this character: the stock hand, "
        "forearm and upper-arm textures, repainted in your mesh's colours, with their red and blue "
        "team versions. Put them in your mod next to the character's textures"
    )
    bl_options = {'REGISTER'}

    directory: StringProperty(name="Folder", subtype='DIR_PATH',
                              description="Where the arm textures are written")
    game_folder: StringProperty(name="Red Faction", subtype='DIR_PATH',
                                description="The game's folder (the one with maps1.vpp). The stock arm "
                                            "textures are read from its .vpp files; nothing is changed there")
    team: EnumProperty(
        name="Team games",
        items=[('SAME', "Same arms", "The red and blue team versions equal the normal one"),
               ('TINT', "Red and blue cloth", "The cloth of the arms turns red or blue, as on stock characters")],
        default='SAME',
    )

    def invoke(self, context, event):
        if not self.directory:
            remembered = _load_texture_folder() or context.scene.get('rf_texture_folder')
            if remembered:
                self.directory = remembered
            elif bpy.data.filepath:
                self.directory = os.path.join(os.path.dirname(bpy.data.filepath), 'rf_textures')
        if not self.game_folder:
            self.game_folder = _find_game_folder(_find_rf_armature(context))
        return context.window_manager.invoke_props_dialog(self, width=440)

    def draw(self, context):
        layout = self.layout
        arm_obj = _find_rf_armature(context)
        for screen, files in (_fp_arm_sets(arm_obj) if arm_obj else []):
            layout.label(text=f"{screen}: {', '.join(dict.fromkeys(files))}")
        layout.prop(self, "directory")
        layout.prop(self, "game_folder")
        layout.prop(self, "team")

    def execute(self, context):
        arm_obj, objs, slots, _, note = _texture_panel_state(context)
        if not arm_obj or not objs:
            self.report({'ERROR'}, note or "No mesh to take colours from")
            return {'CANCELLED'}
        folder = bpy.path.abspath(self.directory) if self.directory else ""
        if not folder:
            self.report({'ERROR'}, "Pick a folder for the arm textures")
            return {'CANCELLED'}
        game = bpy.path.abspath(self.game_folder) if self.game_folder else _find_game_folder(arm_obj)
        written, problems = _make_fp_arms(arm_obj, objs, folder, game, team=self.team)
        for p in problems:
            self.report({'WARNING'}, p)
        if not written:
            self.report({'ERROR'}, problems[0] if problems else "Nothing written")
            return {'CANCELLED'}
        _save_game_folder(game)
        share = _fp_arms_note(arm_obj, written)
        self.report({'INFO'}, f"Wrote {len(written)} first-person arm textures into {folder}"
                              + (f". {share}" if share else ""))
        return {'FINISHED'}


class RFCHAR_OT_UseGameTextureNames(bpy.types.Operator):
    bl_idname = "rfchar.use_game_texture_names"
    bl_label = "Use These Names"
    bl_description = (
        "Rename your textures, in order, to the names this character's skin loads, so your files replace "
        "those stock textures. They replace them for every character that uses the same files"
    )
    bl_options = {'REGISTER', 'UNDO'}

    character: IntProperty(default=0)

    def execute(self, context):
        arm_obj, objs, slots, slot_of, note = _texture_panel_state(context)
        if not slots:
            self.report({'ERROR'}, note or "No textures")
            return {'CANCELLED'}
        _, chars = _mp_characters(arm_obj)
        if not 0 <= self.character < len(chars) or not chars[self.character][2]:
            self.report({'ERROR'}, "That character has no skin; your own names are used")
            return {'CANCELLED'}
        screen, skin_name, skin = chars[self.character]
        n = _skin_texture_count(arm_obj, skin)
        for s, target in zip(slots[:n], skin[:n]):
            if s['image'] is not None:
                s['image'].name = target
            elif s['materials']:
                s['materials'][0].name = os.path.splitext(target)[0]
        self.report({'INFO'}, f"Renamed {min(n, len(slots))} textures to {screen}'s skin")
        if len(slots) > n:
            self.report({'WARNING'}, f"{screen}'s skin covers {n} textures; textures {n + 1}-{len(slots)} "
                                     f"show the wrong image in game. Combine down to {n}")
        return {'FINISHED'}


def _rf_panel_poll(context):
    return _find_rf_armature(context) is not None


class RFCHAR_PT_MainPanel(bpy.types.Panel):
    bl_label = "RF Character"
    bl_idname = "RFCHAR_PT_main"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "RF Character"
    bl_order = 1

    def draw(self, context):
        layout = self.layout
        scn = context.scene
        arm_obj = _find_rf_armature(context)

        # ── Info ──
        if arm_obj:
            box = layout.box()
            col = box.column(align=True)
            col.label(text=arm_obj.get('rf_source_file', arm_obj.name), icon='ARMATURE_DATA')
            extras = [f"{len(arm_obj.data.bones)} bones"]
            rf_actions = _get_rf_actions(arm_obj)
            if rf_actions:
                extras.append(f"{len(rf_actions)} anims")
            pp_count = len([c for c in arm_obj.children if c.type == 'EMPTY' and c.get('rf_prop_point')])
            cs_count = len([c for c in arm_obj.children if c.type == 'EMPTY' and c.name.startswith('CS_')])
            if pp_count:
                extras.append(f"{pp_count} props")
            if cs_count:
                extras.append(f"{cs_count} hitboxes")
            col.label(text="  ·  ".join(extras))

        # ── Step 1: the RF character ──
        layout.label(text="1. Import the RF character", icon='IMPORT')
        row = layout.row(align=True)
        row.scale_y = 1.2
        row.operator("import_scene.rf_v3c", text="Import V3C", icon='IMPORT')
        row.operator("rfchar.find_textures", text="Find Textures", icon='VIEWZOOM')

        recent = list(scn.get('rf_recent_v3c', []))
        if recent:
            box = layout.box()
            row = box.row()
            row.label(text="Recent", icon='FILE_REFRESH')
            row.operator("rfchar.clear_recent", text="", icon='X', emboss=False)
            col = box.column(align=True)
            for fp in recent[:5]:
                op = col.operator("rfchar.import_recent", text=os.path.basename(fp), icon='FILE')
                op.filepath = fp

        if not arm_obj:
            layout.label(text="Start with the stock character", icon='INFO')
            layout.label(text="your mesh will replace")


class RFCHAR_PT_MeshPanel(bpy.types.Panel):
    bl_label = "2. Your Mesh"
    bl_idname = "RFCHAR_PT_mesh"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "RF Character"
    bl_parent_id = "RFCHAR_PT_main"
    bl_order = 0

    @classmethod
    def poll(cls, context):
        return _rf_panel_poll(context)

    def draw(self, context):
        layout = self.layout
        arm_obj = _find_rf_armature(context)
        row = layout.row()
        row.scale_y = 1.2
        row.operator("rfchar.import_custom_mesh", text="Import Mesh", icon='FILE_FOLDER')

        box = layout.box()
        box.label(text="Select your mesh (all its parts):")
        row = box.row()
        row.scale_y = 1.4
        row.operator("rfchar.auto_setup", text="Auto Setup", icon=_icon('SOLO_ON'))
        col = box.column(align=True)
        col.label(text="Lines it up, seals gaps, fits it to the")
        col.label(text="skeleton, copies weights, fixes the rest")

        layout.label(text="Or step by step:")
        row = layout.row(align=True)
        row.operator("rfchar.auto_align", icon=_icon('ORIENTATION_GIMBAL'))
        row.operator("rfchar.fit_to_rf_mesh", text="Height Only", icon=_icon('SNAP_ON'))
        row = layout.row(align=True)
        row.label(text="Turn:")
        row.operator("rfchar.turn_parts", text="+90°", icon=_icon('LOOP_BACK')).angle = 90.0
        row.operator("rfchar.turn_parts", text="-90°", icon=_icon('LOOP_FORWARDS')).angle = -90.0
        row.operator("rfchar.turn_parts", text="180°", icon=_icon('ARROW_LEFTRIGHT')).angle = 180.0
        note = arm_obj.get('rf_fit_note') if arm_obj else None
        if note:
            layout.label(text=note, icon='INFO')
        row = layout.row(align=True)
        row.operator("rfchar.seal_gaps", icon=_icon('AUTOMERGE_ON'))
        row.operator("rfchar.match_pose", icon=_icon('POSE_HLT'))
        if arm_obj and arm_obj.data.pose_position == 'POSE' and _armature_is_posed(arm_obj) \
                and not (arm_obj.animation_data and arm_obj.animation_data.action):
            layout.label(text="Posed: Copy Weights will use this pose", icon=_icon('ARMATURE_DATA'))

        parts = _bound_custom_meshes(context, arm_obj)
        if parts:
            layout.label(text=f"Bound parts: {', '.join(p.name for p in parts[:3])}"
                              f"{'...' if len(parts) > 3 else ''}", icon='MESH_DATA')

        box = layout.box()
        box.label(text="Show / Hide", icon='HIDE_OFF')
        row = box.row(align=True)
        row.operator("rfchar.toggle_rf_mesh", text="RF Mesh", icon='MESH_DATA')
        row.operator("rfchar.toggle_hitboxes", text="Hitboxes", icon='MESH_UVSPHERE')
        row = box.row(align=True)
        row.operator("rfchar.toggle_prop_points", text="Props", icon='EMPTY_ARROWS')
        row.operator("rfchar.toggle_lods", text="LODs", icon='MOD_DECIM')


class RFCHAR_PT_WeightsPanel(bpy.types.Panel):
    bl_label = "3. Weights"
    bl_idname = "RFCHAR_PT_weights"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "RF Character"
    bl_parent_id = "RFCHAR_PT_main"
    bl_order = 1

    @classmethod
    def poll(cls, context):
        return _rf_panel_poll(context)

    def draw(self, context):
        layout = self.layout
        layout.label(text="Select your mesh (all its parts):")
        row = layout.row()
        row.scale_y = 1.3
        row.operator("rfchar.transfer_weights", icon='MOD_DATA_TRANSFER')
        layout.operator("rfchar.repair_mesh", icon=_icon('TOOL_SETTINGS'))
        row = layout.row(align=True)
        row.operator("rfchar.check_weights", icon='VIEWZOOM')
        row.operator("rfchar.clean_weights", icon='MOD_VERTEX_WEIGHT')
        obj = context.active_object
        if obj and obj.type == 'MESH' and not obj.get('rf_original_mesh'):
            if context.mode == 'PAINT_WEIGHT':
                layout.operator("object.mode_set", text="Done Painting", icon='OBJECT_DATAMODE').mode = 'OBJECT'
            else:
                layout.operator("object.mode_set", text="Weight Paint", icon='WPAINT_HLT').mode = 'WEIGHT_PAINT'


class RFCHAR_PT_TexturesPanel(bpy.types.Panel):
    bl_label = "4. Textures"
    bl_idname = "RFCHAR_PT_textures"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "RF Character"
    bl_parent_id = "RFCHAR_PT_main"
    bl_order = 2

    @classmethod
    def poll(cls, context):
        return _rf_panel_poll(context)

    def draw(self, context):
        layout = self.layout
        arm_obj, objs, slots, slot_of, note = _texture_panel_state(context)
        if not slots:
            layout.label(text=note or "No textures", icon='INFO')
            return

        row = layout.row()
        row.scale_y = 1.3
        row.operator("rfchar.convert_textures", icon='IMAGE_DATA')

        # ── The textures, click one to work on it ──
        over = len(slots) > RF_MAX_TEXTURE_SLOTS
        layout.label(text=f"{len(slots)} of {RF_MAX_TEXTURE_SLOTS} textures used"
                          + (" (too many)" if over else ""),
                     icon='ERROR' if over else 'TEXTURE')
        active = _active_texture_slot(context, slots)
        col = layout.column(align=True)
        for i, s in enumerate(slots):
            p = _slot_problem(s)
            img = s['image']
            size = f"   {img.size[0]}x{img.size[1]}" if img is not None and img.size[0] else ""
            icon = ('ERROR' if p[0] == 'ERROR' else 'INFO') if p else 'TEXTURE'
            op = col.operator("rfchar.texture_slot_select", text=f"{i + 1}.  {s['name']}{size}",
                              icon=icon, depress=(i == active))
            op.index = i

        s = slots[active]
        box = layout.box()
        box.label(text=f"Texture {active + 1}")
        if s['image'] is not None:
            box.prop(s['image'], "name", text="Rename")
        elif s['materials']:
            box.prop(s['materials'][0], "name", text="Rename")
            box.label(text="Colour only, no image yet")
        row = box.row(align=True)
        row.operator("rfchar.replace_texture", text="Replace Image", icon='FILEBROWSER').index = active
        row.operator("rfchar.select_texture_faces", text="Select Faces", icon='FACESEL').index = active
        if s['flags'] & RF_MAT_ALPHA:
            box.label(text="Uses alpha (saved 32-bit)")
        p = _slot_problem(s)
        if p:
            # Blender has no 'WARNING' icon: 'ERROR' is the warning triangle
            box.label(text=p[1], icon='CANCEL' if p[0] == 'ERROR' else 'ERROR')

        layout.operator("rfchar.generate_atlas", text="Combine Textures...", icon='TEXTURE')

        # ── What the game loads ──
        key, chars = _mp_characters(arm_obj)
        box = layout.box()
        box.label(text="In multiplayer", icon='COMMUNITY')
        if not chars:
            box.label(text=f"No stock character uses {key or 'this mesh'}")
            return
        for ci, (screen, skin_name, skin) in enumerate(chars):
            if not skin:
                box.label(text=f"{screen}: your names are used", icon='CHECKMARK')
                _draw_fp_arms(box, screen)
                continue
            n = _skin_texture_count(arm_obj, skin)
            names = [x['name'].lower() for x in slots[:n]]
            matches = names == [x.lower() for x in skin[:len(names)]] and len(slots) <= n
            box.label(text=f'{screen}: skin "{skin_name}" loads', icon='CHECKMARK' if matches else 'ERROR')
            col = box.column(align=True)
            for i in range(n):
                col.label(text=f"   {i + 1}.  {skin[i]}")
            if len(slots) > n:
                box.label(text=f"Only {n} textures fit this skin", icon='ERROR')
            if not matches:
                box.operator("rfchar.use_game_texture_names", icon='SORTALPHA').character = ci
            _draw_fp_arms(box, screen)
        if any(screen in rf_arms.FP_ARMS for screen, _, _ in chars):
            box.operator("rfchar.make_fp_arms", icon=_icon('VIEW_PAN'))


def _draw_fp_arms(layout, screen):
    """The first-person arm textures a stock character uses, in a panel."""
    files = rf_arms.FP_ARMS.get(screen)
    if not files:
        return
    col = layout.column(align=True)
    col.label(text="   First-person arms (also _red, _blue):")
    for part, fname in zip(rf_arms.PARTS, files):
        col.label(text=f"      {rf_arms.PART_LABELS[part]}:  {fname}")


class RFCHAR_PT_ExportPanel(bpy.types.Panel):
    bl_label = "5. Export"
    bl_idname = "RFCHAR_PT_export"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "RF Character"
    bl_parent_id = "RFCHAR_PT_main"
    bl_order = 3

    @classmethod
    def poll(cls, context):
        return _rf_panel_poll(context)

    def draw(self, context):
        layout = self.layout
        arm_obj = _find_rf_armature(context)
        objs, note = _export_mesh_objects(context, arm_obj)
        if objs:
            layout.label(text=f"Writes {len(objs)} part{'s' if len(objs) != 1 else ''} as one mesh",
                         icon='CHECKMARK')
        if note:
            layout.label(text=note, icon='INFO')
        row = layout.row(align=True)
        row.operator("rfchar.validate_export", text="Validate", icon='CHECKMARK')
        sub = row.row(align=True)
        sub.scale_x = 1.4
        sub.operator("export_scene.rf_v3c", text="Export V3C", icon='EXPORT')


class RFCHAR_PT_AnimationsPanel(bpy.types.Panel):
    bl_label = "Animations"
    bl_idname = "RFCHAR_PT_animations"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "RF Character"
    bl_order = 2
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        scn = context.scene
        arm_obj = _find_rf_armature(context)

        row = layout.row(align=True)
        row.operator("import_scene.rf_rfa", text="Import RFA", icon='ACTION')
        if arm_obj:
            row.operator("rfchar.browse_anim_folder", text="Batch Anims", icon='FILE_FOLDER')

        # ── Master Animation Folder ──
        box = layout.box()
        box.label(text="Master Animation Folder", icon='BOOKMARKS')
        master = _get_master_folder(context)
        if master:
            row = box.row(align=True)
            row.label(text=os.path.basename(master.rstrip(os.sep)) or master, icon='CHECKMARK')
            row.operator("rfchar.set_master_folder", text="", icon='FILEBROWSER')
            row.operator("rfchar.clear_master_folder", text="", icon='X')
            box.prop(scn, 'rfchar_auto_load_anims')
        else:
            box.operator("rfchar.set_master_folder", text="Set Folder...", icon='FILE_FOLDER')
            box.label(text="Auto-loads anims when you import a V3C", icon='INFO')

        # ── Batch File List (only when files scanned) ──
        if arm_obj and len(scn.rfchar_anim_files) > 0:
            row = layout.row(align=True)
            row.label(text=f"{len(scn.rfchar_anim_files)} files")
            row.operator("rfchar.select_all_anims", text="All")
            row.operator("rfchar.deselect_all_anims", text="None")

            layout.template_list(
                "RFCHAR_UL_AnimList", "",
                scn, "rfchar_anim_files",
                scn, "rfchar_anim_list_index",
                rows=5
            )

            selected_count = sum(1 for f in scn.rfchar_anim_files if f.selected)
            row = layout.row(align=True)
            row.operator("rfchar.import_selected_anims",
                        text=f"Import ({selected_count})", icon='IMPORT')
            row.operator("rfchar.clear_anim_list", text="", icon='X')

        if arm_obj:
            col = layout.column(align=True)
            active_action = arm_obj.animation_data.action if arm_obj.animation_data else None
            if active_action:
                col.operator("export_scene.rf_rfa",
                           text=f"Export '{active_action.name}'", icon='ACTION')
            else:
                col.label(text="No active animation", icon='INFO')
            if _get_rf_actions(arm_obj):
                col.operator("rfchar.export_all_rfa", icon='EXPORT')


class RFCHAR_PT_AdvancedPanel(bpy.types.Panel):
    bl_label = "Advanced"
    bl_idname = "RFCHAR_PT_advanced"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "RF Character"
    bl_order = 3
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return _rf_panel_poll(context)

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.label(text="When there's no RF mesh to copy from:")
        col.operator("rfchar.bind_to_armature", icon='CONSTRAINT_BONE')
        layout.separator()
        col = layout.column(align=True)
        col.label(text="Textures:")
        col.operator("rfchar.fix_texture_names", text="Sync Texture Names", icon='FILE_REFRESH')


class RFCHAR_PT_LoadedAnimsPanel(bpy.types.Panel):
    bl_label = "Loaded Animations"
    bl_idname = "RFCHAR_PT_loaded_anims"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "RF Character"
    bl_parent_id = "RFCHAR_PT_animations"

    @classmethod
    def poll(cls, context):
        arm_obj = _find_rf_armature(context)
        return arm_obj is not None and _get_rf_actions(arm_obj)

    def draw_header(self, context):
        arm_obj = _find_rf_armature(context)
        rf_actions = _get_rf_actions(arm_obj) if arm_obj else {}
        self.layout.label(text=f"({len(rf_actions)})")

    def draw(self, context):
        layout = self.layout
        arm_obj = _find_rf_armature(context)
        rf_actions = _get_rf_actions(arm_obj)
        active_action = arm_obj.animation_data.action if arm_obj.animation_data else None
        active_name = active_action.name if active_action else ""

        # Rest pose button
        layout.operator("rfchar.rest_pose", text="Rest Pose", icon='ARMATURE_DATA')

        # Search box
        row = layout.row(align=True)
        row.prop(context.scene, 'rfchar_anim_search', text="", icon='VIEWZOOM')

        # Grouping toggle
        row = layout.row(align=True)
        row.prop(context.scene, 'rfchar_anim_group_by', text="Group by", expand=True)

        search = (context.scene.rfchar_anim_search or '').lower()
        group_by = context.scene.rfchar_anim_group_by

        def categorize(name):
            n = name.lower()
            weapons = {
                '12mm': ('12mm', 'hg_', '_hg'),
                'Assault Rifle': ('_ar_', 'arifle', 'ar_'),
                'Shotgun': ('_sg_', 'shotgun', 'sg_'),
                'Sniper Rifle': ('_sr_', 'sniper'),
                'Rocket Launcher': ('_rl_', '_rl.', 'rl_'),
                'Flamethrower': ('_ft_', 'flamethrower', 'ft_'),
                'Machine Pistol': ('_mp_', '_smc_', 'smw_'),
                'Heavy MG': ('_hmac_', 'hmac'),
                'Grenade': ('_grn_', '_gren_', 'grenade'),
                'Rail Driver': ('_rr_', 'rrif', 'rail'),
                'Riot Stick': ('riotstick', 'rstick', '_rs_'),
                'Riot Shield': ('rshield', 'riotshield'),
                'Remote Charge': ('rcharge', 'remotecharge', '_rc_'),
                'Scope AR': ('_sar_', 'scope'),
                'Shoulder Cannon': ('shoulder', '_sc_'),
            }
            for cat, patterns in weapons.items():
                if any(p in n for p in patterns):
                    return cat
            if 'death' in n or '_dead' in n: return 'Death'
            if 'flinch' in n or 'blast' in n or 'hit_' in n: return 'Flinch/Hit'
            if 'corpse' in n: return 'Corpse'
            if any(s in n for s in ('walk', 'run', 'stand', 'crouch', 'idle', 'swim', 'jump', 'freefall', 'sidestep')):
                return 'Movement'
            if 'talk' in n or 'cower' in n or 'alarm' in n: return 'Voice/Idle'
            return 'Other'

        # Filter
        filtered_names = [n for n in rf_actions.keys() if not search or search in n.lower()]

        if not filtered_names:
            layout.label(text="No matches", icon='INFO')
            return

        if group_by == 'CATEGORY':
            groups = {}
            for name in filtered_names:
                cat = categorize(name)
                groups.setdefault(cat, []).append(name)
            cat_order = ['Movement', '12mm', 'Assault Rifle', 'Shotgun', 'Sniper Rifle',
                        'Rocket Launcher', 'Flamethrower', 'Machine Pistol', 'Heavy MG',
                        'Scope AR', 'Grenade', 'Rail Driver', 'Riot Stick', 'Riot Shield',
                        'Remote Charge', 'Shoulder Cannon', 'Death', 'Flinch/Hit',
                        'Corpse', 'Voice/Idle', 'Other']
            for cat in cat_order:
                if cat not in groups:
                    continue
                names = sorted(groups[cat])
                box = layout.box()
                box.label(text=f"{cat} ({len(names)})", icon='DISCLOSURE_TRI_DOWN')
                col = box.column(align=True)
                for aname in names:
                    self._draw_anim_button(col, aname, active_name)
        else:
            col = layout.column(align=True)
            for aname in sorted(filtered_names):
                self._draw_anim_button(col, aname, active_name)

    def _draw_anim_button(self, col, aname, active_name):
        is_active = (aname == active_name)
        row = col.row(align=True)
        op = row.operator("rfchar.set_active_action", text=aname,
                         icon='PLAY' if is_active else 'DOT',
                         depress=is_active)
        op.action_name = aname
        row.operator("rfchar.delete_animation", text="", icon='X').action_name = aname


class RFCHAR_PT_RequiredAnimsPanel(bpy.types.Panel):
    bl_label = "Required Animations"
    bl_idname = "RFCHAR_PT_required_anims"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "RF Character"
    bl_parent_id = "RFCHAR_PT_animations"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        arm_obj = _find_rf_armature(context)
        return arm_obj is not None and arm_obj.get('rf_required_anims')

    def draw_header(self, context):
        arm_obj = _find_rf_armature(context)
        req_json = arm_obj.get('rf_required_anims', '[]') if arm_obj else '[]'
        required = json.loads(req_json) if isinstance(req_json, str) else []
        rf_actions = _get_rf_actions(arm_obj) if arm_obj else {}
        loaded_names = set()
        for aname in rf_actions.keys():
            loaded_names.add(aname.lower())
            loaded_names.add(aname.lower() + '.rfa')
            if aname.lower().endswith('.rfa'):
                loaded_names.add(aname.lower()[:-4])
        loaded_count = sum(1 for r in required if r.lower() in loaded_names
                          or os.path.splitext(r)[0].lower() in loaded_names)
        self.layout.label(text=f"({loaded_count}/{len(required)})")

    def draw(self, context):
        layout = self.layout
        arm_obj = _find_rf_armature(context)
        req_json = arm_obj.get('rf_required_anims', '[]')
        required = json.loads(req_json) if isinstance(req_json, str) else []
        if not required:
            return

        # Get loaded action names (lowercase, stripped of extension for matching)
        rf_actions = _get_rf_actions(arm_obj)
        loaded_names = set()
        for aname in rf_actions.keys():
            loaded_names.add(aname.lower())
            loaded_names.add(aname.lower() + '.rfa')
            if aname.lower().endswith('.rfa'):
                loaded_names.add(aname.lower()[:-4])

        # Count loaded vs total
        loaded_count = sum(1 for r in required if r.lower() in loaded_names
                          or os.path.splitext(r)[0].lower() in loaded_names)
        total = len(required)
        missing = total - loaded_count

        # Summary
        box = layout.box()
        row = box.row()
        if missing == 0:
            row.label(text=f"All {total} animations loaded")
        else:
            row.label(text=f"{loaded_count}/{total} loaded, {missing} missing",
                     icon='ERROR' if missing > 0 else 'NONE')

        # Load / Delete buttons
        row = box.row(align=True)
        if missing > 0:
            row.operator("rfchar.load_required_anims",
                        text=f"Load Missing ({missing})", icon='IMPORT')
        if loaded_count > 0:
            row.operator("rfchar.delete_all_animations",
                        text=f"Delete All ({loaded_count})", icon='TRASH')

        # Show remembered folder (if any) with change option
        folder = arm_obj.get('rf_anim_folder') or context.scene.get('rf_last_anim_folder')
        if folder:
            row = box.row(align=True)
            row.label(text=os.path.basename(folder.rstrip(os.sep)) or folder, icon='FILE_FOLDER')
            op = row.operator("rfchar.load_required_anims", text="", icon='FILEBROWSER')
            op.force_browse = True

        # Master folder status
        try:
            master = _get_master_folder(context)
            row = box.row(align=True)
            if master:
                row.label(text=f"Master: {os.path.basename(master.rstrip(os.sep)) or master}",
                         icon='BOOKMARKS')
                if missing > 0:
                    row.operator("rfchar.autoload_from_master", text="Auto-Load", icon='IMPORT')
            else:
                row.operator("rfchar.set_master_folder", text="Set Master Folder...", icon='FILE_FOLDER')
        except Exception:
            pass

        # Toggle between full list and missing-only (collapsible via bl_options)
        row = box.row(align=True)
        row.prop(context.scene, 'rfchar_required_filter', expand=True)

        req_filter = context.scene.rfchar_required_filter

        # Flat checklist
        col = box.column(align=True)
        for rfa in sorted(required):
            name_no_ext = os.path.splitext(rfa)[0]
            name_no_ext_lc = name_no_ext.lower()
            is_loaded = (rfa.lower() in loaded_names or name_no_ext_lc in loaded_names)

            if req_filter == 'MISSING' and is_loaded:
                continue
            if req_filter == 'LOADED' and not is_loaded:
                continue

            icon = 'CHECKBOX_HLT' if is_loaded else 'CHECKBOX_DEHLT'
            col.label(text=name_no_ext, icon=icon)


# ═══════════════════════════════════════════════════════════════════════════════
#  REGISTRATION
# ═══════════════════════════════════════════════════════════════════════════════

def _menu_import(self, context):
    self.layout.operator(RFCHAR_OT_ImportV3C.bl_idname, text="RF Character Mesh (.v3c/.v3m)")
    self.layout.operator(RFCHAR_OT_ImportRFA.bl_idname, text="RF Animation (.rfa)")

def _menu_export(self, context):
    self.layout.operator(RFCHAR_OT_ExportV3C.bl_idname, text="RF Character Mesh (.v3c)")
    self.layout.operator(RFCHAR_OT_ExportRFA.bl_idname, text="RF Animation (.rfa)")

_classes = (
    RFCHAR_AnimFileItem,
    RFCHAR_AtlasImageItem,
    RFCHAR_UL_AnimList,
    RFCHAR_OT_ImportV3C,
    RFCHAR_OT_ImportRFA,
    RFCHAR_OT_BrowseAnimFolder,
    RFCHAR_OT_ImportSelectedAnims,
    RFCHAR_OT_SelectAllAnims,
    RFCHAR_OT_DeselectAllAnims,
    RFCHAR_OT_ClearAnimList,
    RFCHAR_OT_SetActiveAction,
    RFCHAR_OT_ImportCustomMesh,
    RFCHAR_OT_FitToRFMesh,
    RFCHAR_OT_BindToArmature,
    RFCHAR_OT_TransferWeights,
    RFCHAR_OT_AutoAlign,
    RFCHAR_OT_TurnParts,
    RFCHAR_OT_MatchPose,
    RFCHAR_OT_RepairMesh,
    RFCHAR_OT_SealGaps,
    RFCHAR_OT_AutoSetup,
    RFCHAR_OT_ToggleRFMesh,
    RFCHAR_OT_ToggleHitboxes,
    RFCHAR_OT_TogglePropPoints,
    RFCHAR_OT_ToggleLODs,
    RFCHAR_OT_RestPose,
    RFCHAR_OT_DeleteAnimation,
    RFCHAR_OT_DeleteAllAnimations,
    RFCHAR_OT_CheckWeights,
    RFCHAR_OT_CleanWeights,
    RFCHAR_OT_TextureSlotSelect,
    RFCHAR_OT_SelectTextureFaces,
    RFCHAR_OT_ReplaceTexture,
    RFCHAR_OT_ConvertTextures,
    RFCHAR_OT_UseGameTextureNames,
    RFCHAR_OT_MakeFPArms,
    RFCHAR_OT_FindTextures,
    RFCHAR_OT_LoadRequiredAnims,
    RFCHAR_OT_AutoLoadFromMaster,
    RFCHAR_OT_SetMasterFolder,
    RFCHAR_OT_ClearMasterFolder,
    RFCHAR_OT_ImportRecent,
    RFCHAR_OT_ClearRecent,
    RFCHAR_OT_ValidateExport,
    RFCHAR_OT_RenameActionsToDB,
    RFCHAR_OT_GenerateAtlas,
    RFCHAR_OT_FixTextureNames,
    RFCHAR_OT_ExportRFA,
    RFCHAR_OT_ExportAllRFA,
    RFCHAR_OT_ExportV3C,
    RFCHAR_PT_WorkflowPanel,
    RFCHAR_PT_MainPanel,
    RFCHAR_PT_MeshPanel,
    RFCHAR_PT_WeightsPanel,
    RFCHAR_PT_TexturesPanel,
    RFCHAR_PT_ExportPanel,
    RFCHAR_PT_AnimationsPanel,
    RFCHAR_PT_LoadedAnimsPanel,
    RFCHAR_PT_RequiredAnimsPanel,
    RFCHAR_PT_AdvancedPanel,
)

def register():
    print(f"[RF Character] Registering as __name__='{__name__}'")
    # Register classes, skipping any already registered (handles reload scenarios)
    for c in _classes:
        try:
            bpy.utils.register_class(c)
        except (ValueError, RuntimeError):
            # Already registered — try re-registering after unregister
            try:
                bpy.utils.unregister_class(c)
                bpy.utils.register_class(c)
            except Exception as e:
                print(f"[RF Character] Register failed for {c.__name__}: {e}")

    try:
        bpy.types.TOPBAR_MT_file_import.append(_menu_import)
    except Exception:
        pass
    try:
        bpy.types.TOPBAR_MT_file_export.append(_menu_export)
    except Exception:
        pass

    # Scene properties (safe to re-assign)
    bpy.types.Scene.rfchar_anim_dir = StringProperty(
        name="Animation Folder",
        subtype='DIR_PATH',
        default="",
        update=_auto_scan_dir
    )
    bpy.types.Scene.rfchar_anim_files = CollectionProperty(type=RFCHAR_AnimFileItem)
    bpy.types.Scene.rfchar_anim_list_index = IntProperty(name="Index", default=0)
    bpy.types.Scene.rfchar_anim_search = StringProperty(
        name="Search", description="Filter animations by name", default="")
    bpy.types.Scene.rfchar_anim_show_loaded = BoolProperty(
        name="Show loaded", description="Show already-loaded animations", default=True)
    bpy.types.Scene.rfchar_anim_show_missing = BoolProperty(
        name="Show missing", description="Show not-yet-loaded animations", default=True)
    bpy.types.Scene.rfchar_anim_group_by = EnumProperty(
        name="Group",
        items=[('NONE', "None", "Flat list"),
               ('CATEGORY', "Category", "Group by weapon/state type")],
        default='CATEGORY',
    )
    bpy.types.Scene.rfchar_required_filter = EnumProperty(
        name="Show",
        items=[('ALL', "All", "Show all required animations"),
               ('MISSING', "Missing", "Show only not-yet-loaded"),
               ('LOADED', "Loaded", "Show only loaded")],
        default='ALL',
    )
    bpy.types.Scene.rfchar_auto_load_anims = BoolProperty(
        name="Auto-load animations on V3C import",
        description="When enabled, importing a V3C automatically imports its required animations from the master folder",
        default=True,
    )
    bpy.types.Scene.rfchar_tex_active = IntProperty(
        name="Active texture",
        description="Texture picked in the Textures panel",
        default=0,
        min=0,
    )


def unregister():
    # Remove menu hooks safely
    for menu_attr, fn in [('TOPBAR_MT_file_export', _menu_export),
                          ('TOPBAR_MT_file_import', _menu_import)]:
        try:
            getattr(bpy.types, menu_attr).remove(fn)
        except Exception:
            pass

    # Remove scene properties safely
    for prop in ('rfchar_tex_active', 'rfchar_auto_load_anims', 'rfchar_required_filter', 'rfchar_anim_group_by',
                 'rfchar_anim_show_missing', 'rfchar_anim_show_loaded',
                 'rfchar_anim_search', 'rfchar_anim_list_index',
                 'rfchar_anim_files', 'rfchar_anim_dir'):
        try:
            delattr(bpy.types.Scene, prop)
        except Exception:
            pass

    # Unregister classes safely
    for c in reversed(_classes):
        try:
            bpy.utils.unregister_class(c)
        except Exception:
            pass

if __name__ == "__main__":
    register()
