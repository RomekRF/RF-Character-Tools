"""RF Character Tools self-test. Runs inside Blender (4.2 to 5.x).

In Blender: Scripting tab > Text > Open > this file > Run Script (Alt+P).
Or from a terminal:  blender --background --python tests/blender_self_test.py

It builds a stand-in character in a new scene (nothing of yours is touched), runs
Auto Setup and every step-by-step button on it, and writes what passed and what
failed to blender_self_test_result.txt next to this file.

Optional, for a test on the real thing: put paths between the quotes below.
  STOCK_V3C     a stock character, e.g. r"C:\\RF\\meshes\\miner.v3c"
  CUSTOM_MODEL  a model of yours to run Auto Setup on (needs STOCK_V3C)
"""
STOCK_V3C = r""
CUSTOM_MODEL = r""

import contextlib
import io
import json
import math
import os
import sys
import tempfile
import traceback

import bpy
import numpy as np
from mathutils import Matrix

try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    HERE = tempfile.gettempdir()
RESULTS = []
LOG = []


def log(text=""):
    LOG.append(str(text))
    print(text)


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    log(f"  {'PASS' if ok else 'FAIL'}  {name}{'  (' + detail + ')' if detail else ''}")


def step(name, fn):
    """Run fn; a crash is a FAIL with its traceback."""
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            result = fn()
        for line in out.getvalue().splitlines():
            if line.strip():
                LOG.append("      | " + line)
        return result
    except Exception:
        for line in out.getvalue().splitlines():
            if line.strip():
                LOG.append("      | " + line)
        RESULTS.append((name, False))
        log(f"  FAIL  {name}  (crashed)")
        log(traceback.format_exc())
        return None


# ── The add-on ────────────────────────────────────────────────────────────────

def load_addon():
    """The add-on next to this file if there is one (so a new build can be tested
    without installing it), else the installed one."""
    for root in (os.path.dirname(HERE), HERE):
        if os.path.isfile(os.path.join(root, "rf_character_tools", "rf_fit.py")):
            for name, mod in list(sys.modules.items()):
                if name.endswith("rf_character_tools") and hasattr(mod, "unregister"):
                    try:
                        mod.unregister()
                    except Exception:
                        pass
            for name in [n for n in sys.modules if n.split(".")[0] == "rf_character_tools"]:
                del sys.modules[name]
            if root not in sys.path:
                sys.path.insert(0, root)
            import rf_character_tools
            rf_character_tools.register()
            return rf_character_tools, os.path.join(root, "rf_character_tools")
    for name, mod in sys.modules.items():
        if name.endswith("rf_character_tools") and hasattr(mod, "rf_fit"):
            return mod, "installed: " + name
    raise RuntimeError("RF Character Tools 1.12 or later isn't next to this file or installed")


# ── A stand-in character made of capsules ─────────────────────────────────────

RADII = {'pelvis': 0.16, 'spine': 0.15, 'chest': 0.17, 'head': 0.11, 'thigh': 0.08, 'shin': 0.06,
         'foot': 0.05, 'clav': 0.05, 'uarm': 0.05, 'farm': 0.045, 'hand': 0.04}


def skeleton(arm_down_deg, leg=1.0, arm=1.0):
    """(name, parent, head, tail) per bone; faces -Y, about 1.8 tall."""
    bones = []

    def add(name, parent, head, tail):
        bones.append((name, parent, np.array(head, float), np.array(tail, float)))
        return len(bones) - 1

    up = 0.95 * (leg - 1)
    Z = lambda z: z * leg if z <= 0.95 else z + up
    pelvis = add('pelvis', -1, (0, 0, Z(0.95)), (0, 0, Z(1.1)))
    spine = add('spine', pelvis, (0, 0, Z(1.1)), (0, 0, Z(1.35)))
    chest = add('chest', spine, (0, 0, Z(1.35)), (0, 0, Z(1.5)))
    add('head', chest, (0, 0, Z(1.52)), (0, 0, Z(1.8)))
    for side, tag in ((1, 'L'), (-1, 'R')):
        th = add(f'thigh.{tag}', pelvis, (0.1 * side, 0, Z(0.95)), (0.1 * side, 0, Z(0.5)))
        sh = add(f'shin.{tag}', th, (0.1 * side, 0, Z(0.5)), (0.1 * side, 0, Z(0.08)))
        add(f'foot.{tag}', sh, (0.1 * side, 0, 0.08), (0.1 * side, -0.2, 0.03))
        cl = add(f'clav.{tag}', chest, (0.03 * side, 0, Z(1.45)), (0.2 * side, 0, Z(1.45)))
        a = math.radians(arm_down_deg)
        d = np.array([math.cos(a) * side, 0, -math.sin(a)])
        s0 = np.array((0.2 * side, 0, Z(1.45)))
        ua = add(f'uarm.{tag}', cl, s0, s0 + 0.3 * arm * d)
        fa = add(f'farm.{tag}', ua, s0 + 0.3 * arm * d, s0 + 0.55 * arm * d)
        add(f'hand.{tag}', fa, s0 + 0.55 * arm * d, s0 + 0.55 * arm * d + 0.17 * d)
    return bones


def capsules(bones, rings=10, segs=12):
    verts, tris, labels = [], [], []
    for bi, (name, _, h, t) in enumerate(bones):
        r = RADII[name.split('.')[0]]
        u = t - h
        length = np.linalg.norm(u)
        u = u / length
        helper = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        a1 = np.cross(u, helper)
        a1 /= np.linalg.norm(a1)
        a2 = np.cross(u, a1)
        base = len(verts)
        for i in range(rings + 1):
            for j in range(segs):
                ang = 2 * math.pi * j / segs
                verts.append(h + u * (i / rings * length) + r * (math.cos(ang) * a1 + math.sin(ang) * a2))
                labels.append(bi)
        for i in range(rings):
            for j in range(segs):
                a = base + i * segs + j
                b = base + i * segs + (j + 1) % segs
                tris += [(a, b, b + segs), (a, b + segs, a + segs)]
        for end, ring in ((h - u * r * 0.5, 0), (t + u * r * 0.5, rings)):
            ci = len(verts)
            verts.append(end)
            labels.append(bi)
            for j in range(segs):
                a = base + ring * segs + j
                b = base + ring * segs + (j + 1) % segs
                tris.append((ci, b, a) if ring == 0 else (ci, a, b))
    return np.array(verts), np.array(tris), np.array(labels)


def new_mesh_object(name, verts, tris):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, t)) for t in tris])
    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def new_armature(name, bones):
    arm = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, arm)
    bpy.context.scene.collection.objects.link(obj)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    made = []
    for bname, parent, head, tail in bones:
        eb = arm.edit_bones.new(bname)
        eb.head, eb.tail = tuple(head), tuple(tail)
        if parent >= 0:
            eb.parent = made[parent]
        made.append(eb)
    bpy.ops.object.mode_set(mode='OBJECT')
    return obj


def world_verts(obj):
    co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
    obj.data.vertices.foreach_get('co', co)
    m = np.array([list(r) for r in obj.matrix_world])
    return co.reshape(-1, 3).astype(np.float64) @ m[:3, :3].T + m[:3, 3]


def new_scene(name):
    if bpy.app.background or not bpy.context.window:
        for o in list(bpy.context.scene.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        return bpy.context.scene
    scene = bpy.data.scenes.new(name)
    bpy.context.window.scene = scene
    return scene


def select(objs):
    for o in bpy.context.selected_objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]


def build_rf():
    """An armature and mesh marked the way an imported V3C is."""
    bones = skeleton(45)
    arm = new_armature("RF_standin", bones)
    arm['rf_bones'] = json.dumps([{
        'name': n, 'parent_index': p, 'inv_bind_quat': [0, 0, 0, 1],
        'inv_bind_pos': [float(h[0]), float(-h[2]), float(h[1])]} for n, p, h, _ in bones])
    arm['rf_source_file'] = "standin.v3c"
    V, T, L = capsules(bones)
    mesh = new_mesh_object("standin", V, T)
    for bi, (n, _, _, _) in enumerate(bones):
        mesh.vertex_groups.new(name=n).add([int(i) for i in np.flatnonzero(L == bi)], 1.0, 'REPLACE')
    mesh['rf_original_mesh'] = True
    mesh['rf_lod_level'] = 0
    mesh.parent = arm
    mesh.modifiers.new(name='Armature', type='ARMATURE').object = arm
    return arm, mesh, V


def build_custom(tag, with_rig=True):
    """A T-posed character with longer arms and shorter legs, stored Y-up, in
    inches, in two parts, turned and moved away, with a shape key, a texture
    and a rig of its own."""
    V, T, L = capsules(skeleton(0, leg=0.92, arm=1.18))
    V = V @ np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float).T * 39.37   # Y-up, inches
    names = [b[0] for b in skeleton(0)]
    upper = np.array([not names[i].split('.')[0] in ('thigh', 'shin', 'foot') for i in L])
    # No Y-up fix on the object, so it lies on its back; also turned, 1.3x too big
    world = (Matrix.Translation((5, -3, 2)) @ Matrix.Rotation(math.radians(90), 4, 'Z')
             @ Matrix.Scale(1 / 39.37 * 1.3, 4))
    img = bpy.data.images.new(f"selftest_{tag}", 64, 64)
    mat = bpy.data.materials.new(f"selftest_{tag}")
    mat.use_nodes = True
    tex = mat.node_tree.nodes.new('ShaderNodeTexImage')
    tex.image = img
    bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf:
        mat.node_tree.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    rig = None
    if with_rig:
        rig = new_armature(f"old_rig_{tag}", [("OldRoot", -1, np.zeros(3), np.array((0, 10.0, 0)))])
        rig.matrix_world = world
    parts = []
    for mask, pname in ((upper, f"{tag}_upper"), (~upper, f"{tag}_lower")):
        idx = np.flatnonzero(mask)
        remap = -np.ones(len(V), dtype=int)
        remap[idx] = np.arange(len(idx))
        obj = new_mesh_object(pname, V[idx], remap[T[mask[T].all(axis=1)]])
        obj.data.materials.append(mat)
        obj.data.uv_layers.new(name="UVMap")
        obj.matrix_world = world
        if rig:
            obj.parent = rig
            obj.matrix_world = world
            obj.modifiers.new(name='Armature', type='ARMATURE').object = rig
            obj.vertex_groups.new(name="OldRoot").add(list(range(len(idx))), 1.0, 'REPLACE')
        parts.append(obj)
    parts[0].shape_key_add(name='Basis')
    key = parts[0].shape_key_add(name='Smile')
    for i in range(20):
        key.data[i].co.x += 2.0
    return parts, rig


def custom_parts(arm):
    return [o for o in bpy.context.scene.objects
            if o.type == 'MESH' and not o.get('rf_original_mesh') and o.parent == arm]


def weights_ok(obj, bone_names):
    gi = {vg.index for vg in obj.vertex_groups if vg.name in bone_names}
    worst, most = 1.0, 0
    for v in obj.data.vertices:
        ws = [g.weight for g in v.groups if g.group in gi and g.weight > 0]
        worst = min(worst, sum(ws))
        most = max(most, len(ws))
    return worst, most


def nearest_mean(a, b):
    out = []
    for i in range(0, len(a), 512):
        d = np.linalg.norm(a[i:i + 512, None, :] - b[None, :, :], axis=2)
        out.append(d.min(axis=1))
    return float(np.concatenate(out).mean())


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_auto_setup(mod):
    log("\nAuto Setup on a T-posed, Y-up, inch-sized, two-part character with its own rig")
    new_scene("RF self-test 1")
    arm, rf_mesh, rf_v = step("build stand-in RF character", build_rf) or (None, None, None)
    if arm is None:
        return
    built = step("build custom character", lambda: build_custom("a"))
    if not built:
        return
    parts, old_rig = built
    h = float(np.ptp(rf_v[:, 2]))
    select(parts)
    res = step("Auto Setup runs", lambda: bpy.ops.rfchar.auto_setup('EXEC_DEFAULT'))
    if res is None:
        return
    check("Auto Setup finished", 'FINISHED' in res, str(res))
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    mine = custom_parts(arm)
    check("parts joined into one mesh bound to the RF armature", len(mine) == 1, f"{len(mine)} parts")
    if not mine:
        return
    obj = mine[0]
    names = {b.name for b in arm.data.bones}
    worst, most = weights_ok(obj, names)
    check("every vertex weighted, 4 bones at most", worst > 0.99 and most <= 4,
          f"lowest total {worst:.3f}, most bones {most}")
    v = world_verts(obj)
    gap = nearest_mean(v, rf_v) / h
    check("mesh sits on the RF character", gap < 0.02, f"mean gap {gap * 100:.2f}% of height")
    feet = (v[:, 2].min() - rf_v[:, 2].min()) / h
    check("feet on the floor", abs(feet) < 0.015, f"{feet * 100:+.2f}% of height")
    span = np.ptp(v[:, 0]) / np.ptp(rf_v[:, 0])
    check("arms brought into the RF pose and length", 0.9 < span < 1.1, f"arm span {span:.2f} x RF")
    keys = obj.data.shape_keys
    moved = 0.0
    if keys and len(keys.key_blocks) == 2:
        a = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
        b = a.copy()
        keys.key_blocks[0].data.foreach_get('co', a)
        keys.key_blocks[1].data.foreach_get('co', b)
        moved = float(np.abs(a - b).max())
    check("shape key kept", moved > 0, f"largest offset {moved:.3f}")
    check("old rig no longer used", not any(m.object == old_rig for m in obj.modifiers)
          and not any(vg.name == "OldRoot" for vg in obj.vertex_groups))
    posed = any(abs(pb.rotation_quaternion.w - 1) > 1e-5 for pb in arm.pose.bones)
    check("RF armature left in its rest pose", not posed)

    res = step("Check & Repair runs", lambda: (select([obj]), bpy.ops.rfchar.repair_mesh('EXEC_DEFAULT'))[1])
    if res is not None:
        check("Check & Repair finished", 'FINISHED' in res, str(res))
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    select([obj])
    res = step("Validate for Export runs", lambda: bpy.ops.rfchar.validate_export('EXEC_DEFAULT'))
    if res is not None:
        check("Validate for Export passes", 'FINISHED' in res, str(res))
    path = os.path.join(tempfile.gettempdir(), "rf_selftest.v3c")
    res = step("Export V3C runs", lambda: bpy.ops.export_scene.rf_v3c(
        'EXEC_DEFAULT', filepath=path, save_textures=False))
    if res is not None:
        check("V3C written", 'FINISHED' in res and os.path.isfile(path) and os.path.getsize(path) > 1000,
              f"{os.path.getsize(path) if os.path.isfile(path) else 0} bytes")


def test_steps(mod):
    log("\nStep by step: Auto Align, Turn, Seal Gaps, Match Pose, Copy Weights, Check Weights")
    new_scene("RF self-test 2")
    built = step("build characters", lambda: (build_rf(), build_custom("b", with_rig=False)))
    if not built:
        return
    (arm, rf_mesh, rf_v), (parts, _) = built
    h = float(np.ptp(rf_v[:, 2]))
    for label, call in (
        ("Auto Align", lambda: bpy.ops.rfchar.auto_align('EXEC_DEFAULT')),
        ("Turn 180", lambda: bpy.ops.rfchar.turn_parts('EXEC_DEFAULT', angle=180.0)),
        ("Turn back", lambda: bpy.ops.rfchar.turn_parts('EXEC_DEFAULT', angle=-180.0)),
        ("Height Only", lambda: bpy.ops.rfchar.fit_to_rf_mesh('EXEC_DEFAULT')),
        ("Seal Gaps (parts kept apart)", lambda: bpy.ops.rfchar.seal_gaps('EXEC_DEFAULT', join_parts=False)),
        ("Match Pose", lambda: bpy.ops.rfchar.match_pose('EXEC_DEFAULT')),
    ):
        if bpy.context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        select(parts)
        res = step(label + " runs", call)
        if res is not None:
            check(label + " finished", 'FINISHED' in res, str(res))
    gap = nearest_mean(np.vstack([world_verts(o) for o in parts]), rf_v) / h
    bent = [pb.name for pb in arm.pose.bones if abs(pb.rotation_quaternion.w - 1) > 1e-4]
    check("Match Pose bent the arms", any(n.startswith('uarm') or n.startswith('clav') for n in bent),
          ", ".join(bent) or "nothing bent")
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    select(parts)
    res = step("Copy Weights runs", lambda: bpy.ops.rfchar.transfer_weights('EXEC_DEFAULT'))
    if res is not None:
        check("Copy Weights finished", 'FINISHED' in res, str(res))
    names = {b.name for b in arm.data.bones}
    stats = [weights_ok(o, names) for o in parts]
    check("every vertex weighted on both parts", all(w > 0.99 and m <= 4 for w, m in stats), str(stats))
    v = np.vstack([world_verts(o) for o in parts])
    gap = nearest_mean(v, rf_v) / h
    check("mesh moved into the RF pose", gap < 0.03, f"mean gap {gap * 100:.2f}% of height")
    for label, call in (("Check Weights", lambda: bpy.ops.rfchar.check_weights('EXEC_DEFAULT')),
                        ("Limit to 4 Bones", lambda: bpy.ops.rfchar.clean_weights('EXEC_DEFAULT'))):
        if bpy.context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        select(parts)
        res = step(label + " runs", call)
        if res is not None:
            check(label + " finished", 'FINISHED' in res, str(res))


def test_seal(mod):
    log("\nSeal Gaps: two open tubes whose borders are 1 mm apart")
    new_scene("RF self-test 3")
    if step("build stand-in RF character", build_rf) is None:
        return
    tubes = []
    for k, (z0, z1) in enumerate(((1.0, 1.2), (1.201, 1.4))):
        segs = 16
        verts = [(0.1 * math.cos(2 * math.pi * j / segs), 0.1 * math.sin(2 * math.pi * j / segs), z)
                 for z in (z0, z1) for j in range(segs)]
        tris = []
        for j in range(segs):
            a, b = j, (j + 1) % segs
            tris += [(a, b, b + segs), (a, b + segs, a + segs)]
        tubes.append(new_mesh_object(f"tube{k}", np.array(verts), np.array(tris)))
    select(tubes)
    res = step("Seal Gaps runs", lambda: bpy.ops.rfchar.seal_gaps('EXEC_DEFAULT', gap=0.25, join_parts=True))
    if res is None:
        return
    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    left = [o for o in bpy.context.scene.objects if o.name.startswith("tube")]
    check("tubes joined", len(left) == 1, f"{len(left)} objects")
    if left:
        n = len(left[0].data.vertices)
        check("border between them merged", n == 48, f"{n} vertices, 48 expected")


def test_real(mod):
    log(f"\nReal character: {STOCK_V3C}")
    new_scene("RF self-test real")
    res = step("import the V3C", lambda: bpy.ops.import_scene.rf_v3c('EXEC_DEFAULT', filepath=STOCK_V3C))
    if res is None or 'FINISHED' not in res:
        check("V3C imported", False, str(res))
        return
    arm = next((o for o in bpy.context.scene.objects if o.type == 'ARMATURE' and o.get('rf_bones')), None)
    original = next((c for c in arm.children if c.type == 'MESH' and c.get('rf_original_mesh')
                     and c.get('rf_lod_level', 0) == 0), None) if arm else None
    check("RF armature and mesh found", bool(arm and original))
    if not (arm and original):
        return
    rig = mod._RFRig(arm, original)
    chains = mod.rf_fit.limb_chains(rig.parents, rig.W, rig.verts)
    log(f"  {len(rig.bone_names)} bones, {len(rig.verts)} vertices, height {rig.h:.3f}")
    log("  bones: " + ", ".join(rig.bone_names))
    for ch in chains:
        log("  limb: " + " > ".join(rig.bone_names[b] for b in ch))
    check("limbs found on the skeleton (4 or more)", len(chains) >= 4, f"{len(chains)} found")

    # The character's own mesh, stripped of its weights, turned, scaled and moved:
    # Auto Setup should give it back the weights it had
    copy = original.copy()
    copy.data = original.data.copy()
    for key in list(copy.keys()):
        del copy[key]
    copy.name = "selftest_copy"
    bpy.context.scene.collection.objects.link(copy)
    copy.parent = None
    copy.modifiers.clear()
    copy.vertex_groups.clear()
    copy.matrix_world = (Matrix.Translation((3, 2, 1)) @ Matrix.Rotation(math.radians(90), 4, 'Z')
                         @ Matrix.Rotation(math.radians(90), 4, 'X') @ Matrix.Scale(2.5, 4))
    select([copy])
    res = step("Auto Setup on a turned, scaled copy runs",
               lambda: bpy.ops.rfchar.auto_setup('EXEC_DEFAULT', seal=False))
    if res is not None:
        check("Auto Setup finished", 'FINISHED' in res, str(res))
        if bpy.context.mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        mine = custom_parts(arm)
        if mine:
            W0 = rig.W
            W1 = mod._read_rf_weights(mine[0], rig.bone_names)
            if len(W1) == len(W0):
                same = float(np.mean(W0.argmax(axis=1) == W1.argmax(axis=1)))
                diff = float(np.abs(W0 / np.maximum(W0.sum(axis=1, keepdims=True), 1e-9) - W1).sum(axis=1).mean() / 2)
                check("copy got its own weights back", same > 0.9,
                      f"{same * 100:.1f}% same main bone, {diff * 100:.1f}% of weight moved on average")
            else:
                log(f"  (vertex count changed {len(W0)} -> {len(W1)}: sealing merged split vertices)")
            gap = nearest_mean(world_verts(mine[0]), world_verts(original)) / max(rig.h, 1e-9)
            check("copy back on the original", gap < 0.01, f"mean gap {gap * 100:.2f}% of height")

    sets = mod._fp_arm_sets(arm)
    game = mod._find_game_folder(arm)
    log(f"  first-person arms: {sets or 'no stock multiplayer character uses this mesh'}")
    log(f"  Red Faction folder: {game or 'not found'}")
    if sets and game and custom_parts(arm):
        out = os.path.join(tempfile.gettempdir(), "rf_selftest_arms")
        select(custom_parts(arm))
        res = step("Make First-Person Arms runs",
                   lambda: bpy.ops.rfchar.make_fp_arms('EXEC_DEFAULT', directory=out, game_folder=game))
        if res is not None:
            made = sorted(os.listdir(out)) if os.path.isdir(out) else []
            check("first-person arm textures written", 'FINISHED' in res and len(made) >= 3,
                  f"{len(made)} files: {', '.join(made[:9])}")

    if CUSTOM_MODEL:
        log(f"\nYour model: {CUSTOM_MODEL}")
        for o in custom_parts(arm):
            bpy.data.objects.remove(o, do_unlink=True)
        res = step("import your model", lambda: bpy.ops.rfchar.import_custom_mesh('EXEC_DEFAULT', filepath=CUSTOM_MODEL))
        if res is not None and 'FINISHED' in res:
            res = step("Auto Setup on your model runs", lambda: bpy.ops.rfchar.auto_setup('EXEC_DEFAULT'))
            if res is not None:
                check("Auto Setup finished", 'FINISHED' in res, str(res))
                if bpy.context.mode != 'OBJECT':
                    bpy.ops.object.mode_set(mode='OBJECT')
                out = os.path.join(HERE, "blender_self_test_your_model.blend")
                step("save the result", lambda: bpy.ops.wm.save_as_mainfile(filepath=out, copy=True))
                log(f"  result saved to {out}")


def main():
    log(f"RF Character Tools self-test, Blender {bpy.app.version_string}")
    try:
        mod, where = load_addon()
    except Exception:
        log(traceback.format_exc())
        RESULTS.append(("add-on loads", False))
        mod = None
    if mod:
        log(f"Add-on {'.'.join(map(str, mod.bl_info['version']))} from {where}")
        check("add-on loads with the new tools", all(hasattr(bpy.types, n) for n in (
            "RFCHAR_OT_auto_setup", "RFCHAR_OT_seal_gaps", "RFCHAR_OT_auto_align")),
            "operators registered")
        test_auto_setup(mod)
        test_steps(mod)
        test_seal(mod)
        if STOCK_V3C:
            test_real(mod)
    failed = [n for n, ok in RESULTS if not ok]
    log(f"\n{len(RESULTS) - len(failed)} passed, {len(failed)} failed" + (": " + "; ".join(failed) if failed else ""))
    try:
        with open(os.path.join(HERE, "blender_self_test_result.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(LOG) + "\n")
        print("Written to", os.path.join(HERE, "blender_self_test_result.txt"))
    except OSError as e:
        print("Couldn't write the result file:", e)


main()
