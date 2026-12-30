"""First-person arms for RF Character Tools.

In first person the player sees a pair of arms holding the weapon. Which arms
is set per multiplayer character: pc_multi.tbl names an fpgun.tbl entry for
each weapon, and every entry gives three textures (hand, forearm, bicep). This
module knows the stock sets, reads the stock textures out of the game's .vpp
files and recolours them to a custom character's hand, forearm and upper arm.

No bpy in here, only numpy, so it can be tested outside Blender. Images are
(h, w, 4) float arrays, sRGB values 0..1, rows bottom to top as in Blender.
"""

import os
import struct

import numpy as np

from . import rf_fit

PARTS = ('hand', 'forearm', 'bicep')
PART_LABELS = {'hand': "Hand", 'forearm': "Forearm", 'bicep': "Upper arm"}

# Stock multiplayer characters (pc_multi.tbl screen names) and the textures their
# first-person arms use (fpgun.tbl: hand, forearm, bicep). The same three files
# serve all sixteen weapons. In team games the game loads <name>_red.tga and
# <name>_blue.tga instead; stock has both for every file here.
FP_ARMS = {
    'Envirosuit Parker': ('hand1st.tga', 'envirohand.tga', 'armnew1.tga'),
    'Scientist Parker': ('minerjumarm1.tga', 'scientistarm2.tga', 'scientistarm3.tga'),
    'Executive Parker': ('suithand01.tga', 'suithand02.tga', 'suithand02.tga'),
    'Ultor Guard 2': ('guardarm1.tga', 'guardarm2.tga', 'guardarm3.tga'),
    'Envirosuit Guard': ('enviroguardarm1.tga', 'enviroguardarm2.tga', 'enviroguardarm3.tga'),
    'Elite Guard': ('elitearm1.tga', 'elitearm2.tga', 'elitearm3.tga'),
    'Riot Guard': ('riotarm1.tga', 'riotarm2.tga', 'riotarm3.tga'),
    'Nurse': ('nursearm1.tga', 'nursearm2.tga', 'nursearm3.tga'),
    'Female Miner': ('minerarm1-femB.tga', 'minerjumarm2.tga', 'minerjumarm3.tga'),
    'Female Administrator 1': ('suithand01.tga', 'suithand02.tga', 'suithand02.tga'),
    'Masako': ('masakoarm1.tga', 'masakoarm2.tga', 'masakoarm3.tga'),
    'Eos': ('eos1.tga', 'eos2.tga', 'eos3.tga'),
    'Grunt Mercenary': ('mercarm1.tga', 'mercarm2.tga', 'mercarm3.tga'),
    'Technician': ('techarm1.tga', 'techarm2.tga', 'techarm3.tga'),
    'Scientist': ('minerjumarm1.tga', 'scientistarm2.tga', 'scientistarm3.tga'),
    'Medic': ('minerjumarm1.tga', 'scientistarm2.tga', 'scientistarm3.tga'),
    'Envirosuit Scientist 1': ('envirosciarm1.tga', 'envirosciarm2.tga', 'envirosciarm3.tga'),
    'Hendrix': ('Hendrixhand01.tga', 'techarm2.tga', 'techarm3.tga'),
    'Gryphon': ('suithand01.tga', 'suithand02.tga', 'suithand02.tga'),
    'Big Administrator 2': ('suithand01.tga', 'suithand02.tga', 'suithand02.tga'),
}


def characters_sharing(texture_names):
    """Stock characters whose arms use any of these files."""
    want = {n.lower() for n in texture_names}
    return [screen for screen, files in FP_ARMS.items() if want & {f.lower() for f in files}]


# ═══════════════════════════════════════════════════════════════════════════════
#  Reading the game's files
# ═══════════════════════════════════════════════════════════════════════════════

_VPP_SIG = 0x51890ACE


def vpp_entries(path):
    """[(name, offset, size)] of a Red Faction .vpp archive."""
    with open(path, 'rb') as f:
        head = f.read(16)
        if len(head) < 16:
            return []
        sig, _, count, _ = struct.unpack('<4I', head)
        if sig != _VPP_SIG or count > 100000:
            return []
        f.seek(2048)
        raw = f.read(count * 64)
    out = []
    off = 2048 + ((count * 64 + 2047) // 2048) * 2048
    for i in range(len(raw) // 64):
        rec = raw[i * 64:(i + 1) * 64]
        name = rec[:60].split(b'\0')[0].decode('latin1')
        size = struct.unpack('<I', rec[60:])[0]
        out.append((name, off, size))
        off += ((size + 2047) // 2048) * 2048
    return out


def is_game_folder(folder):
    """Whether a folder looks like a Red Faction install (has the stock map archives)."""
    try:
        names = {n.lower() for n in os.listdir(folder)}
    except OSError:
        return False
    return 'maps1.vpp' in names and 'tables.vpp' in names


def read_game_files(folder, names):
    """{lower-case name: bytes} for the files found in the .vpp archives at the top
    of the game folder. Stock archives are read first, so a stock file is not
    replaced by a same-named one from another archive."""
    want = {n.lower() for n in names}
    found = {}
    try:
        vpps = sorted(n for n in os.listdir(folder) if n.lower().endswith('.vpp'))
    except OSError:
        return found
    stock = [n for n in vpps if n.lower().startswith('maps')]
    for vpp in stock + [n for n in vpps if n not in stock]:
        if len(found) == len(want):
            break
        path = os.path.join(folder, vpp)
        try:
            hits = [(n, o, s) for n, o, s in vpp_entries(path)
                    if n.lower() in want and n.lower() not in found]
            if hits:
                with open(path, 'rb') as f:
                    for n, o, s in hits:
                        f.seek(o)
                        found[n.lower()] = f.read(s)
        except OSError:
            continue
    return found


def decode_tga(data):
    """A TGA file's pixels as (h, w, 4) floats 0..1, rows bottom to top.
    True-colour (24 or 32 bit) and greyscale, plain or run-length packed."""
    if len(data) < 18:
        raise ValueError("not a TGA")
    id_len, cmap_type, kind = data[0], data[1], data[2]
    w, h, bpp, desc = struct.unpack_from('<HHBB', data, 12)
    if cmap_type != 0 or kind not in (2, 3, 10, 11) or bpp not in (8, 24, 32) or not w or not h:
        raise ValueError(f"TGA type {kind}, {bpp} bit isn't supported")
    n = bpp // 8
    pos = 18 + id_len
    if kind in (2, 3):
        buf = np.frombuffer(data, dtype=np.uint8, count=w * h * n, offset=pos)
    else:
        out = bytearray()
        need = w * h * n
        while len(out) < need and pos < len(data):
            c = data[pos]
            pos += 1
            run = (c & 0x7F) + 1
            if c & 0x80:
                out += data[pos:pos + n] * run
                pos += n
            else:
                out += data[pos:pos + run * n]
                pos += run * n
        if len(out) < need:
            raise ValueError("TGA is cut short")
        buf = np.frombuffer(bytes(out[:need]), dtype=np.uint8)
    px = buf.reshape(h, w, n).astype(np.float32) / 255.0
    rgba = np.ones((h, w, 4), dtype=np.float32)
    if n == 1:
        rgba[..., :3] = px
    else:
        rgba[..., 0], rgba[..., 1], rgba[..., 2] = px[..., 2], px[..., 1], px[..., 0]
        if n == 4:
            rgba[..., 3] = px[..., 3]
    if desc & 0x20:          # stored top to bottom
        rgba = rgba[::-1]
    if desc & 0x10:          # stored right to left
        rgba = rgba[:, ::-1]
    return np.ascontiguousarray(rgba)


def encode_tga(rgba, alpha=False):
    """(h, w, 4) floats 0..1, rows bottom to top, as an uncompressed TGA."""
    h, w = rgba.shape[:2]
    px = np.clip(np.rint(rgba * 255.0), 0, 255).astype(np.uint8)
    order = [2, 1, 0, 3] if alpha else [2, 1, 0]
    head = struct.pack('<BBBHHBHHHHBB', 0, 0, 2, 0, 0, 0, 0, 0, w, h, 32 if alpha else 24,
                       8 if alpha else 0)
    return head + px[..., order].tobytes()


# ═══════════════════════════════════════════════════════════════════════════════
#  Which part of a character is hand, forearm, upper arm
# ═══════════════════════════════════════════════════════════════════════════════

def arm_bones(heads, tails, parents, W, verts):
    """{'hand': bones, 'forearm': bones, 'bicep': bones} of an RF skeleton, both
    sides together. Arms are the limbs of three or more bones that don't end on
    the floor; the hand takes its finger and thumb bones along."""
    parents = np.asarray(parents, dtype=np.int64)
    nb = len(parents)
    children = [[] for _ in range(nb)]
    for i, p in enumerate(parents):
        if p >= 0:
            children[p].append(i)

    def subtree(b):
        out, stack = [], [b]
        while stack:
            x = stack.pop()
            out.append(x)
            stack.extend(children[x])
        return out

    verts = np.asarray(verts, dtype=np.float64)
    floor = verts[:, 2].min()
    h = rf_fit.height(verts)
    top = W.argmax(axis=1)
    out = {p: [] for p in PARTS}
    for chain in rf_fit.limb_chains(parents, W, verts):
        if len(chain) < 3:
            continue
        mine = np.isin(top, subtree(chain[-1])) & (W.max(axis=1) > 0)
        if mine.any() and verts[mine, 2].min() < floor + 0.1 * h:
            continue
        out['hand'] += subtree(chain[-1])
        out['forearm'].append(chain[-2])
        out['bicep'] += chain[:-2]
    return out


def triangle_parts(W, tris, regions, share=0.5):
    """Per triangle: 0 hand, 1 forearm, 2 bicep, or -1, by where most of its
    vertices' weight goes."""
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    label = np.full(len(tris), -1, dtype=np.int64)
    best = np.full(len(tris), share)
    for k, part in enumerate(PARTS):
        bones = regions.get(part) or []
        if not bones:
            continue
        m = W[:, bones].sum(axis=1)
        tm = m[tris].mean(axis=1)
        take = tm >= best
        label[take] = k
        best[take] = tm[take]
    return label


def sample_image(image, uv):
    """Colours (n, 3) of an image at UV coordinates (wrapping)."""
    h, w = image.shape[:2]
    x = np.floor((uv[:, 0] % 1.0) * w).astype(np.int64).clip(0, w - 1)
    y = np.floor((uv[:, 1] % 1.0) * h).astype(np.int64).clip(0, h - 1)
    return image[y, x, :3]


def triangle_colors(image, tri_uv):
    """Colours seen across each triangle: (triangles, 7, 3), at its corners, edge
    middles and centre."""
    a, b, c = tri_uv[:, 0], tri_uv[:, 1], tri_uv[:, 2]
    pts = [a, b, c, (a + b) / 2, (b + c) / 2, (c + a) / 2, (a + b + c) / 3]
    return np.stack([sample_image(image, p) for p in pts], axis=1)


def dominant_color(colors, weights=None, k=3, rounds=10):
    """The main colour of a set of colours: they are split into k groups and the
    heaviest group's average is returned. (An average of everything would turn
    white armour over a black suit into grey.)"""
    colors = np.asarray(colors, dtype=np.float64).reshape(-1, 3)
    if len(colors) == 0:
        return None
    w = np.ones(len(colors)) if weights is None else np.asarray(weights, dtype=np.float64).ravel()
    if w.sum() <= 0:
        w = np.ones(len(colors))
    lum = colors @ np.array([0.299, 0.587, 0.114])
    order = np.argsort(lum)
    cw = np.cumsum(w[order]) / w.sum()
    centers = np.array([colors[order[min(np.searchsorted(cw, q), len(order) - 1)]]
                        for q in (np.arange(k) + 0.5) / k])
    for _ in range(rounds):
        d = ((colors[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        lab = d.argmin(axis=1)
        for j in range(k):
            m = lab == j
            if w[m].sum() > 0:
                centers[j] = (colors[m] * w[m, None]).sum(axis=0) / w[m].sum()
    d = ((colors[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    lab = d.argmin(axis=1)
    mass = np.array([w[lab == j].sum() for j in range(k)])
    return centers[int(mass.argmax())]


# ═══════════════════════════════════════════════════════════════════════════════
#  Recolouring a stock arm texture
# ═══════════════════════════════════════════════════════════════════════════════

_LUM = np.array([0.299, 0.587, 0.114], dtype=np.float32)
TEAM_COLORS = {'red': (0.62, 0.08, 0.07), 'blue': (0.08, 0.16, 0.62)}


def team_mask(red, blue):
    """Where a stock texture is suit cloth: the pixels its red and blue team
    versions paint differently. 0..1 per pixel."""
    d = np.abs(red[..., :3] - blue[..., :3]).max(axis=2)
    t = np.clip((d - 0.08) / 0.17, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def recolor(base, mask, target):
    """base with its masked part repainted in the target colour, keeping the
    original's light and shade (folds, seams, knuckles)."""
    target = np.asarray(target, dtype=np.float32)
    lum = base[..., :3] @ _LUM
    sel = (mask > 0.5) & (lum > 0.02)
    ref = float(np.median(lum[sel])) if sel.any() else float(np.median(lum))
    r = lum / max(ref, 0.02)
    shade = target[None, None, :] * np.minimum(r, 1.0)[..., None]
    # Brighter than the usual: lift towards white, as light on cloth does
    lift = np.clip(1.0 - 1.0 / np.maximum(r, 1.0), 0.0, 1.0)[..., None] * 0.5
    shade = shade + (1.0 - shade) * lift
    out = base.copy()
    m = mask[..., None]
    out[..., :3] = base[..., :3] * (1.0 - m) + shade * m
    return np.clip(out, 0.0, 1.0)


def make_arm_texture(base, red, blue, target, team='SAME'):
    """{'': image, '_red': image, '_blue': image}: a stock arm texture repainted for
    a character whose matching part has the colour target.

    Where the stock texture is suit cloth (its team versions differ there), only
    the cloth is repainted and plates, straps and skin stay. A texture with no
    cloth (a bare or gloved hand) is repainted whole.

    team 'SAME': both team versions equal the normal one, so the arms look the
    same in team games. 'TINT': the cloth is pulled towards red and blue."""
    mask = team_mask(red, blue) if red is not None and blue is not None else None
    cloth = mask is not None and float(mask.mean()) >= 0.05
    if not cloth:
        mask = np.ones(base.shape[:2], dtype=np.float32)
    normal = recolor(base, mask, target)
    out = {'': normal, '_red': normal, '_blue': normal}
    if team == 'TINT' and cloth:
        t = np.asarray(target, dtype=np.float32)
        for suffix, name in (('_red', 'red'), ('_blue', 'blue')):
            tc = np.asarray(TEAM_COLORS[name], dtype=np.float32)
            out[suffix] = recolor(base, mask, t * 0.3 + tc * 0.7)
    return out
