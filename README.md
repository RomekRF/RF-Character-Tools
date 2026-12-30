# RF Character Tools

Blender add-on for importing and exporting Red Faction character meshes (V3C/V3M) and animations (RFA).

## Features

- **V3C/V3M Import:** Character meshes with armature, bone weights, materials, collision spheres, prop points, and LODs
- **V3C Export:** Full mesh export with skeleton, weights, collision spheres, and prop points
- **RFA Import/Export:** Batch import stock animations, preview in Blender; unedited animations re-export byte-exact, edited ones with your changes
- **Custom Mesh Workflow:** Import OBJ/FBX/glTF/DAE/GLM, then one click (Auto Setup) lines it up with the RF character (any up axis, facing or unit), seals the gaps between its pieces, fits it to the RF skeleton's pose and proportions, copies the weights and repairs the mesh; or do each step yourself. Export with up to 7 textures
- **Textures:** Convert textures to RF-ready TGAs in one click, combine textures into an atlas, see which files each multiplayer character loads, make matching first-person arm textures
- **Animation Management:** Browse and switch animations, delete individually or in bulk
- **Blender 4.0–5.0+** compatible (layered action API supported)

## Installation

1. If version 1.9.x is installed, remove it first (Edit → Preferences → Add-ons, find "RF Character Tools", Uninstall); two copies would load side by side.
2. Download the zip from the [latest release](https://github.com/RomekRF/RF-Character-Tools/releases/latest).
3. Blender 4.2 and later: Edit → Preferences → Add-ons → ⌄ (top right) → Install from Disk…, and pick the zip. It installs as an extension and is enabled.
4. Blender 4.0–4.1: Edit → Preferences → Add-ons → Install…, pick the zip, then enable "RF Character Tools (V3C/V3M/RFA)".

### Automatic updates (Blender 4.2 and later)

Instead of a zip, Blender can install the add-on from this repository's update feed and offer each new version as an update:

1. Edit → Preferences → System → Network: turn on Allow Online Access.
2. Edit → Preferences → Get Extensions → Repositories (top right) → + → Add Remote Repository.
3. URL: `https://raw.githubusercontent.com/RomekRF/RF-Character-Tools/blender-repo/index.json`
4. Tick Check for Updates on Startup and press Create.
5. If a copy installed from a zip is there, uninstall it first; two copies would load side by side.
6. Find "RF Character Tools" in Get Extensions and press Install.

The feed is the `blender-repo` branch. A GitHub workflow rebuilds it from `main` whenever the add-on changes there (`tools/make_update_feed.py`), so releasing an update is: raise `version` in `blender_manifest.toml` and `bl_info`, and push to `main`.

## Workflow

The sidebar follows these steps:

1. **Import the RF character.** Import V3C, then Find Textures to show the stock textures.
2. **Your mesh.** Import Mesh (OBJ, FBX, glTF, DAE, GLM, STL, PLY); the new parts are left selected. Press **Auto Setup**. It:
   - turns, scales and moves your mesh onto the RF character (it works out which way is up and which way the mesh faces, and centimetres or inches);
   - removes loose vertices and zero-size faces, flips parts that are inside out, and seals gaps: border vertices that lie close together become one, and the parts are joined into one mesh;
   - finds your mesh's pose (T-pose, arms down) and where its proportions differ from the RF skeleton's, copies the weights, then moves your mesh onto the skeleton: arms and legs into the RF pose, arms that end 10% or more short of or past the RF hands resized, legs resized when the feet are off the floor;
   - fills vertices left without weights, keeps 4 bones per vertex, gives both sides of every seam the same weights and selects anything it couldn't fix.

   It lists every change it made to your mesh's proportions. Untick "Adjust proportions" to keep them as they are.

   Step by step instead: **Auto Align** (or **Height Only**, the old Fit, plus the Turn buttons), **Seal Gaps**, **Match Pose** (adjust any limb in Pose Mode afterwards), then Copy Weights. Proportions are only adjusted by Auto Setup. Transforms don't need applying; export writes the mesh where it sits in the scene.
3. **Weights.** Copy Weights from RF Mesh binds the parts to the RF armature and copies the RF character's weights from the nearest point of its surface. A spot far from the RF mesh (a cape, a coat) or facing away from it (the inside of an arm, next to the chest) takes the weights of the nearest spot of your mesh that did match, so it follows where it is attached. Small loose parts (buttons, eyes, armour plates: under 5% of the height) follow a single bone. Shape keys are kept. **Check & Repair** fixes what it can and selects the rest, including vertices that follow a bone far away from them; fix those in Weight Paint, then press Limit to 4 Bones.
4. **Textures.** Press Convert Textures for RF: every texture of your mesh is written as an RF-ready TGA into one folder and your materials switch to those files, so Blender shows what the game gets. Click a texture in the list to rename it, replace its image or select the faces that use it. RF allows 7 textures per character; Combine Textures merges some into one.
5. **Export.** Export V3C writes every visible part bound to the armature as one mesh, and saves each texture as an uncompressed `.tga` next to the V3C.

Animations and the master animation folder are in the Animations panel. Bind with Auto Weights is under Advanced.

## Textures

- Convert Textures for RF writes uncompressed TGA: power-of-two size up to a limit you choose (1024 by default), 24-bit, or 32-bit when the material uses the image's alpha. Names keep to ASCII letters, digits, `_` and `-`, 31 characters at most with `.tga`. A material with only a colour gets a 64×64 texture of that colour. Your original files are not changed.
- Each texture slot is one texture. Parts that use the same image share a slot.
- Combine Textures lists every texture with a tick box; only ticked textures are merged into the atlas, the rest keep their own materials. Bigger textures get bigger tiles, each tile has a wrapped border, and faces with tiling UVs (outside 0..1) are moved into their tile.
- Convert and Combine remember the last folder you used.

## Multiplayer characters and skins

Some multiplayer characters wear a skin (`$SkinName` in pc_multi.tbl, `$Skin` in entity.tbl). A skin replaces the mesh's textures by number, so the game loads the skin's files instead of the names in your V3C. The Textures panel shows, for each stock multiplayer character that uses the mesh you are replacing, which files the game loads:

- No skin (for example Executive Parker on parker_suit.v3c): your texture names are used as they are.
- A skin (for example Envirosuit Parker on miner.v3c): Use These Names renames your textures, in order, to the skin's files, so the files you ship replace those stock textures. They replace them for every character that uses the same files, and only as many textures as the skin has fit.

## First-person arms

In first person the player sees arms holding the weapon. Each stock multiplayer character has three textures for them (hand, forearm, upper arm), named in `fpgun.tbl`; the Textures panel lists them for the imported character. **Make First-Person Arms** (also an option in Convert Textures for RF) writes those three files for your character into your texture folder: the stock textures, read from the game's `.vpp` files, repainted in the colours your mesh has on the hand, forearm and upper-arm bones. It also writes the `_red` and `_blue` versions the game loads in team games. Put the files in your mod with the character's other textures.

Only the textures change; the arm's shape stays the stock one. Some characters share a set (the three suit characters, for example), so replacing it changes all of them; the report names them.

## Custom Mesh Tips

- Auto Align reports how much of your mesh sits on the RF one. If it says to check the facing, the mesh is too symmetric to tell front from back: use Turn 180° if needed
- Line your mesh up with the RF character at the joints; Copy Weights takes each vertex's weights from the nearest point of the RF mesh
- Weight paint problem areas (shoulders, hips, knees) for best results
- The RF mesh, hitboxes, prop points and LODs can be shown and hidden in the Your Mesh panel
- Hard edges and flat faces are exported as they look in Blender; Smooth all normals in the export options smooths every vertex instead

## Testing a build

`tests/blender_self_test.py` runs inside Blender (Scripting tab, open it, Run Script). It builds a stand-in character in a new scene, runs Auto Setup and each step on it and writes the results to `blender_self_test_result.txt` next to the script. Set `STOCK_V3C` (and `CUSTOM_MODEL`) at its top to run on real files as well.

## Panel Location

3D Viewport → Sidebar (N) → RF Character

## Compatibility

- Blender 4.0 through 5.3
- Red Faction PC (V3C/V3M format version 0x40000)
- Works with [Alpine Faction](https://github.com/GooberRF/alpinefaction) (DDS textures, no hard caps)

## Credits
- [Romek](https://github.com/RomekRF) - Creating blender add-on
- [rafalh/rf-tools](https://github.com/rafalh/rf-tools) (vmesh) — V3C format reference and coordinate conversion verification
- [GooberRF/redux](https://github.com/GooberRF/redux) — V3C/RFA export reference
- [GooberRF/alpinefaction](https://github.com/GooberRF/alpinefaction) — Enhanced RF client

## License
MIT License

<img width="2208" height="1173" alt="image" src="https://github.com/user-attachments/assets/628d7a30-0c15-4de3-bb61-bf88613f1a2f" />
<img width="2473" height="1269" alt="image" src="https://github.com/user-attachments/assets/b908d393-de25-45ff-bf62-208918a252f1" />
<img width="2560" height="1440" alt="20260506_225632_rmkglass_house" src="https://github.com/user-attachments/assets/ede0989a-32d3-4953-950e-a464576789a5" />
<img width="2560" height="1440" alt="20260419_213625_DM-Jerusalemv2" src="https://github.com/user-attachments/assets/47c3e8ee-36d7-4835-8c62-5971132561da" />
<img width="2560" height="1440" alt="20260428_194135_DM-ImperialB03" src="https://github.com/user-attachments/assets/6dc1cbad-dd63-4d1b-8ab4-ef72dcb93f96" />
<img width="2560" height="1440" alt="20260403_155310_DM-RFU2-Temple-Of-Doom" src="https://github.com/user-attachments/assets/bb441ebe-5da5-4de3-9c44-bcef62189f20" />
<img width="2560" height="1440" alt="20260402_210341_DM_mf_Death_Star_Hanger" src="https://github.com/user-attachments/assets/8193ca85-18d8-4048-9de9-c10d77687068" />

