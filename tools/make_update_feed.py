"""Build the Blender update feed for RF Character Tools.

    python tools/make_update_feed.py OUT_DIR

Writes into OUT_DIR:
  rf_character_tools-<version>.zip   the add-on (the same zip as a release)
  index.json                         the listing Blender reads
  README.md                          how to add the feed to Blender

OUT_DIR's contents are what the `blender-repo` branch holds. The GitHub workflow
runs this on every push to main and publishes the result, so a new version on
main shows up in Blender as an update. Needs Python 3.11 or later, no Blender.
"""
import hashlib
import json
import os
import sys
import tomllib
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ADDON = "rf_character_tools"
FEED_URL = "https://raw.githubusercontent.com/RomekRF/RF-Character-Tools/blender-repo/index.json"


def build_zip(path):
    """The add-on folder as a zip. Same bytes for the same files, so the hash in
    the listing only changes when the add-on does."""
    files = []
    for base, dirs, names in os.walk(os.path.join(ROOT, ADDON)):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for name in sorted(names):
            if not name.endswith((".pyc", ".pyo")):
                files.append(os.path.join(base, name))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in files:
            info = zipfile.ZipInfo(os.path.relpath(f, ROOT).replace(os.sep, "/"),
                                   date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            with open(f, "rb") as src:
                # Line endings as in the repository, whatever the checkout did
                data = src.read()
                if f.endswith((".py", ".toml", ".md", ".txt")):
                    data = data.replace(b"\r\n", b"\n")
                z.writestr(info, data)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(ROOT, ADDON, "blender_manifest.toml"), "rb") as f:
        manifest = tomllib.load(f)
    for old in os.listdir(out):
        if old.startswith(ADDON + "-") and old.endswith(".zip"):
            os.remove(os.path.join(out, old))
    name = f"{ADDON}-{manifest['version']}.zip"
    path = os.path.join(out, name)
    build_zip(path)
    with open(path, "rb") as f:
        data = f.read()

    entry = {k: manifest[k] for k in (
        "schema_version", "id", "name", "tagline", "version", "type", "maintainer", "license",
        "blender_version_min", "blender_version_max", "website", "tags", "permissions",
        "platforms") if k in manifest}
    entry["archive_url"] = "./" + name
    entry["archive_size"] = len(data)
    entry["archive_hash"] = "sha256:" + hashlib.sha256(data).hexdigest()
    with open(os.path.join(out, "index.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"version": "v1", "blocklist": [], "data": [entry]}, f, indent=2)
        f.write("\n")

    with open(os.path.join(out, "README.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(f"""# RF Character Tools: Blender update feed

This branch is what Blender reads to install RF Character Tools and offer updates.
It is written by `tools/make_update_feed.py` on the main branch; don't edit it by hand.

Current version: **{manifest['version']}**

## Add it to Blender (4.2 or later)

1. Edit > Preferences > System > Network: turn on **Allow Online Access**.
2. Edit > Preferences > Get Extensions > **Repositories** (top right) > **+** > **Add Remote Repository**.
3. URL: `{FEED_URL}`
4. Tick **Check for Updates on Startup** and press Create.
5. If you installed RF Character Tools from a zip before, uninstall that copy first.
6. Find "RF Character Tools" in Get Extensions and press Install.

From then on new versions show an **Update** button in Get Extensions.
""")
    print(f"{name}: {len(data)} bytes, {entry['archive_hash']}")


main()
