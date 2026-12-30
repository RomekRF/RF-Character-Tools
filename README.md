# RF Character Tools: Blender update feed

This branch is what Blender reads to install RF Character Tools and offer updates.
It is written by `tools/make_update_feed.py` on the main branch; don't edit it by hand.

Current version: **1.12.0**

## Add it to Blender (4.2 or later)

1. Edit > Preferences > System > Network: turn on **Allow Online Access**.
2. Edit > Preferences > Get Extensions > **Repositories** (top right) > **+** > **Add Remote Repository**.
3. URL: `https://raw.githubusercontent.com/RomekRF/RF-Character-Tools/blender-repo/index.json`
4. Tick **Check for Updates on Startup** and press Create.
5. If you installed RF Character Tools from a zip before, uninstall that copy first.
6. Find "RF Character Tools" in Get Extensions and press Install.

From then on new versions show an **Update** button in Get Extensions.
