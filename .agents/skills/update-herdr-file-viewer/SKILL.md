---
name: update-herdr-file-viewer
description: Update the herdr-file-viewer conda recipe to the latest GitHub release — bump the pinned version and refresh the SHA-256 digests for the Linux (x86_64) and Windows (x86_64) prebuilt binaries.
compatibility: Requires network access to github.com / api.github.com. Designed for the pixi-llm-recipes project.
allowed-tools: Bash Read Edit
---

## Steps

1. Read `pixi-recipes/herdr-file-viewer/recipe.yaml` `context:` — `version` (plain, no `v`
   prefix), `sha256_linux_x86_64`, `sha256_win_64`.

2. Fetch the latest release tag (`v<version>`); abort on failure:

   ```bash
   curl -fsSL --retry 3 --connect-timeout 10 --max-time 20 \
     https://api.github.com/repos/smarzban/herdr-file-viewer/releases/latest \
     | grep -oE '"tag_name": *"[^"]+"'
   ```

   Strip the leading `v`. If it equals the pinned version, report "already at the latest
   version" and stop.

3. Take both digests from the release's `SHA256SUMS` asset, then re-hash the assets and
   require agreement. A digest from a build log or from another release breaks only the
   `windows-latest` jobs.

   ```bash
   REL=https://github.com/smarzban/herdr-file-viewer/releases/download/v${latest}
   curl -fsSL "${REL}/SHA256SUMS"
   curl -fsSL "${REL}/herdr-file-viewer-x86_64-unknown-linux-musl"  | sha256sum | cut -d' ' -f1
   curl -fsSL "${REL}/herdr-file-viewer-x86_64-pc-windows-msvc.exe" | sha256sum | cut -d' ' -f1
   ```

   Each `SHA256SUMS` line is `<digest>  <asset>`; the Windows line's asset name carries a
   leading `*`, a Cygwin/MSYS binary-mode marker that is not part of the name. Abort and
   report if a computed hash does not match the file: the Windows build verifies the same
   digest with `certutil -hashfile`, so a mismatch fails the build.

   Upstream ships no Linux aarch64 prebuilt — that is why the dependency is gated to
   `linux-64` + `win-64` in `pixi.toml`.

4. Edit `recipe.yaml` in place: `version` (quoted, no `v`), `sha256_linux_x86_64`,
   `sha256_win_64`. Change nothing else — comments, blank lines and ordering stay put.

5. Report each of the three fields as `<old> → <new>`.
