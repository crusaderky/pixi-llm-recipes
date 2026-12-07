#!/usr/bin/env python3
"""Every command-line parameter Maya accepts, and where this project sets them.

    pixi run maya-help                      # the first profile in maya.ini
    pixi run maya-help Hy4                  # one named profile or alias
    pixi run maya-help Hy4 -- --context 131072   # what a run would look like

The first half is ``maya.ini``: where it is, which profile is active, how it is written, and
what it says right now.  The second half is Maya's own ``maya.py --help``, printed by maya.py
itself, so the flag list cannot drift from the version this project packages.
"""

from __future__ import annotations

import os
import subprocess
import sys

from maya_common import (
    COMMAND_FLAGS,
    CONFIG_FLAGS,
    ENV_FLAGS,
    PROFILE_ENV,
    START_FLAGS,
    VALUELESS_FLAGS,
    WRAPPER_FLAGS,
    WRAPPER_SET,
    hub_cache,
    ini_path,
    maya_args,
    models_root,
    package_app_dir,
    profiles,
    render,
    select_profile,
)


def main() -> int:
    cli = [a for a in sys.argv[1:] if a != "--"]
    profile = os.environ.get(PROFILE_ENV)
    if cli and not cli[0].startswith("--"):
        profile = cli.pop(0)
    if profile:
        os.environ[PROFILE_ENV] = profile
    pairs = maya_args(cli)
    path = ini_path()
    app = package_app_dir()

    print(f"maya.ini: {path}")
    print(
        "  profiles: "
        + ", ".join(
            name + (f" ({', '.join(aliases)})" if aliases else "")
            for name, aliases in profiles(path)
        )
    )
    print(f"  active profile: {select_profile(profile, path)}")
    print(
        "  every key is an argument for Maya's maya.py: `key = value`, dashes or underscores,\n"
        "  the leading `--` optional. A key with no value is a flag on its own ("
        + ", ".join(sorted(VALUELESS_FLAGS - COMMAND_FLAGS))
        + ");\n  `off`/`no`/`false` drops one."
    )
    print(
        "  profile: task argument > "
        + PROFILE_ENV
        + " > the first section of maya.ini\n"
        "  names and aliases match case-insensitively; start-maya/restart-maya require one,\n"
        "  the other scripts may fall back to the first section\n"
        "  key precedence: command line > "
        + ", ".join(sorted(ENV_FLAGS))
        + " > the profile"
    )
    print(
        "  applied to every start: "
        + ", ".join(sorted(START_FLAGS))
        + "\n  read only when the model is prepared (changing one re-prepares it): everything else"
    )
    print(
        "  written into the run config's args, not passed to maya.py (its setup rewrites\n"
        "  them, so a change re-prepares and rewrites the config): "
        + ", ".join(sorted(CONFIG_FLAGS))
    )
    print(
        "  refused here (one-shot commands, give them after `--`): "
        + ", ".join(sorted(COMMAND_FLAGS))
    )
    print("  set by scripts/maya-run.py itself: " + ", ".join(sorted(WRAPPER_SET)))
    print(
        "  this wrapper's own: " + ", ".join(sorted(WRAPPER_FLAGS | {"--print <key>"}))
    )
    print()
    print("  where things live:")
    print(f"    app tree + engine   {app}")
    print(f"    model files         {models_root()} (symlinks into the Hub cache)")
    print(f"    downloads           {hub_cache()}")
    print()
    print("this run would use:")
    print("  " + " ".join(render(pairs)))
    print()
    print(f"every parameter {app / 'maya.py'} accepts:")
    sys.stdout.flush()
    return subprocess.call([sys.executable, str(app / "maya.py"), "--help"])


if __name__ == "__main__":
    sys.exit(main())
