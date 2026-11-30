#!/usr/bin/env python3
"""Start the UGV terrain receiver from its deployment directory."""

import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(os.environ["MPT_RUNTIME_ROOT"]).expanduser().resolve()))

from deployment.terrain_receiver import main


if __name__ == "__main__":
    main()
