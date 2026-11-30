#!/usr/bin/env python3
"""Start inference using the runtime directory supplied by the launch file."""

import os
from pathlib import Path
import sys

runtime_root = Path(os.environ["MPT_RUNTIME_ROOT"]).expanduser().resolve()
sys.path.insert(0, str(runtime_root))

from deployment.ros_node import main


if __name__ == "__main__":
    main()
