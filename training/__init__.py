"""Training package for the probabilistic U-Net (challenge 1.2, inpainting).

Importing this package puts the repository's ``src/`` folder on ``sys.path``, so the team's
data pipeline (``data_pipeline``, ``scar``) can be imported as top-level modules.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
