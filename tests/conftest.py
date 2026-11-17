import os
from nanovllm.engine.sequence import Sequence

if os.environ.get("USE_REFERENCE_SOLUTIONS") == "1":
    from solutions.apply_solutions import patch_all
    patch_all()
