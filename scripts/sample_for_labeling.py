"""Sample eval debates for blind hand labeling. Same as: python -m debate_rsi label-sample --runs RUN_DIR [RUN_DIR ...] [--n 50] [--seed 0]"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from debate_rsi.cli import main  # noqa: E402

main(["label-sample"] + sys.argv[1:])
