"""Judge agreement with the hand labels (95 percent bootstrap interval); rebuilds the reports.
Same as: python -m debate_rsi label-agreement --labels runs/human_labels"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from debate_rsi.cli import main  # noqa: E402

main(["label-agreement"] + sys.argv[1:])
