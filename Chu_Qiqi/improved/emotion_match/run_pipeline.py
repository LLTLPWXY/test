import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))

from run_pipeline import main

if __name__ == "__main__":
    main(default_fs_strategy="emotion_match")
