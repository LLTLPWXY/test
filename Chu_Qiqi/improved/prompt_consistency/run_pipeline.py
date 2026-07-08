import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))
from run_pipeline import main
main(default_fs_strategy="book_diverse", default_prompt_set="consistency")
