from pathlib import Path

from evaluator.evaluation import ErrorScorerWithGt, ErrorScorerFromPred
from src.evaluator.evaluation import calculate_error_for_json_GT,calculate_detailed_annotated_pages,detailed_statistics,statistics
from src.evaluator.methods.naive_methods import  NaivePredScorer
from src.evaluator.methods.manual_gt_scorer import ManualGTScorer
from src.evaluator.methods.overlay_gt_scorer import OverlayGtScorer
from evaluator.page_parser import *

# define dataset path here (put the path of  where your data is for me its just in root/data
dataset_path = Path(__file__).resolve().parents[2]/ "data"

gt_scorer: ErrorScorerWithGt = OverlayGtScorer()
pred_scorer: ErrorScorerFromPred = NaivePredScorer()

# calculate the errors
gt_annotated_pages, pred_annotated_pages, original_gt_pages = calculate_detailed_annotated_pages(dataset_path, gt_scorer, pred_scorer)

# and get some statistics
example_output_path = Path(__file__).resolve().parents[0]/"output"
detailed_statistics(gt_annotated_pages, pred_annotated_pages, original_gt_pages, None)

# do some fun sorting
# ---------------------------------------------------------------------------
TOP_N = 30

# make sure the method name matches your Page class
get_rel_err = lambda page: page.calculate_total_relative_error_score()

# sort descending (worst pages first)
gt_sorted = sorted(gt_annotated_pages, key=get_rel_err, reverse=True)[:TOP_N]

# pretty console table ------------------------------------------------------
print("\n––– top-{} GT pages by relative error –––".format(TOP_N))
print(f"{'Rank':>4}  {'Page':<40}  {'RelErr':>7}")
print("-" * 60)
for idx, page in enumerate(gt_sorted, 1):
    print(f"{idx:>4}  {page.name:<40}  {get_rel_err(page):>7.4f}")
print("-" * 60)


