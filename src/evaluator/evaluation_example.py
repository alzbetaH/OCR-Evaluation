from pathlib import Path

from src.evaluator.evaluation import calculate_error_for_json_GT, statistics
from src.evaluator.methods.naive_methods import NaiveGtScorer, NaivePredScorer
from src.evaluator.methods.manual_gt_scorer import ManualGTScorer
from src.evaluator.methods.overlay_gt_scorer import OverlayGtScorer

# define dataset path here (put the path of  where your data is for me its just in root/data
dataset_path = Path(__file__).resolve().parents[2]/ "data"

# define both the scorers in my case the naive ones (random number from 0-100)
gt_scorer = ManualGTScorer()
pred_scorer = NaivePredScorer()

# calculate the errors
gt_errors, pred_errors = calculate_error_for_json_GT(dataset_path, gt_scorer, pred_scorer)

# and get some statistics
statistics(gt_errors, pred_errors)