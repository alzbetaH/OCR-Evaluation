import random
from pathlib import Path

from src.evaluator.evaluation import ErrorScorerWithGt, ErrorScorerFromPred


class NaiveGtScorer(ErrorScorerWithGt):
    def calculate_page_error_score(
        self,
        gt_image_path: Path,
        gt_xml_path: Path,
        pred_image_path: Path,
        pred_xml_path: Path,
    ) -> float:
        return random.uniform(0, 100)


class NaivePredScorer(ErrorScorerFromPred):
    def calculate_page_error_score(self, image_path: Path, xml_path: Path) -> float:
        return random.uniform(0, 100)