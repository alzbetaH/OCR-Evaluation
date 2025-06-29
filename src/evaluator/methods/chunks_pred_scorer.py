import json
import pandas as pd
import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path
from pandas.errors import EmptyDataError

from src.evaluator.evaluation import ErrorScorerFromPred
from src.llms_ocr.errors_calculator_chunks import ErrorsCalculator
from transformers import AutoModelForCausalLM, AutoTokenizer


class ChunksPredScorer(ErrorScorerFromPred):
    def __init__(self, data_base_dir: Path = None, data_format: str = "csv"):
        """
        Initializes the ChunksPredScorer.

        Args:
            data_base_dir: The base directory where the data files (JSON/CSV) are located.
            data_format: The format of the data files ("json" or "csv").
        """
        self.data_base_dir = data_base_dir
        self.data_format = data_format.lower()

        if not self.data_base_dir:
            print("No data base directory provided, using default model and tokenizer.")
            self.model = AutoModelForCausalLM.from_pretrained(
                "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
            )

    def calculate_page_error_score(
        self, image_path: Path, xml_path: Path
    ) -> tuple[float, list]:
        """
        Calculate page error score and return line IDs where errors occurred.

        Returns:
            tuple: (error_score, error_line_ids)
                - error_score: float between 0 and 1
                - error_line_ids: list of line IDs where errors occurred
        """
        error_score = 0
        words_list = []
        all_words_count = 0
        error_words_count = 0
        error_line_ids = []

        # Calculate perplexity and all analysis per page and provide error score per page
        if self.data_base_dir:
            base_name = xml_path.stem

            if self.data_format == "csv":
                csv_file_path = self.data_base_dir / f"{base_name}.csv"

                if csv_file_path.exists():
                    print(f"Loading CSV file: {csv_file_path}")
                    try:
                        df = pd.read_csv(csv_file_path)
                    except EmptyDataError:
                        return 0.0

                    # Calculate error statistics from DataFrame
                    all_words_count = len(df)
                    error_words_count = df["is_error"].sum()  # Count True values
                    words_list = df["word"].tolist()

                    # Get line IDs where errors occurred
                    error_rows = df[df["is_error"]]
                    error_line_ids = error_rows["line_id"].unique().tolist()

            else:  # JSON format
                json_file_path = self.data_base_dir / f"{base_name}.json"

                if json_file_path.exists():
                    with open(json_file_path, "r") as f:
                        json_data = json.load(f)
                        problematic_regions = np.array(
                            json_data["problematic_regions"]
                        ).tolist()
                        words_list = json_data["all_words_page"]
                        all_words_count = len(words_list)
                        error_words_count = sum(
                            len(region["words"]) for region in problematic_regions
                        )

                        # Extract line IDs from problematic regions
                        error_line_ids = []
                        for region in problematic_regions:
                            if "line_ids" in region:
                                error_line_ids.extend(region["line_ids"])
                        error_line_ids = list(set(error_line_ids))  # Remove duplicates
                else:
                    print(f"JSON file not found: {json_file_path}")
                    return 0.0

        else:
            print("Parsing XML file")
            calc = ErrorsCalculator(
                model=self.model,
                tokenizer=self.tokenizer,
            )
            result = calc.process_page(
                xml_file=xml_path,
            )
            result["problematic_regions"]
            words_list = result["all_words_page"]
            all_words_count = len(words_list)
            error_words_count = sum(
                len(region["words"]) for region in result["problematic_regions"]
            )

            # Extract line IDs from problematic regions
            error_line_ids = []
            for region in result["problematic_regions"]:
                if "line_ids" in region:
                    error_line_ids.extend(region["line_ids"])
            error_line_ids = list(set(error_line_ids))  # Remove duplicates

        error_score = (
            error_words_count / all_words_count if all_words_count > 0 else 0.0
        )
        error_score = min(error_score, 1.0)

        return error_score
