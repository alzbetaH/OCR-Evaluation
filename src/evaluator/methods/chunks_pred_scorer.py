from pathlib import Path
import json
from typing import Dict, Any
import numpy as np

import xml.etree.ElementTree as ET
from src.evaluator.evaluation import ErrorScorerFromPred
from src.llms_ocr.errors_calculator_chunks import ErrorsCalculator
from transformers import AutoModelForCausalLM, AutoTokenizer


class ChunksPredScorer(ErrorScorerFromPred):
    def __init__(self, json_base_dir: Path = None):
        """
        Initializes the ChunksPredScorer.

        Args:
            json_base_dir: The base directory where the JSON files are located.
        """
        self.json_base_dir = json_base_dir
        if not self.json_base_dir:
            print("No JSON base directory provided, using default model and tokenizer.")
            self.model = AutoModelForCausalLM.from_pretrained(
                "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
            )
            self.tokenizer = AutoTokenizer.from_pretrained(
                "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
            )

    def calculate_page_error_score(self, image_path: Path, xml_path: Path) -> float:
        error_score = 0
        words_list = []
        all_words_count = 0
        error_words_count = 0
        # calculate perplexity and all analysis per page and provide error score per page
        if self.json_base_dir:
            # load the json instead of xml
            base_name = xml_path.stem
            # matching_jsons = list(self.json_base_dir.glob(f"{base_name}.20.15.json"))
            # if not matching_jsons:
            #     return 0.0
            # print(f"Processing {matching_jsons}")
            json_file_path = self.json_base_dir / f"{base_name}.json"

            if json_file_path.exists():
                with open(json_file_path, "r") as f:
                    json_data = json.load(f)
                    # word_smoothed_ppl_page = np.array(data["word_smoothed_ppl_page"])
                    problematic_regions = np.array(
                        json_data["problematic_regions"]
                    ).tolist()
                    words_list = json_data["all_words_page"]
                    all_words_count = len(words_list)
                    error_words_count = sum(
                        len(region["words"]) for region in problematic_regions
                    )

        else:
            print("parinsg xml file")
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

        error_score = (
            error_words_count / all_words_count if all_words_count > 0 else 0.0
        )
        error_score = min(error_score, 1.0)

        return error_score
