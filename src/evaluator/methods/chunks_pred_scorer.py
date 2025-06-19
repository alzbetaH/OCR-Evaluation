from pathlib import Path
import json
from typing import Dict, Any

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
            self.model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")
            self.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")

    def calculate_page_error_score(self, image_path: Path, xml_path: Path) -> float:
        error_score = 0
        # calculate perplexity and all analysis per page and provide error score per page
        if self.json_base_dir:
            # load the json instead of xml
            base_name = xml_path.stem
            json_file_path = self.json_base_dir / f"{base_name}.json"

            if json_file_path.exists():
                with open(json_file_path, "r") as f:
                    json_data = json.load(f)
                    error_score = len(json_data.get("problematic_regions"))
        else:
            print("parinsg xml file")
            calc = ErrorsCalculator(
                model=self.model,
                tokenizer=self.tokenizer,
            )
            calc.process_page(
                xml_file=xml_path,
            )
            error_score = len(calc.problematic_regions)
        return error_score
