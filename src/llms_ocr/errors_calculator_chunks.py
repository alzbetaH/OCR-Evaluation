import json
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from typing import Any
from pagexml.parser import parse_pagexml_file

from src.llms_ocr.sample_lib import (
    perplexity,
    get_raw_paragraphs,
    chunk_text_by_word,
    remove_newlines,
    replace_historical_chars,
    # correct_characters,
    merge_split_words,
    is_page_number,
)


class ErrorsCalculator:
    """
    Calculates word-level perplexity, identifies problematic regions,
    and saves the results to JSON files for a given dataset.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        z_score_threshold: float = 1.0,
        chunk_size: int = 20,
        overlap_size: int = 15,
        out_json_dir: str = Path("../../data/json"),
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.z_score_threshold = z_score_threshold
        self.ppl_threshold = 125
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.problematic_regions = []
        self.all_word_ppl_sums = []
        self.all_word_ppl_counts = []
        self.all_word_texts = []
        self.word_smoothed_ppl_page = []
        self.out_json_dir = out_json_dir

    def process_paragraph(self, paragraph_text_raw: str, paragraph_id: str) -> str:
        """
        Processes a single paragraph, calculates its word-level smoothed perplexity,
        and returns necessary data for page-level aggregation.
        """
        # Preprocess the paragraph text
        merged = merge_split_words(paragraph_text_raw)
        removed_newlines = remove_newlines(merged)
        corrected_paragraph_text = replace_historical_chars(removed_newlines)

        return corrected_paragraph_text

    def get_words_per_paragraph_metrics(self, par_text: str):

        paragraph_words = par_text.split()
        total_words_in_paragraph = len(paragraph_words)

        # Get word chunks and calculate perplexity/error for the current paragraph
        words_chunks = chunk_text_by_word(
            text=par_text,
            chunk_size=self.chunk_size,
            overlap_size=self.overlap_size,
        )
        df_para_chunks = pd.DataFrame(words_chunks)

        df_para_chunks["ppl"] = df_para_chunks["text"].apply(
            lambda t: perplexity(t, self.model, self.tokenizer)
        )

        word_ppl_sums_para = pd.Series(0.0, index=range(total_words_in_paragraph))
        word_ppl_counts_para = pd.Series(0, index=range(total_words_in_paragraph))

        for _, row in df_para_chunks.iterrows():
            start = row["start_word_id"]
            end = row["end_word_id"]
            ppl = row["ppl"]
            word_ppl_sums_para.loc[start:end] += ppl
            word_ppl_counts_para.loc[start:end] += 1

        word_smoothed_ppl_paragraph = word_ppl_sums_para / word_ppl_counts_para
        word_smoothed_ppl_paragraph = word_smoothed_ppl_paragraph.replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0)

        paragraph_mean_ppl_smoothed = word_smoothed_ppl_paragraph[
            word_smoothed_ppl_paragraph > 0
        ].mean()
        if pd.isna(paragraph_mean_ppl_smoothed):
            paragraph_mean_ppl_smoothed = 0.0

        print(
            f"  Mean Perplexity of paragraph (Smoothed Average for Paragraph): {paragraph_mean_ppl_smoothed:.2f}"
        )

        return paragraph_words, word_ppl_sums_para.values, word_ppl_counts_para.values

    def process_page(self, xml_file: Path):
        base_name = xml_file.stem
        self.problematic_regions = []
        self.all_word_ppl_sums = []
        self.all_word_ppl_counts = []
        self.all_word_texts = []
        self.word_smoothed_ppl_page = []
        page = parse_pagexml_file(xml_file)
        raw_paragraphs = get_raw_paragraphs(xml_doc=page)

        for para_idx in tqdm(raw_paragraphs, desc=f"Processing {base_name} paragraphs"):

            # handle empty paragraphs
            if raw_paragraphs[para_idx] == "":
                continue
            # page number has its own paragraph => correct
            elif is_page_number(raw_paragraphs[para_idx]):
                continue
            # most probable noise
            elif len(raw_paragraphs[para_idx].split()) == 1:
                self.problematic_regions.append(
                    {
                        "type": "single_word",
                        "words": [raw_paragraphs[para_idx]],
                    }
                )
                continue
            proccessed_para = self.process_paragraph(
                paragraph_text_raw=raw_paragraphs[para_idx], paragraph_id=para_idx
            )

            p_words, p_ppl_sums, p_ppl_counts = self.get_words_per_paragraph_metrics(
                proccessed_para
            )
            self.all_word_texts.extend(p_words)
            self.all_word_ppl_sums.append(p_ppl_sums)
            self.all_word_ppl_counts.append(p_ppl_counts)

        if not self.all_word_ppl_sums or not self.all_word_ppl_counts:
            json_data = {
                "page_id": base_name,
                "all_words_page": [],
                "word_smoothed_ppl_page": [],
                "problematic_regions": [],
            }
        else:
            combined_ppl_sums = np.concatenate(self.all_word_ppl_sums)
            combined_ppl_counts = np.concatenate(self.all_word_ppl_counts)

            self.word_smoothed_ppl_page = np.divide(
                combined_ppl_sums,
                combined_ppl_counts,
                where=combined_ppl_counts != 0,  # Condition to avoid division by zero
            )
            self.word_smoothed_ppl_page = np.nan_to_num(
                self.word_smoothed_ppl_page, nan=0.0, posinf=0.0, neginf=0.0
            )
            # z_scores_page = zscore(self.word_smoothed_ppl_page)
            # error_flags_page = z_scores_page > self.z_score_threshold
            error_flags_page = self.word_smoothed_ppl_page > self.ppl_threshold
            # total_error_words_page = np.sum(error_flags_page)
            # total_words_page = len(all_word_texts)
            # error_percentage = (total_error_words_page / total_words_page) * 100

            current_part_start_idx = -1

            for i, is_error in enumerate(error_flags_page):
                if is_error and current_part_start_idx == -1:
                    # Start of a new problematic part
                    current_part_start_idx = i
                elif (
                    not is_error and current_part_start_idx != -1
                ):  # end of the problematic part
                    self.problematic_regions.append(
                        {
                            "type": "full_text",
                            "start_idx": current_part_start_idx,
                            "end_idx": i - 1,
                            "words": self.all_word_texts[current_part_start_idx:i],
                        }
                    )
                    current_part_start_idx = -1

            # Check for a problematic part ending at the very end of the page
            if current_part_start_idx != -1:
                self.problematic_regions.append(
                    {
                        "type": "full_text",
                        "start_idx": current_part_start_idx,
                        "end_idx": len(error_flags_page) - 1,
                        "words": self.all_word_texts[current_part_start_idx:],
                    }
                )

            json_data = {
                "page_id": base_name,
                "all_words_page": self.all_word_texts,
                "word_smoothed_ppl_page": self.word_smoothed_ppl_page.tolist(),
                "problematic_regions": self.problematic_regions,
            }

        return json_data

    def save_results(self, data, out_json_dir, file_name="results.json"):
        """
        Saves the results of the processing to a JSON file.
        """
        if not os.path.exists(self.out_json_dir):
            os.makedirs(self.out_json_dir)

        with open(os.path.join(out_json_dir, file_name), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
