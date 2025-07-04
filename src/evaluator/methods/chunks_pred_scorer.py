from pathlib import Path
import pandas as pd
import math

import Levenshtein
from src.evaluator.page_parser import *
from src.evaluator.evaluation import ErrorScorerWithGt, ErrorScorerFromPred


class ChunksPredScorer(ErrorScorerFromPred):
    def __init__(self, data_base_dir: Path = None):
        self.data_base_dir = data_base_dir

    def normalize_text(self, text: str) -> str:
        return (
            text.lower()
            .replace("ſ", "s")
            .replace("ʒ", "z")
            .replace("-", "")
            .replace("ƶ", "z")
        )

    def sigmoid_normalize(self, perplexity, midpoint=100, steepness=0.1):

        return 1 / (1 + math.exp(-steepness * (perplexity - midpoint)))

    def calculate_detailed_error_scores(self, pred_page: Page) -> Page:
        page_words = list(pred_page.iter_words())
        csv_path = self.data_base_dir / f"{pred_page.name}.csv"

        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"Could not read CSV file {csv_path}: {e}")
            return pred_page

        csv_rows = list(df.itertuples(index=False))
        page_words_idx = 0
        csv_idx = 0

        while csv_idx < len(csv_rows) and page_words_idx < len(page_words):
            row = csv_rows[csv_idx]
            csv_word = str(row.word)
            ppl = float(row.perplexity)
            norm_score = self.sigmoid_normalize(ppl)

            word = page_words[page_words_idx]
            next_word = (
                page_words[page_words_idx + 1]
                if page_words_idx + 1 < len(page_words)
                else None
            )

            if word.text.endswith("⸗") and next_word:
                # print(
                #     f"Checking broken hyphenated word: {word.text} + {next_word.text}"
                # )
                combined = word.text.rstrip("⸗") + next_word.text.replace("⸗", "")
                combined = self.normalize_text(combined)
                # print(f"Combined word: {combined}")
                lev_dist = Levenshtein.distance(combined, csv_word.lower())
                if lev_dist <= max(1, int(0.3 * len(csv_word))):
                    # print(
                    #     f"Matched broken hyphenated word: {combined} with CSV word: {csv_word}"
                    # )
                    word.word_error_score = norm_score
                    next_word.word_error_score = norm_score
                    word.error_type = (
                        ErrorType.ERROR if norm_score > 0.5 else ErrorType.NONE
                    )
                    next_word.error_type = (
                        ErrorType.ERROR if norm_score > 0.5 else ErrorType.NONE
                    )
                    page_words_idx += 2
                    csv_idx += 1
                    continue

            # fallback if not a broken hyphenated match
            word.word_error_score = norm_score
            word.error_type = ErrorType.ERROR if norm_score > 0.5 else ErrorType.NONE
            page_words_idx += 1
            csv_idx += 1

        return pred_page

    # def calculate_detailed_error_scores(self, pred_page: Page) -> Page:

    #     page_words = list(pred_page.iter_words())
    #     csv_path = self.data_base_dir / f"{pred_page.name}.csv"
    #     df = pd.read_csv(csv_path)
    #     csv_rows = df.iterrows()

    #     page_words_idx = 0
    #     csv_idx = 0

    #     for i in len(csv_rows):
    #         ppl = float(csv_rows[i].perplexity)
    #         csv_word = csv_rows[i].word
    #         error_norm = self.sigmoid_normalize(ppl)
    #         if page_words[page_words_idx].text.endswith("⸗") and (
    #             page_words[page_words_idx + 1].replace("⸗", "") in csv_word
    #         ):
    #             page_words[page_words_idx].word_error_score = error_norm
    #             page_words[page_words_idx + 1].word_error_score = error_norm
    #             page_words[page_words_idx].error_type = (
    #                 ErrorType.ERROR if score > 0.5 else ErrorType.NONE
    #             )
    #             page_words[page_words_idx + 1].error_type = (
    #                 ErrorType.ERROR if score > 0.5 else ErrorType.NONE
    #             )
    #             page_words_idx += 2
    #         else:
    #             page_words[page_words_idx].word_error_score = error_norm
    #             page_words[page_words_idx].error_type = (
    #                 ErrorType.ERROR if score > 0.5 else ErrorType.NONE
    #             )
    #             page_words_idx += 1

    # def best_match_span(
    #     self, pred_words_slice: List[Word], csv_word: str, max_window: int = 3
    # ) -> Tuple[Tuple[int, int], int]:
    #     """
    #     Find best matching span of words in the provided pred_words_slice for given csv_word.
    #     Returns: ((start_relative_idx, end_relative_idx), Levenshtein_distance)
    #     """
    #     if not pred_words_slice:
    #         return (0, 0), float("inf")

    #     best_score = float("inf")
    #     best_span = (0, 0)

    #     target = (
    #         csv_word.replace("⸗", "").replace("-", "").lower()
    #     )  # Ensure consistent cleaning

    #     for i in range(len(pred_words_slice)):
    #         for span_len in range(1, max_window + 1):
    #             if i + span_len <= len(pred_words_slice):
    #                 span = pred_words_slice[i : i + span_len]
    #                 span_text = "".join(
    #                     w.text.replace("⸗", "").replace("-", "").lower() for w in span
    #                 )

    #                 dist = Levenshtein.distance(span_text, target)
    #                 if dist == 0:
    #                     return (i, i + span_len), 0

    #                 if dist < best_score:
    #                     best_score = dist
    #                     best_span = (i, i + span_len)

    #     if best_score == float("inf"):
    #         return (0, 0), float("inf")

    #     # Recompute the matched span text for comparison
    #     if best_span[1] == 0:
    #         matched_span_text = ""
    #     else:
    #         matched_span_text = "".join(
    #             w.text.replace("⸗", "").replace("-", "").lower()
    #             for w in pred_words_slice[best_span[0] : best_span[1]]
    #         )

    #     # Get the minimum length between the target and the matched span
    #     min_len = min(len(target), len(matched_span_text))

    #     # If the distance is more than half the length of the shorter string, treat as no good match
    #     if best_score > (min_len / 2):
    #         return (0, 0), float("inf")

    #     # Otherwise, return the best match
    #     return best_span, best_score

    # def calculate_detailed_error_scores(self, pred_page: Page) -> Page:
    #     words = []
    #     csv_path = self.data_base_dir / f"{pred_page.name}.csv"

    #     try:
    #         df = pd.read_csv(csv_path)
    #         if df.empty:
    #             print(f"CSV file at {csv_path} is empty. No scores to assign.")
    #             # Set all words to a default score if CSV is empty
    #             for word in pred_page.iter_words():
    #                 word.word_error_score = 0
    #                 word.error_type = ErrorType.NONE
    #             return pred_page
    #         # Ensure 'word' and 'is_error' columns exist
    #         if "word" not in df.columns or "is_error" not in df.columns:
    #             raise ValueError(
    #                 f"CSV file '{csv_path}' must contain 'word' and 'is_error' columns."
    #             )
    #     except FileNotFoundError:
    #         print(f"CSV file not found at {csv_path}. Cannot assign error scores.")
    #         # Set all words to a default score if CSV is missing
    #         for word in pred_page.iter_words():
    #             word.word_error_score = 0
    #             word.error_type = ErrorType.NONE
    #         return pred_page
    #     except Exception as e:
    #         print(f"Error reading CSV file {csv_path}: {e}")
    #         for word in pred_page.iter_words():
    #             word.word_error_score = 0
    #             word.error_type = ErrorType.NONE
    #         return pred_page

    #     words = list(pred_page.iter_words())

    #     pred_word_ptr = 0  # Pointer for words in pred_page
    #     csv_row_ptr = 0  # Pointer for rows in DataFrame

    #     while pred_word_ptr < len(words) and csv_row_ptr < len(df):
    #         csv_row = df.iloc[csv_row_ptr]
    #         csv_word = str(csv_row.word)  # Ensure it's a string
    #         is_error = int(csv_row.is_error)

    #         (relative_start, relative_end), distance = self.best_match_span(
    #             words[pred_word_ptr:], csv_word
    #         )

    #         is_good_match = False
    #         if distance != float(
    #             "inf"
    #         ):  # Check if a match was actually found by best_match_span

    #             if distance == 0:
    #                 is_good_match = True
    #             elif (
    #                 len(csv_word) > 0 and distance < len(csv_word) * 0.35
    #             ):  # Example threshold
    #                 is_good_match = True
    #             elif (
    #                 len(csv_word) <= 3 and distance <= 1
    #             ):  # Allow 1 edit for very short words
    #                 is_good_match = True

    #         if is_good_match:
    #             abs_start = pred_word_ptr + relative_start
    #             abs_end = pred_word_ptr + relative_end

    #             for j in range(abs_start, abs_end):
    #                 words[j].word_error_score = is_error
    #                 words[j].error_type = (
    #                     ErrorType.ERROR if is_error > 0.5 else ErrorType.NONE
    #                 )

    #             pred_word_ptr = abs_end
    #             csv_row_ptr += 1  # Advance to the next CSV word
    #         else:

    #             csv_row_ptr += 1

    #     for j in range(pred_word_ptr, len(words)):
    #         if words[j].word_error_score == -1:  # Only set if not already assigned
    #             words[j].word_error_score = 0
    #             words[j].error_type = ErrorType.NONE

    #     # print(
    #     #     f"Finished alignment: {csv_row_ptr} CSV rows processed, "
    #     #     f"pred_word_ptr ended at {pred_word_ptr}/{len(words)} original words."
    #     # )

    #     return pred_page
