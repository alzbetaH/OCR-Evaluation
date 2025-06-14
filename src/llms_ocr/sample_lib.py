import torch
import math
import re


def print_message(message: str) -> None:
    """
    Print a message to the console.
    Args:
        message (str): The message to print.
    """
    print(message)


def is_page_number(paragraph: str) -> bool:
    pattern = re.compile(r"^\-?\s*\d+\s*\-?\s*ꝰ?$")
    match = bool(pattern.fullmatch(paragraph.strip()))
    return match


def perplexity(text: str, model, tokenizer, max_length=512) -> float:

    inputs = tokenizer(text, return_tensors="pt", truncation=True)

    input_ids = inputs.input_ids

    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        loss = outputs.loss
        return math.exp(loss.item())


def get_raw_paragraphs(xml_doc=None, page_num_detected=False, top_most=None):
    raw_paragraphs = {}
    for paragraph in xml_doc.text_regions:
        if top_most and (paragraph.id == top_most.id) and page_num_detected:
            continue

        text = "\n".join(line.text for line in paragraph.lines if line.text is not None)
        raw_paragraphs[paragraph.id] = text
    return raw_paragraphs


def chunk_text_by_sentence(paragraph_text, nlp_model, window_size=2, overlap_size=1):
    doc = nlp_model(paragraph_text)
    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    chunks = []
    step = window_size - overlap_size

    if step <= 0:
        # Avoid infinite loop if overlap is too large or equal to window_size
        print("Warning: overlap_size is too large. Setting step to 1.")
        step = 1

    for i in range(0, len(sentences), step):
        # Define the end of the current window
        end_index = min(i + window_size, len(sentences))

        # Join the sentences within the current window to form a single chunk string
        current_chunk_sentences = sentences[i:end_index]
        chunks.append(" ".join(current_chunk_sentences))

        # If the window reached the end of the sentences, stop
        if end_index == len(sentences):
            break

    return chunks


def chunk_text_by_word(text, chunk_size=15, overlap_size=5):

    words = text.split()
    processed_chunks_data = []  # This will store our list of dictionaries
    step = chunk_size - overlap_size

    if not words:
        print("Warning: No words found in the text. Returning empty list.")
        return []

    if step <= 0:
        print(
            f"Warning: overlap_size ({overlap_size}) is too large or equal to chunk_size ({chunk_size}). "
            f"Setting step to 1 to ensure progress."
        )
        step = 1

    chunk_counter = 0

    for i in range(0, len(words), step):
        end_word_index_in_words_list = min(i + chunk_size, len(words))
        chunk_words_list = words[i:end_word_index_in_words_list]
        chunk_text = " ".join(chunk_words_list)

        start_word_id = i
        end_word_id = start_word_id + len(chunk_words_list) - 1

        processed_chunks_data.append(
            {
                "chunk_id": chunk_counter,
                "text": chunk_text,
                "start_word_id": start_word_id,
                "end_word_id": end_word_id,
            }
        )

        chunk_counter += 1

        if end_word_index_in_words_list == len(words):
            break

    return processed_chunks_data


def correct_characters(replacements, text):
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def merge_split_words(text):
    return re.sub(r"⸗\n*", "", text)


def remove_newlines(text):
    return re.sub(r"\n+", " ", text)


def get_topmost_region(page):
    min_y = float("inf")
    top_region = None

    for region in page.text_regions:
        points = region.coords.points  # list of (x, y) tuples
        region_min_y = min(y for x, y in points)

        if region_min_y < min_y:
            min_y = region_min_y
            top_region = region

    return top_region
