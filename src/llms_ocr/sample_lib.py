import torch
import math


def print_message(message: str) -> None:
    """
    Print a message to the console.
    Args:
        message (str): The message to print.
    """
    print(message)


def perplexity(text: str, model, tokenizer, max_length=512) -> float:

    inputs = tokenizer(text, return_tensors="pt", truncation=True)

    input_ids = inputs.input_ids

    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        loss = outputs.loss
        return math.exp(loss.item())


def get_raw_paragraphs(xml_doc=None):
    raw_paragraphs = []
    for paragraph in xml_doc.text_regions:
        if paragraph.lines == []:
            continue
        text = "\n".join(line.text for line in paragraph.lines if line.text is not None)
        raw_paragraphs.append(text)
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


# def chunk_text_by_word(text, chunk_size=15, overlap_size=5):

#     words = text.split()
#     chunks = []
#     step = chunk_size - overlap_size

#     if not words:
#         print("No words found in the text.")

#     if step <= 0:
#         # If step is non-positive, it means overlap is too large or equal to chunk_size
#         # For simplicity, we can set step to 1 to ensure progress, or handle as an error
#         print("Warning: overlap_size is too large. Setting step to 1.")
#         step = 1

#     for i in range(0, len(words), step):
#         # Determine the end index of the current chunk
#         # Ensure it doesn't go beyond the list of words
#         end_index = min(i + chunk_size, len(words))

#         # Create the chunk by joining the words
#         chunk_words = words[i:end_index]
#         chunks.append(" ".join(chunk_words))

#         # If the chunk ends at the end of the text, stop
#         if end_index == len(words):
#             break

#     return chunks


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
