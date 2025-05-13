# OCR LLMs
This project is about post-hoc OCR evaluation by using LLMs.

## Install dependencies
```python
pip install --upgdate pip setuptools wheel
pip install -r requirements.txt
```

# Data
The data so far consists of normalized and not normalized images together with the PAGE-XML files, which are the results of the OCR engine processing.
So far we have datasets with and without marginalia - decorative, textual or graphic added in the blank spaces alognside the main body of text.