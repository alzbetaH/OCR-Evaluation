# OCR LLMs
This project is about post-hoc OCR evaluation by using LLMs.

## Project setup

Install `uv` on your system:
- For Linux run from your terminal:

    `curl -LsSf https://astral.sh/uv/install.sh | sh`

- For Windows run from your terminal:

    `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`

- Or, install using pip:

    `pip install uv`

Verify that uv is correctly installed by running `uv --version`.

From the root directory run:

    uv run scripts/sample_script.py

By running this command, .venv will be created and synchronized properly. 

Alternatively you can use python for executing your script, but before every execution update the environment manually by running:

- Linux
```shell
    uv sync
    source .venv/bin/activate
    python scripts/sample_script.py
```
- Windows
```shell
    uv sync
    source .venv\Scripts\activate
    python scripts/sample_script.py
```
Dependencies and libraries can be installed simply by running:

```shell
    uv add DEP_NAME
```
*(list of all dependencies -> `pyproject.toml`, equivalent to `requirements.txt`)* If needed requirements can be always generated, based on the current dependencies configuration:

```shell
    uv export --no-hashes --no-emit-workspace > requirements.txt
```

For more information about `uv` check the documentation here **[uv-docs](https://docs.astral.sh/uv/)**.

## Project structure

- `notebooks`
    - jupyter notebooks for project developing
- `scripts` 
    - python scripts
- `src/llms_ocr` 
    - custom modules, functions required by our project



# Data
The data so far consists of normalized and not normalized images together with the PAGE-XML files, which are the results of the OCR engine processing.
So far we have datasets with and without marginalia - decorative, textual or graphic added in the blank spaces alognside the main body of text.