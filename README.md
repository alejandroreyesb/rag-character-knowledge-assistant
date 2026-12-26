# RAG Character Knowledge Assistant

A Retrieval-Augmented Generation (RAG) project built from scratch with Python, OpenAI embeddings, cosine-distance retrieval, and a language model. Developed as part of the Udacity Generative AI Nanodegree.

## Project Overview

This notebook explores whether providing retrieved context helps a language model answer questions about fictional characters more accurately. It compares answers to **two questions**, each evaluated **with and without RAG**.

The goal is to demonstrate the underlying RAG workflow without relying on LangChain or a vector database.

## Technology Stack

- **Python:** 3.11.17 (Conda environment specification)
- **Environment:** `udacity_rag` (Conda)
- **Embedding model:** `text-embedding-3-small`
- **Generation model:** `gpt-4.1-mini`
- **Core libraries:** `openai`, `pandas`, `numpy`
- **Environment/notebook utilities:** `python-dotenv`, `jupyter`, `ipykernel`, `tiktoken` (install if required by the notebook)

See `requirements.txt`.

## Dataset

The project uses `data/character_descriptions.csv`, with the following original fields:

- `Name`
- `Description`
- `Medium`
- `Setting`

These fields are combined into a `text` column for retrieval.

## How It Works

1. **Data preparation:** Load the CSV with pandas and combine character details into a text field.
2. **Embeddings:** Generate an embedding vector for each text using `text-embedding-3-small`.
3. **Semantic retrieval:** Embed the user's question, calculate cosine distance against stored vectors, and select the closest descriptions.
4. **Prompt augmentation:** Add the retrieved descriptions as context to the question.
5. **Generation:** Request an answer from `gpt-4.1-mini` using the supplied context.
6. **Comparison:** Run two questions both without and with retrieved context, and inspect the differences.

Lower cosine distance indicates closer vector representations; it does not guarantee factual relevance.

## Reproduce the Environment (Windows / Anaconda Prompt)

### 1. Create and activate a Conda environment

```bash
conda create -n udacity_rag python=3.11
conda activate udacity_rag
```

### 2. Install dependencies

If the repository contains `requirements.txt` generated from the tested environment:

```bash
python -m pip install -r requirements.txt
```

Alternatively, install the main packages:

```bash
python -m pip install openai pandas numpy python-dotenv jupyter ipykernel tiktoken
```

### 3. Register the Jupyter kernel

```bash
python -m ipykernel install --user --name udacity_rag --display-name "Python (Udacity RAG)"
```

### 4. Configure your OpenAI API key

Create a local `.env` file in the project root:

```dotenv
OPENAI_API_KEY=your_new_api_key_here
```

Never commit `.env` or real API keys. In Python, load it with:

```python
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
```

API calls use your own OpenAI account and may incur charges.

### 5. Run the notebook

```bash
jupyter notebook
```

Open `project.ipynb`, select **Python (Udacity RAG)** as the kernel, and execute the cells in order. Keep `data/character_descriptions.csv` at the path expected by the notebook.


## Results: With vs. Without RAG

Two questions were tested with and without retrieved context. Add the **actual questions and observed responses** from the completed notebook below; do not replace them with invented outputs.

| Test | Without RAG | With RAG |
| --- | --- | --- |
| Question 1: Who is Emily? | Could you please provide more context or specify which Emily you are referring to? There are many people named Emily, so additional details would help me give you the information you're looking for. | Emily is a young woman in her early 20s, an aspiring actress and the daughter of Alice. She has a bubbly personality and a quick wit but struggles with self-doubt and insecurity. She is also in a relationship with George. |
| Question 2: What is the background and personality of Jack? | Could you please specify which Jack you are referring to? There are many characters named Jack across various books, movies, and other media. Providing the full name or the work they are from will help me give you an accurate background and personality description. | Jack is a middle-aged man in his 40s and a successful businessman. He has a no-nonsense attitude but is fiercely loyal to his friends and family. He is married to Alice. |

**Observation:** The notebook demonstrates how external character descriptions can provide information unavailable in a context-free prompt. The comparison is qualitative; no automated factuality benchmark is claimed.

## Limitations and Future Work

- Small, domain-specific dataset.
- Embedding similarity does not guarantee the retrieved passage answers the question.
- Model outputs may vary between runs.
- The system depends on an external API and network connectivity.
- Future work: retrieval thresholds, source citations, systematic evaluation, and larger datasets.

## Security and Reproducibility

- Never include real API keys in source code, notebook outputs, `.env` files committed to Git, or Git history.
- Keep `.ipynb_checkpoints/`, `.env`, and temporary artifacts in `.gitignore`.
- Rotate any credential that was previously exposed.
- Store results in the notebook or README so reviewers can inspect the comparison without making paid API calls.

## Acknowledgment

Developed as a learning project during the Udacity Generative AI Nanodegree.
