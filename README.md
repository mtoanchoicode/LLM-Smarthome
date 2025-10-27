# Project Setup Guide

## Evaluation

Coming soon ...

## Prerequisites

- **Conda**: Make sure Conda is installed. If not, download it from [Miniconda](https://docs.conda.io/en/latest/miniconda.html) or [Anaconda](https://www.anaconda.com/download).

---

## 1. Create Conda Environment

To set up a Python 3.10.x environment (required for spaCy compatibility), run:

```bash
conda create -n llm python=3.10
conda activate llm
```

### NOTES

Use Python 3.10.x (needed for spaCy compatibility).

Always activate the Conda environment (llm) before running the project:

```
conda activate llm
```

## 2. Install Dependencies

Install all required packages from requirements.txt:

```bash
pip install -r requirements.txt
```

## 3. Download spaCy Language Model

Activate spaCy by downloading the English language model:

```bash
python -m spacy download en_core_web_sm
```

# Run the Development Server

### For LLM hosting

#### Download LLaMA 3 Model:

Note: There's no official model named `llama3.2` — the latest release is LLaMA 3 by Meta, available as llama3 in Ollama.
To download the latest LLaMA 3 model, simply run:

```bash
ollama pull llama3.2
```

To run the ollama server to hosting LLM:

```bash
ollama serve
```

### For Frontend

Start the development server to view the project locally:

#### Using npm:

```bash
cd client
npm run dev
```

Open your browser and navigate to [http://localhost:3000/](http://localhost:3000/) to view the application.

### For Backend

Run the Flask server:

```bash
cd server
python app.py
```

The backend should be running at `http://localhost:5000` by default. Adjust the host or port in `app.py` if needed.
