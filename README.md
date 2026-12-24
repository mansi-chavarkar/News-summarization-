# Personalized News Summarization with RAG

A news-summarization and retrieval-augmented generation (RAG) project that compares multiple retrieval strategies and language models. It also includes preference-aware retrieval, source-weighted fusion, and semantic reranking.

## Dataset

This project uses the **CNN/DailyMail** dataset, version **3.0.0**, loaded from Hugging Face:

- **Dataset:** [`abisee/cnn_dailymail`](https://huggingface.co/datasets/abisee/cnn_dailymail)
- **Configuration:** `3.0.0`
- **Fields used:**
  - `article` — the source news article used as retrieval content.
  - `highlights` — the reference summary used for summarization evaluation.
- **Splits:** `train`, `validation`, and `test`.
- **Sampling:** up to 2,000 records are sampled independently from each split, using random seed `42` (up to 6,000 records total before any downstream evaluation).

The notebook removes rows with missing or empty article/summary text, normalizes whitespace, removes duplicate articles, and then samples each split. The dataset is loaded at runtime with the Hugging Face `datasets` library; the dataset itself is not bundled in this repository.

## Project workflow

1. Load CNN/DailyMail 3.0.0 from Hugging Face.
2. Clean and sample the train, validation, and test splits.
3. Convert articles into documents and split them into overlapping text chunks.
4. Generate embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
5. Build dense and BM25 retrieval indexes.
6. Retrieve relevant context using the selected RAG method.
7. Generate summaries with the enabled language models.
8. Evaluate generated summaries and retrieval performance, and export detailed and aggregate reports.

## Retrieval methods

The notebook compares three retrieval methods:

| Method | Description |
|---|---|
| **Dense** | Semantic retrieval using embeddings and a FAISS vector index. |
| **Hybrid** | Combines dense retrieval and BM25 keyword retrieval using Reciprocal Rank Fusion (RRF). |
| **Fusion** | Combines dense retrieval, BM25, and live Tavily web-search results using RRF. |

The enhanced retrieval stage retrieves a wider candidate pool, applies source-weighted RRF for multi-source retrieval, and then uses a cross-encoder to rerank candidates. If the cross-encoder cannot be loaded, the notebook records a fallback method rather than reporting that neural reranking was performed.

## Language models

The notebook is configured to compare:

- **GPT-4o** — accessed through the OpenAI API.
- **LLaMA 2 7B Chat** — `meta-llama/Llama-2-7b-chat-hf`.
- **Mistral 7B Instruct v0.2** — `mistralai/Mistral-7B-Instruct-v0.2`.

Actual model execution depends on valid credentials, Hugging Face access approval for gated models, and available compute. GPT-4o is enabled only when `OPENAI_API_KEY` is configured. The notebook uses 4-bit quantization for Hugging Face models when configured to do so.

## Personalization

A configurable `USER_PROFILE` specifies reader interests and excluded topics. The profile is incorporated into query expansion and reranking. The notebook includes a preference-aware lexical MMR implementation as well as a source-weighted fusion and cross-encoder semantic reranking implementation.

Update the profile in the notebook to match the intended demonstration user. Do not describe the output as personalized to an individual unless the profile has actually been configured for that person.

## Evaluation

The notebook evaluates generated summaries against the CNN/DailyMail `highlights` reference summaries. The implemented metrics include:

- ROUGE-1, ROUGE-2, and ROUGE-L
- BLEU
- BERTScore F1 (when the optional BERTScore dependency/model is available)
- Retrieval Recall@K and Mean Reciprocal Rank (MRR)
- Retrieval, generation, and total latency
- Prompt-token usage and CPU/GPU memory measurements

**Important evaluation setting:** the notebook currently sets `EVALUATION_SAMPLE_SIZE = 30`. The dataset preparation samples up to 2,000 records per split, but the acceptance-evaluation function uses the first `EVALUATION_SAMPLE_SIZE` records from the cleaned test split. Change that setting if a larger evaluation run is intended, and report the actual completed record count. Recall@K and MRR should be interpreted cautiously because the notebook's relevance target is based on the held-out test document identifier rather than a separately human-annotated relevance set.

## Configuration

Important settings are defined near the top of the notebook:

- `SAMPLE_SIZE_PER_SPLIT = 2000`
- `RANDOM_SEED = 42`
- `CHUNK_SIZE = 1000`
- `CHUNK_OVERLAP = 150`
- `TOP_K = 5`
- `RAG_TECHNIQUES = ["dense", "hybrid", "fusion"]`
- `EVALUATION_SAMPLE_SIZE = 30` (current notebook default)

The notebook also defines four demonstration queries. Review or change them in the `QUERIES` configuration cell before running the experiment.

## Requirements

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

The notebook was designed for **Google Colab**. A CUDA-enabled GPU is recommended for running the local 7B Hugging Face models. CPU execution may be sufficient for parts of data preparation and retrieval, but may not have enough memory for local model inference.

## API keys and access

Configure credentials through Google Colab Secrets or environment variables:

- `HF_TOKEN` — Hugging Face access; required for gated LLaMA 2 access.
- `TAVILY_API_KEY` — enables live web search for the Fusion retrieval method.
- `OPENAI_API_KEY` — enables GPT-4o generation.

Never commit API keys, access tokens, or `.env` files to GitHub. Accept the applicable Hugging Face model licence and obtain access before attempting to download LLaMA 2.

## Generated outputs

Depending on which cells and evaluation runs are completed, the notebook writes:

- `group_news_rag_results.json` — retrieval and generation results.
- `group_rag_evaluation_detailed.csv` and `group_rag_evaluation_detailed.json` — detailed evaluation records.
- `group_rag_comparison_summary.csv` — aggregate comparison by model and RAG method.
- `group_news_rag_application.log` — application log.

These outputs are generated at runtime and may not be present in the repository unless explicitly committed.

## Running the project

1. Open the notebook in Google Colab.
2. Set the runtime to a GPU runtime if running the local Hugging Face models.
3. Add the required credentials to Colab Secrets.
4. Install dependencies (or run the notebook's installation cells).
5. Review the dataset, model, query, user-profile, and evaluation settings.
6. Run the notebook cells in order.
7. Check the generated CSV/JSON reports and verify which models and reranking path actually completed.

## Repository contents

```text
.
├── Personalized_News_RAG_(2) (3)(3).ipynb
├── requirements.txt
└── README.md
```

## Notes

- The dataset is downloaded from Hugging Face when the notebook runs; it is not stored in this repository.
- Model availability, API usage, GPU memory, and runtime duration depend on the execution environment and account access.
- Only report model/method combinations that completed successfully. A configured model is not necessarily a successfully evaluated model.
