# RAG Approach 1: Naive (Dense Vector) RAG with FAISS

This repo implements the **standard "naive" Retrieval-Augmented Generation pipeline**. Documents are split into chunks and embedded into dense vectors with a Sentence-Transformer model. The vectors are stored in a **FAISS** index. At query time, the question is embedded, the most similar chunks are retrieved by cosine similarity, and an LLM answers using only those chunks, citing them as `[1]`, `[2]`, and so on.

## Approach

```
INDEXING (run once)
 data/*.md|.txt|.pdf ──► Loader ──► Chunker ──► Embedder ──► FAISS index ──► index/
                         (text)    (500-char     (MiniLM,      (IndexFlatIP,
                                    chunks,       384-dim,      cosine sim)
                                    120 overlap)  normalised)

QUERYING (every question)
 question ──► Embedder ──► FAISS top-k search ──► Prompt (context + question) ──► LLM ──► answer + sources
```

| Stage | File | What happens |
|---|---|---|
| 1. Load | `rag/loader.py` | Reads `.txt`, `.md` and `.pdf` files (PDFs via `pypdf`) |
| 2. Chunk | `rag/chunker.py` | Splits on paragraphs, then sentences, into ~500-character chunks. The last sentence(s) (≤120 chars) repeat at the start of the next chunk so boundary context isn't lost |
| 3. Embed | `rag/embedder.py` | `sentence-transformers/all-MiniLM-L6-v2` turns each chunk into a 384-dim L2-normalised vector |
| 4. Index | `rag/vector_store.py` | Vectors go into `faiss.IndexFlatIP` (exact inner product, which equals cosine similarity for normalised vectors). The index and chunk texts are saved to `index/` |
| 5. Retrieve | `rag/pipeline.py` | The question is embedded with the same model, and FAISS returns the top-k (default 4) chunks with scores |
| 6. Generate | `rag/generator.py` | The retrieved chunks are numbered and put into a grounded prompt. The LLM is told to answer only from the context and to cite sources |

**Why "naive"?** It uses one retrieval signal, semantic similarity, with no keyword search, re-ranking or query rewriting. It's simple, fast and strong on paraphrased questions. It can miss exact-term matches such as codes, IDs and rare names. Approach 2 (hybrid RAG) addresses that.

## Document collection

`data/` has 6 documents covering core machine-learning topics: supervised learning, bias/variance and overfitting, evaluation metrics, unsupervised learning, neural networks/Transformers, and RAG itself. To use your own collection, drop `.txt`, `.md` or `.pdf` files into `data/` and re-run `ingest`.

## Project structure

```
rag-naive-dense/
├── data/                 # document collection
├── rag/
│   ├── loader.py         # step 1: load documents
│   ├── chunker.py        # step 2: chunking with overlap
│   ├── embedder.py       # step 3: sentence-transformer embeddings
│   ├── vector_store.py   # step 4: FAISS index (save/load)
│   ├── generator.py      # step 6: LLM answer generation
│   └── pipeline.py       # wires everything together
├── main.py               # CLI: ingest / ask / chat / demo
├── requirements.txt
└── README.md
```

## Setup

Requires Python 3.9+.

```bash
git clone https://github.com/<your-username>/rag-naive-dense.git
cd rag-naive-dense
python -m venv venv
# Windows: venv\Scripts\activate      macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the embedding model (~90 MB) and, if you use the local backend, `flan-t5-base` (~1 GB).

### Choosing the LLM (generation backend)

The backend is picked automatically. You can also force one with `LLM_BACKEND`.

| Backend | How to enable | Notes |
|---|---|---|
| `local` (default) | nothing, as long as `transformers` and `torch` are installed | `google/flan-t5-base` runs on CPU with no key. Answers are short |
| `api` | set `LLM_API_KEY` (plus `LLM_BASE_URL` and `LLM_MODEL` for non-OpenAI providers) | Best answers. Works with any OpenAI-compatible API |
| `extractive` | `LLM_BACKEND=extractive` | No LLM. Returns the best-matching retrieved sentences. Good for offline testing |

Free option with Groq:
```bash
export LLM_API_KEY=your_groq_key
export LLM_BASE_URL=https://api.groq.com/openai/v1
export LLM_MODEL=openai/gpt-oss-20b
```
Local option with Ollama (`ollama pull llama3.2` first):
```bash
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=llama3.2
```
On Windows PowerShell, use `$env:LLM_API_KEY="..."` instead of `export`.

## Running

```bash
python main.py ingest                                    # 1. build the index
python main.py ask "What is the difference between precision and recall?"
python main.py demo                                      # 5 sample questions
python main.py chat                                      # interactive mode
```

Options: `ingest --data <folder> --chunk-size 500 --overlap 120`, `ask "<q>" -k 4`.

### Example output

Real run with the Groq API backend (`openai/gpt-oss-20b`):

```
$ python main.py ask "How does k-means clustering work?"
Q: How does k-means clustering work?

Retrieved chunks:
  [1] score=0.775  04_unsupervised_learning.md#0  # Unsupervised Learning Unsupervised learning finds structure in data that has no labels. The two most common ...
  [2] score=0.751  04_unsupervised_learning.md#1  The number of clusters k must be chosen in advance; the elbow method and the silhouette score are common ways ...
  [3] score=0.528  04_unsupervised_learning.md#2  Agglomerative clustering starts with every point as its own cluster and repeatedly merges the two closest clus...
  [4] score=0.330  04_unsupervised_learning.md#3  It finds orthogonal directions, called principal components, that capture the maximum variance in the data. Th...

A: K-means clustering partitions data into k clusters by iteratively refining cluster centers.
1. Initialize k centroids (often chosen at random).
2. Assign each data point to the nearest centroid, forming k clusters.
3. Update each centroid to be the mean of all points assigned to that cluster.
4. Repeat steps 2-3 until the cluster assignments no longer change.

The algorithm requires the number of clusters k to be chosen beforehand and is most
effective when clusters are roughly spherical and of similar size; it is also sensitive
to feature scaling, so standardising features is common practice. [1][2]
```

The top two chunks (scores 0.775 and 0.751) both come from the unsupervised-learning document, and the answer uses only facts from them, which shows grounded generation.

## Dependencies

`sentence-transformers` for embeddings, `faiss-cpu` for the vector index, `numpy`, and `pypdf` for PDF loading. For generation: `transformers` and `torch` (local) and/or `openai` (API client).

## Limitations

- It uses dense retrieval only, so it can miss exact keywords such as product codes or rare acronyms.
- There's no re-ranking. The top-k by cosine similarity goes straight to the LLM.
- Fixed-size chunking ignores document structure such as headings and tables.
