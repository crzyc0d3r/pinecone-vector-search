# Pinecone Vector Search

Turn text into vectors, upsert records by ID, and retrieve similar records with optional category filtering. The project makes the complete embedding and retrieval flow visible in a small runnable example.

Two backends serve different purposes:

| Backend | Embeddings | Storage/search | Requirements |
| --- | --- | --- | --- |
| `local` (default) | Normalized word counts over a fitted vocabulary | In-memory exact squared Euclidean search | Python 3.10+ only |
| `pinecone` | Neural sentence embeddings from `all-MiniLM-L6-v2` | Managed Pinecone schema/document index with Euclidean ranking | Optional packages, model download, Pinecone account/key |

The local backend demonstrates the mechanics using lexical overlap. It performs no neural inference, has no synonym understanding, and is not a Pinecone emulator or an approximate nearest-neighbor benchmark. Out-of-vocabulary queries fail clearly. The live backend computes real neural embeddings and sends vectors plus the example text to Pinecone.

```mermaid
flowchart TD
    A["Example text and query"] --> B["Lexical or neural encoder"]
    B --> C["Vectors and metadata"]
    C --> D["Local exact store or Pinecone index"]
    D --> E["Ranked and filtered matches"]
```

## CODE MAP

| File | Responsibility and connections |
| --- | --- |
| `main.py` | Holds six example documents, parses CLI options, selects encoder/store, upserts the corpus, and emits search results as JSON. |
| `embeddings.py` | Provides a deterministic corpus-fitted lexical encoder and optional SentenceTransformers neural encoder; both return vectors with a declared dimension. |
| `stores.py` | Validates vectors, implements exact local retrieval, and adapts the same records/query flow to Pinecone's SDK v10 schema/document API. |
| `test_vector_search.py` | Verifies actual retrieval order, overwrite/filter behavior, atomic local validation, invalid input, and the optional adapter's API calls and visibility timeout using mocks. |
| `requirements.txt` | Documents the dependency-free local runtime. |
| `requirements-live.txt` | Optional cloud SDK and neural encoder dependencies. |
| `.gitignore` | Excludes environment files, model/data downloads, bytecode, and generated artifacts. |

## Run locally

```bash
python main.py
python main.py --query "vector embeddings search" --category technology --top-k 2
python -m unittest -v
```

The default query ranks `bicycle` first. Local `score` is negative squared Euclidean distance: `0` is an identical vector, and higher values are closer. Results tie-break by ID. Local state lasts only for the current process.

## Run with Pinecone and a neural encoder

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-live.txt
export PINECONE_API_KEY="YOUR_PINECONE_API_KEY"
python main.py --backend pinecone --query "training for a long bicycle race"
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` and set `$env:PINECONE_API_KEY = "YOUR_PINECONE_API_KEY"` instead.

The first neural run downloads the model. The live command creates a managed index named `sentence-vector-search` if it is missing and upserts six IDs into the `vector-search-demo` namespace. Repeating it overwrites these example IDs. It does not delete the index or its contents. Use a dedicated demo index; the cloud service may charge for storage and operations.

`--index`, `--namespace`, `--cloud`, `--region`, and `--model` override defaults. An existing index must declare an `embedding` dense vector field whose dimension matches the model and whose metric is `euclidean`; an incompatible index is rejected without changing its schema. If changing model, choose a new index and namespace even if both models have the same dimension, because their embedding spaces can differ.

Creation has a 120-second readiness timeout. Upserts are eventually consistent, so the program waits up to 30 seconds for all example IDs to become fetchable before searching. A timeout is reported rather than silently returning an empty success. Cloud scores are passed through from the service; compare them within that backend rather than against local scores.

## Validation scope

The included tests require no network or credentials. They execute the local pipeline and mock the cloud boundary, including index creation, metadata filtering, embedding dimensions, overwrite behavior, and visibility timeout. The schema serializer and dense-vector query construction were also smoke-checked against the actual Pinecone 10.0.0 package, and the adapter signatures were checked against that package's source. These checks do not establish live service connectivity or model download availability. No real Pinecone calls or neural model downloads are required for the default demonstration.

## Upstream projects and API references

- [Pinecone Python SDK](https://github.com/pinecone-io/python-sdk)
- [Sentence Transformers](https://github.com/huggingface/sentence-transformers)
- [Pinecone SDK quickstart](https://sdk.pinecone.io/python/getting-started/quickstart.html)
- [SentenceTransformer encoding API](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html)

The optional adapter uses SDK v10's `pc.indexes.create`, `pc.index`, and `index.documents` API with a named vector field; older SDK examples using pod specifications and legacy vector methods are not interchangeable with this schema-based index.
