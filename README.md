![ONS Logo](./ONS_Logo_Digital_Colour_Landscape_English_RGB.svg)

### A tool produced by the UK Office for National Statistics - Central Data Science & AI group

# ClassifAI

ClassifAI is a free, open-source (MIT Licence) Python package that simplifies semantic search and Retrieval Augmented Generation (RAG) pipelines for classification tasks in the production of official statistics. It is designed to help data professionals build applications and pipelines to label new text samples to official statistical classifications, by leveraging (augmented) semantic search over a knowledgebase of previously coded examples.

The Office for National Statistics often needs to classify free-text survey responses or other data to standard statistical classifications. The most well-known examples include the Standard Industrial Classification ([SIC](https://www.gov.uk/government/publications/standard-industrial-classification-of-economic-activities-sic)), the Standard Occupational Classification ([SOC](https://www.ons.gov.uk/methodology/classificationsandstandards/standardoccupationalclassificationsoc)), and the Classification Of Individual COnsumption according to Purpose ([COICOP](https://en.wikipedia.org/wiki/Classification_of_Individual_Consumption_According_to_Purpose)), as well as international equivalents such as [ISCO](https://esco.ec.europa.eu/en/about-esco/escopedia/escopedia/international-standard-classification-occupations-isco) and [ISIC](https://en.wikipedia.org/wiki/International_Standard_Industrial_Classification). The ClassifAI package has been designed specifically to help us build applications, pipelines and analyses for this kind of task.

Use cases:

- **Web apps**: ClassifAI can provide a production-ready, batteries-included REST interface to serve as a backend for web applications that need to code free text
- **Pipelines**: using either the Python SDK or the REST mode, ClassifAI can be a key ingredient in scheduled statistical processing pipelines
- **Analysis**: ClassifAI is simple enough to be used for one-off classification tasks. It requires no training or fine-tuning, and can give accurate results out-of-the-box, dependent only on the quality of the knowledgebase.

Key Features of the package include:

- Use included vectorisers (including FastEmbed, Google Cloud, Huggingface and Ollama embedders) or implement your own
- Built in support for custom hook logic - choose from a library of pre-processing and post-processing functions that control the flow of data (spell checking, results deduplication, etc) or write your own hooks
- Deploy Easily with FastAPI - Deploy your semantic search classifier with FastAPI capabilities built into the package for easy REST API deployment

## What are semantic search and RAG?

ClassifAI facilitates text classification using semantic search over a knowledgebase (possibly augmented by RAG).
The knowledgebase is a collection of pieces of text (called "documents" even if they're very short) with a known classification label that serve as a reference for the classification task. They might be canonical definitions of each classification label, or examples of correct labelling, or a combination of those.

**Semantic search** uses a vectoriser (usually a language model) to convert each document into a vector (called an embedding). When a query (another piece of text) arrives from the user, the query is first embedded in the same way as a vector of numbers, then the query embedding is compared to each of the embeddings in the knowledgebase by calculating similarities between vectors. The top _N_ closest knowledgebase entries are returned along with the matching labels, documents and distance scores for each one.

**Retrieval-augmented generation (RAG)** entails feeding search results into the prompt of a generative language model, with instructions for the model to further process the result. In the context of the package, RAG is constrained to operate on structured result sets and return result sets with the same structure.

![ClassifAI Workflow](./vectorstore_search.png)



## Why this approach?

The knowledgebase search approach to classification has advantages and disadvantages compared to machine learning (ML) approaches that train a model for the task. On balance, this approach is well-suited to statistical production use cases. To make a fair comparison between ML and knowledgebase search, it helps to think of the knowledgebase as training data, and compare the performance when the size of the training dataset is similar to the size of a knowledgebase (tens to low hundreds of thousands)

**Advantages**

- **Explainability**: it's relatively easy to understand why ClassifAI produced a result, because the matching knowledgebase entries are provided
- **Agility**: the quality of results can be tweaked by adding or removing a handful of knowledgebase entries, without expensive retraining
- **Accountability**: the knowledgebase can be maintained and developed by professional methodologists, separate from the developer team
- **Time-to-prototype**: Because no training or feature engineering is needed, it's possible to have a working prototype producing reasonable results in minutes
- **Customisation**: the method is easily customisable with the option to easily swap vectorisers, knowledgebases and pre- and post-processing hooks
- **Accuracy**: the knowledgebase approach can produce results with accuracy comparable to machine learning approaches in like-for-like comparisons
- **Large, unbalanced label sets**: ML approaches tend not to work well on label sets like SIC, SOC or COICOP where the set of classifications is large and unbalanced, and the training data may be sparse for some classifications. Knowledgebase search works well in these cases

**Disadvantages**

- **Uncertainty quantification**: the knowledgebase approach doesn't produce calibrated uncertainty measures out-of-the-box, although there are methods (such as conformal prediction) that show promise
- **Scaling**: the knowledgebase approach has been tested and works well on mid-scale training data and may not scale as well as ML approaches on big data
- **Cost**: Cloud-provided vectorisers have a per-request cost, although this is usually small and outweighed by the cost of developer FTEs

The comparison on other aspects, such as per-request speed or hardware requirements is less clear because no formal comparison has been undertaken. ClassifAI is in production in the ONS and appears to provide results quickly enough for users.


---


## Table of Contents


- [Installation](#installation)
- [Example: Indexing and Searching a Document Collection](#example-indexing-and-searching-a-document-collection)
- [Deployment](#deployment)
- [Dev set-up and contributing](#contributing-to-this-repo-and-development-setup)
- [Contact and Support](#contact-and-support)



## Installation

You can install the package directly from GitHub in your Python environment, using your preferred package manager.
By default, only the minimum dependencies of the base versions will be installed; you must specify
`classifai[all]` to install all sets of optional dependencies, or `classifai[huggingface, ...]` to install one or more specific sets of optional dependencies.
The current sets of optional dependencies are `[all, huggingface, fastembed, ollama, gcp]`.
Use `classifai[fastembed]` for a lighter local embedding setup that does not require `torch` or `transformers`.

##### Pip
```bash
pip install "classifai[<dependency list(s)>] @ https://github.com/datasciencecampus/classifai/releases/download/v<version e.g. 1.1.1>/classifai-<version e.g. 1.1.1>-py3-none-any.whl"
```

##### Astral UV
One-off add to environment:
```bash
uv pip install "classifai[<dependency list(s)>] @ https://github.com/datasciencecampus/classifai/releases/download/v<version e.g. 1.1.1>/classifai-<version e.g. 1.1.1>-py3-none-any.whl"
```
Persist as an environment requirement:
```bash
uv add "classifai[<dependency list(s)>] @ https://github.com/datasciencecampus/classifai/releases/download/v<version e.g. 1.1.1>/classifai-<version e.g. 1.1.1>-py3-none-any.whl"
```

## Example: Indexing and searching a knowledgebase

ClassifAI supports statistical classification through searching a knowledgebase. The knowledgebase is a set of labelled examples that show how different texts (e.g. survey responses) map to statistical classifications.
The size and quality of the knowledgebase dictates the quality of results you can expect from using the tool.

#### Step 1: Choose a vectoriser

A vectoriser transforms a query text string into an embedding vector. You can choose from embedding models accessed via HuggingFace, a lighter local FastEmbed backend, Google or Ollama, or build your own vectoriser.

```python
from classifai.vectorisers import HuggingFaceVectoriser

# Create a vectorizer model
vectoriser = HuggingFaceVectoriser(model_name="sentence-transformers/all-MiniLM-L6-v2")

# You can use the 'transform' method to call the vectoriser
vector = vectoriser.transform("Example text to vectorize")
print(vector.shape)
```

If you want a lighter local runtime without `torch` or `transformers`, install `classifai[fastembed]` and use `FastEmbedVectoriser` with the same model name.

#### Step 2: Build a vector store

You provide a knowledgebase of labelled examples (currently only allows data to be provided as a csv) to build a vector store

```python
from classifai.indexers import VectorStore

vector_store = VectorStore(
    file_name="occupations_knowledgebase.csv",
    data_type="csv",
    vectoriser=vectoriser,
    batch_size=8,
    output_dir="vector_store"
)
```

#### Step 3: Search the vector store

The query is provided as a dataframe-like object to the search method, and the results are returned as a dataframe-like object.
```python
from classifai.indexers.dataclasses import VectorStoreSearchInput

input_data = VectorStoreSearchInput({'id': [1], 'query':["construction worker scaffolder"]})

results = vector_store.search(input_data, n_results=5)
print(results)
```

#### Using an existing Qdrant collection

If your knowledgebase is already indexed in Qdrant, use `QdrantVectorStore` instead of
building a local vector store. Query text is embedded client-side (for example with
`OpenRouterVectoriser`) and Qdrant performs similarity search over the configured named
vector using the payload mapping supplied in configuration.

Install the optional extras:

```bash
pip install "classifai[qdrant,openrouter]"
# or with uv:
uv add "classifai[qdrant,openrouter]"
```

Set the connection and payload mapping in your environment (see `.env.template` for all
available variables, including `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION`,
`QDRANT_VECTOR_NAME`, `QDRANT_LABEL_FIELD`, `QDRANT_TEXT_FIELD`,
`QDRANT_METADATA_FIELDS`, and the `OPENROUTER_*` embedding settings), then:

```python
from classifai.indexers import QdrantVectorStore, VectorStoreSearchInput
from classifai.servers import get_server
from classifai.vectorisers import OpenRouterVectoriser

vectoriser = OpenRouterVectoriser()
vector_store = QdrantVectorStore.from_env(vectoriser=vectoriser)

search_input = VectorStoreSearchInput({"id": ["1"], "query": ["construction worker scaffolder"]})
results = vector_store.search(search_input, n_results=5)

# Qdrant stores expose only the search endpoint; local VectorStore stores keep
# their embed and reverse_search endpoints as well.
app = get_server(vector_stores=[vector_store], endpoint_names=["isco08_large"])
```

The default Qdrant payload mapping uses `code` as `doc_label`, `combined` as
`doc_text`, and exposes `__id__`, `title`, and `level` as metadata; both field
names and metadata columns are configurable through environment variables or
`QdrantConfig` / `QdrantPayloadMapping`. Reverse search and direct embedding are
not supported by the Qdrant backend.

#### Step 4: Deploy as a REST API

In addition to using ClassifAI as a local package, you can use it to create / attach to a FastAPI REST API.
You can create a new FastAPI application which you can modify as required, connect it to an existing FastAPI
application, or deploy it immediately as an REST API service using `uvicorn`.

```python
from classifai.servers import get_server, get_router, run_server

...

# Create a FastAPI restAPI application object;
app = get_server(vector_stores=[vector_store], endpoint_names=["Occupations"])

# Create and expose the API routing to be attached to an existing FastAPI service;
routing = get_router(vector_stores=[vector_store], endpoint_names=["Occupations"])

# Directly spin up a new locally-hosted FastAPI server with `uvicorn`;
run_server(vector_stores=[vector_store], endpoint_names=["Occupations"], port=8000)
```

#### Learn more

Further guides and tutorials can be found in the [DEMO folder](./DEMO/) of this repo. It currently includes the following notebooks:

- [General workflow](./DEMO/general_workflow_demo.ipynb)
  - A general introduction to using the ClassifAI package.
- [Evaluation Module](./DEMO/evaluation_workflow_demo.ipynb)
  - Evaluate and compare VectorStore performance in a multi-class single-label setting using your own ground truth data.
- [Custom vectorisers](./DEMO/custom_vectoriser.ipynb)
  - make your own custom vectoriser model that will interact with the core features of the package.
- [Custom pre- and post-processing "hooks"](./DEMO/using_hooks.ipynb)
  - Using provided default hooks that modify the `VectorStore` behaviour, and build your own custom hooks.
- [AI agents in ClassifAI](./DEMO/ai_agent_hooks.ipynb)
  - Utilise the premade RAG hook to perform AI agent tasks with the `VectorStore`.
- (more demos to come soon)

## Deployment

For a full production Docker Compose deployment behind an existing Nginx reverse
proxy (including Dockerfile, `.dockerignore`, TLS/Nginx configuration, hardening,
rollback, and verification), see [DEPLOYMENT.md](./DEPLOYMENT.md).

### Qdrant + OpenRouter deployment example

The repository includes [DEMO/qdrant_deployment.py](./DEMO/qdrant_deployment.py), which
connects to an existing Qdrant collection, embeds query text client-side through
`OpenRouterVectoriser`, and starts the FastAPI server with the built-in search UI.

Prerequisites:

- A Qdrant collection with vectors compatible with the configured embedding model.
- A read-only Qdrant API key and the collection name/vector name.
- OpenRouter API key and the matching embedding model. For the `isco08_large`
  collection the stored vectors were originally produced by Azure OpenAI
  `text-embedding-3-large` (3072 dimensions) and migrated from Azure AI Search;
  use `openai/text-embedding-3-large` (3072 dimensions) for query embedding and
  verify compatibility with a calibration query.
- Optional extras installed:

```bash
uv sync --extra qdrant --extra openrouter
# or in a Python virtual environment:
pip install -e ".[qdrant,openrouter]"
```

Configure the variables documented in `.env.template` (via your shell, secret manager,
or deployment platform). The main settings are:

| Variable | Purpose |
|---|---|
| `QDRANT_URL`, `QDRANT_API_KEY` | Qdrant Cloud endpoint and read-only API key |
| `QDRANT_COLLECTION`, `QDRANT_VECTOR_NAME` | Collection and named vector to search (`isco08_large`, `combined_embedding` by default) |
| `QDRANT_MAX_N_RESULTS`, `QDRANT_TIMEOUT` | Result cap (default `100`) and request timeout |
| `QDRANT_LABEL_FIELD`, `QDRANT_TEXT_FIELD`, `QDRANT_METADATA_FIELDS` | Payload mapping (`code`, `combined`, `__id__,title,level` by default) |
| `OPENROUTER_API_KEY`, `OPENROUTER_BASE_URL`, `OPENROUTER_EMBEDDING_MODEL` | OpenRouter client-side embedding settings (`openai/text-embedding-3-large`; EU routing base URL `https://eu.openrouter.ai/api/v1` is available) |
| `OPENROUTER_EMBEDDING_PATH`, `OPENROUTER_EMBEDDING_DIMENSIONS`, `OPENROUTER_EMBEDDING_EXTRA_BODY`, `OPENROUTER_EXTRA_HEADERS` | Optional OpenRouter endpoint/request formatting (`OPENROUTER_EMBEDDING_DIMENSIONS=3072` matches this collection; leave extra body blank unless provider routing is required) |
| `QDRANT_ENDPOINT_NAME` | API path/UI endpoint name (defaults to `QDRANT_COLLECTION`) |
| `API_HOST`, `API_PORT`, `API_LOG_LEVEL` | Server bind address (default `127.0.0.1:8000`) and log level |
| `SERVER_MAX_QUERY_LENGTH` | Maximum search query length in the UI and API (default `1000` characters) |

Run the example:

```bash
uv run --extra qdrant --extra openrouter python DEMO/qdrant_deployment.py
```

### Local Python run without `uv`

If `uv` is not available, use Python's built-in virtual environment and `pip` from
the repository root. Python >=3.11 is required.

**PowerShell (Windows):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[qdrant,openrouter]"
```

If script activation is blocked by PowerShell policy, skip activation and invoke the
venv Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[qdrant,openrouter]"
.\.venv\Scripts\python.exe DEMO\qdrant_deployment.py
```

**Git Bash / macOS / Linux:**

```bash
python -m venv .venv
source .venv/Scripts/activate  # Windows Git Bash
# source .venv/bin/activate   # macOS / Linux
python -m pip install --upgrade pip
python -m pip install -e ".[qdrant,openrouter]"
```

Set the required environment variables listed in `.env.template` (via your shell,
secret manager, or deployment platform) before starting. The deployment script also
loads the repository-root `.env` file automatically (never the current working
directory), without overriding variables already set in the process environment;
only documented `QDRANT_*`, `OPENROUTER_*`, `API_*`, and `SERVER_MAX_QUERY_LENGTH`
keys are accepted. For example, copy `.env.template` to `.env` (git-ignored) in the
repository root, fill in the values, and run `python DEMO/qdrant_deployment.py`.

Alternatively, set variables directly in the shell, for example in PowerShell:

```powershell
$env:QDRANT_URL = "https://<your-cluster>.qdrant.io"
$env:QDRANT_API_KEY = "<readonly-key>"
$env:QDRANT_COLLECTION = "isco08_large"
$env:QDRANT_VECTOR_NAME = "combined_embedding"
$env:OPENROUTER_API_KEY = "<openrouter-key>"
$env:OPENROUTER_EMBEDDING_MODEL = "openai/text-embedding-3-large"
$env:OPENROUTER_EMBEDDING_DIMENSIONS = "3072"
```

Or, in Git Bash/POSIX shells, load a filled-in local `.env` file (git-ignored):

```bash
set -a
source .env
set +a
```

Then start the deployment:

```bash
python DEMO/qdrant_deployment.py
```

The built-in UI is at `http://127.0.0.1:8000/` and Swagger docs are at
`http://127.0.0.1:8000/docs`.

Without `uv`, run tests and checks directly too:

```bash
python -m pip install pytest ruff bandit
python -m pytest tests
python -m ruff check src tests DEMO/qdrant_deployment.py
python -m bandit -r src
```

Then open:

- **Search UI:** `http://127.0.0.1:8000/`
- **Swagger API docs:** `http://127.0.0.1:8000/docs`
- **Search API:** `POST http://127.0.0.1:8000/<endpoint_name>/search`

Example API request:

```bash
curl -X POST "http://127.0.0.1:8000/isco08_large/search?n_results=5" \
  -H "Content-Type: application/json" \
  -d '{"entries":[{"id":"1","query":"woodworking machine operator"}]}'
```

The built-in UI accepts occupation keywords or a short job description, shows a
character counter, and caps input at `SERVER_MAX_QUERY_LENGTH` both in the browser
(`maxlength`) and in server-side Pydantic validation (HTTP 422 if exceeded). Results
are rendered with escaped DOM text content and show rank, `code`, score, metadata
(`__id__`, `title`, `level`), and the retrieved document text. Reverse search and
embed endpoints remain available only for local/other vector store backends.

**Security note:** the built-in server and UI have no authentication or rate limiting
and bind to loopback (`127.0.0.1`) by default. For shared or production deployment,
put the service behind an authenticated TLS reverse proxy/API gateway, restrict
network access, apply rate/payload limits, and inject all credentials from a secret
manager. Set `API_HOST=0.0.0.0` only inside a controlled container/network. Before
go-live, run a calibration query against the collection (for example, a woodworking
query should return `code = "7523"`) to verify the query embedding matches the stored
vector space. If you need to call an Azure OpenAI deployment directly rather than
through OpenRouter, the endpoint URL/auth scheme differs (`/openai/deployments/...`
and `api-key`/`api-version`); the current `OpenRouterVectoriser` targets the
OpenAI-compatible OpenRouter `/embeddings` endpoint.

For local CSV/parquet vector stores, [DEMO/general_workflow_serve.py](./DEMO/general_workflow_serve.py)
remains available as a deployment example.

## Contributing to this repo and development Setup

If you are a developer working on ClassifAI, this section describes how to set up the repo correctly on your local machine to start working on the codebase. 3rd party developers please also read [CONTRIBUTING.md](./CONTRIBUTING.md)

<b>NOTE</b>: This section is for developers who are making alterations and changes to the codebase of this repo itself, not for developers who are using the features of the package.


To begin making changes to the codebase, you will need a working [`uv`](https://docs.astral.sh/uv/) installation, and to follow these instructions on your development machine:

1. Clone the repo:
```bash
git clone git@github.com:datasciencecampus/classifAI.git

cd classifAI
```

2. Set up pre-commit hooks:
```bash
make setup-git-hooks
```
  (or, if you don't have Docker available)
```bash
make setup-git-hooks-no-docker
```

3. Create / activate the virtual environment:
```bash
uv lock

uv sync
```

And that's you good to go! Please refer to `CONTRIBUTING.md` for additional details if you wish to contribute your changes to our codebase.

During development, you might want to run linters / code vulnerability scans; you can do so at any point via

```bash
make check-python
```

You may also want to run the Unit Tests for either the whole codebase, or for the module you're working on; you can do so via

```bash
make run-tests-all # all tests
make run-tests-vectorisers # vectoriser module tests
make run-tests-indexers # indexer module tests (WIP)
make run-tests-servers # indexer module tests (Planned - not yet available)
make run-tests-evaluation # evaluation module tests (Planned - not yet available)
```



## Contact and Support

In the event that you come across any issues such as potential bugs in the code or something that may be unclear or not explained in the various DEMO content, please read [CONTRIBUTING.md](./CONTRIBUTING.md) file for instructions. It contains sections on Getting Help, Asking Questions, Reporting Bugs, and other guides on working with the package.
