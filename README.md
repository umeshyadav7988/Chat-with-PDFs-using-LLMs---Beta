# Chat with PDFs using LLMs - Beta

## Overview

A Streamlit chat application using LangChain and Retrieval Augmented Generation (RAG). It downloads PDF documents from URLs supplied in the sidebar, splits them into chunks, and indexes their OpenAI embeddings with FAISS. It retrieves relevant snippets to help answer questions about the documents.

You need your own OpenAI API key.

## Features

- Add or remove PDF URLs in the sidebar.
- Retrieve relevant PDF passages using a FAISS vector index.
- Ask questions through an OpenAI-powered chat interface.
- View retrieved snippets and page numbers in expandable sections.
- Keep recent conversation context within the Streamlit session.

## Installation and local setup

1. Clone the repository and enter the application directory:

```bash
git clone https://github.com/umeshyadav7988/Chat-with-PDFs-using-LLMs---Beta.git
cd "Chat-with-PDFs-using-LLMs---Beta/PDF_Q&A"
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` instead of the `source` command.

3. Install the project's pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

4. Start the Streamlit application from the same directory:

```bash
python -m streamlit run app_chat.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`).

**Compatibility note:** This beta uses older pinned dependencies. The current `langchain_utils.py` also imports `langchain_community`, which is not listed in `requirements.txt`. A clean installation may therefore need dependency reconciliation before the app starts; the commands above identify the actual entry point and dependency file, not a guarantee of a working fresh installation.

## Usage

1. Enter your OpenAI API key in the sidebar.
2. Add a direct, accessible PDF URL and repeat for additional documents.
3. Enter a question in the message field. The app downloads and indexes the documents before querying the language model.
4. Inspect the retrieved snippets below the response to verify the answer against the source.

The current interface accepts PDF URLs, not local file uploads.

## How it works

1. `search_indexing.py` downloads PDF files, splits their contents into chunks and builds a FAISS index using OpenAI embeddings.
2. `langchain_utils.py` retrieves relevant snippets and combines them with conversation context to construct the model prompt.
3. `app_chat.py` manages the Streamlit interface, session state and displayed answers.

## Known limitations

- OpenAI requests require a valid API key and available quota.
- Large or inaccessible PDF files can cause indexing delays or errors.
- Retrieved context and model responses may be incomplete or incorrect; check important answers against the original PDF.
- PDF text is sent to OpenAI for embeddings, and retrieved snippets are sent with the chat prompt. Use documents you are authorized to share and never commit an API key to the repository.
- The application downloads user-supplied URLs server-side. Only use trusted URLs in a local environment; review network restrictions before exposing it publicly.

## Contact

For any questions or further clarifications, feel free to reach out to me.
