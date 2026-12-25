The four original FHWA PDFs are kept in this folder in the public MixTrial GitHub repository and in the full project folder.

They are primary source documents for traceability, not runtime dependencies: the RAG service reads the prepared passages in ../knowledge_base and their metadata in ../sources.json.

If a local copy is ever missing the PDFs, run this command from the MixTrial folder:

    python .\02_Documents\fetch_sources.py

The helper downloads each document from the official URLs recorded in sources.json and checks basic file/content markers. Alternatively, open sources.json and download the URLs manually into this folder using the file names in its "file" fields.
