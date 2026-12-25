The four original FHWA PDFs are kept in the full project folder in the submission.

They are omitted from MixTrial.zip only to keep the source archive small. They are primary source documents for traceability, not runtime dependencies: the RAG service reads the prepared passages in ../knowledge_base and their metadata in ../sources.json, and both are included in the ZIP.

To restore the PDFs after extracting the ZIP, run this command from the extracted MixTrial folder:

    python .\02_Documents\fetch_sources.py

The helper downloads each document from the official URLs recorded in sources.json and checks basic file/content markers. Alternatively, open sources.json and download the URLs manually into this folder using the file names in its "file" fields.
