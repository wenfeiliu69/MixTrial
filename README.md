# MixTrial

MixTrial is a small tool for planning concrete trial mixes. It predicts compressive strength from seven ingredient amounts and age, compares two mixes at the same test age, and looks up relevant FHWA documents. A Gemini agent can use the prediction and document tools and save a pending review card.

The tool is for laboratory test planning only. It does not approve a mix for construction and does not estimate cost or carbon emissions.

## Project files

- 01_Data/raw/concrete.csv: original concrete strength data (1,030 rows, 9 numeric columns).
- 01_Data/processed/concrete_clean.csv: cleaned data after removing 25 exact duplicates (1,005 rows).
- 02_Documents/raw: four FHWA PDF files used as the document sources.
- 02_Documents/knowledge_base: 15 short passages with IDs D01-1 to D04-3.
- 02_Documents/sources.json, questions.json, questions_challenge.json: source details, ten main test questions and three harder test questions.
- 03_Notebooks/MixTrial_Task2a_2b.ipynb: Task 2a and Task 2b notebook with outputs.
- 04_App: FastAPI services, Streamlit page, saved model and Dockerfiles.
- 05_Evidence: numeric predictions, API checks, RAG results and end-to-end checks. The EDA and error plots are kept in the notebook outputs and the report rather than as duplicate PNG files.
- compose.yaml: Docker Compose file for the six services.
- .env.example: names of the environment variables needed by Compose.

### Source repository

The complete source code, including the four original PDFs, is available in the public GitHub repository: https://github.com/wenfeiliu69/MixTrial . The repository is public, so no GitHub account or access request is required to read it. It contains the full application source, both Dockerfiles, the Docker Compose file, dependency files, saved model, knowledge-base passages, datasets, notebook, numeric evidence and this README. The original FHWA PDFs are already included in 02_Documents/raw; no download is needed.

## Data and model

The original data is the Concrete Compressive Strength data set from UCI (Yeh, 1998, DOI 10.24432/C5PK67, CC BY 4.0). The CSV actually used here is the public transcription at https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/concrete.csv. It has short column names and rounded values, but no rows or values were changed. The model uses cement, slag, ash, water, superplastic, coarse aggregate, fine aggregate and age. Two ratios are added: water / (cement + slag + ash) and (slag + ash) / (cement + slag + ash).

Rows were split by recipe so the same recipe is not in both training and test data. The training set has 341 recipes (800 rows) and the test set has 86 recipes (205 rows). Linear regression, SVR and random forest were compared. SVR and random forest were tuned with five-fold cross-validation on the training recipes. The selected random forest has test MAE 3.889 MPa and R2 0.903. Of the 205 test rows, 198 are inside the training input ranges: their MAE is 3.637 MPa. The 7 rows outside the range have MAE 11.019 MPa and would be rejected by the API. The notebook has the full comparison and error analysis.

## Run the notebook

Use Python 3.12. From the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\04_App\requirements-pilot.txt
.\.venv\Scripts\python.exe -m pip install jupyterlab
.\.venv\Scripts\python.exe -m jupyter lab
```

Open 03_Notebooks/MixTrial_Task2a_2b.ipynb and select the Python 3.12 environment. A full rerun writes the model and evidence files again.

In VS Code, open the project folder and choose .venv\Scripts\python.exe as the interpreter. Select the same environment as the notebook kernel. The notebook only needs the saved outputs for viewing, so a rerun is not necessary just to read it.

A standalone copy of this notebook may be placed in the submission's 02_Jupyter Notebook file folder. That copy is not self-contained: to rerun it, extract/clone the complete GitHub repository so that the project is at ../03_SourceCode/MixTrial relative to the standalone notebook, or simply open 03_Notebooks/MixTrial_Task2a_2b.ipynb inside the extracted project. The saved outputs can be read without running the notebook; rerunning it writes artifacts and evidence into the project tree.

## Run the full application

Docker Desktop is needed. The tested Docker version is 29.10.2 and Compose is v5.8.1.

1. Copy .env.example to .env.
2. Fill in DOCKERHUB_USER and GOOGLE_API_KEY in .env. GEMINI_MODEL is set to gemini-3.5-flash-lite and IMAGE_TAG is trial01. Do not share the .env file.
3. Build the two images from this folder and start all six services:

```powershell
docker compose up -d --build
```

4. Open the Streamlit page at http://127.0.0.1:8501 or the FastAPI docs at http://127.0.0.1:8000/docs.
5. To stop the app, run docker compose down. The saved review records stay in the records_data volume.

The Compose file starts six services: model, records, rag, agent, api and frontend. The backend services share one backend image, and the frontend has its own image.

The public images are:

- Backend: https://hub.docker.com/r/liuwenfei/mixtrial-backend (image liuwenfei/mixtrial-backend:trial01)
- Frontend: https://hub.docker.com/r/liuwenfei/mixtrial-frontend (image liuwenfei/mixtrial-frontend:trial01)

To pull the published images and start the app without building, use one command: docker compose up -d --pull always. To rebuild under your own Docker Hub account, set DOCKERHUB_USER in .env, run docker compose build, then docker compose push.

## API

The gateway runs at http://127.0.0.1:8000.

- GET /health: gateway check.
- GET /model-info: feature list, training ranges and model metrics.
- POST /predict: prediction for one mix.
- POST /compare: prediction and difference for two mixes at the same age.
- POST /retrieve: top three passages from Chroma.
- POST /qa: RAG answer with passage IDs and sources.
- POST /agent: agent answer, tool names, saved_id and sources.
- GET /reviews/{request_id}: read a saved review card and its record_state.

Example request for /predict:

```json
{
  "cement": 376.0,
  "slag": 0.0,
  "ash": 0.0,
  "water": 214.6,
  "superplastic": 0.0,
  "coarseagg": 1003.5,
  "fineagg": 762.4,
  "age": 28
}
```

Example response, shortened here by omitting the final use note:

```json
{
  "mpa": 29.677,
  "mpa_raw": 29.676933333333388,
  "age_days": 28,
  "version": "mixtrial-01",
  "training_cv_mae": 3.95746,
  "training_cv_mae_raw": 3.957458641118677,
  "unseen_age": false
}
```

The use note omitted above reads: Lab planning only. A combination inside the column bounds may still be unfamiliar.

## RAG and agent

The RAG service reads the four text files in 02_Documents/knowledge_base. These are 15 short passages selected by hand from the four FHWA PDFs, with an ID such as D01-1. Haystack TextFileToDocument and DocumentSplitter then create one chunk per paragraph. Each passage has its PDF page number in 02_Documents/sources.json, and the source URLs are the official PDF files. The embedding model is sentence-transformers/all-MiniLM-L6-v2, which gives 384 numbers per passage. Chroma stores the embeddings and returns the top three by cosine similarity. Only those three passages go to Gemini. The answer must cite a passage with a bracket such as [D01-1], or return INSUFFICIENT EVIDENCE.

The test set has 10 questions: 8 can be answered from the passages and 2 cannot. The top passage was correct for all 8 answerable questions, and all 8 answers were correct and cited the right source. The 2 unanswerable questions returned INSUFFICIENT EVIDENCE. I checked each answer against the passages by hand. The results are in 05_Evidence/rag: rag_retrieval.json, live_qa_results.json, rag_answer_review.csv and rag_summary.json.

Three extra questions test a wording change, a two-document question and a mixed question with one unsupported part. The first two answers were correct. For the third question, the answer gave the supported cold-weather point with a citation and stated that the evidence for an exact CO2 reduction is insufficient. It did not invent a number. This is a partial answer, not a fully answered question. These are supplementary checks and are not counted in the main ten-question metrics. See rag_challenge_results.json and rag_challenge_review.csv.

rag_order_check.json also passes two preset model replies through the real RAG validation: one puts the insufficient-evidence sentence before the supported answer and one puts it after. Both keep the supported answer. Only a reply equal to INSUFFICIENT EVIDENCE is treated as a complete refusal.

The agent uses Haystack and Gemini. It has three tools:

- predict_pair calls the prediction service for both mixes.
- find_evidence calls the RAG retrieval endpoint.
- save_review saves a pending review card. It only runs when save is true, a pair and comparison are present, and the note cites passages that were actually retrieved.

The saved record can be read again with GET /reviews/{id}. It keeps note and final_answer as separate fields, and note_sources and final_answer_sources as separate source lists. 05_Evidence/agent_check.json contains API runs; frontend_check.json contains Streamlit AppTest runs against the running service.

Before a comparison answer is accepted, the validator checks each strength estimate against its labelled mixture. It checks the signed candidate-minus-reference difference and the training CV MAE separately, and accepts consistent rounding. Equal predictions still need both Reference and Candidate. A value that is not a faithful rounding of the corresponding tool output causes the attempt to be rejected, and explicit misdefinition of CV as coefficient of variation is also rejected. The save_review note is checked by the same role rules; a swapped or inconsistent prediction is refused before a record is created. This is a numeric and terminology check, not proof that every sentence is semantically supported by its citations. 05_Evidence/numeric_validation_checks.json records controlled wrong-answer tests and real Gemini runs.

When save_review stores the card, final_answer is not known yet. The record_state is draft_saved at that point. After the final answer and its sources are stored, record_state becomes finalized. The review status remains Pending human review. If generation fails after a card was saved, the error response includes the saved_id and the record_state read back from GET /reviews/{id}: finalized, draft_saved, or unknown when the lookup fails. A finalized record is immutable; repeating the same request returns the original validated answer and sources instead of overwriting them. A new alternative requires a new request_id.

05_Evidence/agent_cases_check.json also shows six controlled requests sent directly to the /agent API that did not name any tool. A fly-ash question used only find_evidence. A comparison without saving used predict_pair and find_evidence. A comparison with save allowed used all three tools. A comparison request without a pair asked for the missing inputs. When saving was not allowed, no record was written. A request with save enabled but no pair returns HTTP 200 with a prompt to provide both the Reference Mix and the Candidate Mix, saved_id null and no database write. The response also lists every attempt, its tool calls and any validation issues, so retries are visible. The Streamlit Agent path is covered separately by frontend_check.json: its AppTest configuration always sends the pair, and its saved run follows the prediction-and-evidence path.

## Sources and limits

The document sources are US FHWA publications: Fly Ash Facts for Highway Engineers, Blast Furnace Slag in Concrete (FHWA-RD-97-148), Supplementary Cementitious Materials (FHWA-HIF-16-001) and Concrete Mixture Optimization (FHWA-RD-03-060). Their official PDF URLs, report numbers, SHA-256 values, section names and page numbers are in 02_Documents/sources.json. The text in knowledge_base is a short manual excerpt, not the full report text. These are US documents and not Malaysian standards.

The model only covers the training ranges. The API rejects inputs outside those ranges. The comparison band is one training CV MAE; it is only a warning rule for this project. Predictions and retrieved passages do not replace laboratory testing. The knowledge base has only 15 short passages, so the retrieval scores are from a small internal test.
