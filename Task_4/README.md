# Task 4: Transformers, Fine-tuning and Serving
Needs internet access to Hugging Face. A GPU is recommended (Colab: Runtime > Change runtime type > T4 GPU).

```
pip install -r requirements.txt
python explore.py      # tokeniser + sentiment and NER pipelines -> report/pipelines_output.txt
python train.py        # fine-tune, save to model/, write report/comparison_table.md
python test_api.py     # save report/api_response.json
uvicorn app:app        # open http://127.0.0.1:8000/docs for the screenshot
```
In Colab, upload the zip, then `!unzip Week3_Assessment.zip`, `%cd Week3/Task_4` and put `!` before each command
(skip uvicorn there; for the screenshot, run it on your own machine after downloading the `model/` folder).

## Screenshot for submission
In `/docs`, open POST /predict, press Try it out, send `{"text": "Great product"}` and save the
screenshot in `report/screenshots/`.

## Decisions
- DistilBERT, 2 epochs, learning rate 2e-5, max length 128.
- Same data, split and seed as Task 3, so the comparison is fair.
- The model loads once at startup. Blank text is rejected with 422.
- Compare training times with care: TF-IDF runs on CPU, DistilBERT on whatever device the table names.

## BERT vs GPT
1. BERT is an encoder: each token attends to words on both its left and right.
2. GPT is a decoder: each token attends only to earlier words, and it predicts the next one.
3. BERT suits understanding tasks such as classification and NER.
4. GPT suits generation tasks such as writing replies or summaries.
5. For this task I would use a BERT-family model (DistilBERT): it is small, fast and built for classification.
