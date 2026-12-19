# Can a CV classifier be made fair?

A course project at Linköping University (spring 2026), done as a group of three.

We fine-tuned RoBERTa to predict whether a job applicant is hired or rejected from the text of their CV, and then asked the harder question: does the model treat men and women the same, and can anonymising the CVs fix it if it doesn't?

## What we did

1. **Baseline.** A bag-of-words classifier on the raw CVs. It reached 57 % accuracy on a balanced test set, and its most predictive words included a first name. That was the first sign that gender leaks into the decision.
2. **Anonymisation.** We removed personal details from every CV with named-entity recognition, replacing names, emails and similar fields with tags such as `[PERSON]` and `[EMAIL]`. We compared three models for this: BERT, DistilBERT and GLiNER.
3. **Classifier.** We fine-tuned `roberta-base` for two classes (hired / rejected), 3 epochs, 512 tokens per CV.
4. **Fairness check.** For every model version we counted how many men and women it accepted and rejected, and saved the result so versions could be compared.

## What we learned

Removing names and pronouns was the easy part. Gender kept leaking through proxies: an award, a women's-only school, a job title. Each fix revealed another proxy.

The main lesson is that you cannot assume a model is fair because the obvious signals are gone. You have to measure it, per group, for every version.

## Data

A public, synthetic dataset of 10,174 generated CVs with interview transcripts and a hire decision (5,060 selected, 5,114 rejected). No real applicants are involved. The dataset is not included on this branch.

## Files

| File | What it does |
|---|---|
| `main.py` | Fine-tunes `roberta-base` on the CV text and evaluates each epoch |
| `inference.py` | Runs a trained model over the anonymised CVs and counts accepted and rejected applicants by gender, per model version |

The anonymisation notebooks and the bag-of-words baseline are on the `PII_extraction` branch.

## Run it

```bash
pip install pandas scikit-learn torch transformers
python main.py        # expects dataset.csv next to the script
python inference.py   # paths point at Google Drive, where we trained; change them to your own
```

Trained weights and result tables are not in the repository.
