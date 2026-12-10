# Financial Tweet Sentiment Analysis

Classifying finance-related tweets as bearish, bullish or neutral, with the end goal of fine-tuning a BERT model on the cleaned data.

**Status:** exploratory data analysis and cleaning are complete. Fine-tuning is the next stage.

## Data
Around 12,000 labelled finance tweets (about 9,500 train and 2,400 validation), each labelled bearish (0), bullish (1) or neutral (2). The cleaned splits are in `cleaned_datasets/`.

## What the EDA found, and what I decided because of it
| Finding | Decision |
|---|---|
| Neutral tweets make up around 65% of the data | Use class weights during training and judge the model on F1, not accuracy |
| Most tweets are under 30 tokens | Set `max_length` to 32 to avoid unnecessary padding |
| Tweet length is distributed almost the same across all three classes | Don't use length as a feature, focus on the text |
| Common stop words dominate the raw word counts | Remove a custom stop word list chosen from the frequency analysis |

The full analysis, with plots and reasoning, is in `notebooks/01_eda_financial_tweets.ipynb`.

## Tech stack
Python, pandas, matplotlib, seaborn

## Next steps
- [ ] Fine-tune `bert-base-cased` with class weights
- [ ] Evaluate on the validation set (per-class F1 and a confusion matrix)
- [ ] Compare against a simple TF-IDF and logistic regression baseline

## Running
```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_eda_financial_tweets.ipynb
```
