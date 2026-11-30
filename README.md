# CPU Article Summarizer

Creates a title-aware extractive summary of at most five sentences for every row in a CSV with `title` and `content` columns.

## Use in GitHub Codespaces

1. Create a Codespace from this repository.
2. Upload the CSV directly into the Codespace workspace. Do not commit the large dataset to GitHub.
3. Run:

```bash
python cpu_parallel_5_sentence_summarizer.py \
  --source cleaned_news_dataset_64550.csv \
  --destination news_cpu_5_sentence_summaries.csv \
  --workers 11
```

The script uses only the Python standard library. It saves progress every 25 records. If the terminal disconnects, run the same command again; it resumes from the destination CSV.

Use fewer workers if the selected Codespace has fewer cores. For example, use `--workers 3` on a 4-core Codespace.

## Output columns

The source columns are retained and these are added:

- `summary`
- `summary_method`
- `summary_quality_status`
