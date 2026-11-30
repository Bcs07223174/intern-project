"""Resume-safe, CPU-parallel, title-aware extractive summaries for article CSVs.

Designed for the HP i5-1235U (12 logical processors): the default 11 workers
aim for roughly 90-92% CPU availability while leaving capacity for Windows.
No GPU, PyTorch, or downloaded language model is required.

Example:
    py cpu_parallel_5_sentence_summarizer.py ^
      --source D:\Ai_agent\cleaned_news_dataset_64550.csv ^
      --destination D:\Ai_agent\news_cpu_5_sentence_summaries.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path


csv.field_size_limit(2_147_483_647)
DEFAULT_WORKERS = 11  # 11 / 12 logical processors = about 92% capacity.
SUMMARY_COLUMNS = ["summary", "summary_method", "summary_quality_status"]
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "were", "will", "with",
}


def clean_text(value: object) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def split_sentences(text: str) -> list[str]:
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", clean_text(text)) if sentence.strip()]


def first_sentences(text: str, sentence_limit: int = 5) -> str:
    """Hard-cap every fallback or generated summary to the requested sentence count."""
    return " ".join(split_sentences(text)[:sentence_limit]).strip()


def words(text: str) -> list[str]:
    return [word for word in re.findall(r"[a-zA-Z]{3,}", text.casefold()) if word not in STOP_WORDS]


def summarize(title: str, content: str, sentence_limit: int = 5) -> tuple[str, str]:
    """Select the most title-relevant, informative source sentences in original order."""
    title = clean_text(title)
    sentences = split_sentences(content)
    if len(sentences) < 2 or len(words(content)) < 25:
        return first_sentences(content, sentence_limit), "source_text_too_short"

    title_terms = set(words(title))
    frequencies = Counter(words(content))
    highest_frequency = max(frequencies.values(), default=1)
    scored: list[tuple[float, int]] = []

    for index, sentence in enumerate(sentences):
        sentence_words = words(sentence)
        if len(sentence_words) < 5:
            continue
        frequency_score = sum(frequencies[word] / highest_frequency for word in sentence_words) / len(sentence_words)
        title_score = len(title_terms.intersection(sentence_words)) * 2.5
        lead_bonus = 0.8 if index < 3 else 0.0
        length_bonus = 0.4 if 10 <= len(sentence_words) <= 45 else 0.0
        scored.append((frequency_score + title_score + lead_bonus + length_bonus, index))

    if not scored:
        return " ".join(sentences[:sentence_limit]), "limited_source_sentences"

    selected_indices = sorted(index for _, index in sorted(scored, reverse=True)[:sentence_limit])
    return " ".join(sentences[index] for index in selected_indices), "passed"


def summarize_row(row: dict[str, str]) -> dict[str, str]:
    summary, status = summarize(row.get("title", ""), row.get("content", ""))
    row["summary"] = summary
    row["summary_method"] = "cpu_parallel_title_aware_extractive_max_5_sentences"
    row["summary_quality_status"] = status
    return row


def completed_rows(path: Path) -> int:
    if not path.exists() or path.stat().st_size == 0:
        return 0
    with path.open(encoding="utf-8", newline="") as output_file:
        return max(0, sum(1 for _ in output_file) - 1)


def rows_after(reader: csv.DictReader, completed: int):
    for index, row in enumerate(reader):
        if index >= completed:
            yield index, row


def main() -> None:
    parser = argparse.ArgumentParser(description="Create title-aware five-sentence summaries using CPU workers.")
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--limit", type=int, default=None, help="Use a small value such as 10 for testing.")
    args = parser.parse_args()

    if args.workers < 1 or args.checkpoint_every < 1:
        raise ValueError("--workers and --checkpoint-every must be at least 1")
    if not args.source.exists():
        raise FileNotFoundError(f"Source CSV not found: {args.source}")

    args.destination.parent.mkdir(parents=True, exist_ok=True)
    completed = completed_rows(args.destination)
    print(f"Using {args.workers} CPU workers; resuming after {completed:,} rows.", flush=True)

    with args.source.open(encoding="utf-8-sig", newline="") as source_file:
        reader = csv.DictReader(source_file)
        if not reader.fieldnames or not {"title", "content"}.issubset(reader.fieldnames):
            raise ValueError("Source CSV must contain title and content columns.")

        fieldnames = list(reader.fieldnames) + [column for column in SUMMARY_COLUMNS if column not in reader.fieldnames]
        mode = "a" if completed else "w"
        with args.destination.open(mode, encoding="utf-8", newline="") as destination_file:
            writer = csv.DictWriter(destination_file, fieldnames=fieldnames)
            if not completed:
                writer.writeheader()

            row_iterator = rows_after(reader, completed)
            pending: dict[object, int] = {}
            ready: dict[int, dict[str, str]] = {}
            next_index = completed
            processed = 0
            exhausted = False
            max_pending = args.workers * 3  # bounded memory; prevents queuing the complete CSV.

            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                while not exhausted or pending:
                    while not exhausted and len(pending) < max_pending:
                        if args.limit is not None and processed + len(pending) >= args.limit:
                            exhausted = True
                            break
                        try:
                            index, row = next(row_iterator)
                        except StopIteration:
                            exhausted = True
                            break
                        pending[executor.submit(summarize_row, row)] = index

                    if not pending:
                        continue

                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        index = pending.pop(future)
                        ready[index] = future.result()

                    # Always write source order, so resume-by-row-count stays correct.
                    while next_index in ready:
                        writer.writerow(ready.pop(next_index))
                        next_index += 1
                        processed += 1
                        if processed % args.checkpoint_every == 0:
                            destination_file.flush()
                            os.fsync(destination_file.fileno())
                            print(f"Checkpoint saved: {completed + processed:,} rows", flush=True)

            destination_file.flush()
            os.fsync(destination_file.fileno())

    print(f"Done. Rows written this run: {processed:,}; total: {completed + processed:,}", flush=True)


if __name__ == "__main__":
    main()

