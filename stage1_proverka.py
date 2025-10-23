import json

total = 0
missing = 0
with open("vedomosti_news_corpus_cleaned_normalized.jsonl", "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue
        rec = json.loads(line)
        if "word_count_normalized" in rec:
            total += int(rec["word_count_normalized"])
        else:
            missing += 1
print(f"Total words (normalized): {total}")
print(f"Records without word_count_normalized: {missing}")
