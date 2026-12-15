import argparse
import sys
from pathlib import Path


from collections import Counter

from rag_bot.loader import load_chunks


def load_and_chunk(folder_path, chunk_size=1000, chunk_overlap=200):
    if not isinstance(chunk_size, int) or not isinstance(chunk_overlap, int):
        raise TypeError("chunk_size и chunk_overlap должны быть целыми числами")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Требуется 0 <= chunk_overlap < chunk_size")
    counts = Counter()
    result = []
    for chunk in load_chunks(Path(folder_path), chunk_size, chunk_overlap):
        result.append(dict(text=chunk.text, source=chunk.source, chunk_index=counts[chunk.source]))
        counts[chunk.source] += 1
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Загрузка текстовых документов и разбиение на фрагменты"
    )
    parser.add_argument("folder_path", help="Путь к папке с документами")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--chunk-overlap", type=int, default=200)
    args = parser.parse_args(argv)

    try:
        chunks = load_and_chunk(
            args.folder_path, args.chunk_size, args.chunk_overlap
        )
    except (FileNotFoundError, NotADirectoryError, ValueError, TypeError) as error:
        print(f"Ошибка: {error}", file=sys.stderr)
        return 1

    documents = sorted({chunk["source"] for chunk in chunks})
    print(f"Документов: {len(documents)}")
    print(f"Фрагментов: {len(chunks)}")

    if chunks:
        example = chunks[0]
        print("Пример фрагмента:")
        print(f"  source: {example['source']}")
        print(f"  chunk_index: {example['chunk_index']}")
        example_text = example["text"][:200]
        safe_text = example_text.encode(
            sys.stdout.encoding or "utf-8", errors="replace"
        ).decode(sys.stdout.encoding or "utf-8")
        print(f"  text: {safe_text}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
