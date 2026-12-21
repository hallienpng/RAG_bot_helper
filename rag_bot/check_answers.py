"""Прогон 12 эталонных вопросов через полный пайплайн. Оставлен для совместимости с инструкциями.

Подробные режимы и сравнение версий промпта: python -m rag_bot.evaluate_generation --help
"""

from rag_bot.evaluate_generation import main as evaluate


def main() -> int:
    return evaluate(["run", "--mode", "pipeline", "--label", "check"])


if __name__ == "__main__":
    raise SystemExit(main())
