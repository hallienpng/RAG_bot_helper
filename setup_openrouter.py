"""Локальная настройка OpenRouter без передачи ключа в аргументах команды."""

import getpass
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent



def configure(root: Path, key: str) -> None:
    if not re.fullmatch(r"sk-or-[A-Za-z0-9_-]+", key):
        raise ValueError("Проверьте формат ключа OpenRouter.")
    target = root / ".env"
    if target.is_symlink():
        raise ValueError("Файл .env не должен быть символической ссылкой.")
    source = target if target.exists() else root / ".env.example"
    values = {
        "LLM_BACKEND": "openai",
        "LLM_BASE_URL": "https://openrouter.ai/api/v1",
        "LLM_MODEL": "openrouter/free",
        "LLM_API_KEY": key,
    }
    lines = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if line.partition("=")[0].strip().removeprefix("export ") not in values:
            lines.append(line)
    lines.extend(f"{name}={value}" for name, value in values.items())

    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=root,
            prefix=".env.",
            delete=False,
            mode="w",
            encoding="utf-8",
        ) as stream:
            tmp = Path(stream.name)
            stream.write("\n".join(lines) + "\n")
            stream.flush()

        # Временный файл уже закрыт — теперь Windows разрешит замену.
        os.replace(tmp, target)
        tmp = None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)



if __name__ == "__main__":
    if not sys.stdin.isatty():
        sys.exit("Запустите команду в интерактивном терминале.")
    try:
        configure(ROOT, getpass.getpass("Вставьте новый ключ OpenRouter (ввод скрыт) и нажмите Enter: ").strip())
    except ValueError as error:
        sys.exit(str(error))
    print("Настройки сохранены в .env. Продолжите запуск по инструкции в README.md.")
