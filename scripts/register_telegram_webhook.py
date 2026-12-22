"""Подключение публичного HTTPS-адреса ФинГида к Telegram."""

import argparse
import getpass
import json
import re
import subprocess
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def read_secret(label: str, from_clipboard: bool) -> str:
    if not from_clipboard:
        return getpass.getpass(f"{label}: ").strip()
    input(f"Скопируй «{label}» в буфер обмена, затем нажми Enter без вставки: ")
    try:
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", "Get-Clipboard -Raw"],
            capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit("Не удалось прочитать буфер обмена через Windows PowerShell.") from None
    return result.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", help="Корневой HTTPS-адрес, например https://finguide.vercel.app")
    parser.add_argument("--clipboard", action="store_true", help="Прочитать значения из буфера Windows по очереди")
    args = parser.parse_args()
    site = urlsplit(args.site)
    if site.scheme != "https" or not site.hostname or site.username or site.password or (
        site.path not in ("", "/") or site.query or site.fragment
    ):
        parser.error("Укажи корневой HTTPS-адрес проекта.")

    token = read_secret("Токен Telegram-бота от BotFather", args.clipboard)
    if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", token):
        parser.error("Нужен токен от BotFather в формате «цифры:строка». Проверь, что скопирован весь токен.")
    secret = read_secret("Значение TELEGRAM_WEBHOOK_SECRET из Vercel", args.clipboard)
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", secret):
        parser.error("Секрет должен содержать от 1 до 256 латинских букв, цифр, '-' или '_'.")

    webhook_url = f"https://{site.netloc}/telegram/webhook"
    payload = {"url": webhook_url, "secret_token": secret,
               "allowed_updates": ["message"], "max_connections": 1}
    request = Request(f"https://api.telegram.org/bot{token}/setWebhook",
                      data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=20) as response:
            confirmation = json.load(response)
    except HTTPError as error:
        raise SystemExit(f"Telegram отклонил регистрацию (HTTP {error.code}).") from None
    except (URLError, TimeoutError, ValueError):
        raise SystemExit("Не удалось получить подтверждение от Telegram.") from None
    if not confirmation.get("ok"):
        raise SystemExit("Telegram не подтвердил регистрацию.")
    print(f"Webhook зарегистрирован: {webhook_url}")


if __name__ == "__main__":
    main()
