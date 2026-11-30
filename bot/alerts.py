"""Alert delivery helpers."""

import http.client
import json
import os
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request


PROJECT_ROOT = Path(__file__).resolve().parents[1]
_USER_AGENT = "trading-bot-alerts/1.0"
_warned = False


def _webhook_url():
    env_url = os.environ.get("DISCORD_WEBHOOK_URL")
    if env_url:
        env_url = env_url.strip()
        if env_url:
            return env_url

    try:
        file_url = (PROJECT_ROOT / "secrets" / "discord_webhook.txt").read_text(
            encoding="utf-8"
        ).splitlines()[0].strip()
    except (OSError, UnicodeError, IndexError):
        return None
    return file_url or None


def _is_discord_webhook(url):
    try:
        parsed = urllib.parse.urlsplit(url)
        return (
            parsed.scheme == "https"
            and parsed.hostname in {"discord.com", "discordapp.com"}
            and parsed.port is None
            and parsed.username is None
            and parsed.password is None
            and parsed.path.startswith("/api/webhooks/")
            and len(parsed.path.split("/")) >= 5
            and bool(parsed.path.split("/")[3])
            and bool(parsed.path.split("/")[4])
        )
    except ValueError:
        return False


def discord_alert(msg: str) -> bool:
    """Send an alert to Discord, or use the legacy local sender when unconfigured."""
    url = _webhook_url()
    if url is None:
        sender = Path.home() / ".local" / "bin" / "discord-send"
        if not sender.exists():
            return False
        try:
            result = subprocess.run(
                [str(sender), msg],
                timeout=30,
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return result.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    if not _is_discord_webhook(url):
        global _warned
        if not _warned:      # say so once (never print the URL itself): silent alerts were the bug
            print("alerts: configured webhook is not a https://discord.com/api/webhooks/... URL; "
                  "Discord alerts are disabled", file=sys.stderr)
            _warned = True
        return False

    request = urllib.request.Request(
        url,
        # allowed_mentions: alert text (incl. broker strings) can never ping @everyone
        data=json.dumps({"content": msg[:1900], "allowed_mentions": {"parse": []}}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": _USER_AGENT,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            status = getattr(response, "status", 200)
            return 200 <= status < 300
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError):
        return False


if __name__ == "__main__":      # python -m bot.alerts "test message"
    ok = discord_alert(" ".join(sys.argv[1:]) or "[trading-bot] test alert")
    print("alert sent" if ok else "alert NOT sent (no webhook configured, or Discord refused it)")
    sys.exit(0 if ok else 1)
