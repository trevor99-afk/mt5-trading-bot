import json
from pathlib import Path
import subprocess
import urllib.error

from bot import alerts


WEBHOOK_URL = "https://discord.com/api/webhooks/123456/secret-token"


class Response:
    status = 204

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def configure_isolated_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(alerts, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)


def test_not_configured_returns_false(monkeypatch, tmp_path):
    configure_isolated_paths(monkeypatch, tmp_path)

    assert alerts.discord_alert("test") is False


def test_uses_environment_webhook(monkeypatch, tmp_path):
    configure_isolated_paths(monkeypatch, tmp_path)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", WEBHOOK_URL)
    calls = []

    def fake_urlopen(request, timeout):
        calls.append((request, timeout))
        return Response()

    monkeypatch.setattr(alerts.urllib.request, "urlopen", fake_urlopen)

    assert alerts.discord_alert("hello") is True
    assert calls[0][0].full_url == WEBHOOK_URL
    assert calls[0][1] == 10


def test_uses_webhook_file(monkeypatch, tmp_path):
    configure_isolated_paths(monkeypatch, tmp_path)
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "discord_webhook.txt").write_text(WEBHOOK_URL + "\nignored", encoding="utf-8")
    calls = []
    monkeypatch.setattr(
        alerts.urllib.request,
        "urlopen",
        lambda request, timeout: calls.append(request) or Response(),
    )

    assert alerts.discord_alert("hello") is True
    assert calls[0].full_url == WEBHOOK_URL


def test_rejects_non_discord_url(monkeypatch, tmp_path):
    configure_isolated_paths(monkeypatch, tmp_path)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "https://evil.example/api/webhooks/123/token")
    monkeypatch.setattr(
        alerts.urllib.request,
        "urlopen",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected request")),
    )

    assert alerts.discord_alert("hello") is False


def test_http_error_returns_false(monkeypatch, tmp_path):
    configure_isolated_paths(monkeypatch, tmp_path)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", WEBHOOK_URL)
    monkeypatch.setattr(
        alerts.urllib.request,
        "urlopen",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            urllib.error.HTTPError(WEBHOOK_URL, 429, "rate limited", {}, None)
        ),
    )

    assert alerts.discord_alert("hello") is False


def test_message_is_truncated_to_discord_limit(monkeypatch, tmp_path):
    configure_isolated_paths(monkeypatch, tmp_path)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", WEBHOOK_URL)
    captured = {}

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr(alerts.urllib.request, "urlopen", fake_urlopen)
    message = "x" * 2000

    assert alerts.discord_alert(message) is True
    request = captured["request"]
    assert len(json.loads(request.data)["content"]) == 1900
    assert request.get_header("User-agent") == "trading-bot-alerts/1.0"
    assert captured["timeout"] == 10


def test_webhook_url_is_not_printed(monkeypatch, tmp_path, capfd):
    configure_isolated_paths(monkeypatch, tmp_path)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", WEBHOOK_URL)
    monkeypatch.setattr(alerts.urllib.request, "urlopen", lambda *args, **kwargs: Response())

    alerts.discord_alert("hello")

    captured = capfd.readouterr()
    assert WEBHOOK_URL not in captured.out
    assert WEBHOOK_URL not in captured.err


def test_uses_legacy_sender_when_unconfigured(monkeypatch, tmp_path):
    configure_isolated_paths(monkeypatch, tmp_path)
    sender = tmp_path / ".local" / "bin" / "discord-send"
    sender.parent.mkdir(parents=True)
    sender.touch()
    calls = []
    monkeypatch.setattr(
        alerts.subprocess,
        "run",
        lambda *args, **kwargs: calls.append((args, kwargs))
        or subprocess.CompletedProcess(args[0], 0),
    )

    assert alerts.discord_alert("hello") is True
    assert calls[0][0] == ([str(sender), "hello"],)
    assert calls[0][1]["timeout"] == 30


def test_mentions_are_disabled(monkeypatch, tmp_path):
    configure_isolated_paths(monkeypatch, tmp_path)
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", WEBHOOK_URL)
    captured = {}
    monkeypatch.setattr(alerts.urllib.request, "urlopen",
                        lambda request, timeout: captured.setdefault("r", request) and Response())
    assert alerts.discord_alert("@everyone kill switch") is True
    assert json.loads(captured["r"].data)["allowed_mentions"] == {"parse": []}


def test_bad_webhook_warns_once_without_the_url(monkeypatch, tmp_path, capfd):
    configure_isolated_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(alerts, "_warned", False)
    bad = "https://evil.example/api/webhooks/123/token"
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", bad)
    assert alerts.discord_alert("a") is False and alerts.discord_alert("b") is False
    err = capfd.readouterr().err
    assert err.count("Discord alerts are disabled") == 1 and bad not in err
