"""
alerting.py
-----------
Sends risk alert notifications when a supplier's score exceeds threshold.

Supported channels:
  - Slack (via Incoming Webhook — free)
  - Telegram Bot (free)
  - Email (via SMTP/Gmail)

Setup instructions are in README.md under "Alerting Configuration".
"""

import smtplib
import requests
import logging
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime

logger = logging.getLogger(__name__)


def format_alert_message(alerts: list[dict], format_type: str = "text") -> str:
    """Format alert data into a readable message string."""
    timestamp = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"🚨 SUPPLIER RISK ALERT — {timestamp}", ""]

    for alert in alerts:
        level_emoji = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡"}.get(alert["level"], "⚪")
        lines.append(
            f"{level_emoji} [{alert['level']}] {alert['name']} — Score: {alert['score']}/100"
        )
        for news in alert.get("top_news", [])[:2]:
            lines.append(f"   └─ {news.get('title', 'N/A')} ({news.get('risk_category', '')})")
        lines.append("")

    lines.append("→ View full dashboard for details.")
    separator = "\n" if format_type == "text" else "<br>"
    return separator.join(lines)


def send_slack_alert(
    webhook_url: str,
    alerts: list[dict],
    threshold: int = 70
) -> bool:
    """
    Send alert to Slack via Incoming Webhook.
    Get a free webhook at: https://api.slack.com/messaging/webhooks

    Args:
        webhook_url: Your Slack Incoming Webhook URL
        alerts: List of alert dicts from RiskScoringEngine.get_alerts()
        threshold: Score threshold that triggered this alert

    Returns:
        True if sent successfully, False otherwise.
    """
    if not alerts:
        logger.info("No alerts to send to Slack.")
        return True

    message = format_alert_message(alerts)
    payload = {
        "text": f"*Supplier Risk Assessment System*\n{message}",
        "username": "RiskBot",
        "icon_emoji": ":warning:"
    }

    try:
        resp = requests.post(webhook_url, json=payload, timeout=10)
        if resp.status_code == 200:
            logger.info(f"✅ Slack alert sent for {len(alerts)} suppliers.")
            return True
        else:
            logger.error(f"Slack webhook returned {resp.status_code}: {resp.text}")
            return False
    except Exception as e:
        logger.error(f"Slack alert failed: {e}")
        return False


def send_telegram_alert(
    bot_token: str,
    chat_id: str,
    alerts: list[dict]
) -> bool:
    """
    Send alert via Telegram Bot API (completely free).

    Setup:
      1. Create a bot via @BotFather on Telegram → get bot_token
      2. Get your chat_id by messaging your bot and calling:
         https://api.telegram.org/bot<TOKEN>/getUpdates

    Args:
        bot_token: Token from @BotFather
        chat_id: Your Telegram chat/group ID
        alerts: List of alert dicts
    """
    if not alerts:
        return True

    message = format_alert_message(alerts)
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": message,
        "parse_mode": "Markdown"
    }

    try:
        resp = requests.post(url, json=payload, timeout=10)
        data = resp.json()
        if data.get("ok"):
            logger.info(f"✅ Telegram alert sent for {len(alerts)} suppliers.")
            return True
        else:
            logger.error(f"Telegram error: {data.get('description')}")
            return False
    except Exception as e:
        logger.error(f"Telegram alert failed: {e}")
        return False


def send_email_alert(
    smtp_host: str,
    smtp_port: int,
    sender_email: str,
    sender_password: str,
    recipient_email: str,
    alerts: list[dict]
) -> bool:
    """
    Send email alert using SMTP (works with Gmail, Outlook, etc.).

    For Gmail: enable 2FA and create an App Password at:
    https://myaccount.google.com/apppasswords

    Args:
        smtp_host: e.g. "smtp.gmail.com"
        smtp_port: e.g. 587 (TLS)
        sender_email: Your Gmail address
        sender_password: App Password (not your Gmail password)
        recipient_email: Where to send the alert
        alerts: List of alert dicts
    """
    if not alerts:
        return True

    subject = f"🚨 Supplier Risk Alert — {len(alerts)} suppliers at HIGH/CRITICAL risk"
    html_body = format_alert_message(alerts, format_type="html")

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender_email
    msg["To"] = recipient_email
    msg.attach(MIMEText(html_body, "html"))

    try:
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.ehlo()
            server.starttls()
            server.login(sender_email, sender_password)
            server.sendmail(sender_email, recipient_email, msg.as_string())
        logger.info(f"✅ Email alert sent to {recipient_email}.")
        return True
    except Exception as e:
        logger.error(f"Email alert failed: {e}")
        return False


def dispatch_alerts(
    alerts: list[dict],
    config: dict
) -> dict[str, bool]:
    """
    Dispatch alerts to all configured channels.

    config example:
    {
        "slack": {"webhook_url": "https://hooks.slack.com/..."},
        "telegram": {"bot_token": "123:ABC...", "chat_id": "-100123456"},
        "email": {
            "smtp_host": "smtp.gmail.com", "smtp_port": 587,
            "sender_email": "you@gmail.com", "sender_password": "app-password",
            "recipient_email": "manager@company.com"
        }
    }
    """
    results = {}

    if "slack" in config and config["slack"].get("webhook_url"):
        results["slack"] = send_slack_alert(config["slack"]["webhook_url"], alerts)

    if "telegram" in config and config["telegram"].get("bot_token"):
        results["telegram"] = send_telegram_alert(
            config["telegram"]["bot_token"],
            config["telegram"]["chat_id"],
            alerts
        )

    if "email" in config and config["email"].get("sender_email"):
        results["email"] = send_email_alert(**config["email"], alerts=alerts)

    if not results:
        logger.warning("No alerting channels configured. See README for setup instructions.")

    return results
