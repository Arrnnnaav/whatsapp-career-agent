"""Outbound delivery + Twilio webhook signature validation."""

from __future__ import annotations

import base64
import hashlib
import hmac

import httpx

from wca import config
from wca.bus import Bus


def twilio_signature(auth_token: str, url: str, params: dict[str, str]) -> str:
    """Twilio's scheme: base64(HMAC-SHA1(token, url + sorted key+value pairs))."""
    payload = url + "".join(k + params[k] for k in sorted(params))
    digest = hmac.new(auth_token.encode(), payload.encode(), hashlib.sha1).digest()
    return base64.b64encode(digest).decode()


def valid_twilio_request(url: str, params: dict[str, str], signature: str) -> bool:
    if not config.TWILIO_AUTH_TOKEN:
        return True  # local/sim mode: no token configured
    expected = twilio_signature(config.TWILIO_AUTH_TOKEN, url, params)
    return hmac.compare_digest(expected, signature or "")


class Channel:
    """Sends via Twilio when configured, otherwise to a Redis outbox (simulator)."""

    def __init__(self, bus: Bus):
        self.bus = bus
        self._http = httpx.AsyncClient(timeout=15)

    async def send(self, user_id: str, text: str) -> None:
        if user_id.startswith("whatsapp:") and config.TWILIO_ACCOUNT_SID:
            url = (
                "https://api.twilio.com/2010-04-01/Accounts/"
                f"{config.TWILIO_ACCOUNT_SID}/Messages.json"
            )
            # WhatsApp caps a message at 1600 chars.
            for i in range(0, len(text), 1500):
                r = await self._http.post(
                    url,
                    data={
                        "From": config.TWILIO_FROM,
                        "To": user_id,
                        "Body": text[i : i + 1500],
                    },
                    auth=(config.TWILIO_ACCOUNT_SID, config.TWILIO_AUTH_TOKEN),
                )
                r.raise_for_status()
        else:
            await self.bus.outbox_push(user_id, text)

    async def aclose(self) -> None:
        await self._http.aclose()
