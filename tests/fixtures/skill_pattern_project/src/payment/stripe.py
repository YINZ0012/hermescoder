"""Stripe payment integration stub."""

from dataclasses import dataclass


@dataclass
class PaymentIntent:
    id: str
    amount_cents: int
    currency: str


class StripeClient:
    def __init__(self, api_key: str):
        self.api_key = api_key

    def create_intent(self, amount_cents: int, currency: str = "usd") -> PaymentIntent:
        return PaymentIntent(id="pi_demo", amount_cents=amount_cents, currency=currency)

    def capture(self, intent_id: str) -> bool:
        return bool(intent_id)
