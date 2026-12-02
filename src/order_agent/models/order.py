"""An order as the order system returns it."""

from pydantic import BaseModel, ConfigDict


class Order(BaseModel):
    """One order. Frozen: a looked-up order is never changed by the agent."""

    model_config = ConfigDict(frozen=True)

    # 8 uppercase letters and digits, e.g. "AB12CD34".
    order_number: str
    # The 5-digit delivery zip code; must match for the order to be returned.
    zip_code: str
    # Where the order is: "processing", "shipped" or "delivered".
    status: str
    # What was ordered, as told to the caller, e.g. "wireless headphones".
    item: str
    # Expected delivery date, or the date it was delivered, e.g. "November 28".
    eta: str
