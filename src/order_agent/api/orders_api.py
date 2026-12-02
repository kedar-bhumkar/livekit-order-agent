"""Order system.

This is an in-memory stand-in for your real order system. Replace the body of
`search_order` with an HTTP call or database query; keep the signature so the
agent and the tests don't change. The values passed in are already confirmed by
the caller and in canonical form: "AB12CD34" and "94107".
"""

from order_agent.models.order import Order

# Sample data for local testing. Order numbers are 8 uppercase alphanumerics.
_ORDERS = {
    o.order_number: o
    for o in [
        Order(
            order_number="AB12CD34",
            zip_code="94107",
            status="shipped",
            item="wireless headphones",
            eta="November 28",
        ),
        Order(
            order_number="XK9M2P7Q",
            zip_code="10001",
            status="processing",
            item="standing desk",
            eta="December 3",
        ),
        Order(
            order_number="7TR4ZB1N",
            zip_code="60614",
            status="delivered",
            item="coffee grinder",
            eta="November 20",
        ),
    ]
}


async def search_order(order_number: str, zip_code: str) -> Order | None:
    """Looks an order up by order number and zip code. Returns it only if both
    match, so nobody learns about an order from its number alone; otherwise
    None. Reads in-memory sample data for now: replace the body with a call to
    the real order system and keep the signature.

    Args:
        order_number: the confirmed order number in canonical form: 8
            uppercase letters and digits, e.g. "AB12CD34".
        zip_code: the confirmed zip code on the order: 5 digits, e.g.
            "94107".
    """
    order = _ORDERS.get(order_number)
    if order and order.zip_code == zip_code:
        return order
    return None
