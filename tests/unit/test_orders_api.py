"""Offline test for the order system stand-in."""

from order_agent.api.orders_api import search_order


async def test_search_order_requires_matching_zip() -> None:
    assert (await search_order("AB12CD34", "94107")).status == "shipped"
    assert await search_order("AB12CD34", "10001") is None
    assert await search_order("ZZZZZZZZ", "94107") is None
