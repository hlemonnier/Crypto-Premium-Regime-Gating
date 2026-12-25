"""Cover malformed timestamps, invalid payloads, and fail-closed data outages.

The daily API can return an empty list or a list of invalid observations.
Neither is a tradable quote. Preserve errors for bad envelopes and configuration.
"""
from unittest.mock import MagicMock, Mock, patch

import pandas as pd
import pytest

from src.onchain import (
    OnchainConfig,
    build_onchain_validation_frame,
    fetch_defillama_stablecoin_prices,
)
from src.pipeline import load_config


def response(payload):
    reply = Mock()
    reply.json.return_value = payload
    return patch("src.onchain.requests.get", return_value=reply)


@pytest.mark.parametrize("timestamps", [[], ["bad", [], float("inf"), -1]])
def test_no_valid_prices_have_a_stable_empty_schema(timestamps):
    with response([{"date": stamp, "prices": {}} for stamp in timestamps]):
        prices = fetch_defillama_stablecoin_prices(OnchainConfig())
    assert prices.empty
    assert list(prices) == ["timestamp_utc", "onchain_usdc_price", "onchain_usdt_price"]


def test_bad_envelope_is_rejected():
    with response({"error": "temporarily unavailable"}), pytest.raises(ValueError, match="payload"):
        fetch_defillama_stablecoin_prices(OnchainConfig())


@pytest.mark.parametrize("closed", [True, False])
def test_unexpected_provider_error_respects_configured_guard(closed):
    index = pd.date_range("2023-02-01", periods=2, tz="UTC")
    cfg = OnchainConfig(enabled=True, fail_closed_on_error=closed)
    with (
        patch("src.onchain.load_onchain_daily", side_effect=RuntimeError("test outage")),
        pytest.warns(UserWarning, match="DefiLlama fetch failed"),
    ):
        result = build_onchain_validation_frame(
            index=index, stablecoin_proxy=pd.Series(1.0, index=index), cfg=cfg
        )
    assert (result["onchain_guardrail_fail_closed"] == closed).all()
    assert not result["onchain_data_available"].any()


@pytest.mark.parametrize("closed", [True, False])
@pytest.mark.parametrize("payload", [[], [{"date": "bad", "prices": {}}]])
def test_provider_without_usable_prices_warns_that_validation_is_off(tmp_path, payload, closed):
    """An empty download must stay visible, whichever way the guard is configured."""
    index = pd.date_range("2023-02-01", periods=2, tz="UTC")
    cfg = OnchainConfig(enabled=True, fail_closed_on_error=closed, cache_path=str(tmp_path / "daily.csv"))
    with response(payload), pytest.warns(UserWarning, match="no usable"):
        result = build_onchain_validation_frame(
            index=index, stablecoin_proxy=pd.Series(1.0, index=index), cfg=cfg
        )
    assert (result["onchain_guardrail_fail_closed"] == closed).all()
    assert not result["onchain_data_available"].any()


def test_malformed_yaml_config_is_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("- item")
    with pytest.raises(ValueError, match="mapping"):
        load_config(path)


def test_failed_download_leaves_no_partial_file(tmp_path):
    """Retry a transient outage, then report a final error without an empty cache hit."""
    from src.binance_data import download_file_cached

    def cut_off(chunk_size):
        yield b"half of the file"
        raise TimeoutError("temporary")

    reply = MagicMock()
    reply.__enter__.return_value.iter_content = cut_off
    destination = tmp_path / "observations.zip"
    with (
        patch("src.binance_data.requests.get", side_effect=[TimeoutError("temporary"), reply]) as request,
        patch("src.binance_data.time.sleep"),
        pytest.raises(RuntimeError, match="after 2 attempts"),
    ):
        download_file_cached("https://example.invalid/", destination, max_retries=2)
    assert request.call_count == 2
    assert not list(tmp_path.iterdir())


def test_retry_provider_ret_code_before_using_a_successful_page():
    """A provider error is not an empty, successfully downloaded day."""
    from src.bybit_data import _fetch_kline_chunk

    session = Mock()
    first, second = Mock(), Mock()
    first.status_code = second.status_code = 200
    first.json.return_value = {"retCode": 1}
    second.json.return_value = {"retCode": 0, "result": {"list": [["row"]]}}
    session.get.side_effect = [first, second]
    with patch("src.bybit_data.time.sleep"):
        result = _fetch_kline_chunk(
            session, category="spot", symbol="BTCUSDT", interval="5", start_ms=1, end_ms=2, max_retries=2
        )
    assert result == [["row"]]
    assert session.get.call_count == 2
