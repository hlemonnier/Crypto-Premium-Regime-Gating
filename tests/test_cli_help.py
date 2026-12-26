"""Public data commands must be discoverable without fetching any archives."""

import subprocess
import sys


def test_binance_help_describes_the_optional_depth_feed() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "src.binance_data", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--include-bookdepth" in result.stdout
    assert "±1% bookDepth" in " ".join(result.stdout.split())
