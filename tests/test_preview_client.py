"""Run the dependency-free deterministic browser preview regression tests."""
from pathlib import Path
import shutil
import subprocess
import pytest


def test_browser_preview_recovery():
    node = shutil.which('node')
    if node is None:
        pytest.skip('Node.js is required for browser preview regression tests')
    result = subprocess.run([node, '--test', str(Path(__file__).with_name('preview_client.test.cjs'))],
                            text=True, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
