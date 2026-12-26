from benchmarks.compare import compare
import pytest


def test_comparison():
    row = dict(
        agent="a",
        model="v",
        revision="r",
        task="1",
        repeat="1",
        passed="0",
        arm="baseline",
        input_tokens="12",
        cached_input_tokens="4",
        output_tokens="6",
    )
    other = dict(row, arm="engine", passed="1", input_tokens="")
    result = compare([row, other])[0]
    assert result["baseline"] == dict(pass_rate=0, mean_tokens=18)
    assert result["engine"] == dict(pass_rate=1, mean_tokens=None)
    with pytest.raises(ValueError):
        compare([row])
