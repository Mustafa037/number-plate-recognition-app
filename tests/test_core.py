import json

import pytest

from anpr.metrics import cer, edit_distance, exact_match, normalize, percentile
from anpr.ordering import CharBox, order_text, split_rows
from eval.vlm import GeminiReader, parse


def box(ch, x, y, w=10, h=20):
    return CharBox(ch, x, y, x + w, y + h)


# --- ordering ---------------------------------------------------------------
def test_single_row_reads_left_to_right_regardless_of_input_order():
    boxes = [box("C", 40, 5), box("3", 0, 4), box("A", 20, 6), box("4", 10, 5)]
    assert order_text(boxes) == "34AC"


def test_small_vertical_jitter_stays_one_row():
    boxes = [box("1", 0, 0), box("2", 12, 6), box("3", 24, -4)]
    assert len(split_rows(boxes)) == 1


def test_two_row_plate_reads_top_row_first():
    # Top row "34", bottom row "AB12"; bottom-row characters start further left.
    top = [box("3", 20, 0), box("4", 32, 1)]
    bottom = [box("A", 0, 30), box("B", 12, 31), box("1", 24, 30), box("2", 36, 29)]
    assert order_text(bottom + top) == "34AB12"


def test_x_only_sort_would_interleave_two_rows():
    top = [box("3", 20, 0), box("4", 32, 1)]
    bottom = [box("A", 0, 30), box("B", 12, 31), box("1", 24, 30), box("2", 36, 29)]
    naive = "".join(b.char for b in sorted(top + bottom, key=lambda b: b.x1))
    assert naive != "34AB12"


@pytest.mark.parametrize("boxes, text", [([], ""), ([box("7", 0, 0)], "7")])
def test_empty_and_single(boxes, text):
    assert order_text(boxes) == text


# --- metrics ----------------------------------------------------------------
def test_normalize_drops_separators():
    assert normalize(" 34 abc-123 ") == "34ABC123"
    assert normalize(None) == ""


def test_edit_distance():
    assert edit_distance("34ABC123", "34ABC123") == 0
    assert edit_distance("34ABC123", "34A8C123") == 1
    assert edit_distance("", "ABC") == 3


def test_cer_is_corpus_level():
    assert cer(["34ABC123", "06XY99"], ["34ABC123", "06XY98"]) == pytest.approx(1 / 14)


def test_exact_match_ignores_spacing():
    assert exact_match(["34 ABC 123", "06XY98"], ["34ABC123", "06XY99"]) == 0.5


def test_missing_prediction_counts_as_all_deletions():
    assert cer([""], ["34ABC123"]) == 1.0


def test_percentile_nearest_rank():
    assert percentile([5, 1, 3, 2, 4], 50) == 3
    assert percentile(list(range(1, 101)), 95) == 95


# --- VLM client -------------------------------------------------------------
def test_parse_reads_plate_and_counts_thinking_tokens():
    reply = {"candidates": [{"content": {"parts": [{"text": '{"plate": "34ABC123"}'}]}}],
             "usageMetadata": {"promptTokenCount": 300, "candidatesTokenCount": 10, "thoughtsTokenCount": 5}}
    a = parse(reply, 812.0)
    assert (a.plate, a.input_tokens, a.output_tokens, a.ms) == ("34ABC123", 300, 15, 812.0)


def test_parse_bad_json_gives_empty_plate():
    assert parse({"candidates": [{"content": {"parts": [{"text": "no json"}]}}]}, 1).plate == ""


def test_offline_uses_cache_and_never_calls_api(tmp_path):
    vlm = GeminiReader(cache_dir=tmp_path, offline=True)
    img = b"fake-jpeg-bytes"
    (tmp_path / f"{vlm.key(img)}.json").write_text(
        json.dumps({"plate": "06XY99", "ms": 900, "input_tokens": 280, "output_tokens": 12}))
    a = vlm.read(img)
    assert a.plate == "06XY99" and a.cached
    with pytest.raises(KeyError):
        vlm.read(b"other-image")


def test_cache_key_depends_on_model(tmp_path):
    a = GeminiReader(cache_dir=tmp_path, offline=True)
    b = GeminiReader(model="gemini-3.5-flash-lite", cache_dir=tmp_path, offline=True)
    assert a.key(b"x") != b.key(b"x")
