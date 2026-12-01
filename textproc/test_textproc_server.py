# Tests for textproc_server / textproc (generation 2)
#
# Run using the pytest command:
# pytest test_textproc_server.py
#
# Uses config_latest.json (Swedish, English and Basque).
# The config and the fixture are defined here: TEXTPROC_CONFIG must be set
# before textproc_server is imported, since the server reads it at import.

import os
import pytest

os.environ["TEXTPROC_CONFIG"] = "./config_latest.json"

from fastapi.testclient import TestClient
from textproc_server import app


@pytest.fixture(scope="module")
def client2():
    with TestClient(app) as c:
        yield c


def output(client, name, input):
    response = client.get("/process_utt", params={"name": name, "input": input})
    assert response.status_code == 200
    return response.json()


# --- tests from test_textproc_server_gen1.py ---------------------------------------

def test_read_main(client2):
    assert client2.get("/").status_code == 404


def test_read_docs(client2):
    assert client2.get("/docs").status_code == 200


def test_single_word(client2):
    response = client2.get("/process_text?name=sv_se_1&input=hej")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    item = data[0]
    assert item["input"] == "hej"
    assert item["derived_input_text"] == "hej"
    assert item["derived_output_text"] == "hej"
    tokens = item["tokens"]
    assert len(tokens) == 1
    assert tokens[0]["type"] == "text"
    assert tokens[0]["text"] == "hej"
    words = tokens[0]["words"]
    assert len(words) == 1
    assert words[0]["input"] == "hej"
    assert words[0]["word"] == "hej"


def test_single_word_post(client2):
    payload = {
        "name": "sv_se_1",
        "input_type": "tokens",
        "input": [
            {'text': 'jag heter', 'type': 'text'},
            {'text': 'Karl XII', 'type': 'alias', 'alias': 'Karl den tolfte'},
            {'text': 'och jag är en', 'type': 'text'},
            {'text': 'apa', 'type': 'phonemes', 'phonemes': '"" A: . p a'}
        ]
    }
    response = client2.post("process_utt", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 4
    tokens = data["tokens"]
    assert len(tokens) == 8
    assert tokens[0]["text"] == "jag"
    assert tokens[2]["text"] == "Karl XII"
    assert tokens[2]["type"] == "alias"
    assert tokens[2]["alias"] == "Karl den tolfte"
    assert tokens[7]["text"] == "apa"
    assert tokens[7]["type"] == "phonemes"
    assert tokens[7]["words"][0]["phonemes"] == "\"\" A: . p a"


def test_orphan_punct(client2):
    converted_ssml_input = [{'text': '"', 'type': 'text'}, {'text': 'All', 'type': 'phonemes', 'phonemes': '" o: l'}, {'text': 'Apologies" hamnade på plats sju över de ', 'type': 'text'}, {'text': '20', 'type': 'alias', 'alias': 'tjugo'}, {'text': 'mest spelade Nirvana-låtarna.', 'type': 'text'}]
    expect = [
        {'type': 'text', 'text': '"', 'words': [{'input': '"', 'word': '"'}]},
        {'text': 'All', 'type': 'phonemes', 'words': [{'word': 'All', 'phonemes': '" o: l'}]},
        {'type': 'text', 'text': 'Apologies"', 'words': [{'input': 'Apologies"', 'word': 'Apologies', 'postpunct': '"'}]},
        {'type': 'text', 'text': 'hamnade', 'words': [{'input': 'hamnade', 'word': 'hamnade'}]},
        {'type': 'text', 'text': 'på', 'words': [{'input': 'på', 'word': 'på'}]},
        {'type': 'text', 'text': 'plats', 'words': [{'input': 'plats', 'word': 'plats'}]},
        {'type': 'text', 'text': 'sju', 'words': [{'input': 'sju', 'word': 'sju'}]},
        {'type': 'text', 'text': 'över', 'words': [{'input': 'över', 'word': 'över'}]},
        {'type': 'text', 'text': 'de', 'words': [{'input': 'de', 'word': 'de'}]},
        {'text': '20', 'type': 'alias', 'alias': 'tjugo', 'words': [{'input': 'tjugo', 'word': 'tjugo'}]},
        {'type': 'text', 'text': 'mest', 'words': [{'input': 'mest', 'word': 'mest'}]},
        {'type': 'text', 'text': 'spelade', 'words': [{'input': 'spelade', 'word': 'spelade'}]},
        {'type': 'text', 'text': 'Nirvana-låtarna.', 'words': [{'input': 'Nirvana-låtarna.', 'word': 'Nirvana-låtarna', 'postpunct': '.'}]}
    ]
    payload = {"name": "sv_se_1", "input_type": "ssml", "input": converted_ssml_input}
    response = client2.post("process_utt", json=payload)
    assert response.status_code == 200
    assert response.json()["tokens"] == expect


def test_sv_ekr(client2):
    response = client2.get("/process_text?name=sv_se_1&input=cirka år 400 e.Kr. till 1500 e.Kr.")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["derived_output_text"] == "cirka år fyra-hundra efter Kristus till femton-hundra efter Kristus."  # gen2: final full stop is kept


# --- new in gen2 -------------------------------------------------------------

def test_multiple_rules_same_span(client2):
    # numerals rule (10.6 -> 10 punkt 6), then units abbrev rule (6GHz -> 6 gigahertz)
    data = output(client2, "sv_se_1", "Det var 10.6GHz")
    assert data["derived_output_text"] == "Det var tio punkt sex gigahertz"
    alias = [t for t in data["tokens"] if t["type"] == "alias"]
    assert len(alias) == 1
    assert alias[0]["text"] == "10.6GHz"
    assert alias[0]["alias"] == "10 punkt 6 gigahertz"


def test_acronym(client2):
    for inp in ["200 F.Kr", "200 f Kr", "200 f.Kr var", "200 f. kr. var"]:
        assert output(client2, "sv_se_1", inp)["derived_output_text"].startswith("två-hundra före Kristus")
    # a dot at the end of the utterance is kept as a full stop
    assert output(client2, "sv_se_1", "200 f.Kr.")["derived_output_text"] == "två-hundra före Kristus."


def test_abbrev(client2):
    for inp in ["10kHz", "10 kHz"]:
        assert output(client2, "sv_se_1", inp)["derived_output_text"] == "tio kilohertz"
    assert output(client2, "sv_se_1", "10 kHz.")["derived_output_text"] == "tio kilohertz."
    assert output(client2, "sv_se_1", "10 kHz. och mer")["derived_output_text"] == "tio kilohertz och mer"


def test_token_rule_with_final_punctuation(client2):
    assert output(client2, "sv_se_1", "Året var 1994.")["derived_output_text"] == "Året var nitton-hundra-nittio-fyra."
    assert output(client2, "sv_se_1", "Året var 1994")["derived_output_text"] == "Året var nitton-hundra-nittio-fyra"


def test_say_as_inline_kept_as_is(client2):
    data = output(client2, "sv_se_1", 'Siffran <say-as interpret-as="characters">1994 f.Kr.</say-as> och 1994 f.Kr.')
    assert data["derived_output_text"] == "Siffran 1994 f.Kr. och nitton-hundra-nittio-fyra före Kristus."
    say_as = [t for t in data["tokens"] if t["type"] == "say-as"]
    assert len(say_as) == 1
    assert say_as[0]["text"] == "1994 f.Kr."
    assert say_as[0]["interpret-as"] == "characters"


def test_say_as_item_kept_as_is(client2):
    payload = {
        "name": "sv_se_1",
        "input_type": "tokens",
        "input": [
            {'text': 'år 200', 'type': 'text'},
            {'text': 'f.Kr.', 'type': 'say-as', 'interpret-as': 'characters'},
            {'text': 'och 3:e', 'type': 'text'},
        ]
    }
    response = client2.post("process_utt", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["derived_output_text"] == "år två-hundra f.Kr. och tredje"
    assert data["tokens"][2]["type"] == "say-as"
    assert data["tokens"][2]["text"] == "f.Kr."


def test_say_as_not_split_into_sentences(client2):
    response = client2.get("/process_text", params={"name": "sv_se_1", "input": 'Han sa <say-as interpret-as="characters">a. B</say-as> igen. Sen gick han.'})
    assert response.status_code == 200
    data = response.json()
    assert [u["derived_output_text"] for u in data] == ["Han sa a. B igen.", "Sen gick han."]


def test_en(client2):
    assert output(client2, "en_1", "Charles II, for example, placed 2nd")["derived_output_text"] == "Charles the second, for example, placed second"


def test_eu(client2):
    assert output(client2, "eu_1", "Ramses II.a Egiptoko XIX. dinastiako hirugarren faraoia izan zen")["derived_output_text"] == "Ramses bigarrena Egiptoko hemeretzigarren dinastiako hirugarren faraoia izan zen"


# --- bug fixes ---------------------------------------------------------------

def test_abbrev_dot_before_say_as_is_not_full_stop(client2):
    # the dot after an abbreviation is only kept as a full stop at the end of the utterance,
    # not at the end of a text stretch followed by say-as/phonemes/alias
    data = output(client2, "sv_se_1", 'Han sa t.ex. <say-as interpret-as="characters">ABC</say-as> igen')
    assert data["derived_output_text"] == "Han sa till exempel ABC igen"
    payload = {"name": "sv_se_1", "input_type": "tokens", "input": [
        {"type": "text", "text": "Han kom 200 f.Kr."},
        {"type": "phonemes", "text": "apa", "phonemes": "A: p a"}]}
    response = client2.post("process_utt", json=payload)
    assert response.json()["derived_output_text"] == "Han kom två-hundra före Kristus apa"


def test_rule_output_with_missing_group_fails_on_load(tmp_path):
    import json
    import textproc
    rules = {"token_split_re": "[\\s]+", "punctuation_re": "[(),;.?!]+", "tests": [],
             "rules": [{"rule_type": "abbrev", "input": "{numeric} kHz", "output": "\\1 kilohertz", "tests": []}]}
    (tmp_path / "bad.json").write_text(json.dumps(rules))
    with pytest.raises(IOError, match="group"):
        textproc.load_textproc("bad", "sv", "bad.json", [str(tmp_path)])


def test_invalid_input_gives_400(client2):
    response = client2.get("/process_utt", params={"name": "sv_se_1", "input": "hej", "input_type": "ssml"})
    assert response.status_code == 400
    response = client2.post("process_utt", json={"name": "sv_se_1", "input_type": "text", "input": ["hej"]})
    assert response.status_code == 400
    response = client2.post("process_utt", json={"name": "sv_se_1", "input_type": "tokens", "input": [{"type": "phonemes", "text": "apa"}]})
    assert response.status_code == 400
    response = client2.post("process_utt", json={"name": "sv_se_1", "input_type": "tokens", "input": [{"type": "foo", "text": "apa"}]})
    assert response.status_code == 400


def test_self_closing_say_as_is_removed(client2):
    data = output(client2, "sv_se_1", 'Ring <say-as interpret-as="telephone"/> nu')
    assert data["derived_output_text"] == "Ring nu"
    assert [t["type"] for t in data["tokens"]] == ["text", "text"]


def test_token_rule_replaces_only_start_of_word():
    import re
    import textproc
    tp = textproc.load_config("config_latest.json")["sv_se_1"]
    rule = {"rule_type": "token", "input": "([0-9]+)-([a-z]+)", "output": "\\1 \\2", "tests": []}
    rule["input_compiled"] = re.compile(rule["input"])
    assert tp.apply_single_rule(rule, "12-ab-34-cd") == "12 ab-34-cd"


def test_derived_input_text_keeps_original_spacing(client2):
    assert output(client2, "sv_se_1", "By-SA 4.0")["derived_input_text"] == "By-SA 4.0"
    assert output(client2, "sv_se_1", "Det var karl XII, som dog")["derived_input_text"] == "Det var karl XII, som dog"
