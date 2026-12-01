# Server for tokenization and text processing

[![Textproc server](https://github.com/stts-se/wikispeech-tts-wrappers/actions/workflows/textproc-server.yml/badge.svg)](https://github.com/stts-se/wikispeech-tts-wrappers/actions/workflows/textproc-server.yml)

**1. Install [uv](https://docs.astral.sh/uv/getting-started/installation) (optional)**


**2. Set up `venv` and install requirements**

```
uv venv 
source .venv/bin/activate
uv pip install -r requirements.txt
```


**3. Check config**

Verify paths and other config settings in `config_sample.env` / `config_sample.json`


**4. Start server** 

`uvicorn textproc_server:app --env-file config_sample.env --port 8011 [--reload]`



**5. Try it out** 

http://localhost:8011/docs


**6. API access** 

http://localhost:8011/process_utt?name=TEXTPROCNAME&input=INPUT&input_type=INPUT_TYPE" --response-charset=utf8

Example (requires `httpie`):

```
http 'http://localhost:8011/process_utt?name=sv_se_1&input=god%20morgon, idag är det den 24 mars&input_type=text'
```


**Custom RBNF rules**

Number expansion uses [unicode-rbnf](https://github.com/rhasspy/unicode-rbnf). For languages not bundled with unicode-rbnf (e.g. Basque), add a CLDR-style RBNF XML file to a resource path and point to it with `rbnf_file` in the textproc rules file, e.g. in `components/eu_textproc.json`:

```
"rbnf_lang": "eu",
"rbnf_file": "eu_rbnf.xml",
```

Test rules from the command line: `python rbnf.py -l eu -x components/eu_rbnf.xml -f ordinal 25`


**Generation 2 (`textproc_gen2.py` / `textproc_server_gen2.py`)**

`uvicorn textproc_server_gen2:app --env-file config_mvp3_gen2.env --port 8011` · tests: `pytest test_textproc_server_gen2.py`

* Several rules can apply to the same part of the input. Each rule sees the output of earlier rules (e.g. `10.6GHz` → numerals rule → `10 punkt 6GHz` → units rule → `10 punkt 6 gigahertz`). Words with tags (`3|||ordinal`) are final and not matched by later rules.
* Say-as is kept as-is (no rules, no number expansion): either as an input item `{"type": "say-as", "text": "...", "interpret-as": "..."}`, or inline in text input as `<say-as interpret-as="...">...</say-as>`. A self-closing `<say-as .../>` has no content and is removed (with a warning in the log).
* New rule types:
   * `acronym`, e.g. `"input": "f kr"` matches `f.Kr`, `F.Kr.`, `f Kr`, `fkr`. Add `"require_separator": true` to require a dot/space between the parts.
   * `abbrev`, e.g. `"input": "({numeric}) kHz"` matches `10kHz`, `10 kHz`, `10,5 kHz.`.
   * For both types, a dot after the abbreviation is part of it, except at the end of the utterance, where it is kept as a full stop (`200 f.Kr.` → `200 före Kristus.`).
* Placeholders `{numeric}` and `{int}` can be used in the input of all rule types. Note that they don't add a group: write `({numeric})` to use it as `\1` in the output.
* A rule whose output refers to a group the input doesn't have (e.g. `\1` without `(...)`) is an error when the rules are loaded.
* Invalid input (e.g. `input_type=ssml` with a plain string, or an item without required fields) gives a 400 response with an explanation.
* `token` rules match the raw word, with or without trailing punctuation (`1994.`). Only the match at the start of the word is replaced; the rest of the word is kept.
* Rule tests ignore whitespace before final punctuation (`1994|||year .` == `1994|||year.`).
* `config_mvp3_gen2.json` uses `sv_textproc_gen2.json` / `en_textproc_gen2.json` (with acronym/abbrev rules, which the old textproc.py can't load). Basque uses the same file as before. `sv_textproc_gen2.json` also has fixed fallback rules (number/letter split), which no longer match a lone `,` or `.`.
