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
