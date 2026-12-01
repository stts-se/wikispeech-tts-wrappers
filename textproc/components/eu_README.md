# Basque (eu) number expansion

## Added in first version

* `components/eu_rbnf.xml`: the Basque rules, in the same XML format as the library's own files. Examples:
   * Counting in twenties below 100: 21 → hogeita bat, 50 → berrogeita hamar, 99 → laurogeita hemeretzi.
   * "eta" only before the last part of the number: 101 → ehun eta bat, 1100 → mila eta ehun, 1234 → mila berrehun eta hogeita hamalau, 2024 → bi mila eta hogeita lau.
   * Large numbers: 10⁶ → milioi bat, 10⁹ → mila milioi, 10¹² → bilioi bat.
   * Negatives and decimals: "minus" and "koma", e.g. 3,5 → hiru koma bost.
   * Years: read as ordinary numbers (1984 → mila bederatziehun eta laurogeita lau).
   * Ordinals: 1 → lehen, 5 → bosgarren, 21 → hogeita batgarren, 101 → ehun eta batgarren.
* `textproc.py`: a new `rbnf_file` setting loads a custom rule file through the normal resource paths. I also moved the RBNF loading so it happens once per textproc instead of once per rewrite rule.
* `components/eu_textproc.json`: RBNF is switched on (`"rbnf_lang": "eu"`, `"rbnf_file": "eu_rbnf.xml"`), with end-to-end tests added.
* `rbnf.py`: a new `-x` option takes a custom rule file, e.g. `python rbnf.py -l eu -x components/eu_rbnf.xml -f ordinal 25`. I also fixed the bug where choosing `cardinal` printed an error. The README has a short section on all this.

## Added in second version: numbers with case endings and ordinals

Six rewrite rules in `components/eu_textproc.json`, following Euskaltzaindia's [rule 203](https://www.euskaltzaindia.eus/dok/arauak/Araua_0203.pdf). They run before number expansion and split the ending off the number. The `|||nodelim` tag then joins the expanded number and the ending without a space. In order:

1. Ordinal abbreviation: an Arabic or Roman numeral followed by `.a` (or `.ak`, `.ari`, `.aren`, `.an`, `.ean`, `.ek`, `.ekin`, `.etik`, `.era`, `.ko`) is read as an ordinal, e.g. `Karlos V.a` → Karlos bosgarrena, `1.a` → lehena, `XII.ean` → hamabigarrenean.
2. Ordinal with only a dot, e.g. `XX. mendea` → hogeigarren mendea, `1. solairua` → lehen solairua, `2. eta 3. ataletan` → bigarren eta hirugarren ataletan. To avoid reading a sentence-final dot as an ordinal, the next word must start with a lowercase letter (`Hamar urte ditu 5.` → … bost.).
3. Numbers ending in "hamar" (…10, …30, …50, …70, …90): the final r doubles before an ending that starts with a vowel, but the doubled r is not written, so the rule adds it, e.g. `10etik` → hamarretik, `10ek` → hamarrek.
4. Numbers ending in 3 or 4 (hiru, lau) keep an old final r in the plural (section 12.2): `3ak` → hirurak, `4ek` → laurek, `3etan` → hiruretan. Singular endings are not affected (`urriaren 3an` → urriaren hiruan).
5. Ending starting with a vowel: the number is expanded with the `spellout-stem` rule set in `eu_rbnf.xml` (tag `ruleset=spellout-stem`), which drops a final ‑a (a + a = a, a + e = e, section 12.1): `1000ek` → milek, `11ek` → hamaikek, `1000ak` → milak. For all other numbers the stem is the ordinary cardinal: `5ean` → bostean, `1984an` → mila-bederatziehun-eta-laurogeita-lauan.
6. Ending starting with a consonant: `2000n` → bi-milan, `11n` → hamaikan, `12tik` → hamabitik, `9ri` → bederatziri.

Rules 1 and 2 are case-sensitive, so lowercase letters are not read as Roman numerals. Basque spelling already writes the linking e after a consonant (`5ean`, `10eko`), so apart from rules 3–5 the ending can be added to the last number word as written. The lists of endings are a first pass and may need extending.

`textproc.py` supports a tag `ruleset=NAME` that expands a number with a named RBNF rule set instead of the cardinal/ordinal/year default. Rule 5 uses it. The name `spellout-stem` doesn't contain "cardinal", "ordinal" or "year", so the library doesn't also compute it on ordinary calls.

## Checked against Euskaltzaindia's rules

* Where "eta" goes after "mila" and "milioi" matches [rule 7](https://www.euskaltzaindia.eus/dok/arauak/Araua_0007.pdf) and [rule 203](https://www.euskaltzaindia.eus/dok/arauak/Araua_0203.pdf) (section 4): "eta" is left out if it also appears later in the number, otherwise it is kept. Rule 203's examples, all produced by `eu_rbnf.xml`: 1 200 000 → milioi bat eta berrehun mila, 2 700 000 → bi milioi eta zazpiehun mila, 60 200 001 → hirurogei milioi berrehun mila eta bat. Getting this right takes about 200 generated rules in the file; RBNF has no shorter way to express it.

## Worth having a Basque speaker check

* Known gap: above 10¹² ("bilioi"), a remainder of a million or more gets no "eta" (1 000 002 000 000 → bilioi bat bi milioi, not bilioi bat eta bi milioi).
* Very large ordinals: from one million up they're the cardinal plus "garren", so the bost → bos change isn't applied there.
* Decimals: digits after "koma" are read one at a time (0,25 → zero koma bi bost), which is the library's default.
