<p align="center">
  <a href="https://query.farm">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/logo/wordmark-dark.svg">
      <img src="https://query.farm/media-kit/logo/wordmark-light.svg" alt="Query.Farm" width="300">
    </picture>
  </a>
</p>

<h1 align="center">Classical NLP — NER, Sentiment & Language Detection in DuckDB</h1>

<p align="center">
  <a href="https://github.com/Query-farm/vgi-nlp/actions/workflows/ci.yml"><img src="https://github.com/Query-farm/vgi-nlp/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://github.com/Query-farm/vgi-nlp/releases/latest"><img src="https://img.shields.io/github/v/release/Query-farm/vgi-nlp?sort=semver&color=45632F" alt="Latest release"></a>
  <a href="https://query.farm/products/orchard/connectors/nlp/"><img src="https://img.shields.io/badge/docs-Orchard-D9A441" alt="Documentation on Orchard"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Query Farm Source--Available License, Version 1.0-blue" alt="License: Query Farm Source-Available License, Version 1.0"></a>
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/shields/vgi-worker.svg" alt="vgi worker: query.farm" height="20"></a>
</p>

<p align="center"><b>vgi-nlp</b> · a <a href="https://query.farm/vgi/">VGI</a> worker by <a href="https://query.farm">Query.Farm</a></p>

A [VGI](https://github.com/query-farm/vgi-python) worker that brings **classical
NLP** into DuckDB/SQL: language detection, tokenization/lemmatization,
named-entity recognition, part-of-speech tagging, noun-phrase extraction, and
lexicon sentiment — all callable as SQL scalar and table functions. Built on
[spaCy](https://spacy.io/), [fastText](https://fasttext.cc/), and
[VADER](https://github.com/cjhutto/vaderSentiment).

<p align="center">
  <a href="https://query.farm/products/orchard/connectors/nlp/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://query.farm/media-kit/products/orchard/orchard-banner-dark.png">
      <img src="https://query.farm/media-kit/products/orchard/orchard-banner-light.png" alt="Documentation and hosting on Orchard: every function and table with runnable examples; run it yourself or let Query.Farm host it" width="640">
    </picture>
  </a>
</p>

## Quick start

```sql
SET allow_extension_repositories = 'allowed';

CREATE EXTENSION REPOSITORY IF NOT EXISTS query_farm
    WITH PREFIX 'https://duckdb-extensions.query.farm';

INSTALL vgi FROM query_farm;
LOAD vgi FROM query_farm;

ATTACH 'nlp' AS nlp (
  TYPE vgi,
  LOCATION 'uvx --from git+https://github.com/Query-farm/vgi-nlp@v0.5.0 vgi-nlp-worker'
);

-- Detect the language of a French string.
SELECT nlp.main.detect_lang('Bonjour tout le monde') AS lang;

-- Score the sentiment of a positive English review.
SELECT nlp.main.sentiment('I absolutely love this product!') AS score;

-- Bucket a review into a neg/neu/pos sentiment label.
SELECT nlp.main.sentiment_label('This was a terrible experience') AS mood;
```

## Documentation

- **[Orchard: Classical NLP — NER, Sentiment & Language Detection](https://query.farm/products/orchard/connectors/nlp/)**: every function and table, with examples you can run, and setup for each way to run the worker (release binary, signed Docker image, or your own server).
- [Catalog reference](https://query.farm/products/orchard/connectors/nlp/#catalog): the full list of functions and tables with their arguments and columns.
- [Executed notebooks](notebooks/README.md): worked analyses using the published worker.
- [What is VGI?](https://query.farm/vgi/): the protocol that connects workers like this one to DuckDB.

<p align="center">
  <a href="https://query.farm/vgi/"><img src="https://query.farm/media-kit/products/vgi/vgi-logo.png" alt="VGI: Vector Gateway Interface" width="160"></a>
</p>

## Development

```sh
make models      # download the spaCy + fastText models
make test        # unit + SQL end-to-end
make test-unit   # pytest
make test-sql    # end-to-end .test files via haybarn-unittest
make lint        # ruff
make typecheck   # mypy
```

## License

Query Farm Source-Available License, Version 1.0, see [LICENSE](LICENSE). Written by [Query.Farm](https://query.farm).

Copyright 2026 Query Farm LLC - https://query.farm
