# Web search

## Goal

Answer questions that need current facts (scores, news, weather, ratings, cast, release
dates) in the persona's voice, without a cloud account.

## Design

- Search engine: a self-hosted SearXNG instance on the home network with the JSON format on.
  The URL is local config (`search_url` in `data/personas.toml` or `--search`).
- The brain picks `web_search` with a short query. It is not used for playing things: "play X
  trailer" stays a YouTube search.
- The server fetches the top 5 results, then a second LLM call writes at most 25 spoken words in
  character from the titles and snippets, with today's date in the prompt.
- About 1-1.5 s extra, only on turns that search.

## Test

Gold rows: questions that must search, and look-alikes that must not ("TITLE trailer chala" is a
YouTube search).

## Status

Built on the GPU server and tested by hand. The small brain gets about 1000 web search rows in
the v2 data. Weather answers are weak: result snippets rarely contain the current numbers.
