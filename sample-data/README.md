# Sample data

## wiki.test.raw

[Standard benchmark text](https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip)

- ~1.3m characters
- ~295k tokens
- ~600 llama-perplexity chunks @ `-c 512`

## wiki.test.head-2.4k.raw

Same as above, first 2400 lines

- ~0.7m characters
- ~159k tokens
- ~5 llama-perplexity chunks @ `-c 32768`

## wiki.train.head-10k.raw

`wiki.train.raw` from the same dataset linked above, first 10k lines

- ~3m characters
- ~674k tokens
- ~20 llama-perplexity chunks @ `-c 32768`

## describe-me.jpg

Arbitrary image for multi-modal smoke tests. It also probes the agent's awareness of
local AI and meme culture.
