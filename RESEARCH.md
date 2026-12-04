# Research note (one page)

_Fill this in before and while you build. Short answers are fine. Say where you learned things (links, papers, docs)._

## 1. Chunking: how I split the handbook

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| By section heading | | | |
| Fixed size (N words) with overlap | | | |
| _another you tried_ | | | |

**I chose:** ... **because:** ...

## 2. Retrieval: how I find the right section

| Option | How it works | Good for | Problem I found |
| --- | --- | --- | --- |
| Keyword (BM25) | | | |
| Vector search (embeddings) | | | |
| Hybrid | | | |

**I chose:** ... **because:** ...

## 3. Stopping made-up answers

How does my assistant decide to say "Please ask HR"? How does it avoid old (superseded) policies and questions
that try to trick it?

...

## 4. My test set and my accuracy

My test set is in `...` (at least 20 questions: some the handbook doesn't cover, some phrased differently from the
handbook, some with two parts).

| Measure | Result |
| --- | --- |
| Questions in my test set | |
| Right fact | _x / n_ |
| Right section | _x / n_ |
| Not covered: said "ask HR" | _x / n_ |
| Covered, but said "ask HR" by mistake | _x / n_ |

**The questions it gets wrong, and why:** ...

**What I would try next:** ...
