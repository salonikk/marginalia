# Design notes

## Chunk size is measured in characters

Chunks are capped at 1,500 characters (about 300 to 400 tokens). Token counts only matter when they match the tokenizer of the model reading the text, and the embedding model is not chosen yet. In milestone 2, chunk size will switch to the embedding model's tokenizer and its maximum input length.

## Long sections split at paragraph breaks

A section over the limit is split at blank lines, and paragraphs are packed greedily up to the limit. A paragraph over the limit is split between words. Every piece keeps the section's heading path. Known limitation: a fenced code block that contains blank lines can be split across chunks.

## HTML extraction uses simple rules

The HTML loader takes text from `<article>`, then `<main>`, then `<body>`, and drops scripts, styles, navigation, headers, footers, asides and forms. A content-scoring library such as readability handles messy pages better but adds a dependency and is harder to explain. The simple rules are enough for saved articles, and a library can replace them if retrieval quality suffers.

## PDFs are chunked page by page

Each PDF page is its own section, so a chunk never spans two pages and citations can name an exact page. Extracted PDF text has hard line wraps and no reliable paragraph breaks, so all whitespace is collapsed to single spaces. Scanned PDFs have no text layer and produce no chunks. OCR is out of scope.

## Known ingestion limitations

- HTML is parsed with Python's built-in `html.parser`, which handles unclosed tags such as `<p>one<p>two` differently from browsers. Pages saved from a browser are well-formed, so `lxml` is not added for now.
- HTML text is collected from `p`, `li`, `pre` and `blockquote`. Text placed directly in a `div`, `td` or `figcaption` is skipped.
- A single word longer than the chunk limit stays whole, so that chunk exceeds the limit.
- Folder ingestion does not follow symlinked folders. Symlinked files are read.

## Embeddings are stored in Postgres with pgvector

Chunks and their embeddings live in one Postgres table, so search filters are plain SQL `WHERE` clauses on the same rows. A dedicated vector database such as Qdrant or Pinecone scales further, but it is a second datastore to run and keep in sync with the metadata. At a personal-notes scale of thousands of chunks, Postgres is enough.

## Only the chunk text is embedded

The embedding is computed from the chunk text alone. Prepending the title and heading path would help short chunks whose meaning depends on their section, but it also pulls every chunk in a file toward the same vector. This can be revisited with the retrieval eval in milestone 4.

## The vector dimension is fixed at 384

The schema stores `vector(384)`, which matches bge-small-en-v1.5. Vectors from different models are not comparable, so a model with a different dimension is rejected with a clear message rather than silently mixed in. Switching models means changing the schema and re-indexing everything.

## Re-indexing replaces the whole index in one transaction

`marginalia index` embeds every chunk first, then deletes the old rows and inserts the new ones inside one transaction. A crash during embedding or inserting leaves the previous index untouched. Re-embedding everything is wasteful for large folders. Incremental indexing by file hash is a later improvement.

## Chunks over the model's token limit are warned about, not split

bge-small reads at most 512 tokens and silently ignores the rest. Chunks are still sized in characters, so `marginalia index` logs a warning for any chunk over the limit. Token-based chunking at 400 tokens comes in milestone 4.

## The database runs on port 5433

Docker maps Postgres to port 5433 so it never collides with another local Postgres on the default 5432.

## Vector search uses an HNSW index with iterative scans

HNSW (m = 16, ef_construction = 64, ef_search = 40) answers nearest-neighbor queries without comparing the query to every chunk, at the cost of occasionally missing a true neighbor. Filters are SQL `WHERE` clauses, and a selective filter can leave the first batch of HNSW candidates with fewer than k matches. pgvector 0.8's `hnsw.iterative_scan = relaxed_order` keeps scanning until k rows pass, and an outer query re-sorts the slightly out-of-order rows. At the current size of tens of chunks, an exact scan would be just as fast. The index is there so the design holds at hundreds of thousands of chunks.

## Folder filters are prefixes on the source path

`--prefix notes/training` becomes `source LIKE 'notes/training/%'`, using a `text_pattern_ops` index. A trailing slash is added so a folder never matches its siblings, `%` and `_` in the value are escaped, and paths that start with `/` or contain a `..` segment are rejected. Filter values are always bound parameters.

## BM25 is written from scratch and rebuilt per query

Keyword search loads the filtered chunks from Postgres and builds an in-memory BM25 index (k1 = 1.5, b = 0.75) for each query. Because the index is built over the filtered set, IDF and average length come from the chunks the user is searching, not the whole corpus. Building the index dominates the cost: about 1 ms at 30 chunks, 50 ms at 1,000 and 7.6 s at 100,000, while the search itself stays under 2 ms. Each CLI run is a new process, so an in-memory cache would not survive between queries anyway. The scaling path is to write a postings table (term, chunk id, count) and chunk lengths at index time, so a query reads only the rows for its terms. IDF then comes from the whole corpus rather than the filtered set, as in Elasticsearch. The agent in milestone 5 will cache the index in memory for repeated searches within one question.

## The tokenizer keeps digits

Text is lowercased and split into runs of letters and digits, so "2027" and "DHPP" are searchable. There is no stemming or stop-word list, so "vaccine" does not match "vaccines". The embedding side covers those paraphrases, and hybrid search in MG-4 combines the two.

## Hybrid search merges the two rankings with Reciprocal Rank Fusion

BM25 scores have no upper bound and cosine similarities sit between 0 and 1, so adding them would let BM25 dominate, and rescaling breaks on outliers and drifts between queries. RRF ignores scores and gives each chunk 1 / (60 + rank) from every list it appears in. It needs no tuning, but it rewards agreement between the methods and cannot tell which one to trust for a given query. For "puppy tugs hard during strolls", vector search ranks the leash-walking note first, yet chunks that match the word "puppy" in both lists push it to fifth. The retrieval eval in milestone 4 measures how often this happens and whether weighted fusion would do better.

Each method contributes max(20, k) candidates. Fusing more than k lets a chunk ranked second by both methods beat one ranked first by only one, and the k floor keeps a large `-k` filled.

## Answers use structured outputs plus citation validators

`marginalia ask` sends the `Answer` JSON schema with the request, so the API's constrained decoding guarantees the reply parses and has the right fields. Constrained decoding cannot check meaning, so Pydantic validators receive the retrieved chunks as validation context and reject any citation whose chunk was not retrieved or whose quote is not in that chunk word for word. Quotes are compared after collapsing whitespace and must be at least 10 characters, so a single common word cannot pass as evidence. Matching is case-sensitive and does not require whole-word boundaries.

A reply that fails validation, is cut off, or is refused shows the top 3 sources instead of the answer, so unverified text is never printed. The next ticket adds repair attempts before that fallback. A question with no matching chunks returns "not found" without a model call, and the Anthropic client is only created when there is something to ask.

Chunks go into the prompt inside `<chunk>` tags, the system prompt says their text is data, and a closing tag inside a note is neutralized so it cannot end its chunk early. This is a baseline only. Prompt-injection guardrails come in milestone 9.

## Invalid answers get two repairs before the fallback

A reply that fails validation goes back to the model as its own assistant turn, followed by a user turn listing each error as `path: message`. The model sees what it wrote and exactly what to fix, which works better than resampling the original prompt. There are at most two repairs, so a question costs at most three calls. Each repair resends the whole conversation, so input tokens grow with every attempt, and success rarely improves after two targeted repairs.

A reply cut off at the token limit is repaired with a request to answer more briefly. A refusal is not repaired, and neither is a reply that ran out of context window, because a repair only adds to the conversation. A repair that switches to `not_found` counts as a failure, because otherwise a model told its quotes are wrong could pass validation by giving up and hide relevant notes. Every attempt's errors and tokens are kept on the result and shown with `--verbose`.

## The agent is an explicit graph with a router

`marginalia agent` runs search, route, then answer or refuse, and a router decides whether to answer, rewrite the query and search again, or refuse. Code defines every possible path, and the router is a single structured-output call that chooses among three actions, validated by Pydantic with one repair. This is easier to test and to cap than a tool-use loop where the model chooses tools freely, and it maps directly to LangGraph nodes and conditional edges. The cost is flexibility: the agent can only take the paths written in code. A tool-use version is the next ticket, so the two designs can be compared.

A rewrite must differ from every query already tried, ignoring case and spacing, so the agent cannot loop on one search. Chunks from every search are merged, deduplicated, and capped at 10, because a second search often finds the missing half of an answer.

Each run is limited to 3 searches, 8 steps, and 20,000 input tokens. The longest normal run is 7 steps, so the step limit is a backstop against bugs. The token budget is checked before every model call, because a call's tokens are spent once it is made. The next call is estimated as the largest call so far, and the answer step's repair loop checks the remaining budget before each repair.

A failing step, such as a database error or a timed-out model call, is recorded in the trace instead of crashing the run. After a failed search the router gets one chance to answer or refuse rather than searching again. Two failures, or a failed answer call, stop the run with the sources found so far. A run that found nothing because the database failed reports an error instead of claiming the notes do not cover the question.

Every run and step is saved to `runs` and `run_steps` in Postgres in one transaction, so a run is never half saved. If saving fails, the answer still prints with a warning. On the 29 sample chunks the router answered after the first search every time, because the first top 5 already contained the answer. Rewrites should matter with the larger corpus in milestone 4, whose eval compares the agent with plain `ask`.

## The same agent as a tool-use loop

`marginalia agent --engine tools` gives Claude three tools, `search`, `answer`, and `refuse`, and lets it decide what to call. Each tool call comes back as a `tool_result` linked by its id, and the loop repeats until Claude calls `answer` or `refuse`. `answer` takes no arguments and runs the same validated answer step as the graph, so Claude decides when to answer but never writes the final answer itself. A reply with no tool call would be unverified text, so it is counted as a failure and Claude is asked once more.

Limits are enforced by telling the model. A fourth search, a repeated query, an empty query, an unknown tool, or a failed search gets back a tool result marked `is_error`, and Claude adjusts. Searches in a turn run before `answer` or `refuse` in the same turn, so the answer sees their chunks. Every tool call also costs a model call, so the tool loop allows 10 steps instead of 8. Each call resends the whole conversation, so the budget estimates the next call as the last one plus its growth, not the largest so far. Replies are sent back exactly as the API returned them, which keeps any thinking blocks attached to their tool calls.

On "Is Biscuit a healthy weight for his breed?" against the sample notes:

| | Graph | Tool-use loop |
|---|---|---|
| Model calls before answering | 1 router call | 3 decide calls |
| Searches | 1 | 3, two of them in parallel in the first turn |
| Input tokens | 2,348 | 6,664 |
| Answer | 31 pounds is a bit heavy for a beagle | the same, plus the breed's 20 to 30 pound range |

The tool loop cost about 2.8 times as much and took more steps, but it chose to run searches in parallel and found a second source that made the answer more complete. The graph is cheaper, predictable, and easier to test, and the tool loop covers more ground at a cost that depends on the model's choices. The retrieval eval in milestone 4 measures both on more than one question.
