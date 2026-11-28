# M2 speaking notes (draft, ~2.5 min)

Target ≈330–370 words at a calm pace. Fill the numbers after the real build;
keep the same numbers as the slides and the report.

---

**[0:00–0:15] Transition from M1**

M1 gave us the same documents cut into two different chunkings — A with 800-character
chunks and B with 1600. Now these are still just text files. My job is to turn them
into something a question can actually search, without changing anything M1 did.

**[0:15–0:50] What we store**

For every chunk we compute one vector with {{MODEL}}, a {{DIM}}-dimensional
multilingual model, and we store that vector together with the chunk's id, document
id, source and character range. So when the system later cites a sentence, we can
point back to the exact place in the guide — that is what makes the citation
verifiable rather than decorative.

The important choice here is separation: strategy A and strategy B live in two
different database files. A query for A cannot return a B chunk, because there is no
shared table to leak through. That matters because the whole A-versus-B experiment
in M5 is only fair if the only difference between them is the chunking.

**[0:50–1:25] How it is built and rebuilt**

Building the index is one command. It first checks the chunk files — unique ids, the
right strategy label, no empty text — and logs a reason for anything it rejects.
Then it embeds in batches, with a cache keyed on the model plus the exact text, so
identical chunks are never embedded twice and a rebuild takes seconds instead of
minutes. Writing is a delete-and-insert inside one transaction, so running the build
twice does not double the row count.

Every build writes a manifest with the model, the dimension, the number of chunks,
the rejections and the hash of the input files. If someone changes the model but
forgets to rebuild, the verification command fails instead of quietly returning
nonsense.

**[1:25–1:55] What M3 receives**

M3 gets one call: search with a question, a strategy and a top-k. It returns a
sorted list of chunks with their scores. Our score is cosine similarity with
normalised vectors, so bigger means closer, and the list is already sorted. If the
strategy does not exist, or the query vector has the wrong dimension, the call raises
an error — it never falls back to another collection. An empty index returns an empty
list, which is a different situation from a broken call.

The one thing M3 must not do is embed the question with a different model. That
mistake produces no error at all; it just returns wrong neighbours.

**[1:55–2:20] Evidence**

We verify this with automated checks: row counts against the manifest, sampled text
against M1's files, disjoint id sets between A and B, and a reload in a fresh
process. All checks pass on the current build, and the offline test suite covers the
error cases as well.

**[2:20–2:30] Hand over**

One limitation to keep in mind for the results: B's longer chunks are closer to the
model's context limit, so some of them are truncated — that is one reason B is not
automatically better. I will hand over to M3, who turns a real question into these
retrieval results.

---

### Rehearsal checklist

* [ ] Numbers match `manifest.json` and the slides
* [ ] Say "similarity, larger is closer" once, clearly
* [ ] Say why A/B are separate files once
* [ ] End on the hand-over sentence, not on a new point
* [ ] Time it: if over 2:40, cut the cache sentence first
