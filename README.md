# YouTube Chatbot

[![tests](https://github.com/rahulbonu/youtube-chatbot/actions/workflows/tests.yml/badge.svg)](https://github.com/rahulbonu/youtube-chatbot/actions/workflows/tests.yml)

**Paste a YouTube link. Ask the video questions. Get answers with the exact
moment each thing was said — click the time and the video jumps there.**

Instead of scrubbing through a two-hour lecture looking for the bit about
chronotypes, you ask *"what's a chronotype?"* and get an answer plus
`▶ 13:32`. Click it, and the player is there.

### ▶ Try it: **https://rahul-youtube-chatbot.netlify.app**

It asks for your own free Groq and Gemini keys on first use — the
[API Keys](#bring-your-own-api-keys) tab links to both and explains why.

> **⏳ The first load can take up to a minute.** The backend runs on a free
> tier that sleeps after 15 minutes of no traffic, so the first request has
> to wake it up. It isn't broken — give it a minute. Everything after that
> is fast until it goes back to sleep.

![The app with a video loaded: player and details on the left, summary and chat on the right](docs/screenshots/app-video-and-chat.png)

*A loaded video. Ask a question on the right; every answer cites the moment it
came from, and clicking that time jumps the player there.*

---

## Contents

- [What problem does this solve?](#what-problem-does-this-solve)
- [How it works, in plain English](#how-it-works-in-plain-english)
- [The three AI services, and what each one does](#the-three-ai-services-and-what-each-one-does)
- [Bring your own API keys](#bring-your-own-api-keys)
- [How the pieces fit together](#how-the-pieces-fit-together)
- [Privacy and your keys](#privacy-and-your-keys)
- [Does it actually work? (measuring it)](#does-it-actually-work-measuring-it)
- [Run it on your computer](#run-it-on-your-computer)
- [Settings](#settings)
- [What the files do](#what-the-files-do)
- [API](#api)
- [Deployment](#deployment)
- [Known limits](#known-limits)

---

## What problem does this solve?

Long videos are hard to search. YouTube's own search finds *videos*, not
*moments inside a video*. If a 90-minute podcast mentions one thing you care
about, finding it means dragging the scrubber around and guessing.

This app reads the whole video once, then lets you ask questions about it in
plain language. Every answer tells you **when** it was said.

**What makes it different from pasting a transcript into ChatGPT:**

- You only give it a link. No copying, no downloading.
- It handles videos far too long to paste anywhere.
- Answers come with working timestamps, verified against the transcript.
- It tells you when the video *doesn't* answer your question, instead of
  making something up.

![An answer citing three moments in the video, each a clickable timestamp, ending with a "See in the video" line](docs/screenshots/answer-timestamps.png)

*"About which cricketer is the speaker speaking about?" — the answer cites
`00:00`, `00:27` and `00:55`, each one clickable. Every time shown was checked
against the transcript before being displayed, so the model cannot invent a
moment that was never said.*

---

## How it works, in plain English

The technique is called **RAG** — Retrieval-Augmented Generation. The name is
intimidating; the idea is not.

> **The analogy.** Think of the index at the back of a textbook. You don't
> read all 900 pages to answer a question — you look up the term, flip to the
> three pages listed, and read those. RAG is the same trick: build an index of
> the video, look up the question, and hand only the relevant passages to the
> AI.

Why bother? Because AI models can only read so much at once, and because an AI
given the *right three paragraphs* answers accurately, while an AI given
*everything* gets vague, and an AI given *nothing* invents things.

### What happens when you paste a link

**1. Get the words out of the video.**
The app needs a transcript. It tries three sources in order, because the first
two often fail:

| Try | Source | Why it might fail |
|---|---|---|
| 1 | YouTube's own captions | YouTube blocks requests from cloud servers |
| 2 | Supadata (a transcript service) | Needs a paid key; skipped if absent |
| 3 | Gemini watches the video itself | Slow and uses lots of quota, but always works |

Step 3 is the safety net — Gemini can literally watch a video and describe
what's said and shown, including text on slides that captions never capture.

**2. Cut it into pieces.**
The transcript is split into chunks of roughly 900 characters, each stamped
with the time it was spoken — that's where the clickable timestamps come from.
A two-hour video becomes about 266 chunks.

**3. Turn each piece into numbers.**
This is the part that sounds strange. Each chunk is sent to Google's embedding
model, which returns a list of **3,072 numbers** describing its *meaning*.

> **Why numbers?** Computers can't compare meanings, but they can compare
> numbers. Two chunks about the same topic end up with similar numbers, even if
> they share no words. "The brain needs rest" and "sleep restores cognition"
> look nothing alike as text, but land close together as numbers.

**4. Answer your question.**
Your question gets converted into its own 3,072 numbers. The app finds the
chunks whose numbers are closest, and sends just those — usually 6 — to the
chat model, along with your recent messages so follow-ups make sense.

The model is told, firmly, to answer only from what it was given, and never to
invent a timestamp.

### Three things that aren't obvious

**It combines two kinds of search.** Meaning-based search is great at
paraphrases but bad at exact terms — ask about a specific name and it may drift
to "similar-sounding" passages. So the app also does plain keyword matching and
blends the two scores, 70% meaning and 30% keywords. [Measured](eval/RESULTS.md):
blending beats meaning-alone, and keywords alone collapse completely.

**It knows when to say nothing.** If the best match isn't actually related, the
app sends one chunk instead of six, so the model can honestly say the video
doesn't cover it. Without this, an off-topic question gets six irrelevant
passages and a confident wrong answer.

**"Summarise the video" is handled differently.** No amount of searching
answers *"what are the main themes?"* — every part of the video is relevant.
Those questions skip search entirely and use the full summary plus excerpts
spread across the whole thing.

---

## The three AI services, and what each one does

The app has no AI of its own. It calls out to three companies, each doing a
different job.

| Service | Job here | Think of it as |
|---|---|---|
| **Google Gemini** | turns text into numbers; watches videos with no captions | the librarian who files everything |
| **Groq** | writes the actual answers and summaries | the person who explains it to you |
| **YouTube Data API** | title, channel, duration, language | the label on the box |

**Google Gemini** is Google's AI, the one behind the Gemini app. It has two
jobs here: converting chunks into those 3,072 numbers, and — when a video has
no captions at all — watching the video and writing down what happens.

**Groq** is a different kind of company. It doesn't make AI models; it builds
*chips designed to run them very fast*, and rents access. The model running on
them here is `gpt-oss-20b`, an open-weight model. Speed matters because this is
the part you sit and wait for.

> Groq-with-a-Q is this chip company. Grok-with-a-K is Elon Musk's chatbot.
> Unrelated companies, confusingly similar names.

**YouTube Data API** just fetches facts about the video. It sounds skippable,
but without it the app can't know how long a video is — and that breaks
long-video handling, because the code can no longer tell when to process a
video in parts.

---

## Bring your own API keys

Most demo apps ship with the developer's own API keys. Ten people use it, the
free quota runs out, and the demo is dead for everyone.

This one asks each visitor for **their own free keys**, entered in the app's
**API Keys** tab. Your usage is yours; nobody queues behind anyone else.

![The API Keys tab, with a masked field for each key and a link to where to get it](docs/screenshots/app-api-keys.png)

Each field says what that key is for, links to where it's issued free, and
keeps the value masked. **Test & Save** checks both against the real services
before storing anything, so a typo is caught immediately rather than surfacing
as a confusing failure three minutes into loading a video.

**How to get them (both free):**

| Key | Where | What it powers |
|---|---|---|
| Groq | [console.groq.com/keys](https://console.groq.com/keys) | writing answers and summaries |
| Gemini | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | search, and reading videos without captions |

Paste them in, click **Test & Save** — each key is checked with one real call
before it's accepted, so a typo shows up immediately rather than three minutes
into loading a video.

**Where your keys go.** They're stored in your browser only, and sent with each
request as HTTP headers so the server can call Groq and Gemini on your behalf.
The server never writes them to disk, never logs them, and never shares them.
Headers are used rather than the request body specifically so keys can't end up
in server request logs.

**For whoever deploys this:** set `ALLOW_SERVER_KEYS=false` and visitors must
bring their own. Leave it `true` (the default) and anyone without keys falls
back to yours, under the usage limits.

---

## How the pieces fit together

Nothing runs on the author's computer. The frontend is static files on a CDN,
the backend is a separate server, and the two only ever meet in your browser.

```mermaid
flowchart TB
    subgraph browser["Your browser"]
        UI["index.html · app.css · script.js"]
        LS[("localStorage<br/>your API keys")]
    end

    subgraph netlify["Netlify · static hosting"]
        CDN["serves the 3 frontend files<br/>no build step, no server code"]
    end

    subgraph render["Render · FastAPI backend"]
        API["main.py<br/>routes, CORS, usage limits"]
        ENG["youtube_chatbot.py<br/>chunking · hybrid search · prompts"]
        DISK[("video_data/<br/>transcript + embeddings<br/>cleared on restart")]
    end

    YT["YouTube<br/>captions, title, duration"]
    GEM["Google Gemini<br/>embeddings · reads videos<br/>without captions"]
    GRQ["Groq<br/>writes answers<br/>and summaries"]

    UI -->|"1 · paste a link"| CDN
    LS -.->|"keys as X-Groq-Key /<br/>X-Gemini-Key headers"| API
    UI -->|"2 · HTTPS request"| API
    API --> ENG
    ENG <--> DISK
    ENG -->|"3 · fetch transcript"| YT
    ENG -->|"4 · turn text into numbers"| GEM
    ENG -->|"5 · answer from<br/>retrieved passages only"| GRQ
    API -->|"6 · answer + timestamps"| UI
```

**Reading it:** your keys never touch Netlify, and they are never stored on
Render — they ride along with each request and are used immediately. The
backend talks to Groq and Gemini **using your key**, which is why your usage is
never queued behind anyone else's.

---

## Privacy and your keys

A public site that asks for API keys deserves a straight answer about what
happens to them.

| Question | Answer |
|---|---|
| Where are my keys stored? | In your browser's `localStorage`, on your own device |
| Does the server save them? | No — never written to disk, never logged |
| How are they transmitted? | As HTTP headers over HTTPS, not in the request body, so they can't land in server request logs |
| Can other visitors see them? | No — each request carries only its own sender's keys |
| Does the site have keys of its own? | No. `/health` reports `"groq_configured": false` and `"gemini_configured": false` |
| What if I use a shared computer? | Press **Clear keys** on the API Keys tab when you're done |

**The backend only answers one website.** `ALLOWED_ORIGINS` names the live
frontend, and every other origin is refused. You can check this yourself:

```bash
# from the real site -> 200, with an access-control-allow-origin header
curl -I -X OPTIONS https://youtube-chatbot-iqet.onrender.com/api/validate-keys \
  -H "Origin: https://rahul-youtube-chatbot.netlify.app" \
  -H "Access-Control-Request-Method: POST"

# from anywhere else -> 400, no such header
curl -I -X OPTIONS https://youtube-chatbot-iqet.onrender.com/api/validate-keys \
  -H "Origin: https://example.com" \
  -H "Access-Control-Request-Method: POST"
```

**What is stored:** processed transcripts and their embeddings, in
`video_data/` on the server, keyed by YouTube video ID. No accounts, no
identities, nothing tying a video to the person who loaded it. Your chat
history and recently-viewed list live in your browser, not on the server.

---

## Does it actually work? (measuring it)

Most RAG projects claim they work. This one measures it, in [`eval/`](eval/).

**The problem with "it seems fine":** you change a setting, answers feel
better, you keep the change. But "feels better" is unfalsifiable, and RAG fails
in two different ways — either the right passage never reached the AI, or it
did and the AI still botched it. Those need fixing differently, so they need
measuring separately.

**How the test is built.** The app takes passages from a video and asks the AI
to write a question that each passage answers. Because we know which passage
each question came from, **we automatically know the right answer** — no human
labelling. 50 questions in minutes.

One trap: if the generated question reuses the passage's own words, finding it
is trivial and the test proves nothing. The prompt insists on rephrasing. (The
first version of this harness scored 100% on everything and was worthless.)

**What gets measured:**

- Did the right passage reach the AI?
- How highly did it rank?
- How much irrelevant text came with it?
- For questions the video *can't* answer, how little does it send?
- Does every timestamp in the answer really exist in the source?

**Results so far** — 50 questions across a 2h52m video and a 17-minute one:

| | Before tuning | After |
|---|---|---|
| Right passage reached the AI | 100% | 100% |
| Right passage ranked **first** | 70% | **78%** |
| Irrelevant text on off-topic questions | 6.2 chunks | **3.0 chunks** |
| Questions needing two separate passages | 30% | **80%** |
| Whole-video questions reaching the whole video | 14% | **100%** |
| Timestamps that were real, not invented | — | **32 / 32** |

Every run is appended to [`eval/RESULTS.md`](eval/RESULTS.md) with a note on
what changed since the previous one.

**The tuning was not intuition.** A sweep script tries 384 combinations of
settings and ranks them. It found the hand-picked values ranked **337th of
384** — and one of them, a threshold set "conservatively", was costing real
quality. Details in [`eval/README.md`](eval/README.md), including a case where
the sweep's top answer was *rejected* because the score it optimises couldn't
see what the setting was actually for.

### Reranking, and what it actually bought

The first search pass is cheap and recall-oriented: it always got the right
passage in front of the model, but ranked it **first** only 70% of the time.
A second pass now re-scores just the top five candidates with sharper lexical
evidence — BM25, which weights rare words above common ones and stops a long
passage winning on length alone.

| | Before | After |
|---|---|---|
| Right passage ranked first | 70% | **78%** |
| MRR | 0.847 | **0.875** |
| Right passage reached the model at all | 100% | 100% |
| Right passage in the top 3 | 100% | 98% |
| Irrelevant text on off-topic questions | 2.9 chunks | 3.0 chunks |

**Two things this cost.** One question slipped from the top 3 to the top 5,
and off-topic questions now carry a tenth of a chunk more noise. Both were
judged worth 8 points of recall@1, because the passage still always reaches
the model — only its position changed.

**The first attempt made things worse**, and the eval caught it. Rewriting the
shortlist as evenly spaced ranks preserved the ordering but destroyed the
*spacing* between scores — which is what the relevance floor reads to decide
how much context to send. Recall@3 fell to 94% and two-passage questions from
80% to 60%. Writing the new scores back into the range the shortlist already
occupied fixed it. That rule is now pinned down by a test.

**One idea that did not pay off.** A bonus for question words appearing
*adjacent* in a passage ("world cup" together, rather than "world" and "cup"
scattered) measured identical at 0.0 and 0.5, and slightly worse at depth 5.
It stays in the code, switched off, rather than being credited with a gain it
did not produce.

**How much to trust 8 points.** It is 4 questions out of 50. The direction is
consistent across every setting tried — 12 of 18 configurations beat the
baseline on recall@1, none of the winners lost hit rate — but a dataset this
size cannot resolve a difference this small with confidence. It is evidence,
not proof.

---

## Run it on your computer

You'll need **Python 3.11 or newer** and the two free API keys above.

Two halves run at once — the Python backend and the web page — so you need
**two terminal windows**. Both stay running until you stop them with `Ctrl+C`.

### Terminal 1 — the backend

```bash
git clone https://github.com/rahulbonu/youtube-chatbot.git
cd youtube-chatbot

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env               # then open .env and paste your keys
uvicorn main:app --reload --port 8000
```

Check it worked: open <http://127.0.0.1:8000/health> — it reports which keys it
found.

### Terminal 2 — the web page

```bash
cd youtube-chatbot
python3 -m http.server 5500 --directory frontend
```

Then open **<http://127.0.0.1:5500>**.

### Three things that will trip you up

- **Port 5500 is not optional.** The backend only trusts ports 5500 and 5501
  (a browser security rule called CORS). On any other port the page loads but
  nothing works.
- **Don't double-click `index.html`.** That opens a `file://` address, which is
  blocked for the same reason. It must be served over HTTP.
- **Start `uvicorn` from the project folder.** It reads `.env` from wherever
  you launched it, so starting it elsewhere means your keys are invisible.

---

## Settings

All optional except the keys. Put them in `.env` — never commit that file.

### Keys

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Writes answers and summaries |
| `GEMINI_API_KEY` | Search, and reading videos without captions |
| `YOUTUBE_API_KEY` | Title, channel, duration, language. Needed for long videos without captions |
| `SUPADATA_API_KEY` | Transcript fallback for when YouTube blocks your server |
| `ALLOW_SERVER_KEYS` | `false` forces every visitor to bring their own keys |

### Models

| Variable | Default |
|---|---|
| `GROQ_MODEL` | `openai/gpt-oss-20b` |
| `GEMINI_MODEL` | `gemini-3.8-flash` |
| `EMBED_MODEL` | `gemini-embedding-001` |
| `GEMINI_FALLBACK_MODEL` | unset — a second model to try if the first keeps failing |

### Speed and quota

| Variable | Default | What it does |
|---|---|---|
| `GROQ_TOKENS_PER_MINUTE` | `8000` | Matches Groq's free tier. Calls wait for room instead of failing |
| `SUMMARY_PIECE_CHARS` | `20000` | Transcript per summary call. Under ~20 min needs only one |
| `LIMIT_VIDEOS_PER_DAY` | `5` | New videos per visitor |
| `LIMIT_CHATS_PER_HOUR` | `30` | Questions per visitor |
| `LIMIT_SUMMARIES_PER_HOUR` | `10` | Summaries per visitor |
| `GLOBAL_VIDEOS_PER_DAY` | `30` | New videos per day, whole site |

Set any limit to `0` to switch it off. Limits are skipped for visitors using
their own keys — they're spending their own quota, not yours.

---

## What the files do

```
ytchat/               the engine, one module per concern
  config.py           settings, read once from the environment
  keys.py             per-request API keys and the clients built from them
  budget.py           pacing Groq calls inside the free tier's token budget
  helpers.py          link parsing, time formatting, video metadata
  captions.py         transcripts that already exist (YouTube, then Supadata)
  transcribe.py       Gemini watching the video, when no captions exist
  index.py            chunking, embeddings, hybrid search
  storage.py          the processed-video cache, in memory and on disk
  loader.py           turning a link into a searchable video, in the background
  chat.py             answering questions, including whole-video questions
  summary.py          the timestamped summary, cached per language
  keyvalid.py         checking a visitor's keys for the API Keys tab
youtube_chatbot.py    a shim re-exporting ytchat, so older imports keep working
main.py               the web layer: URLs, usage limits, API-key handling
frontend/             the web page (plain HTML/CSS/JS, no framework, no build step)
eval/                 the harness that measures retrieval quality on real videos
tests/                unit tests over the pure functions (pytest, no API keys)
video_data/           cache of processed videos (created automatically, git-ignored)
```

**`video_data/`** deserves a word. Processing a video is expensive, so the
finished work is filed here and reused. Two files per video: a `.json` with the
transcript and chunks, and a `.npy` holding the grid of numbers. Delete the
folder and nothing breaks — the app just redoes the work.

The frontend has **no framework and no build step**. Three hand-written files,
about 2,000 lines. That's why you serve it with a plain file server rather than
`npm run dev`: there's nothing to compile.

![The app in dark mode: translucent panels over a drifting coloured backdrop](docs/screenshots/app-home-dark.png)

Light and dark are the same stylesheet. Surfaces are translucent and blurred
over a slowly drifting backdrop, so depth comes from light passing through
layers rather than from borders and drop shadows — about 1,300 lines of CSS,
no framework.

---

## API

| Method | Route | Purpose |
|---|---|---|
| `POST` | `/api/validate-keys` | Check a visitor's keys before saving them |
| `POST` | `/api/load-video` | Start loading a video (returns immediately) |
| `GET` | `/api/load-status/{video_id}` | Loading progress |
| `POST` | `/api/chat` | Ask a question |
| `POST` | `/api/summary` | Generate the summary |
| `GET` | `/health` | Health and configuration |
| `GET` | `/api/gemini-models` | Models available to your Gemini key |

Loading returns immediately and you poll for progress, because a long video can
take minutes and a normal HTTP request would time out.

---

## Deployment

Live at **https://rahul-youtube-chatbot.netlify.app** — backend on Render,
frontend on Netlify, both free tiers.

The two halves are deployed separately and each needs the other's address,
so the order matters.

**1. Backend (Render).** New Web Service from this repo:

| Setting | Value |
|---|---|
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn main:app --host 0.0.0.0 --port $PORT` |

`$PORT` is literal — Render assigns the port and passes it in. Then add:

| Variable | Value |
|---|---|
| `ALLOW_SERVER_KEYS` | `false` — so visitors spend their own quota, not yours |
| `PYTHON_VERSION` | `3.12.8` |

Do **not** put your own Groq or Gemini keys here; that defeats the
bring-your-own-key design. Check it worked by opening `/health` and
confirming `"allow_server_keys": false`.

**2. Frontend (Netlify).** Import the repo. Leave the build command and
publish directory blank — `netlify.toml` sets them. It also sets
`base = "frontend"`, which stops Netlify finding `requirements.txt` at the
repository root and trying to install the backend's Python packages onto a
static host. Without it the build fails at "Install dependencies".

Set `BACKEND_URL` at the top of `frontend/script.js` to your Render address
and push.

**3. Introduce them.** Back on Render, add:

| Variable | Value |
|---|---|
| `ALLOWED_ORIGINS` | your Netlify address, e.g. `https://my-site.netlify.app` |

`https://`, no trailing slash, exact match. Until this is set the site loads
but every request fails — that is the browser blocking it, not a bug in the
code. Verify with:

```bash
curl -I -X OPTIONS https://your-backend.onrender.com/api/validate-keys \
  -H "Origin: https://your-site.netlify.app" \
  -H "Access-Control-Request-Method: POST"
```

A `200` with an `access-control-allow-origin` header means you are connected.

---

## Known limits

- **Free tiers are slow to wake.** A sleeping backend can take a minute on the
  first request.
- **Usage limits live in memory** and reset when the server restarts.
- **Videos must be public**, and videos without captions need Gemini.
- **Gemini's timestamps drift** by a few seconds; caption timestamps are exact.
- **Deployed, every video takes the slow path.** See below — the single biggest
  difference between running this locally and running it on a server.
- **Very long summaries can time out in the browser** even though the backend
  finishes. Loading has a 30-minute window; summarising does not.
- **The chat can't see the summary panel.** Ask "explain the third point" and
  it's guessing, unless the video happens to number its own points.

### YouTube blocks caption requests from cloud servers

This one is worth understanding, because it makes the deployed app behave
differently from the same code on your laptop.

Getting the transcript has three steps, tried in order:

| | Source | On a laptop | On Render / any cloud host |
|---|---|---|---|
| 1 | YouTube's own captions | Works — seconds | **Blocked** |
| 2 | Supadata (captions via their servers) | Not needed | Works, needs an API key |
| 3 | Gemini watches the video itself | Rarely needed | **Every video ends up here** |

YouTube refuses caption requests coming from data-centre IP addresses. A home
connection is fine; a cloud server is not. So step 1, the fast path, never
succeeds once deployed.

With no `SUPADATA_API_KEY` set, step 2 is skipped too, and **every video falls
through to Gemini** — even videos with perfectly good captions sitting right
there. That path is slower (minutes rather than seconds), spends far more
Gemini quota, and is the one that fails with *"Gemini is overloaded right now"*
when Google is busy.

**How to tell it is happening:** the status line says *"Gemini is watching the
video"* for a video you know has captions.

**The fix, if you want it:** set `SUPADATA_API_KEY` on the server and step 2
takes over. The code already supports it. This deployment deliberately runs
without it and accepts the slower path, so the app needs nothing but a Groq and
a Gemini key.

**Other options:** route caption requests through a residential proxy
(`youtube-transcript-api` supports one), or run the backend somewhere with a
non-data-centre IP. Both add cost or complexity for what is, on a free tier, a
tolerable slowdown.

---

### Ideas not built yet

Streaming answers · persistent storage for limits and history · PDF export ·
user accounts
