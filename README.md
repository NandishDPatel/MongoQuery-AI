# MongoQuery AI

Ask questions about a MongoDB database in plain English and get back a real MongoDB query, ready to run.

MongoQuery AI turns a question such as *"Average review score per product category for sellers in São Paulo"* into a read-only MongoDB query (`find`, `count` or an aggregation pipeline). It shows you the query first and runs it only when you click **Run**. It has two modes:

- **⚡ Normal:** one LLM call with the whole schema goes straight from question to query. Fast and simple.
- **🔀 Hybrid:** checks a **memory** of verified queries first. The same question costs **0 tokens**, and a similar saved question can be reused for 0 tokens too. Otherwise, four agents build the query step by step (intent → collections → columns → query), and you review and edit each step. The agents pick as many collections and columns as the question needs: no fixed number.

Every answer shows exactly how many tokens it used, and the **Token usage** tab compares the two modes.

It runs on the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce): about 100k real, anonymised orders, reshaped into 7 MongoDB collections.

**Stack:** Python · Streamlit · LangChain · Groq (`gpt-oss-120b`) · fastembed (local embeddings) · MongoDB Atlas · Docker · pytest

---

## Contents

- [Screenshots](#screenshots)
- [How it works](#how-it-works)
  - [The big picture](#the-big-picture)
  - [Normal mode](#normal-mode-one-call)
  - [Hybrid mode](#hybrid-mode-memory-then-four-reviewed-steps)
  - [Which mode costs fewer tokens?](#which-mode-costs-fewer-tokens)
  - [Safety net](#safety-net-around-the-llm)
- [Run the app](#run-the-app)
  - [Before you start](#before-you-start)
  - [Method 1: Docker](#method-1-docker)
  - [Method 2: Python virtual environment](#method-2-python-virtual-environment)
- [Using the app](#using-the-app)
- [The data](#the-data)
- [Project structure](#project-structure)
- [Tests](#tests)
- [Limitations](#limitations)

---

## Screenshots

**The two modes.** Pick one above the example questions. Hybrid is the default.

![Mode toggle: Normal and Hybrid](assets/images/hybrid-modes.png)

**Hybrid ⓪, memory:** a question that was verified before is answered from memory: no LLM call, 0 tokens.

![Answered from memory with 0 tokens](assets/images/hybrid-memory.png)

**Hybrid ⓪, a similar saved question:** you choose to reuse its query (0 tokens) or continue with the steps.

![Similar saved question offered for reuse](assets/images/hybrid-similar.png)

**Hybrid ①, intent:** the intent agent restates the question as a precise task and lists its assumptions. You can edit both.

![Step 1: task and assumptions, editable](assets/images/image-03.png)

**Hybrid ②, collections:** a local search shortlists the collections that could be relevant (no tokens), and the agent picks the ones the task needs, with a reason for each. You can add or remove any collection.

![Step 2: shortlist and chosen collections](assets/images/hybrid-step2.png)

**Hybrid ③, columns:** the agent picks the columns the query needs. Add or remove columns, or give more context and re-pick.

![Steps 2 and 3: chosen collections and the column picker](assets/images/image-04.png)

**Hybrid ④, query:** written from the chosen columns only, guided by similar verified examples. Below it: the results, the tokens used and a table of tokens per step.

![Step 4: the query, results and tokens per step](assets/images/hybrid-result.png)

**When MongoDB rejects a query,** **Fix query** sends the error back to the model…

![MongoDB rejects the query, with a Fix query button](assets/images/image-05-error.png)

…and the corrected query runs.

![The fixed query and its results](assets/images/image-06-success.png)

**Normal mode:** one LLM call, straight from the question to the query. The same question as above, asked with **Ask with ⚡ Normal**.

![Normal mode answer with its token count](assets/images/normal-result.png)

**Token usage tab:** average tokens per answered question in each mode, and every question with its route (memory, 4 steps or 1 call).

![Token usage tab comparing the two modes](assets/images/token-usage.png)

**Explore data tab:** collection cards and a schema explorer, built from the metadata files in `data/metadata/`.

![Explore data: collection cards and schema explorer](assets/images/image-02.png)

---

## How it works

### The big picture

```mermaid
flowchart LR
    User(["👤 User"]) -->|question| UI["Streamlit UI<br/>chat + mode toggle"]
    UI -->|"Hybrid: check first"| Mem[("Memory<br/>verified queries")]
    UI --> Agents["LLM agents<br/>Groq gpt-oss-120b"]
    Meta[("Schema metadata<br/>data/metadata/")] -.->|descriptions| Agents
    Mem -.->|similar examples| Agents
    Agents -->|query plan| Check["Checker<br/>safety · fields · dates"]
    Check -->|mongosh query| UI
    UI -->|"👤 Run"| DB[("MongoDB Atlas<br/>Olist")]
    DB -->|"rows (max 100)"| UI
```

1. **The metadata files are the source of truth.** Every collection has a JSON file describing each field: its type, meaning, allowed values and links to other collections. The LLM never sees the data itself, only these descriptions.
2. **Agents write a query *plan*, they never execute anything.** A plan is a small JSON object: the collection, the operation, and a filter or pipeline.
3. **The checker reviews every plan before you see it.** It blocks anything that could write data or run server-side code (`$out`, `$merge`, `$where`, `$function`), turns dates into real BSON dates, and flags fields that don't exist.
4. **Nothing runs until you click Run.** Queries are read-only, time out after 30 seconds and return at most 100 rows.

### Choosing a mode

```mermaid
flowchart TD
    Q["Your question"] --> M{"Mode?"}
    M -->|"⚡ Normal"| N["1 LLM call<br/>question + whole schema"]
    M -->|"🔀 Hybrid"| H{"Memory:<br/>asked before?"}
    H -->|"same question"| Z["Reuse saved query<br/>0 tokens"]
    H -->|"similar question"| O{"👤 Reuse it?"}
    O -->|yes| Z
    O -->|"no, build a new one"| S
    H -->|"nothing similar"| S["4 agents, you review each step<br/>intent → collections → columns → query"]
    N --> R["Query shown → 👤 Run → results"]
    Z --> R
    S --> R
```

### Normal mode: one call

```mermaid
flowchart LR
    Q["Question"] --> W["Query agent<br/>1 LLM call<br/>question + WHOLE schema"]
    W --> C{"Checker"}
    C -->|"unknown field<br/>(retry once)"| W
    C -->|ambiguous| ASK["Asks you a<br/>clarifying question"] -->|your answer| W
    C -->|ok| S["Query shown<br/>in mongosh syntax"]
    S -->|"👤 Run"| DB[("MongoDB")]
    DB -->|rows| R["Results table"]
    DB -->|error| F["👤 Fix query"] --> W
```

The model gets the question and the description of the whole database (about 3,300 tokens) and writes the query in one go. It is quick, and good for straightforward questions like *"How many orders were delivered late in 2018?"*.

### Hybrid mode: memory, then four reviewed steps

```mermaid
flowchart TD
    Q["Question"] --> MEM{"⓪ Memory · local search, 0 tokens<br/>asked and verified before?"}
    MEM -->|"same question"| HIT["Reuse its saved query<br/>0 LLM tokens"]
    MEM -->|"similar question"| OFFER(["👤 Reuse the similar query,<br/>or continue with the steps?"])
    OFFER -->|reuse| HIT
    OFFER -->|continue| A1
    MEM -->|"nothing similar"| A1

    subgraph STEPS["Four agents · you review and can edit after each one"]
        direction TB
        A1["① Intent agent<br/>restates the question as a precise task + assumptions<br/>(asks you if ambiguous, stops if the data doesn't exist)"]
        A1 --> R1(["👤 edit task and assumptions"])
        R1 --> SL["Local search shortlists collections<br/>that could be relevant · 0 tokens"]
        SL --> A2["② Collections agent<br/>picks EVERY collection the task needs: 1 or all"]
        A2 --> R2(["👤 add or remove any collection"])
        R2 --> A3["③ Columns agent<br/>picks every field the query needs"]
        A3 --> R3(["👤 add or remove columns, or add context and re-pick"])
        R3 --> A4["④ Query agent<br/>sees only the chosen columns<br/>+ similar verified examples as a guide"]
    end

    A4 --> SHOW["Checked query shown"]
    HIT --> SHOW
    SHOW -->|"👤 Run"| DB[("MongoDB")]
    DB --> RES["Results + tokens used"]
    RES -->|"👤 Save as verified example"| SAVED[("Memory<br/>next time: 0 tokens")]
```

**⓪ Memory.** The question is first compared with every verified question: 13 hand-checked seed examples in `data/examples/olist_examples.json`, plus every answer you save (`data/examples/learned.json`).

- **Same question** (wording differences such as "Show me the top 10 sellers" vs "top 10 sellers" are ignored): its saved query is reused. No LLM call, 0 tokens. Different years, states or numbers never count as the same question.
- **Similar question** (for example the same question for another year): you see the saved question and choose to reuse its query (0 tokens) or continue with the steps.
- Similar questions are found by meaning with local embeddings ([fastembed](https://github.com/qdrant/fastembed), `bge-small-en-v1.5`, about 70 MB, runs on your machine, no API key).

**① to ④: four agents, with your review between each step.** Each agent sees only what it needs, so each prompt stays small:

| Step | Agent | What the model sees | What it returns | What you can change |
|---|---|---|---|---|
| ① | Intent | Database overview + one-line summary of each collection | A precise task and its assumptions, a clarifying question, or "out of scope" | Edit the task and assumptions, or answer its question |
| ② | Collections | The task + a short summary of each **shortlisted** collection (top-level fields, links) | Every collection the task needs, with a reason for each | Add or remove any collection |
| ③ | Columns | The task + the full field list of the **chosen** collections | Every field the query needs | Add or remove columns; add context and re-pick |
| ④ | Query | The task + **only the chosen columns** + up to 2 similar verified examples | A query plan (find / count / aggregate) | Run it, or Fix it if MongoDB rejects it |

**No fixed number of collections or columns.** The collections agent picks every collection the question needs, whether that is 1 or all 7. The local search before it only drops collections that clearly have nothing to do with the question. That matters on large databases with hundreds of collections, where the agent can't read every summary. You can still add any collection by hand.

**Going back.** Every step has an **Edit** button. Going back to an earlier step clears the later ones, so a query never uses an out-of-date selection.

### Which mode costs fewer tokens?

Every answer shows its exact token count under the query, read from Groq's own usage report for each call: total, number of LLM calls, input and output tokens (including hidden reasoning). In Hybrid mode, a table shows the tokens of each step. The **📊 Token usage** tab adds up the session by mode.

Measured on the Olist database with the real Groq model (`gpt-oss-120b`), each generated query run on MongoDB:

| Question | ⚡ Normal (1 call) | 🔀 Hybrid, new question (4 calls) | 🔀 Hybrid, saved before |
|---|---|---|---|
| How many orders were canceled? | 4,821 ✅ | 6,741 ✅ | **0** (memory) |
| Average review score per product category for sellers in São Paulo state | 5,129 ❌ *0 rows: wrong answer* | 7,740 ✅ 73 rows | **0** |
| English names of the 5 best-selling product categories | 4,987 ✅ | 6,858 ✅ | **0** |
| Customers who ordered more than 3 times and live in RJ | 4,897 ✅ | 6,741 ✅ | **0** |
| For each month of 2017: revenue, orders and % late deliveries | 4,781 ✅ | 7,458 ✅ | **0** |
| What's the weather in Lisbon today? (not in the data) | 4,819 | 2,273 (stops at step ①) | – |

Hybrid's tokens for a new question, step by step: intent ~2,300–2,500 · collections ~900–1,100 · columns ~800–1,600 · query ~2,100–3,100.

- **Normal** always sends the whole database description, about 3,300 input tokens, whatever the question. It is the cheaper choice for a **new** question on a small database like this one.
- **Hybrid** costs about 40% more for a new question (4 calls instead of 1), but you see and can correct every decision. In the test above, that caught a multi-collection question that Normal silently got wrong. A question that was saved before costs **0 tokens**.
- **As the database grows**, Normal's single prompt grows with every collection, while each Hybrid step reads only what it needs: summaries of the shortlisted collections, then only the chosen collections, then only the chosen columns. With hundreds of collections, Hybrid is the only one that fits.

### Safety net around the LLM

| Problem | What happens |
|---|---|
| The query tries to write or run code (`$out`, `$merge`, `$where`, `$function`, …) | Rejected; never shown or run |
| It uses a field that doesn't exist (or wasn't chosen) | The model is asked once to fix it; if it's still there, you see a warning |
| It writes dates as text | Dates are written as `{"$date": "2018-01-01T00:00:00Z"}` and converted to real BSON dates |
| The JSON is broken (e.g. a stray `}` in a long pipeline) | Repaired automatically, then checked like any other query |
| MongoDB rejects the query | The error is shown, and **Fix query** sends it back to the model |
| Groq rate limit | A message that says which limit was hit (per minute or per day) and how long to wait; no tokens are counted |

---

## Run the app

### Before you start

You need two things, and both have free tiers:

1. **A MongoDB connection string.** The easiest option is a free [MongoDB Atlas](https://www.mongodb.com/cloud/atlas/register) cluster (M0). The data uses about 95 MB of the 512 MB free tier.
   - In Atlas: **Database → Connect → Drivers**, then copy the `mongodb+srv://…` string and put your password in it.
   - Under **Network Access**, allow your IP address.
2. **A Groq API key** from [console.groq.com/keys](https://console.groq.com/keys).

Clone the repo and create your `.env` file:

```bash
git clone https://github.com/NandishDPatel/MongoQuery-AI.git
cd MongoQuery-AI
cp .env.example .env
```

Open `.env` and fill in:

```ini
MONGODB_CONNECTION_STRING=mongodb+srv://<user>:<password>@<cluster>.mongodb.net/
GROQ_KEY=gsk_...
# Optional
# MONGODB_DB_NAME=Olist
# GROQ_MODEL=openai/gpt-oss-120b
```

> `.env` is in `.gitignore`. Never commit it.

Then choose **one** of the two methods below.

### Method 1: Docker

Requires [Docker Desktop](https://www.docker.com/products/docker-desktop/), installed and running. You don't need to install Python.

```bash
# 1. Load the Olist data into MongoDB (first time only, takes about 4 minutes)
docker compose run --build --rm mongoquery-ai python scripts/import_olist.py

# 2. Start the app
docker compose up --build
```

Open **http://localhost:8501**.

```bash
# Stop the app
docker compose down
```

> **MongoDB running on your own machine** instead of Atlas? Inside Docker, use `mongodb://host.docker.internal:27017` instead of `localhost`.

### Method 2: Python virtual environment

Requires **Python 3.11 or 3.12**. Python 3.13 doesn't work yet: `langchain-community` 0.0.29 needs `numpy<2`, which has no Python 3.13 builds. Check your version with `python3 --version`. On macOS you can install 3.12 with `brew install python@3.12`, or download it from [python.org](https://www.python.org/downloads/).

```bash
# 1. Create and activate a virtual environment
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies and the app's own package
pip install -r requirements.txt
pip install -e .

# 3. Load the Olist data into MongoDB (first time only, takes about 4 minutes)
python scripts/import_olist.py

# 4. Start the app
streamlit run app.py
```

Open **http://localhost:8501**. Stop it with `Ctrl+C`, and leave the virtual environment with `deactivate`.

> The import replaces the Olist collections if they already exist. Use `python scripts/import_olist.py --dry-run` to build the documents without writing anything, or `--db <name>` to load them into another database.

> The first Hybrid question takes a few extra seconds: the embedding model (about 70 MB) is downloaded once into `.cache/`.

---

## Using the app

1. Pick a mode above the examples: **⚡ Normal** or **🔀 Hybrid** (the default).
2. Type a question in the box at the top, or click one of the example chips.
3. In Hybrid mode, follow the steps: check the task, the collections and the columns, and click **Continue** each time. If a similar question was saved before, you can reuse its query instead.
4. Read the generated query, then click **▶ Run query**.
5. Check the token count under the answer. Use **Ask with …** to ask the same question in the other mode and compare.
6. If the answer is right, click **Save as verified example**. Hybrid mode will answer the same question from memory next time, for 0 tokens.
7. Open the **📊 Token usage** tab to compare the modes: average tokens per answered question, LLM calls, and input and output tokens.

**Questions to try in Normal mode**

- *How many orders were delivered late in 2018?*
- *Average delivery days by customer state*
- *Monthly revenue in 2017*
- *1-star reviews that mention 'atraso'* (review text is in Portuguese; *atraso* means "delay")

**Questions to try in Hybrid mode**

- *How many orders were canceled?* (a seed example: answered from memory, 0 tokens)
- *Revenue by customer state in 2017* (similar to a saved 2018 question: you are offered its query)
- *Who are our best customers in Rio?* (ambiguous on purpose: the intent agent asks whether you mean the city or the state)
- *Average review score per product category for sellers in São Paulo state* (needs several collections)
- *For each month of 2017, show revenue, number of orders and the percentage of late deliveries*

> Groq's free tier allows 8,000 tokens per minute and 200,000 tokens per day for each model. That's roughly 1–2 Normal questions or one Hybrid question a minute. If you hit a limit, the app tells you which one and how long to wait. Questions answered from memory always work.

---

## The data

The 9 relational Olist CSVs (in `data/olist/raw/`) are reshaped by `scripts/import_olist.py` into 7 document collections. Each order **embeds** its items, payments and review, and common figures are **precomputed**, so many questions need only one collection and no joins.

```mermaid
erDiagram
    customers ||--o{ orders : "customer_unique_id"
    orders ||--|{ items : "embeds"
    orders ||--|{ payments : "embeds"
    orders ||--o| review : "embeds"
    items }o--|| products : "product_id"
    items }o--|| sellers : "seller_id"
    products }o--|| categories : "category = name"
    orders ||--o| reviews : "order_id (copy with context)"
    geolocation ||--o{ customers : "zip_code_prefix"
```

| Collection | Documents | What's in it |
|---|---|---|
| `orders` | 99,441 | status, purchase and delivery dates, `delivery_days`, `is_late`, totals, categories; embedded `items[]`, `payments[]`, `review` |
| `customers` | 96,096 | location, `order_count`, `total_spent`, first and last order, average review score |
| `products` | 32,951 | category, size and weight, `times_sold`, average price and review score |
| `sellers` | 3,095 | location, items and orders sold, `revenue`, average review score |
| `reviews` | 98,673 | score, Portuguese title and comment, plus order context (state, categories, sellers, `is_late`) |
| `categories` | 73 | English and Portuguese names, product count |
| `geolocation` | 19,015 | one GeoJSON point per postcode prefix (2dsphere index) |

Dates are real BSON dates, and money is in Brazilian reals (BRL).

**Schema metadata.** `data/metadata/` describes all of this for the agents and for the **Explore data** tab:

- `database.json`: overview, shared conventions (ID format, dates, currency, the exact category names, state codes) and the list of collections.
- One file per collection (`orders.json`, `customers.json`, …): every field with its type, description, example and allowed values (nested fields included), the primary key, links to other collections, and example questions.

To point the app at a different database, describe it in `data/metadata/` in the same format. The agents need no code changes.

---

## Project structure

```
MongoQuery-AI/
├── app.py                          # Streamlit entry point
├── src/mongoquery/
│   ├── config.py                   # Settings from .env, project paths
│   ├── metadata.py                 # Loads data/metadata/, builds full or trimmed schema text for prompts
│   ├── llm/
│   │   ├── prompts.py              # One system prompt per agent
│   │   ├── agents.py               # Intent, collections, columns and query agents
│   │   ├── client.py               # Groq chat model, JSON replies, retries, rate-limit messages
│   │   └── usage.py                # Exact token counting per call
│   ├── retrieval/
│   │   ├── embedder.py             # Local text embeddings (fastembed)
│   │   ├── memory.py               # Verified examples: same-question match and similar-question search
│   │   └── shortlist.py            # Shortlists collections relevant to a question (no fixed number)
│   ├── query/
│   │   ├── plan.py                 # Parse and check query plans: safety, fields, dates, JSON repair
│   │   └── shell.py                # Render a plan as a mongosh command
│   ├── db/                         # MongoDB connection and read-only execution
│   ├── services/
│   │   ├── pipeline.py             # Runs each step; records time and tokens; turns failures into messages
│   │   └── hybrid.py               # Hybrid mode's memory check
│   └── ui/
│       ├── app.py                  # Page layout, sidebar, Explore data tab
│       ├── chat.py                 # Chat, mode toggle, memory offers, step review screens, tokens per answer
│       └── usage.py                # Token usage tab: comparison of the modes
├── scripts/import_olist.py         # CSV → MongoDB documents
├── data/
│   ├── metadata/                   # Schema descriptions (the agents' only view of the data)
│   ├── examples/                   # Verified question → query pairs (seed set + the ones you save)
│   └── olist/raw/                  # Olist CSVs
├── tests/                          # pytest suite (no network needed)
├── assets/                         # CSS and README screenshots
├── .streamlit/config.toml          # Theme
├── Dockerfile, docker-compose.yml
└── requirements.txt, requirements-dev.txt, pyproject.toml
```

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The suite needs no network connection, Groq key or Atlas cluster:

- **Agents** are tested with a scripted fake LLM: what each prompt contains, and how bad replies, invalid JSON and rate limits are handled. The collections agent may pick one collection, all of them, or none.
- **Query execution** runs against `mongomock`, an in-memory MongoDB.
- **Query checking** covers unsafe operators, date conversion, unknown fields, JSON repair and mongosh rendering.
- **Metadata** tests check that the files are well-formed and every link points at a described field.
- **Hybrid mode** is tested with a deterministic fake embedder: same-question memory hits, similar-question offers, saving examples, the collection shortlist, and examples reaching the query agent.
- **Token counting** tests check totals, nested steps, retries, and that failed attempts are counted too.

Beyond the unit tests, both modes were checked end to end against the real Groq model and the Atlas database (the token table above), and the UI was clicked through in a browser: memory hits, similar-question offers, all four Hybrid steps, Edit, Save, Ask with, and the Token usage tab.

---

## Limitations

- **Rate limit:** Groq's free tier allows roughly one Hybrid question a minute.
- **Some token counts are estimates:** when Groq rejects a reply as invalid JSON, it sends no usage report; the app repairs the reply and estimates that call's input from the prompt length (marked **≈**).
- **Usage history is per session:** the Token usage tab resets when the browser session ends.
- **No follow-ups:** each question is answered on its own; it can't build on the previous answer yet.
- **Results capped:** at most 100 rows are shown, though `count` and aggregations still cover all the data.
- **Accuracy not yet scored:** there's no benchmark of questions with known answers comparing the two modes yet.

---

**Data credit:** [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) by Olist, licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
