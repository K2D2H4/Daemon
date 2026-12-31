-- Daemon storage contract.
--
-- Markdown files under memory/ and persona/ are the SOURCE OF TRUTH.
-- This database holds (a) metadata the model must not be able to forge in prose
-- and (b) regenerable search indexes. Deleting this file must never lose user
-- data: it is rebuilt from the markdown. See docs/PLAN.md 4.2.
--
-- Verified against SQLite 3.45.3 (Python 3.13 stdlib): STRICT, FTS5, json1 all OK.
--
-- Conventions
--   * Timestamps are TEXT, ISO-8601 UTC with 'Z' ('2026-08-03T07:14:00Z').
--   * Booleans are INTEGER 0/1.
--   * Every table that the model can cause writes to carries provenance columns.
--   * Milestone markers below say when a table starts being used; create them
--     all up front so later milestones never need a migration that rewrites
--     earlier rows.

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS schema_version (
    version     INTEGER NOT NULL,
    applied_at  TEXT    NOT NULL
) STRICT;

-- ---------------------------------------------------------------------------
-- M1a: conversation log mirror
-- ---------------------------------------------------------------------------
-- The markdown file memory/log/YYYY-MM-DD.md is the original. This table is a
-- mirror that exists so FTS5 recall (M1b) and reflection (M2) can query
-- efficiently. It is rebuildable from the markdown.

CREATE TABLE IF NOT EXISTS messages (
    id            INTEGER PRIMARY KEY,
    ts            TEXT    NOT NULL,
    role          TEXT    NOT NULL CHECK (role IN ('user', 'assistant')),
    content       TEXT    NOT NULL,

    -- provenance (docs/PLAN.md 4.2) -----------------------------------------
    origin        TEXT    NOT NULL CHECK (origin IN ('owner', 'agent', 'untrusted', 'system')),
    session_kind  TEXT    NOT NULL CHECK (session_kind IN ('interactive', 'voice', 'proactive', 'reflection')),
    modality      TEXT    NOT NULL CHECK (modality IN ('text', 'voice')),

    channel       TEXT    NOT NULL,
    sender_id     TEXT,
    log_file      TEXT    NOT NULL,   -- relative path of the markdown original
    recalled      INTEGER NOT NULL DEFAULT 0,
                  -- 1 = this row was surfaced by recall. Still written, no longer
                  -- read (2026-08-05): it used to exclude the row from reflection
                  -- permanently, which removed 29 of 38 messages on a real day and
                  -- prevented no loop - recall's hits are injected as a system
                  -- block and are never rows. See Store.messages_for_day.

    -- The channel's own id for this message (a Telegram update_id). Telegram
    -- only confirms an update on the *next* getUpdates, so a restart in that
    -- window re-delivers it; without a dedup key the append-only markdown would
    -- gain a duplicate on an ordinary restart, with nothing to reconcile it by.
    external_id   TEXT,

    -- 1 = provenance was inferred by rebuilding from the markdown, not observed
    -- when the message arrived. The markdown deliberately carries no provenance
    -- (it lives in columns so a model cannot forge it), so a rebuild has to
    -- guess, and reflection must be able to tell a guess from a fact.
    reindexed     INTEGER NOT NULL DEFAULT 0,

    -- v10 (docs/adr/0022): the door. `origin` says whose turn this claims to be;
    -- `quality` says whether it is fit to become evidence. Voice rows are stamped
    -- origin='owner' whatever the microphone heard - measured on the live log,
    -- 126 of 731 voice user rows hold no Hangul, and two business meetings are
    -- stored as the owner speaking. 'ambient' = speech the daemon overheard,
    -- 'noise' = not speech addressed to anyone. A label, never a deletion: the
    -- row and its markdown stay (non-negotiable 1), readers filter on it.
    -- `quality_by` makes an owner's flip sticky - the classifier never overrides
    -- a row the owner labelled.
    --
    -- These three follow everything older in the table, and must: an existing
    -- file gains them through ALTER TABLE ADD COLUMN, which appends.
    quality        TEXT   NOT NULL DEFAULT 'ok' CHECK (quality IN ('ok', 'ambient', 'noise')),
    quality_reason TEXT,              -- short machine reason: 'no_hangul', 'meeting_session'
    quality_by     TEXT   NOT NULL DEFAULT 'classifier' CHECK (quality_by IN ('classifier', 'owner')),

    -- v12 (docs/adr/0028): which conversation this row belongs to - one voice
    -- session, or one stretch of typed conversation with no long quiet in it
    -- (daemon/memory/sessions.py). 't…' typed, 'v…' voice, 'r…' a guess made from
    -- the gaps after a rebuild: the markdown keeps no session, as it keeps no
    -- origin. NULL for every row older than v12 and for a row that belongs to no
    -- session. Last for the same reason as `quality`: ADD COLUMN appends.
    session_id     TEXT
) STRICT;

CREATE INDEX IF NOT EXISTS idx_messages_ts ON messages (ts);
CREATE INDEX IF NOT EXISTS idx_messages_kind ON messages (session_kind, ts);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages (session_id, ts);
CREATE UNIQUE INDEX IF NOT EXISTS idx_messages_external
    ON messages (channel, external_id) WHERE external_id IS NOT NULL;

-- Where each channel's inbound stream got to. Written only after a message has
-- been fully handled: saving on receipt would trade duplicates for silent loss,
-- and losing what the user said is the worse failure.
CREATE TABLE IF NOT EXISTS channel_cursor (
    channel     TEXT    PRIMARY KEY,
    offset_at   INTEGER NOT NULL,
    updated_at  TEXT    NOT NULL
) STRICT;

CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5 (
    content,
    content = 'messages',
    content_rowid = 'id',
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts (rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts (messages_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages BEGIN
    INSERT INTO messages_fts (messages_fts, rowid, content) VALUES ('delete', old.id, old.content);
    INSERT INTO messages_fts (rowid, content) VALUES (new.id, new.content);
END;

-- ---------------------------------------------------------------------------
-- v12: action records - what the daemon did on an owner's turn (docs/adr/0028)
-- ---------------------------------------------------------------------------
-- The mirror of the `action` records in memory/log/YYYY-MM-DD.md, rebuildable
-- from them like `messages` is. Not `tool_calls`: that table is the audit, lives
-- only here and cannot be rebuilt (CONTRACTS 12); this one exists so that what
-- was done can be found again and can support a memory, which has to rest on
-- the markdown (CONTRACTS 1).
--
-- A table of its own rather than a third `messages.role`. Every query that
-- reads `messages` today means "something that was said", and each of them
-- would have had to learn to leave an action out or count it as the owner's
-- words; and widening that CHECK is a rebuild of the table `embeddings`
-- cascades from.
--
-- `arguments` is what the model sent, after secrets are masked. `result` is a
-- short summary kept for continuity and nothing else: it is not evidence for a
-- memory and is not indexed below. `outside` = 1 when the tool brings in text
-- the owner did not write (`brings_outside_content`); a session holding such a
-- row has read outside text. `reindexed` = 1 means the row was rebuilt from the
-- markdown, so `outside` and `session_kind` are guesses - as on `messages`.

CREATE TABLE IF NOT EXISTS actions (
    id            INTEGER PRIMARY KEY,
    ts            TEXT    NOT NULL,
    tool          TEXT    NOT NULL,
    arguments     TEXT    NOT NULL CHECK (json_valid(arguments)),
    result        TEXT    NOT NULL DEFAULT '',
    ok            INTEGER NOT NULL CHECK (ok IN (0, 1)),
    outside       INTEGER NOT NULL DEFAULT 0 CHECK (outside IN (0, 1)),
    session_id    TEXT,
    -- The same vocabularies as `messages`: an action happened on a turn, and a
    -- turn's surface is one of these.
    session_kind  TEXT    NOT NULL CHECK (session_kind IN ('interactive', 'voice', 'proactive', 'reflection')),
    modality      TEXT    NOT NULL CHECK (modality IN ('text', 'voice')),
    channel       TEXT    NOT NULL,
    log_file      TEXT    NOT NULL,
    reindexed     INTEGER NOT NULL DEFAULT 0 CHECK (reindexed IN (0, 1))
) STRICT;

CREATE INDEX IF NOT EXISTS idx_actions_session ON actions (session_id, ts);

CREATE VIRTUAL TABLE IF NOT EXISTS actions_fts USING fts5 (
    tool,
    arguments,
    content = 'actions',
    content_rowid = 'id',
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS actions_ai AFTER INSERT ON actions BEGIN
    INSERT INTO actions_fts (rowid, tool, arguments) VALUES (new.id, new.tool, new.arguments);
END;
CREATE TRIGGER IF NOT EXISTS actions_ad AFTER DELETE ON actions BEGIN
    INSERT INTO actions_fts (actions_fts, rowid, tool, arguments)
        VALUES ('delete', old.id, old.tool, old.arguments);
END;
CREATE TRIGGER IF NOT EXISTS actions_au AFTER UPDATE ON actions BEGIN
    INSERT INTO actions_fts (actions_fts, rowid, tool, arguments)
        VALUES ('delete', old.id, old.tool, old.arguments);
    INSERT INTO actions_fts (rowid, tool, arguments) VALUES (new.id, new.tool, new.arguments);
END;

-- ---------------------------------------------------------------------------
-- Onboarding: channel pairing
-- ---------------------------------------------------------------------------
-- How the owner's channel id gets known without anyone copying a numeric id by
-- hand. An unknown sender's first DM is dropped and answered with a short code;
-- the owner approves that code from the terminal, and the id is captured from
-- the message rather than typed.
--
-- The shape follows OpenClaw's, which has the security details already worked
-- out: 8 uppercase characters with the ambiguous ones (0O1I) left out, roughly an
-- hour of validity, one code per sender per hour, and at most a few pending
-- requests at a time so the code cannot be guessed by volume. Approval is
-- per-sender and grants nothing else.
--
-- Unlike everything else in this file these rows are NOT rebuildable from the
-- markdown: they are the allowlist. Losing them means pairing again, which is
-- recoverable, so the file stays a rebuildable index in spirit.

CREATE TABLE IF NOT EXISTS channel_pairing (
    channel     TEXT    NOT NULL,
    sender_id   TEXT    NOT NULL,
    code        TEXT,                -- NULL once approved; the code is spent
    state       TEXT    NOT NULL CHECK (state IN ('pending', 'approved')),
    created_at  TEXT    NOT NULL,
    expires_at  TEXT,                -- pending only
    approved_at TEXT,
    -- The first approval bootstraps the owner. Recorded so it can only happen
    -- once: later approvals add a guest, they do not hand over ownership.
    is_owner    INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (channel, sender_id)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_pairing_pending ON channel_pairing (channel, state, expires_at);
CREATE UNIQUE INDEX IF NOT EXISTS idx_pairing_code
    ON channel_pairing (channel, code) WHERE code IS NOT NULL;

-- ---------------------------------------------------------------------------
-- M1b: vector index for recall
-- ---------------------------------------------------------------------------
-- Vectors are stored as raw float32 BLOBs and searched by brute force in numpy,
-- deliberately *not* through a sqlite extension. Measured on this project's
-- target machine: 0.18 ms per query over 10k messages, 1.07 ms over 50k - far
-- inside the voice latency budget at one person's scale. An extension would buy
-- nothing here and cost portability: this very Python build ships with
-- enable_load_extension disabled, so sqlite-vec cannot load at all, and the same
-- failure would hit anyone self-hosting on such a build.
--
-- Regenerable like every other index: drop the rows and re-embed from the
-- markdown. `model` and `dim` are recorded so a model change invalidates only
-- its own rows instead of silently mixing vector spaces.
--
-- Measured afterwards, and worth knowing before optimising the wrong thing: the
-- vector lane is the cheap half. At 10k messages it costs 0.22 ms against the
-- FTS5 lane's 1.9 ms, and at 50k it is 1.29 ms against 9.1 ms - a six-term OR of
-- common tokens is simply more work than one matmul. Both stay far inside the
-- voice budget. What actually dominates Lane 1 is neither: the embedder round
-- trip for the query is ~117 ms, almost all of it fixed overhead rather than
-- inference (see docs/PLAN.md 4.3.1).

CREATE TABLE IF NOT EXISTS embeddings (
    message_id  INTEGER PRIMARY KEY REFERENCES messages (id) ON DELETE CASCADE,
    model       TEXT    NOT NULL,
    dim         INTEGER NOT NULL,
    vector      BLOB    NOT NULL,   -- float32, L2-normalised
    created_at  TEXT    NOT NULL
) STRICT;

CREATE INDEX IF NOT EXISTS idx_embeddings_model ON embeddings (model);

-- ---------------------------------------------------------------------------
-- M1b/M2: curated memory tier
-- ---------------------------------------------------------------------------
-- Small, always injected at session start, gated writes. Body lives in
-- memory/core.md; this table holds the metadata used for recall scoring.
-- Recall score = hybrid similarity x exp recency decay (30d half-life) x importance.

CREATE TABLE IF NOT EXISTS memory_entries (
    id                INTEGER PRIMARY KEY,
    body              TEXT    NOT NULL,
    importance        INTEGER NOT NULL DEFAULT 5 CHECK (importance BETWEEN 1 AND 10),
    trigger_phrases   TEXT    NOT NULL DEFAULT '[]' CHECK (json_valid(trigger_phrases)),

    origin            TEXT    NOT NULL CHECK (origin IN ('owner', 'agent', 'untrusted', 'system')),
    session_kind      TEXT    NOT NULL CHECK (session_kind IN ('interactive', 'voice', 'proactive', 'reflection')),
    modality          TEXT    NOT NULL DEFAULT 'text' CHECK (modality IN ('text', 'voice')),
    created_at        TEXT    NOT NULL,
    updated_at        TEXT    NOT NULL,

    -- New facts with the same key retire the old row instead of piling up a
    -- contradiction ("has a girlfriend" / "does not"). docs/PLAN.md 4.4.
    supersession_key  TEXT,
    -- 'retired' = replaced or withdrawn, 'expired' = aged out (v10). Neither is
    -- ever injected; neither is ever deleted. Since docs/adr/0022 a row may leave
    -- 'active' with no successor, so `superseded_by` can be NULL on a retired row.
    -- 'pending' (v12, docs/adr/0028) = remembered during a session that had read
    -- text the owner did not write: stored, not injected, and holding no
    -- supersession key, until the session's pass promotes or retires it.
    status            TEXT    NOT NULL DEFAULT 'active'
                      CHECK (status IN ('active', 'retired', 'expired', 'pending')),
    superseded_by     INTEGER REFERENCES memory_entries (id),

    source_file       TEXT,
    source_anchor     TEXT,

    -- v10 (docs/adr/0022): facts that know their age and cite their source.
    -- Columns only, like importance and supersession_key above: core.md shows a
    -- stamp for a human to read, and `rebuild` strips it and never reads it back,
    -- so a hand-edited date cannot expire a fact (non-negotiable 3). A rebuild
    -- therefore restores a body with kind NULL - treated as an unconfirmed state.
    --
    -- 'event' is deliberately not a kind: something that happened once belongs
    -- to the episodic log, not to the tier injected into every turn.
    --
    -- 'instruction' (v12, docs/adr/0028) is a standing instruction: "앞으로 이렇게
    -- 해 줘". Not a fact about the owner, so it is not aged, and every reader of
    -- "the facts" leaves it out (Store.active_entries).
    kind              TEXT    CHECK (kind IS NULL OR kind IN ('trait', 'state', 'instruction')),
    observed_at       TEXT,   -- when the supporting message was said
    last_confirmed_at TEXT,   -- last time a message re-supported it
    valid_until       TEXT,   -- optional hard end, a LOCAL date 'YYYY-MM-DD' (a flight, a deadline)
    evidence          TEXT    NOT NULL DEFAULT '[]' CHECK (json_valid(evidence)),
                      -- messages.id that support it: owner-origin, quality='ok'
    source            TEXT    NOT NULL DEFAULT 'conversation' CHECK (source IN (
                          'conversation', 'gmail', 'slack', 'calendar', 'owner_correction'
                      )),
    status_reason     TEXT,   -- why it left 'active', for the history view
    status_by         TEXT,   -- what moved it: reflection, consolidation, the owner

    -- v12 (docs/adr/0028). Columns only, like the v10 ones above.
    --
    -- `route` is which write path stored the row: the `remember` tool during a
    -- conversation, the pass that runs when a session ends, or the nightly pass.
    -- A different axis from `source`, which says where the *words* came from
    -- (conversation, gmail, slack ...): a fact from a mail could arrive by any of
    -- the three.
    route             TEXT    NOT NULL DEFAULT 'nightly'
                      CHECK (route IN ('remember', 'session', 'nightly')),
    session_id        TEXT,   -- the conversation it was stored in or drawn from
    evidence_actions  TEXT    NOT NULL DEFAULT '[]' CHECK (json_valid(evidence_actions)),
                      -- actions.id whose *arguments* fill in what the owner's words
                      -- point at. A different id space from `evidence`.
    quote             TEXT,   -- the owner's words it rests on, verbatim, for the admin
    no_mention        INTEGER NOT NULL DEFAULT 0 CHECK (no_mention IN (0, 1)),
                      -- 1 = still remembered, never brought up first
    replaces          INTEGER REFERENCES memory_entries (id)
                      -- on a 'pending' row: the fact to retire when it becomes active
) STRICT;

CREATE INDEX IF NOT EXISTS idx_memory_active ON memory_entries (status, updated_at);
CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_supersession
    ON memory_entries (supersession_key) WHERE status = 'active' AND supersession_key IS NOT NULL;

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5 (
    body,
    content = 'memory_entries',
    content_rowid = 'id',
    tokenize = 'unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS memory_ai AFTER INSERT ON memory_entries BEGIN
    INSERT INTO memory_fts (rowid, body) VALUES (new.id, new.body);
END;
CREATE TRIGGER IF NOT EXISTS memory_ad AFTER DELETE ON memory_entries BEGIN
    INSERT INTO memory_fts (memory_fts, rowid, body) VALUES ('delete', old.id, old.body);
END;
CREATE TRIGGER IF NOT EXISTS memory_au AFTER UPDATE ON memory_entries BEGIN
    INSERT INTO memory_fts (memory_fts, rowid, body) VALUES ('delete', old.id, old.body);
    INSERT INTO memory_fts (rowid, body) VALUES (new.id, new.body);
END;

-- ---------------------------------------------------------------------------
-- M2: entity notes (episodic tier metadata)
-- ---------------------------------------------------------------------------
-- Body lives in memory/entities/{name}.md, written only by the AI, wiki-linked
-- with [[name]] so Obsidian/Logseq can render the graph for free.

CREATE TABLE IF NOT EXISTS entities (
    id           INTEGER PRIMARY KEY,
    name         TEXT    NOT NULL UNIQUE,
    kind         TEXT,                -- person / pet / organization / project / place /
                                      -- topic, and the reserved self / assistant
    file         TEXT    NOT NULL,
    created_at   TEXT    NOT NULL,
    updated_at   TEXT    NOT NULL,
    mention_count INTEGER NOT NULL DEFAULT 0,

    -- v10 (docs/adr/0022). A merged duplicate is not deleted: the loser row
    -- stays, points at the winner, and its name becomes one of the winner's
    -- aliases ('UJET.cx' -> 'UJET'). Last in the table for the same reason as
    -- messages.quality: an existing file gains them by ALTER TABLE ADD COLUMN.
    merged_into  INTEGER REFERENCES entities (id),
    aliases      TEXT    NOT NULL DEFAULT '[]' CHECK (json_valid(aliases))
) STRICT;

CREATE TABLE IF NOT EXISTS entity_links (
    src_id  INTEGER NOT NULL REFERENCES entities (id) ON DELETE CASCADE,
    dst_id  INTEGER NOT NULL REFERENCES entities (id) ON DELETE CASCADE,
    PRIMARY KEY (src_id, dst_id)
) STRICT;

-- ---------------------------------------------------------------------------
-- M2: persona observations (append-only) - THE LOG CLOCK
-- ---------------------------------------------------------------------------
-- Lit early on purpose: persona evolution needs ~2 weeks of accumulated real
-- observations before it can be judged, and that wall-clock time cannot be
-- compressed. Extraction is retroactive over messages, so the earlier the log
-- exists the earlier this can be backfilled. docs/PLAN.md 8.1.
-- Never UPDATE or DELETE rows here.

CREATE TABLE IF NOT EXISTS observations (
    id            INTEGER PRIMARY KEY,
    body          TEXT    NOT NULL,   -- "shorter messages in the morning land better"
    created_at    TEXT    NOT NULL,
    observed_from TEXT    NOT NULL,   -- ISO date range of the source messages
    modality      TEXT    NOT NULL DEFAULT 'text' CHECK (modality IN ('text', 'voice')),
    origin        TEXT    NOT NULL DEFAULT 'agent' CHECK (origin IN ('owner', 'agent', 'untrusted', 'system')),
    confidence    REAL    NOT NULL DEFAULT 0.5 CHECK (confidence BETWEEN 0 AND 1),
    consumed_by   INTEGER REFERENCES persona_rules (id)
) STRICT;

CREATE INDEX IF NOT EXISTS idx_observations_unconsumed ON observations (consumed_by, created_at);

-- ---------------------------------------------------------------------------
-- M4: persona rules
-- ---------------------------------------------------------------------------
-- Body is mirrored into persona/learned.md (AI-owned). persona/seed.md is
-- human-owned and never represented here - that asymmetry IS the anchor.
-- docs/PLAN.md 5.1.
-- Rate limits live in config: max active rules, max added per cycle.

CREATE TABLE IF NOT EXISTS persona_rules (
    id           INTEGER PRIMARY KEY,
    body         TEXT    NOT NULL,
    created_at   TEXT    NOT NULL,
    status       TEXT    NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'retired')),
    retired_at   TEXT,
    retired_why  TEXT,
    supersession_key TEXT,
    evidence     TEXT    NOT NULL DEFAULT '[]' CHECK (json_valid(evidence)),
                 -- observation ids this rule was derived from, for the diff diary

    -- v11 (docs/adr/0024). Columns, not headings in learned.md (CONTRACTS 3).
    -- Added columns go last: `ALTER TABLE ADD COLUMN` appends them.
    scope        TEXT    NOT NULL DEFAULT 'persona'
                 CHECK (scope IN ('persona', 'proactive')),
    origin       TEXT    NOT NULL DEFAULT 'agent' CHECK (origin IN ('owner', 'agent'))
) STRICT;

CREATE INDEX IF NOT EXISTS idx_persona_active ON persona_rules (status, created_at);

-- ---------------------------------------------------------------------------
-- M3: proactivity - THE LABEL CLOCK
-- ---------------------------------------------------------------------------
-- Candidates are generated deterministically with ZERO model calls, then pass a
-- deterministic gate, and only then does one LLM call decide whether to speak.
-- Silence is the default. docs/PLAN.md 6.1.

CREATE TABLE IF NOT EXISTS proactive_candidates (
    id            INTEGER PRIMARY KEY,
    kind          TEXT    NOT NULL CHECK (kind IN (
                      'open_loop',      -- A: unfinished context, due
                      'emotional',      -- B: emotional follow-up
                      'silence',        -- C: quiet too long
                      'pattern_time',   -- D: usual talking hour, nothing today
                      'association',    -- E: old memory strongly linked to recent context
                      'topic',          -- F: something they care about, gone quiet
                      'calendar'        -- G: an event on their calendar, about to start
                  )),
    reason        TEXT    NOT NULL,     -- human-readable, goes into the LLM prompt
    payload       TEXT    NOT NULL DEFAULT '{}' CHECK (json_valid(payload)),
    created_at    TEXT    NOT NULL,
    due_at        TEXT,
    expires_at    TEXT,

    state         TEXT    NOT NULL DEFAULT 'pending' CHECK (state IN (
                      'pending', 'armed', 'fired', 'done', 'cancelled', 'expired'
                  )),
    fire_count    INTEGER NOT NULL DEFAULT 0,
    fire_budget   INTEGER NOT NULL DEFAULT 1,
    cooldown_secs INTEGER NOT NULL DEFAULT 86400,
    last_fired_at TEXT
) STRICT;

CREATE INDEX IF NOT EXISTS idx_candidates_due ON proactive_candidates (state, due_at);

CREATE TABLE IF NOT EXISTS proactive_utterances (
    id             TEXT    PRIMARY KEY,   -- uuid; echoed back by the label button
    candidate_id   INTEGER REFERENCES proactive_candidates (id),
    kind           TEXT    NOT NULL,
    text           TEXT    NOT NULL,
    spoken_at      TEXT    NOT NULL,
    route          TEXT    NOT NULL CHECK (route IN ('local_speaker', 'telegram', 'both')),

    -- deterministic gate readings at decision time, so a bad call can be
    -- diagnosed later instead of guessed at
    gate_snapshot  TEXT    NOT NULL DEFAULT '{}' CHECK (json_valid(gate_snapshot)),

    label          TEXT    CHECK (label IN ('good', 'bad')),
    labeled_at     TEXT,
    responded      INTEGER NOT NULL DEFAULT 0,

    -- v11 (docs/adr/0024): how a message landed and what it was about
    outcome        TEXT    CHECK (outcome IS NULL OR outcome IN ('replied', 'ignored', 'stopped')),
    reply_latency_s INTEGER,
    grounds        TEXT    NOT NULL DEFAULT '[]' CHECK (json_valid(grounds)),
    observed       INTEGER NOT NULL DEFAULT 0   -- written to `observations` already
) STRICT;

CREATE INDEX IF NOT EXISTS idx_utterances_label ON proactive_utterances (spoken_at, label);

-- ---------------------------------------------------------------------------
-- M1c: tool use (PC control)
-- ---------------------------------------------------------------------------
-- Like channel_pairing and channel_cursor above, these four are NOT rebuildable
-- from the markdown, and for the same reason: they are not what the user said,
-- they are what the machine did and what it was allowed to do. Losing them costs
-- an audit trail and a set of standing approvals, not conversation.
--
-- The decision recorded here is always made *before* the tool runs and without a
-- model call (docs/PLAN.md tool policy). `verdict` is therefore the deterministic
-- answer, and `ran` says whether execution followed - the two differ for every
-- approval that was requested and never granted.

CREATE TABLE IF NOT EXISTS tool_calls (
    id             INTEGER PRIMARY KEY,
    ts             TEXT    NOT NULL,
    tool           TEXT    NOT NULL,
    arguments      TEXT    NOT NULL DEFAULT '{}' CHECK (json_valid(arguments)),
    preview        TEXT    NOT NULL,   -- one line, as shown to the user

    verdict        TEXT    NOT NULL CHECK (verdict IN ('allow', 'ask', 'deny')),
    mode           TEXT    NOT NULL,   -- policy mode in force at the time
    reason         TEXT    NOT NULL DEFAULT '',

    -- provenance (docs/PLAN.md 4.2). `origin` is the load-bearing one: a turn
    -- that is not the owner's own words never reaches a tool, and this column is
    -- the evidence of which turns did.
    origin         TEXT    NOT NULL CHECK (origin IN ('owner', 'agent', 'untrusted', 'system')),
    channel        TEXT    NOT NULL,
    sender_id      TEXT,

    ran            INTEGER NOT NULL DEFAULT 0,
    ok             INTEGER,
    output_excerpt TEXT,
    elapsed_ms     INTEGER
) STRICT;

CREATE INDEX IF NOT EXISTS idx_tool_calls_ts ON tool_calls (ts);

-- Owner-requested work handed off from a voice turn to the text agent and run in
-- the background (docs/superpowers/specs/2026-08-14-async-delegation-design.md).
-- Durable so a restart cannot silently swallow a promised task: the ack was
-- already spoken.
CREATE TABLE IF NOT EXISTS delegated_tasks (
    id           INTEGER PRIMARY KEY,
    request      TEXT    NOT NULL,
    status       TEXT    NOT NULL DEFAULT 'queued'
                         CHECK (status IN ('queued', 'running', 'done', 'failed')),
    result       TEXT,
    error        TEXT,
    created_ts   TEXT    NOT NULL,
    finished_ts  TEXT,
    origin       TEXT    NOT NULL,
    channel      TEXT    NOT NULL,
    sender_id    TEXT
) STRICT;

CREATE INDEX IF NOT EXISTS idx_delegated_tasks_status ON delegated_tasks (status, id);

-- Pending approval codes. Shaped after channel_pairing, which had the security
-- details worked out already, with one addition: `fingerprint` binds the approval
-- to the exact call. OpenClaw's exec approvals bind cwd, argv and the resolved
-- executable for the same reason - an approval for `ls /tmp` must not authorise
-- `rm -rf /`, and the model is the one that would supply the difference.
CREATE TABLE IF NOT EXISTS tool_approvals (
    code        TEXT    PRIMARY KEY,
    channel     TEXT    NOT NULL,
    sender_id   TEXT    NOT NULL,
    tool        TEXT    NOT NULL,
    arguments   TEXT    NOT NULL DEFAULT '{}' CHECK (json_valid(arguments)),
    fingerprint TEXT    NOT NULL,
    preview     TEXT    NOT NULL,
    state       TEXT    NOT NULL CHECK (state IN ('pending', 'spent', 'denied')),
    created_at  TEXT    NOT NULL,
    expires_at  TEXT    NOT NULL,
    decided_at  TEXT
) STRICT;

CREATE INDEX IF NOT EXISTS idx_tool_approvals_pending ON tool_approvals (state, expires_at);

-- Standing approvals ("/approve CODE always"). Config carries the allowlist a
-- user wrote by hand; this carries the ones they granted in conversation, so the
-- two can be told apart and this one can be emptied without editing .env.
CREATE TABLE IF NOT EXISTS tool_allowlist (
    id         INTEGER PRIMARY KEY,
    tool       TEXT    NOT NULL,
    pattern    TEXT    NOT NULL,   -- argv prefix, e.g. 'git status'
    created_at TEXT    NOT NULL
) STRICT;

CREATE UNIQUE INDEX IF NOT EXISTS idx_tool_allowlist_entry
    ON tool_allowlist (tool, pattern);

-- Standing approvals for a whole tool, which is a different axis from the table
-- above and not a generalisation of it. `tool_allowlist` holds argv prefixes, and
-- a tool with no argv cannot have one: measured on this build, `write_file` is
-- the only *built-in* in that position, but every MCP tool is (tools/mcp.py -
-- `McpTool` is deliberately not `Executable`), so `mode=allowlist` refused every
-- remote tool an owner added and no setting could change it.
--
-- Not merged into tool_allowlist with an empty pattern. The two are read by
-- different code for different questions - "does this argv match a prefix" and
-- "is this tool allowed at all" - and one table serving both would make a row
-- with an empty pattern mean "any command", which is `mode=full` reachable by
-- anything that can write one row.
--
-- `channel` is '*' - every channel - in every row written today, so today's
-- behaviour is exactly that of a table without the column. It exists now for the
-- reason the unused tables further up exist (see the header of this file): "this
-- tool over text, never over voice" is a sentence a later milestone wants, and
-- adding the column then would mean a migration. `tools/policy.py:_granted`
-- matches on it from the start rather than after, because a row the gate ignored
-- would be a grant that reads as granted and is not.
CREATE TABLE IF NOT EXISTS tool_grants (
    id         INTEGER PRIMARY KEY,
    tool       TEXT    NOT NULL,
    channel    TEXT    NOT NULL DEFAULT '*',
    created_at TEXT    NOT NULL
) STRICT;

CREATE UNIQUE INDEX IF NOT EXISTS idx_tool_grants_entry
    ON tool_grants (tool, channel);

-- ---------------------------------------------------------------------------
-- M5: telemetry the admin reads back
-- ---------------------------------------------------------------------------
-- Two tables that exist so a *quiet* daemon can be told apart from a broken one
-- (docs/PLAN.md 6.1's tuning readout, and the same worry reflection.py's Result
-- docstring names). Everything else here records what happened; these record what
-- was decided, including the rounds and passes where the decision was "nothing".
--
-- Not rebuildable from the markdown, and not meant to be: like tool_calls, this
-- is what the machine did, not what the user said. Losing them costs a graph.

-- One row per proactivity tick. `daemon proactive` writes one too - an audit that
-- skipped the rounds a human triggered would mis-state the day.
--
-- Rounds where proactivity is switched off write nothing: the job is not even
-- registered then (daemon/app.py), so a row would be the CLI's alone and would
-- read as a round the daemon ran.
CREATE TABLE IF NOT EXISTS proactive_rounds (
    id         INTEGER PRIMARY KEY,
    ts         TEXT    NOT NULL,
    generated  INTEGER NOT NULL DEFAULT 0,
    expired    INTEGER NOT NULL DEFAULT 0,
    considered INTEGER NOT NULL DEFAULT 0,
    spoke      INTEGER NOT NULL DEFAULT 0,
    declined   INTEGER NOT NULL DEFAULT 0,

    -- {rule: count} for the candidates the gate refused this round. The rule name
    -- is the part of `Verdict.why` before the colon, which is what TickResult
    -- already aggregates for `daemon proactive`.
    blocked_by TEXT    NOT NULL DEFAULT '{}' CHECK (json_valid(blocked_by))
) STRICT;

CREATE INDEX IF NOT EXISTS idx_proactive_rounds_ts ON proactive_rounds (ts);

-- One row per reflection pass, including the ones that failed. The artifact file
-- is still the idempotence marker (reflection.py) - this is not that. A pass that
-- could not reach the model writes no artifact, so a file-based reading of "did
-- last night run?" answers "no" identically for a night that was skipped and a
-- night that broke.
CREATE TABLE IF NOT EXISTS reflection_runs (
    id            INTEGER PRIMARY KEY,
    ts            TEXT    NOT NULL,   -- when the pass ran
    date          TEXT    NOT NULL,   -- the local day it read
    status        TEXT    NOT NULL,   -- Result.status, verbatim
    messages_read INTEGER NOT NULL DEFAULT 0,
    facts         INTEGER NOT NULL DEFAULT 0,
    entities      INTEGER NOT NULL DEFAULT 0,
    observations  INTEGER NOT NULL DEFAULT 0,
    detail        TEXT    NOT NULL DEFAULT ''
) STRICT;

CREATE INDEX IF NOT EXISTS idx_reflection_runs_ts ON reflection_runs (ts);
