## Onix3.5 architecture [using hot and cold path]
[ User Turn (Text / Voice) ]
                                                │
                                                ▼
┌───────────────────────────────────────────────────────────────────────────────────────────────┐
│                                 OnixConversationEngine (engine.py)                            │
│  • Causal barrier awaits pending Cold Path tasks before read-sensitive turns                  │
│  • Sets `_hot_path_active` event so background LLM never contends with Hot Path on GPU        │
└───────────────────────────────────────────────┬───────────────────────────────────────────────┘
                                                │
                        ┌───────────────────────┴───────────────────────┐
                        ▼                                               ▼
┌───────────────────────────────────────────────┐   ┌───────────────────────────────────────────┐
│        HOT PATH (MultiAgentOrchestrator)      │   │       FIFO COLD QUEUE (`_cold_queue`)     │
│                                               │   │   Sequential async worker (zero races)    │
│  1. SemanticIntentGate (CPU ONNX, 0 VRAM)     │   └─────────────────────┬─────────────────────┘
│     • `BAAI/bge-small-en-v1.5` (`embed_passage`)                        │
│     • Regex interrogative guard + 0.68 cosine │                         ▼
│       ├── Bypass (< 0.68, non-question) ──┐   │   ┌───────────────────────────────────────────┐
│       └── Route  (>= 0.68 or '?') ────────┤   │   │  COLD PATH LANGGRAPH (`CognitiveColdPath`)│
│                                           │   │   │                                           │
│  2. Contrastive 4B Router (`ChatOllama`)  │   │   │  Node 1: `archive_and_retrieve`           │
│     • `<routing_examples_only>` guard     │   │   │   • Embeds & inserts user/asst turns      │
│       ├── `DIRECT_REPLY` ─────────────────┤   │   │   • Fast-skips LLM judge on pure queries  │
│       └── `AGENT_WORKFLOW` (DAG Waves) ───┤   │   │   • Tri-Signal Candidate Node Retrieval   │
│                                           │   │   │     (Vector + Target-Date + Recent Plans) │
│  3. Isolated Domain Workers               │   │   │                     │                     │
│     • `MemoryRecallAgent`                 │   │   │                     ▼                     │
│       ├─ `recall_conversations`           │   │   │  Node 2: `pairwise_judge` (`ChatOllama`)  │
│       ├─ `check_chronological_window`     │   │   │   • Pauses while `_hot_path_active` is set│
│       └─ `count_topic_mentions`           │   │   │   • Extracts coref, nodes & transitions   │
│     • `TaskStateAgent`                    │   │   │                     │                     │
│       └─ `manage_open_loops`              │   │   │                     ▼                     │
│                                           │   │   │  Node 3: `vault_transition_and_emit`    │
│  4. Final Synthesizer (`ChatOllama`)      │   │   │   • Patches retroactive pronouns in vault │
│     • Enforces `NEVER_DISCUSSED` & persona│   │   │   • Transitions nodes (ACTIVE -> CANCELLED│
└───────────────────────┬───────────────────────┘   │     / SUPERSEDED / COMPLETED)             │
                        │                           │   • Enforces `MemoryGuardEngine` rules    │
                        ▼                           │   • Pushes to `proactive_queue` if needed │
               [ Assistant Reply ]                  └─────────────────────┬─────────────────────┘
                                                                          │
                        ┌─────────────────────────────────────────────────┘
                        ▼
┌───────────────────────────────────────────────────────────────────────────────────────────────┐
│                            STORAGE & DETERMINISTIC ENGINE LAYER                               │
│                                                                                               │
│  • `OnixVault` (SQLite WAL + `BEGIN IMMEDIATE` write lock + non-blocking read snapshots)      │
│    ├─ `episodes` & `conversations` + `conversations_fts` (BM25) + `conversations_vec` (vec0)  │
│    ├─ `memory_nodes` + `memory_nodes_vec` (bi-temporal plans, stances, facts & supersession)  │
│    ├─ `open_loops` (reminders/deadlines), `entities` & `entity_attributes`, `creator_profile` │
│    └─ `pending_clarifications` (SQLite-backed unresolved pronoun & conflict state machine)    │
│  • `OnixRetriever` (4-Ring Progressive Temporal Expansion + RRF + Recency Decay + SQL Counts) │
│  • `TemporalResolver` (Timezone-aware buckets, STT clock normalization & forward rollover)    │
│  • `MemoryGuardEngine` (2-stage task dedup, venting quarantine & entity domain guards)        │
│  • `OnixEmbedder` (`fastembed` `BAAI/bge-small-en-v1.5` pinned to `CPUExecutionProvider`)     │
└───────────────────────────────────────────────────────────────────────────────────────────────┘

