# NInferno Resource Scheduling and Context Cache

This document defines the rules by which NInferno selects, validates, and commits context state under limited Device/Host resources. It is the maintainer authority for admission
materialization, prefix reuse, cache retention, and pressure planning.

The problem this document solves is:

> After the Scheduler has selected a waiting request, from which recoverable position should it start, and which inactive contexts should it retain or degrade,
> in order to reach, at the lowest predicted cost, a terminal state that is physically executable and does not break the completion guarantee of any active request?

The top-level request order and lifecycle are defined by [Engine Architecture](engine-architecture.md). The physical contracts of KV pages, address spaces,
replicas, and consumer views are defined by [Paged KV Context Store](paged-kv-cache.md).

---

## 1. Terminology and Boundaries

This document uses the following terms:

| Term | Meaning |
|---|---|
| owner | An active sequence, private continuation, or shared prefix |
| checkpoint | The immutable complete state of a recoverable frontier within an owner |
| candidate | A root or exact checkpoint source that the incoming request can adopt |
| planning target | The complete logical terminal state of a candidate together with all affected inactive owners |
| reservation | Capacity that has been deducted from the global available capacity and set aside for future materialization or transaction purposes |
| resource plan | An ordered physical transition sealed by the Program for one target |
| placement | The Device/Host replica state of one complete StateImage or one KV logical page |

In the rest of this document, the planning target is abbreviated as `target`, meaning the terminal state of one resource decision.

Prefix reuse is one kind of source selection in admission. It reuses an already computed prefix with complete identity and state coverage, reducing redundant
prefill while preserving model semantics and request order. Different prefill chunkings or numerical paths are not required to produce identical logits or generated tokens.

The current product setting is a single GPU, a single resident model, a fixed `max_concurrency=1..8`, and non-preemptible active requests.
This yields two basic rules:

1. The Scheduler first determines the request for the current attempt, and the resource layer optimizes only the materialization of that request;
2. Once a request is published as Active, its maximum legal execution range has a complete resource guarantee, and the inactive cache policy
   may no longer borrow that capacity.

---

## 2. Decision Ownership

### 2.1 Scheduler

The Scheduler selects:

- the current FIFO head or a backfill request that has been proven safe;
- the timing of admission attempts;
- the execution order of prefill, control, and decode.

The Scheduler does not read checkpoint placement, victim, page, or allocator facts.

### 2.2 ResourceManager

The ResourceManager owns the logical cache policy:

- the private/shared catalog and the SessionIndex;
- the candidate shortlist and logical claims;
- retention class, hit history, and publication order;
- target search and cost comparison across candidates;
- logical adoption of the Program's terminal results.

The ResourceManager may know the Program summary that "a checkpoint can be restored from Device, Host, or root",
but it keeps no copy of physical occupancy, refcounts, free pages, or Host arena geometry.

The ResourceManager's logical protection of an active request is stored as an owner edge, not as a catalog capability or a refcount mirror.
A capability generation is a transient structural snapshot for planning/transactions; an owner edge is a logical lease that lasts until the active request's terminal
settlement, or to the first capture of a conversation's later turns: no Fork is open then, so the request runs on a state of its own, and the
checkpoint it went on from may go (`Program::release_sources`). Held to the end, a system prompt kept its image from the state that the
conversation's next turn needs, and that turn began at the system prompt again, and so did every one after it. A conversation's first turn does
hold its beginning to the end: another conversation has just asked for it. When another reader changes the Device/Host residency of the same owner, the generation may advance, but this does
not make existing owner edges stale. All active logical reference counts are derived from these edges.

### 2.3 Program

The Program is the sole physical authority and owns:

- the real objects, references, and replicas of State and KV;
- Device pools, Host stores, allocators, and reservations;
- continuation completeness and exact prefix identity;
- Move, Fork, COW, transfer, and last-reference release;
- the complete post-state and the physical feasibility of every transition stage;
- the `ResourcePlan` bound to the current resource state.

The call relationship is:

```text
Scheduler selects one request
        │
        ▼
ResourceManager enumerates candidates and compares targets
        │
        ▼
Program projects each complete target from real physical state
        │
        ▼
Program seals and executes one ResourcePlan
        │
        ▼
ResourceManager adopts one stable ResourceResult
```

Logical policy and physical facts interact through the candidate assessment, the opaque target handle, the `ResourcePlan`, and the
`ResourceResult`, not through a physical ledger shared across layers.

---

## 3. Resource Model

### 3.1 Capacity Axes

At startup the Program establishes a fixed capacity vector:

```text
PhysicalCapacity = {
    Device StateImage slots,
    Host StateImage slots,
    Device page groups for each typed KV pool,
    Host KV arena bytes and allocator geometry,
}
```

Capacity is derived from the loaded model configuration, the actual weight bindings, the enabled components, and the startup options. The physical representation of the weights affects the execution
workspace and the available budget; the mathematical state, concrete storage, and capacity of KV/GDN are the responsibility of the model implementation and the Program respectively.

These axes are independent. Headroom on one resource axis cannot compensate for a shortfall on another. The total free bytes of the Host KV likewise cannot replace
the allocator's judgment of whether a concrete extent geometry can be allocated.

The Engine also has fixed logical capacities:

- active lanes;
- private continuation catalog slots;
- shared prefix catalog slots;
- the checkpoint/anchor limit per continuation.

Lanes and catalog slots do not count toward physical bytes, but a target can be published only if it satisfies both the logical and the physical capacity.

### 3.2 Unique Physical Occupancy

For any physical resource dimension \(r\), the occupancy of state \(S\) is:

\[
Used_r(S)=
\sum_{x\in UniqueAllocations(S)} size_r(x)
+
\sum_{y\in ConcreteReservations(S)} size_r(y)
\]

`UniqueAllocations` includes:

- Device/Host StateImage replicas;
- Device KV page replicas;
- Host KV extents.

`ConcreteReservations` includes:

- future growth of an active request that has not yet been materialized;
- partial-tail COW destinations;
- copy destinations and replacement capacity of resource transitions.

When one physical allocation is referenced by multiple checkpoints or address spaces, it is counted once. Capacity that has been materialized
counts as an allocation, and capacity that is not yet materialized but protected counts as a reservation; one unit of capacity cannot be counted in both.

Global physical occupancy and owner-exclusive resources are two different views. The former comes directly from the unique
allocations and concrete reservations of the State/KV stores; the latter represents only the resources that can be settled when a single owner is removed in isolation. An allocation referenced by both a
private checkpoint and a shared prefix is counted once in global occupancy, but in neither owner's exclusive
resources. Owner-exclusive resources can be used for eviction effect, ownership transfer, and active
entitlement validation, but not for judging whether a checkpoint has a resident replica; that can only be queried from the corresponding physical
store.

Every stable state and every intermediate transition state must satisfy:

\[
Used_r(S)\le Capacity_r
\]

### 3.3 Complete Post-state and Joint Reclaim

Resource reclamation is determined by the final remaining references. For a set of logical actions \(V\):

\[
Reclaim_r(S,V)=
Used_r(S)-Used_r(PostState(S,V))
\]

`PostState` must simultaneously apply:

- the retain or consume of the selected source;
- all victim owner/checkpoint outcomes;
- all surviving Device/Host placements;
- active destination references and reservations;
- the release of zero-reference objects.

Therefore in general:

\[
Reclaim(S,A\cup B)\ne Reclaim(S,A)+Reclaim(S,B)
\]

Deleting one alias may release no allocation; when two owners together delete the last batch of references, the same allocation
is released only once. The ResourceManager does not compute or sum per-owner reclaim credit.

Move, Fork, partial-tail COW, and source placement are likewise determined by the complete post-state. That a source has multiple references in the initial state
does not mean it will necessarily be Forked in the end; conversely, after retaining the references required by any checkpoint it also cannot be treated as a Move.

A capture that replaces a shared prefix and evicts victims as well releases the victims first. The prefix then frees what it held alone when the capture was
assessed, and what it shared with those victims alone: at least the assessed resources, not exactly them.

### 3.4 Ordered Stage Peaks

A physical plan is an ordered sequence of stages between stable states:

\[
S_0\rightarrow S_1\rightarrow\cdots\rightarrow S_n
\]

It is executable if and only if:

\[
\forall r,\qquad
\max_{0\le i\le n} Used_r(S_i)\le Capacity_r
\]

The stage order must express the real dependencies:

```text
reserve destination
  -> copy
  -> verify and publish replacement
  -> release old replica
```

State restore, KV H2D/D2H, D2D fork, partial-tail COW, and Host extent replacement all follow this rule.
The final net occupancy cannot hide the transient peak of copy-before-release.

### 3.5 Resource revision

The Program exposes a monotonic `resource_revision`, so that read-only assessments and sealed plans are bound to one stable physical state.
The following changes advance the revision:

- the owner/reference topology changes;
- inactive Device/Host placement changes;
- global free/reserved capacity changes;
- the geometry state that affects later allocator feasibility changes.

When an active request performs mapped/reserved conversion within its own reservation, advances its committed frontier, or updates state contents,
the global available capacity does not change, so the revision is not advanced.

The intermediate stages of an open resource transition do not publish a revision. Once it reaches a stable commit/abort state,
if global physical facts have changed, the revision advances exactly once. The handle's owner/generation validation independently prevents stale capabilities caused by slot reuse.

---

## 4. Continuation and Checkpoint

### 4.1 Complete Recovery Conditions

The current Qwen3.5 model contains both pageable Full Attention KV and recurrent state that cannot be rolled back losslessly from an arbitrary later state.
Therefore a frontier can be reused if and only if the Program can prove:

1. a complete StateImage exists for that frontier;
2. the Main KV satisfies the typed coverage defined by the target;
3. the selected backend's KV and fixed state satisfy the same continuation;
4. the token, position, Vision, and mode identity exactly match the incoming prompt.

With only a token match, KV bytes, or a page match, what is missing is a complete continuation, not a partial cache hit.

### 4.2 Continuation Organization

A private continuation represents a session history that can continue to evolve:

```text
PrivateContinuation
├── exact target/token history
├── Main KV address space
├── optional backend KV address space
└── one or more immutable checkpoints
```

A shared prefix is an immutable reuse source and may be Forked by multiple private branches. Multiple checkpoints within one continuation
may reference different prefixes of the same address space, but each checkpoint has its own complete StateImage
identity.

### 4.3 Checkpoint Kinds

| Kind | Semantics |
|---|---|
| `SessionEndpoint` | The latest continuable state of a completed request |
| `TurnClosure` | The stable state in the current turn before the replaceable assistant suffix |
| `ResponseReplay` | The stable state before the generation opener from which the response can be regenerated |
| `LongAnchor` | An earlier long-context recovery point selected by the retention policy |
| `SharedStablePrefix` | An immutable stable prefix shared by multiple histories |

The frontier of `TurnClosure` and `ResponseReplay` must lie before the assistant suffix that the next request may replace.
This way, when a conversation system appends a new user message or rewrites the generated tail, the stable history can still be reused, and the mutable suffix is not mistaken for part of
the prefix identity.

After a checkpoint is published:

- its identity, frontier, and required coverage do not change;
- the StateImage and the protected KV prefix are no longer modified in place;
- Device/Host placement may be changed by resource transitions.

### 4.4 Valid and Device-ready

Checkpoint \(c\) is valid if and only if:

- the StateImage has at least one complete Device or Host replica;
- every required KV logical page has at least one Device or Host replica with consistent content epoch and sufficient coverage.

\[
\forall p\in RequiredPages(c),\qquad ValidDevice(p,c)\lor ValidHost(p,c)
\]

A valid checkpoint may need an H2D restore. It is Device-ready only when all execution requirements are already on the Device and the active future
reservation can be obtained.

### 4.5 Exact Identity

The Program's exact verification may use:

- token IDs and token types;
- position/MRoPE axes and RoPE delta;
- Vision spans and media digest;
- template/runtime mode;
- the checkpoint frontier.

Session keys, markers, hashes, and the prefix index only narrow the candidate set and do not prove a hit.

`rewrite_execution_frontiers` is also part of the exact identity. It records the exact token frontiers at which replay/root prefill must be segmented,
so that the reconstruction path adopts the same execution decomposition as the original generation path; it cannot be ignored in order to adopt an endpoint.
A family whose calls join (`models::family_joins_prefill`) segments the recurrence there and not the call: one call runs over the frontiers, and over up to
two captures of a turn (DECISIONS 129).
When NInferno's own accepted output forms a boundary that the history renderer can reconstruct exactly, the ownership chain is fixed as:

```text
Frontend detects the model-output reconstruction boundary
  -> Engine transports relative accepted-prefix metadata
  -> Program atomically commits resident identity and shortlist digest
```

The Frontend publishes metadata only when the canonical boundary ends exactly at a token frontier, and makes preview rollback, stop
truncation, and speculative partial accept obey the same accepted-prefix transaction. The Program converts the relative position to the
resident absolute frontier and commits it together with the token ledger, State/KV, and backend state; it does not scan the output text.
The ResourceManager neither infers nor relaxes this fact. This way, NInferno output that the client has not rewritten can continue to adopt an exact endpoint; if the client
reorders tool JSON, fills in defaults, or rewrites history, that is a different rendered identity and can only match an earlier legal checkpoint.

### 4.6 Request Cache Participation

Before entering the Engine, each request is fixed to one of these semantics:

- `ReadWrite`: allows reading exact candidates, capturing checkpoints, and publishing a continuation at finish;
- `Disabled`: allows only root materialization and releases all active context resources at the end.

A `Disabled` request still receives the normal active completion guarantee, but leaves no private/shared catalog entry,
SessionIndex binding, or Device/Host checkpoint replica. Serve warmup uses this semantics.

---

## 5. Placement Semantics of State and KV

### 5.1 StateImage

A StateImage is the unit of complete migration. Let the maximum active concurrency be \(C\) and the extra Device checkpoint slots be \(H\);
then:

\[
Capacity_{DeviceState}=C+H
\]

The first \(C\) units of capacity form the active guarantee, and all slots are still managed by the same Program pool, not pinned to lanes one-to-one.
Host State is charged by complete image and by independent slot capacity.

The semantics of State transitions are only:

| Operation | Condition and result |
|---|---|
| InPlace | The sole active writer advances on its own destination |
| Move | The private source is consumed, and the original StateImage becomes the active destination |
| Fork | An immutable source, or one that must still be retained, is written to a new private destination |
| Freeze | A committed active StateImage becomes an immutable checkpoint |
| Snapshot/Restore | A complete StateImage is copied between Device and Host |

Every running sequence has a Device image of its own. The other images of the pool, an idle lane's as well, hold
checkpoints, whatever each is kept for (the session's next turn, a shared prefix, an anchor), for as long as nobody
needs the image. Whoever needs one, a request that is admitted or the sequence that goes on after a capture, takes a
free image, or else the one of the checkpoint used longest ago (captured, or resumed from), a running session's too.
That checkpoint moves to Host in the same transaction, with the pressure copies
(`StateImageStore::movable_checkpoints`, `ProgramImpl::plan_checkpoint_moves`). On a full Host tier the planner gives up
what is worth least there for it. The copy runs on the transfer stream while the other lanes go on, and never takes a
checkpoint a round reads: the source of a Fork stays pinned until that round commits. No owner loses a checkpoint by a
move, so the catalog does not see it.

The checkpoint in hand, the one a request resumes from or a capture has just made, is in use now: it comes last. Where
only its image is left, or the requests already waiting take all the others (`capture_prefers_device`), it is copied to
Host itself and the sequence goes on in that image: a Snapshot instead of a Fork. Without a Host tier nothing moves: the
Fork is the only placement, and a request that lacks an image waits for a finish.

What running requests keep (their checkpoints, and those of the owners they resumed from, while they hold them) can move but not be evicted.
So all of it must fit in the cached images and the Host slots (`checkpoint_has_place`): a capture beyond that is
skipped, and every idle lane finds an image for the next request.

Nothing is held back for a request that may come. Kept free for every idle lane, the images cost a conversation alone on
the server two copies out and a copy back at each turn, all before the first token (#1639). Given to checkpoints of
running sequences that no admission could move, they left the late requests of a burst waiting for a finish: 17 s at 8
lanes and no cached image (#1633).

Nobody waits for the copy of a move either. As soon as no image is free, the checkpoint that moves next is copied to
Host at a worker boundary, and the copy runs beside a prompt, a round or an idle Engine
(`ProgramImpl::copy_checkpoint_ahead`, `StateImageStore::next_copy_ahead`). It lies in a slot beyond the Host tier's
capacity that nothing counts: until the checkpoint moves every plan sees it on Device alone, and its move takes a Host
slot as before and finds the copy made. A copy whose image is resumed from or given up first is forgotten.
`RuntimeStats::state_d2h_ahead_count` counts the moves that found their copy; for the others of `state_d2h_count` a
request waited.

More conversations than images are no worse off. Each turn brings its state back from Host under any rule; the one used
longest ago costs the fewest copies out. Gemma 4 12B on an RTX 2080 Ti, 4 lanes and no cached image, time to first token
over turns 2-10, images kept for the idle lanes against this rule: 212 against 178 ms for conversations one after
another, 273 against 248 ms for eight that take turns.

The Program chooses Move or Fork from the complete post-state. The Fork source stays pinned until the destination's first state-writing commit completes;
this settlement belongs to the active model transaction and may not overlap with a new global resource transition.

The active State binding also records the lifetime ownership of the read source. For Root, Move, Restore, and active-capture Fork,
the initial read is provided by the current sequence; when a Fork is established from a retained source or from a consumed
source that still has a surviving checkpoint reference, the read is retained by the surviving owner/reference graph, and the active primary binding owns only the
write destination. This borrowed read participates in global physical occupancy and is protected by the source pin, but cannot be charged
again through the primary binding, and cannot be released on abort/release by the primary binding alone; if the surviving checkpoint is itself an optional checkpoint exclusively owned by the active
lineage, it counts toward the entitlement only through that checkpoint's ownership, and after that ownership
settles it decides whether the source can be released. After Fork settlement, both read and write switch to the destination, and lifetime ownership returns to
the active sequence.

### 5.2 Typed KV

Each continuation holds a separate typed address space for the Main KV and the selected backend KV. The frontier,
capacity, and placement of each pool are independent.

Resource planning uses only the following semantics:

- required logical pages and committed coverage;
- the available Device/Host replicas of each page;
- immutable references and the sole writer;
- the partial-tail COW requirement;
- the effect of restore, demote, or release on capacity and machine work.

The concrete page geometry, Host packed extents, COW, and block-table publication are defined by
[Paged KV Context Store](paged-kv-cache.md).

After a prefix Fork, the active address can contain both shared and private pages, in this order:

```text
immutable full pages | unique mutable full pages | optional unique mutable tail
```

Active capture only adds a reference to immutable full pages and Freezes unique writable full pages in place; an unaligned tail page is kept for the checkpoint, and only
one page is copied as the new active writer. An aligned frontier incurs no KV copy, and a new writer page is materialized when later growth requires it.
The Program's capture assessment, reservation, and commit use the same snapshot-shape analysis, so the resource credit,
transfer cost, and the page-ownership conditions that can actually be committed are consistent.

State and KV can be placed independently, for example State on Device, part of the Main KV on Device and the rest of the Main KV on Host, and
the backend KV with a different coverage. A checkpoint continues to exist only while every required component retains at least one valid
replica.

---

## 6. Active Completion Guarantee

### 6.1 Admission Reservation

Before a candidate is published as Active, the Program guarantees for it:

```text
required Device checkpoint prefix
+ remaining prompt growth
+ maximum effective output growth
+ target-defined provisional/speculative growth
+ State and partial-tail COW destinations
+ selected backend requirements
```

These resources are bound in the returned `SequenceHandle`. Materialization progress converts capacity only between allocation and reserved-but-unmapped,
and never hands the capacity to another request.

Active truncate or speculative rollback may remove mappings, but the corresponding capacity still belongs to that active reservation.
Only terminal release, or a resource transition that explicitly shrinks the active entitlement, can return capacity to the global pool.

The active entitlement includes only the active owner's destination, private growth reservations, and the
exclusive optional resources already attributed to that lineage. An immutable StateImage/KV source borrowed during a Fork cannot be charged again
through the primary binding: if it is retained by another surviving owner it exists only in global physical occupancy, and if it is exclusively owned by an optional
checkpoint of the active lineage it is counted once through that checkpoint. Otherwise the same allocation would be charged twice, and a legal
Fork would be misjudged as exceeding the active guarantee.

What a running request holds is counted when it is asked for (`lane_resources`): its owner-exclusive pages and images, and its lane. No tally is kept beside
them. A request shares pages with idle owners, and any of those may go while it runs: evicted or cut by a capture's pressure, taken over by another
request, cleared with a cancelled one. The last page reference left is then the request's, and a tally has to be told so at each of these places. One that
was not told underflowed at the next capture, and the Engine reset.

### 6.2 Terminal and Capture

A TerminalPending request keeps holding its `SequenceHandle` and complete reservation until the Program completes either:

- **Finish**: publishes one complete immutable checkpoint; or
- **Discard**: releases the entire active continuation.

If Finish cannot form a legal retained terminal state, Discard must be adopted. Optional capture may change
inactive owners through the same pressure graph, but a complete terminal state is committed only if it is strictly better than the private-only baseline; otherwise shared publication is skipped,
the active request is not blocked, and the private capture that was originally executable at the same frontier is not changed.

### 6.3 Persistent Backfill Proof

Whether the Scheduler allows backfill is decided by [Engine Architecture](engine-architecture.md#52-admission-order). The physical proof
provided by the Program uses the same feasibility oracle:

```text
hypothetical state =
    current stable state
    - protected donor active reservations after their terminal release
    + borrower full active reservation
    + head root materialization
    with all unprotected inactive cache releasable
```

Only if this complete state is feasible does the borrower qualify for persistent-safe backfill. The proof is bound to `resource_revision`
and does not use the borrower's or donors' predicted completion times.

---

## 7. Materialization Planning Problem

### 7.1 Candidate

The ResourceManager builds a bounded candidate set for the selected request:

- root;
- matching private endpoint;
- typed rewrite checkpoint;
- retained long anchor;
- shared stable prefix.

When the same capability is hit through different indexes, it is deduplicated first. The Program performs exact verification on each shortlist entry
and produces an `AdmissionCandidate`. A candidate fixes the source, destination, prompt, and request work, but does not decide in advance
Move/Fork, victims, or final placements.

A request that goes on from a long anchor (an edited question, or a next turn whose closure found no place) leaves behind what its conversation
holds past that anchor. The candidate retains the source, so that this branch stays while there is room for both. Where it does not fit, a second
candidate takes the conversation over (`ConsumeToActive`), and the branch is the first to go; the conversation of another session is only ever
retained. On a server of one lane and two cached images all three belong to one conversation, and beside a retained source there is never room:
without the second candidate every second turn of a person alone began at the root.

A conversation taken over keeps no point past the anchor, not even the turn closure that the prompt reads up to again: its keys are cut at the
anchor, and a request that ends on the way there would leave the closure without them. The request captures it anew when it comes to it.

Root always exists. It does not reuse continuation state and represents normal prefill from the start of the prompt.

### 7.2 Shared Publication Candidate

The three states of a shared prefix must not be conflated:

- a **boundary** is a logical content boundary indicated by the protocol or the Engine;
- a **candidate** is an optional write opportunity that the Frontend has resolved to an exact token frontier;
- an **owner** is an immutable checkpoint that the Program has published, with complete State/KV identity and placement.

An external protocol or C++ `PromptInput` submits at most four explicit markers per request. The Frontend can also generate at most three Engine
candidates: after all tools, after the consecutive leading System/Developer messages, and the full prompt. Identical frontiers are merged,
so each request has at most seven prepared candidates. This fixed limit is not a startup configuration.

The shared catalog is an Engine-wide public capacity, not a per-lineage quota. When the context cache is enabled, the default logical
capacity covers both the active-concurrency lower bound and the at most seven prepared candidates of a single request, that is,
`max(max_concurrency, kMaximumPreparedPromptCacheCandidatesPerRequest)`; an explicit configuration fully overrides the default. This lower bound allows an earlier
stable layer and a later rolling marker to both become owners, but whether to capture, retain, or replace is still decided only by the generic portfolio/pressure
planning, with no special case for Claude, compact, or token position.

A candidate stores evidence flags. The policy meaning is:

| Evidence | Admission capability on first occurrence |
|---|---|
| `ExplicitBoundary` | May participate in pressure, but still requires a strictly positive net gain |
| `RequestedAutomatic` | May participate in pressure, but still requires a strictly positive net gain |
| `DefaultAutomatic` | May use only the spare-capacity terminal state that does not degrade existing owners |
| `EngineStructural` | May use only the spare-capacity terminal state that does not degrade existing owners |
| `EngineObserved` | May be created only after at least two independent reuse domains have observed the same key |

Markers, evidence, and shortlist keys do not prove a hit; the Program re-verifies the complete identity for read, dedup, and publication. The order of sources for candidate creation is: an exact shared owner is directly deduplicated; the selected exact private reuse base is
promoted with zero prefill before the first model mutation; a later frontier is captured by active prefill. A candidate that precedes the selected
reuse base and has no ready exact source is kept only as a demand observation, and no state is rolled back and no prefill is redone.

A shared candidate must decide before prefill whether to add a split, while the physical state can only be determined when the frontier arrives. The implementation is therefore
split into two steps:

1. After admission has selected the materialization source, the ResourceManager chooses the candidate subset using the optimistic gain upper bound of the complete logical portfolio and
   the exact split cost returned by the Program; this step reserves no resources and promises no publication;
2. After the capture offer arrives, the `CapturePublicationPlanner` (`capture_planner.h`) searches complete physical targets
   from the current `resource_revision`, and may jointly demote/evict multiple legal inactive private/shared owners. When the shared catalog
   is full, logical replacement and the other physical victims belong to the same target and the same transaction.

The baseline of the actual planner is the private-only policy at the same frontier. Shared publication is an optional investment: when no feasible
target with strictly positive gain exists, the private baseline or Skip is executed.

Private checkpoints (TurnClosure, ResponseReplay, long anchor) use the same planner and the same rule:
if private-only capture is feasible in spare capacity it is published directly; if not feasible (the Device/Host State slots are full of inactive owners),
it enters the planner as a scenario, where the candidate is the new checkpoint of the active continuation it joins, counted by the turns
expected of that continuation, and the victims are all legal inactive owners (the request's own lineage is the evidence for a private
checkpoint and does not need the pressure evidence that shared requires). A turn that goes on from it saves the way from the last checkpoint
below it that the conversation keeps, or from a shared beginning, not the way from root. Only with a strictly positive gain does it evict/demote; otherwise Skip.
An anchor of the conversation's own may give up its image as well (`own_replacements`), when the turns expected save more by the new checkpoint
than the edits expected lose by the old one. Where its image alone makes the room, as on a full Host, it goes before the capture (decision 528).
Without this path, once the catalog fills all State slots, every new request would skip its own checkpoint, while its endpoint would still evict an old owner
at finish: the old owner would stay forever and the new checkpoint would never be saved (repeated requests and the next conversation turn
would all re-prefill from root for a recurrent-state model).

Which checkpoints hold Device StateImages is the pool's rule (section 5.1), not part of the target.

### 7.3 Target

The planner's search node is a complete target, not an isolated eviction action. A target determines at once:

```text
selected candidate
selected source retained or consumed-to-active
every eligible owner retained or evicted
every surviving checkpoint and required coverage
every surviving KV Device/Host placement
logical publication destination
```

Eligible victims include only the inactive owners not protected by an active reference, selected-source protection, or an open transaction pin.
Zero-reference objects produced after the target is applied are released automatically.

The Program re-derives from this complete terminal state:

- Move or Fork;
- State/KV replacement and partial-tail COW;
- last-reference releases;
- the active completion reservation;
- Host allocator geometry;
- ordered stage peaks;
- immediate work and future recovery work.

A candidate's `identity target` applies only the incoming activation and the necessary source disposition, leaving the checkpoint contents and placements of the other
eligible inactive owners unchanged. It is the root of that candidate's pressure degradation graph.

### 7.4 Monotonic Degradation Graph

A pressure target expands from the candidate's identity target along monotonic degradation directions:

- remove a redundant Host State replica, or a redundant Device or Host KV replica;
- demote Device KV to Host-only;
- shorten checkpoint coverage that is no longer retained;
- delete a checkpoint;
- evict a complete inactive owner.

The Program generates semantic successors from the current residual deficit, checkpoint frontiers, page/extent boundaries, and shared references. The search does not enumerate permutations of physical operations; each target is mapped by the Program to a unique canonical stage order.

A single owner action temporarily yields no reclaim and cannot be deleted before the joint post-state, because it may form a last-reference release
together with another action.

A target changes each KV page and each StateImage once. Owners that begin with one system prompt hold the same pages, so the successors
of an owner leave out what the target's other owners already move or free; a target that changed a page twice would be structurally
invalid. The drop of a checkpoint beside pages on their way to Host takes the pages it frees out of that move.

---

## 8. Planning Objective and Algorithm

In this section, `incumbent` means the best feasible complete target found so far.

### 8.1 Separation of Feasibility and Value

The Program first determines whether a target is structurally legal, physically feasible, and still degradable. The ResourceManager compares value only among targets that are
physically feasible and whose logical publication can be adopted.

The cost model does not participate in capacity decisions. Any prediction error can only change "which feasible plan is chosen" and can never let an infeasible plan pass.

### 8.2 Machine Cost

The Program folds the physical work into:

```text
Immediate =
    ordered transfer phases
  + remaining Text/Vision prefill
  + required State/KV copy work
```

A transfer batch of the same phase and the same direction uses:

\[
Transfer =
\max(batch\_ns+operations\cdot operation\_ns,\ bytes\cdot ns\_per\_byte)
\]

The prefill work of the Text suffix uses:

\[
AttentionPairs = B\,S+\frac{S(S+1)}{2}
\]

where \(B\) is the number of reused prefix tokens and \(S\) is the number of remaining suffix tokens. Vision item/patch work uses independent components of the same
startup-resolved machine model.

Transfer and prefill coefficients come from the machine of the device's GPU class: the first key of its class chain that names a compiled machine; else the machine of the nearest measured board within `measured::kCarryDistance`, as measured; else the generic defaults. An external `--context-cost-presets` entry found along the same chain layers over them. Prefill coefficients are selected also by the `prefill_signature`, derived from the actual Text/Vision config, binding structure, and Uses with no hardware input; it does not use checkpoint/release names and does not contain weight values. The two sets of coefficients are resolved
independently; a binding the machine did not measure takes the machine's class prefill, else the generic one, and a machine without a transfer of its own takes the generic transfer ([Serving, Context-cost presets](../reference/serving.md#context-cost-presets)). The cost only affects ordering among feasible plans and is not a load or execution gate.

### 8.3 Portfolio Value and Future Loss

The ResourceManager stores the most recent 32 requests that were successfully materialized as Active. Each demand record stores the reuse domain,
the pace of its conversation (below), a key of the prompt up to the end of its last question, one up to the question before it by which the request was known as a turn of that conversation (so a question asked
again and again in other words stays known when the request that asked the earlier one has left the window), one up to the end of the answer, and the prefix keys that
request exact-matched, selected, or could create; it does not store the prompt, media content, raw session text, or API cache keys. A request with an Engine session key uses its stable
digest as the domain; each request without a session key forms an independent domain.

The records tell of the requests to come (`demands_of_window`):

- a conversation that began in the window, of others that begin the same way: as many of the next 32 requests as it was of those recorded, so one in a
  full window and \(32/\max(n,8)\) where only \(n\) requests have come yet (decision 528). Each is a use of every prefix it asked for, but not of the end of its own
  question, behind which only the conversation itself goes on, unless two conversations have asked for it word for word: that is a beginning as well,
  and it takes no number of requests to tell;
- the last turn of an idle conversation, of its next turns: as many uses as are expected of it (\(u_o\) below). They go on from the conversation's own
  checkpoints or, with none left, from the deepest prefix of others that this turn asked for.

So a system prompt is worth one use for every conversation begun with it, however many turns that one had, and all the turns of the conversations that
have no state of their own any more. Counted by all the requests that began with it, it took the place of the states of the very conversations that asked
for it; counted by the new conversations alone, it was given up under three people who shared it, and two of them read it anew at every turn.

For a checkpoint \(p\) and the complete portfolio state \(S\):

\[
Saving(p,S)=\max(0,\ Rebuild(p)-Recovery(p,S))
\]

`Rebuild` is the canonical prefill cost from root to that frontier. The Program enumerates all supported restore/copy/interval-prefill recovery recipes from the actual State/KV placement;
the common runner prices them with the same immutable machine cost model of this planning problem and takes the minimum as `Recovery`. The Program does not receive the cost model and does not pick
a recipe for the policy layer. Each demand takes only the maximum saving over all matching checkpoints:

\[
EmpiricalValue(S)=\sum_q w_q\max_{p\ matches\ q}Saving(p,S)
\]

with \(w_q\) the uses expected of the demand, \(32/\max(n,8)\) or \(u_o\).

Thus nested prefixes such as tools, instructions, and the full prompt are not priced repeatedly for the same future request. Adding the not-yet-expired
explicit shared credit gives the public value:

\[
PublicValue(S)=EmpiricalValue(S)+SharedCredit(S)
\]

A private owner is expected to be used again by the next turn of its conversation, which nobody has asked for yet. When comparing the
baseline \(S_b\) with the target \(S_t\), keeping checkpoint identity unchanged, first compute each checkpoint's saving loss, then take the maximum
within the owner:

\[
PrivateLoss_o(S_b,S_t)=u_o\max_{p\in o}
s_p\max(0,Saving(p,S_b)-Saving(p,S_t))
\]

\(s_p\) is the share of the turns that would go on from \(p\) with all the points of the conversation there (`TurnPoints`), measured on this
server: of the end of an answer, the share of turns that hand it back as it was generated (begun with a half); of the end of the last question, 1; of an
anchor, the share of turns that ask the question after it in other words (begun with one in sixteen), once more for each further question back. A turn
tells both by its text, whatever state it goes on from (`tell_where_it_begins`): it begins with the last question and the last answer, with the last
question alone, or only with an earlier one. Told by the state it went on from, the answers' ends of a template that never hands one back kept their
images: no turn was seen to pass them by once nothing else was left of a conversation.

`PrivateLoss` of different owners is summed. This way, nested checkpoints of the same continuation are not all treated as future requests,
nor does a still-usable end checkpoint mask the loss of an earlier TurnClosure or long anchor.

Where the next turns of an idle conversation count for a prefix of others, its own checkpoints (`own_demand`) stand in for it, each as often as a turn
goes on from it (\(s_p\)), and count for no more than that prefix would save: while they are there, a lost system prompt costs these turns nothing; once
they are gone, the turns ask for it; and their own loss is the private loss alone.

To give up an owner's state costs, beside this loss, nothing for the one that is missed least. For the others it costs between one
and two copies of a state to Host, the one missed most the most, and the time to read again the tokens that the edits expected
would read without it; no state costs less than one that is missed less (`giving_up`). The ends of a chat's old turns and the branches it
has left are mostly worth 0, and between two losses of 0 a copy decided: the newest state, still on the Device, went and the
oldest stayed on Host (decision 331). The end of a turn is missed by the tokens read again without it, down to the state below
it, times the share of the edits between it and the state above, an edit twice as far back being half as likely, times
the turns the chat is expected to have. What a chat has left goes first, conversations that may come back and prefixes that
several have asked for go last. The branch that the chat left last costs what it holds of its own, times the share of the
questions in other words after which chats have gone back (`TurnPoints::back`, counted). A prefix and a conversation of one
request that hold one state between them cost it once.

\(u_o\) is the number of uses expected of the conversation among the next 32 requests, as the public value counts the uses of a prefix among the last
32 (`conversation_pace.h`):

\[
u_o=\frac{32\,s(r_o)}{\max(g_o,\ n_o)}\cdot\frac{a_o+a}{r_o+1}
\]

The first factor is the number of turns expected (`expected_turns`), the second the share of them that go on from a state that has waited while
others were served:

- \(n_o\) is its silence: the requests admitted since its last turn.
- \(g_o\) is its usual pause, in requests as well: the mean of its own pauses and of one to begin with. That one is what the server is used
  to, measured on the conversations that come back (a running mean, a sixteenth of the way to each pause). The mean starts at 8, which is
  soon forgotten: started at 2 or at 32, the streams below change by 2 % at most.
- \(s(r)\) is the share of the conversations on this server that have come back after \(r\) returns: a one-time request looks like the first turn
  of a conversation, and a chat that is over like one that pauses. It is counted after one, two and three turns and after four or more, over the last 32 to 64 of each, for owners with
  a session key and for those without (`ReturnShares`). Each count begins with four that came back, but after the first turn without a key
  with one of four. That quarter was once a constant, and after a second turn nothing was in doubt: a new chat then gave way to longer ones that were over.
- \(r_o\) counts the turns after its first, \(a_o\) those of them that others were admitted before, and \(a\) is their share on this server. A turn that
  follows the last one at once goes on from what that one has just left. A person who asks ten questions in a row and then begins another chat has needed no
  state to wait; counted by all the ten turns, the old chat pushed the system prompt out, and every new chat read it again. A private checkpoint that is
  about to be captured counts by all the turns, the next one included.

A conversation that comes back every other request counts 16 times, one that has been silent for 64 requests half a time. Until it is late
it counts the same, however long its pauses are. Three owners do not follow their own pace:

- of a Disposable one nothing is expected, whatever it did before: 1/65536 of a use, which tells only between two of them;
- a session a router keeps (`CacheRetentionHint::Kept`) is never late: until it is released, \(n_o\) does not count;
- the branch a conversation has left begins again, as an owner that has had one turn: RecentPrivate, or Disposable without a session key.

A pace belongs to a conversation, not to an entry of the catalog. A request is the next turn of its session's conversation or, without a key, of the one
in the window with the latest question that its prompt begins with (`earlier_turns_of`), whatever state it goes on from and even if none is left. Known by
the state it went on from alone, a conversation that had lost its states was a new one at every turn, and never got a place for one.

Where a capture of the running request asks for a place, an idle conversation is weighed as long as it is after its next turn, if that turn adds what
its last one did (`uses_beside_running`):

\[
u'_o=u_o\left(1+\frac{d_o}{L_o}\right)
\]

- \(L_o\) is its length up to the end of its last question, \(d_o\) the length its last turn added to that.

The running conversation has just had the turn that the idle ones are still to have, so its state is a turn longer than theirs. Weighed as they are, each
new state was the longest among conversations of about one length that take turns, and it took the place of the one whose turn was next: with two images,
three people behind a system prompt of 300 to 1,500 tokens read their conversations from the first token at every turn, once these had outgrown the prompt.
Now the places stay with the same conversations, and only the others are read again.

The numbers 16, 4 and 1 of the three classes were the whole weight before. A conversation then kept its price long after it was over: the
long ones, the dearest to rebuild, stayed, and one that had spoken a moment ago went, so that a better search computed more in a steady mix
of sessions, not less. A value that falls from the first request of silence on, as \(1/(1+n/n_0)\), is no way out either: where
conversations take turns and all but one fit, the one silent for longest is the next to speak.

`ninferno_qwen3_5_pressure_plan_test` serves streams of requests with the planner and counts the prompt tokens that have to be computed. For
16 streams of 300 requests each: with the search and the weights of before, with the search of 8.7 and those weights, and now:

| | before | the search alone | now |
|---|---:|---:|---:|
| a mix of sessions and one-time requests | 7,994,027 | +2.3 % | −17.5 % |
| six conversations in strict turn where five fit | 4,557,123 | −0.5 % | −0.5 % |
| bursts of long one-time requests over four conversations | 11,758,791 | −0.1 % | −22.9 % |
| forty short conversations under one system prompt | 1,608,614 | −4.1 % | −21.6 % |

Most clients name no session. The same streams without names, one more, and the third of the above, which has none either, against
two other rules: the constant quarter, and no price at all, the owner that nobody has asked for the longest giving way
(`Rule::Oldest`; what is computed may never be more than by that):

| | the silence alone | with a constant quarter | now |
|---|---:|---:|---:|
| the mix, no session named | 7,494,172 | −6.5 % | −3.9 % |
| the forty, no session named | 1,437,285 | +3.0 % | −12.2 % |
| bursts of long one-time requests over four conversations | 11,696,014 | −22.8 % | −22.5 % |
| six people with a chat after another | 3,729,244 | +4.3 % | −0.6 % |

And 120 chats of a few turns, several at once, nobody names a session, with the states a conversation leaves in the engine: 33 of them in all, 12
conversations. The later turns that go on from the one before, and the prompt tokens computed against the silence alone:

| | the silence alone | with a constant quarter | now |
|---|---:|---:|---:|
| two turns, four at once | 120 of 120 | 97, +5.2 % | 120, 0.0 % |
| two turns, twelve at once | 120 of 120 | 43, +61.6 % | 117, +0.7 % |
| three turns, eight at once | 240 of 240 | 165, +22.5 % | 239, +0.2 % |
| three turns, twelve at once | 120 of 240 | 144, −17.8 % | 234, −48.5 % |
| five turns, eight at once | 375 of 480 | 406, −34.8 % | 450, −41.9 % |

A server that has just started has no pauses of its own yet. Over its first 32 requests, 1,000 streams of each kind, the four are at 0.00, −0.87
(±0.17, one standard error), −14.4 and 0.00 % against the class alone, over its first 64 at −0.14, −0.40 (±0.07), −30.0 and −0.05 %.

Those streams have one state a conversation. What several states of one are worth beside each other shows in simulated people: one, two and three of
them on one lane with two cached images and no Host tier, with session keys and without, with edited questions, behind a system prompt of 4,000 tokens or
none, 20 mixes in all. They compute 1,260,172 prompt tokens, 2,549,907 when only the states of other conversations gave way, and 410,632 if every state
were kept. `ninferno_qwen3_5_engine_conversations_test` holds the engine to the cases with one right answer: a person alone, two in turns, a new chat, and
three behind one system prompt never read a prompt again that a state could have saved.

Of a shared owner no uses are expected beyond those counted. `ExplicitBoundary` or `RequestedAutomatic` brings an owner-scoped credit at publication time;
it is consumed on the first later exact match, or expires after 32 successful materializations.
Multiple pieces of evidence at the same frontier do not stack credits.

For the candidate identity state \(I_c\) of a mandatory materialization and a pressure target \(T\):

\[
FutureLoss_c(T)=\max(0,PublicValue(I_c)-PublicValue(T))
+\sum_o PrivateLoss_o(I_c,T),\qquad
J(c,T)=Now(c,T)+FutureLoss_c(T)
\]

For an optional capture, compare the baseline state \(S_b\) (private-only publication for shared capture, or Skip when the baseline itself
is infeasible; Skip for private capture) with the complete target \(S_t\):

\[
NetGain=PublicValue(S_t)-PublicValue(S_b)
+\sum_o PrivateGain_o(S_b,S_t)-\sum_o PrivateLoss_o(S_b,S_t)-ImmediateDelta
\]

\(PrivateGain_o\) is the same expression in the opposite direction:
\(u_o\max_{p\in o}s_p\max(0,Saving(p,S_t)-Saving(p,S_b))\). Pressure can only lower the saving of existing owners,
so the gain comes only from the published candidate checkpoint: it counts by the turns expected of the continuation it joins;
when the baseline has already published that private checkpoint, by none (not counted twice).

Before execution, the candidate subset additionally subtracts the exact `SplitCost`; after the capture offer arrives the split has already happened and is not charged again.
`ImmediateDelta` includes the transfer/copy cost of the shared target relative to the private baseline, multiplied by the number of the current capture owner
and the other requests blocked by this global transition. Publication happens only if `NetGain>0`; if equality, overflow, or saturation prevents proving a strictly
positive gain, the baseline is kept.

A legal `ConsumedToActive` of the selected source is an ownership transfer and is not counted as eviction. What the source gives up with it (a closure
past the anchor it goes on from, the images and pages it shares only with the plan's victims) is counted among the resources that the plan frees
(`source_release_added`). Other checkpoints that are deleted
or degraded along with the pressure enter the future loss through the public value and the private transition loss.

### 8.4 Ordering Hints Are Not Proofs

For a target that has not been assessed, the Program returns the physical residual, the estimated remaining steps, the transfer/recovery work, and a
stable ordinal. The ResourceManager merges these facts with the portfolio policy and the logical publication conditions into a priority.
The construction target contains both the physical capacity and the logical adoptability; a zero physical deficit cannot substitute for the publication-slot check.

The search is as good as this forecast, so it is made of what the exact assessment is made of:

- A dropped checkpoint comes back from the nearest one its owner keeps below it plus the prefill between the two, and from the root where
  none is left (`checkpoint_rebuilds`). Priced from the root, an endpoint a few tokens past its own turn closure, the cheapest thing there
  is to give up, looked like the dearest.
- What several owners hold together comes free when the last of them lets go (`joint_release`); no owner's own effect says so.

These values only decide the exploration order, which targets are assessed, and whether the optional quota boundary is worth continuing to search: they cannot mark a target feasible, cannot prove that the
incumbent is optimal, and cannot participate in physical readiness. A combined action may cancel a copy, so the predicted cost is not a lower bound of what a target leads to. Without the request's copies it is:
further actions only add to what a target loses. A target that is no cheaper than the incumbent even so is not assessed. Only a complete exact assessment together with the logical-adoption check can produce an adoptable plan.

### 8.5 No-pressure Path

The planner must first read all exact candidate identities. Only when the Program states explicitly that none of the candidates needs or is able to
improve the current materialization work through pressure may the best adoptable identity be sealed directly. As long as any candidate
is still expandable, the same bounded pressure domain is built; it cannot be skipped because the estimated cost is higher than the incumbent.

The final shared-capture split is chosen by the ResourceManager after the selected candidate has been determined. The Program validates and
consumes the `FinalScheduleIntent` inside the seal; the returned `ResourcePlan` no longer has a post-seal mutation API, and the summary the Scheduler sees
is already final.

### 8.6 Correctness Incumbent

If no identity target satisfies both the physical and the logical publication conditions, the planner assesses, outside the optional budget:

```text
root candidate
+ release all unprotected inactive cache
```

The root maximal target is built from the candidate-specific eligible domain; the selected source has no victim cell. It retains no
sacrificable cache value, but guarantees that a heuristic, target budget, or planning budget failure does not misjudge a runnable request as blocked.
Active requirements, source required coverage, the writer, and transaction pins always stay in the Program's requirement
union.

If the isolated root exceeds the static contract, the result is permanently infeasible; if the isolated root is feasible but the active guarantee,
a lane, or an open transaction blocks it, the result is temporarily blocked.

### 8.7 Bounded Heuristic Search

Materialization and capture use two typed entrypoints to one search. The incumbent of materialization is the verified
identity or the root maximal; that of a capture is Skip, replaced only by an exact `NetGain>0`.

Within one planning problem:

1. The ResourceManager mints the candidate/owner IDs and keeps the unique mapping to catalog capabilities; the Program builds, for each
   candidate, an eligible victim domain structurally lacking the selected source.
2. The Program holds the opaque targets and the sharded construction state; the Runtime orders the legal options by the predicted complete J and the deficit improvement,
   balancing value against forming a feasible plan quickly, without constructing State/KV actions.
3. Complete candidates are evaluated first, and after a failure repair continues according to the exact physical and logical feedback. Conditions such as Host geometry that cannot be proven from total bytes
   require earlier exact feedback. Ordinary alternatives are kept outside the local construction.
4. An alternative that its forecast leaves short of room is first completed by the cheapest construction options, once a target: an
   assessment costs as much as two hundred of them and would only confirm that room is short.
5. The complete joint post-state settles unique objects, aliases, Move/Fork, COW, Host geometry, and stage peaks.
   Only results that are physically feasible and logically adoptable participate in the final J and the stable tie-break comparison.
6. When any optional planning, work, or capacity budget is exhausted, the best verified incumbent is returned.

`ninferno_qwen3_5_pressure_plan_test` (no GPU) holds the search to the best plan there is, found by trying every one, on random small
caches. The chosen plan's price over the best one's, on 1000 caches of private conversations and on 1000 where a system prompt is shared:

| | best plan found | mean | worst | assessments |
|---|---:|---:|---:|---:|
| private conversations | 98.7 % | +0.01 % | +3 % | 3.7 |
| with a shared system prompt | 84 % | +0.2 % | +6 % | 5.1 |

Construction, repair, ordinary expansion, the maximal target, and seal share the candidate-specific domain and the exact evaluator.
Cursors, the target arena, and borrowed summaries are valid only within the same planning session/revision; stopping or discarding a batch cannot produce a
real resource mutation. After the search ends, old state is not resumed across decode/prefill.

The budgets are counted work, never time (`materialization_budget.h`,
[Deterministic decisions](deterministic-decisions.md)): the same catalog, prompt and boundary select the same cached states on
every machine, and a CPU test replays any decision. Every Program operation is charged work units from discrete facts of the
operation itself. One unit is the nominal host cost of one construction-option step (about 1 µs):

| Operation | Units |
|---|---|
| construction option | 1 |
| exact target assessment (identity, maximal, constructed, pending) | 200 + its projection work (one per owner decision or checkpoint-recovery alternative it projected) |
| target expansion | 200 + the targets it committed |

The planner predicts the next operation's cost from the units the previous ones were charged. Nothing bounds the search's
wall time but these units, so an assessment and an expansion are charged at the worst host cost expected of one (about
200 µs, against a typical 20 µs): at 200 µs an assessment, a busy boundary still ends within about 10 ms and an idle one
within 50 ms. A construction option is charged 1 unit and assumed to take at most 1 µs. Beside an RTX 4070 Ti, over 512
searches of 64 conversations, a unit took 0.23 µs on average and 0.55 µs in the slowest. A capture decision has the 10 000
units of a busy boundary over all its scenarios and its private fallback (`kDecisionWork`). Every unit cost and boundary size is a declared estimate awaiting calibration on lab hosts against the
request log's `search_elapsed_ns` against `search_units` and `planning_elapsed_ns` against `planning_units`; a wrong one changes
only how much optional planning a boundary does.

The Engine provides an optional quota shared across the admission boundary: one ledger that the head and every backfill
inspection charge, so none of them resets it. It is 50 000 units when no other request is runnable and 10 000 when others
wait (the former 50 ms and 10 ms at the nominal unit, and at most 250 and 50 assessments). The mandatory identity assessments are charged to it too. The planner
first searches with a window of at most 5 000 units, whole where the only plan so far is the one that gives everything
up: a capture has no prompt left to read, and its victims may be priced at nothing, so a share of its price allowed no step
and the last resort was carried out (#2307). It then decides whether to extend it from the expected improvement still
obtainable and the completion cost: a search may spend a twentieth of the predicted saving, at 1 000 predicted device
nanoseconds a unit, shared by the affected requests. Every extension after the first also needs a better plan found since the
one before it; until there is any, work alone will do. An incomplete prediction gets only one exploration episode of at most
5 000 units, and realized gains cannot be used repeatedly to extend the quota. Neither of these two limits holds while the plan
in hand gives up later work so dear that a twentieth of it pays for the units spent and for one more window
([decision 482](decisions/482.md)). Targets, work, and session storage are still
independently bounded. A cancelled request keeps no optional headroom; its queue deadline is checked before inspection and
does not shorten the search.

The identity and root maximal correctness assessments are not cancelled when the optional quota is exhausted. The quota is
checked between Program operations against each operation's predicted cost; the final seal must still complete. The budget
therefore affects only cache quality, does not change mandatory readiness, and does not promise that the whole planning call
can be interrupted at an arbitrary moment.

A capture is searched the same way (`CapturePublicationPlanner`): to the search it is a request with nothing to compute that needs the
place of its checkpoint, and every idle owner may give one. What the checkpoint is worth with nobody giving way is known before the search, so there is
none where that is nothing, and the plan found is taken only if it costs less (8.3): Skip is the incumbent. Because the search goes by price
from the cheapest owner, a full cache of any size takes a new checkpoint in whenever something worth less is there. A search of its own had
walked the targets of all owners from the first slot on, and given up at once where they were more than 50. A server with its
default places has more than that as soon as they are taken, and from then on it kept no conversation that began
(Gemma 4 26B on an RTX 3060: 13 of 40 second turns found their first one).

A shared checkpoint with every place taken has one scenario for each prefix it could replace. They come in the order of what those are worth, each
with half of the work that is left, and leave half of the decision to the private fallback. The request log's interval record
reports `context_cache.capture_search` (decisions, targets, elapsed_ns, and the longest decision since start).

### 8.8 Objective Function and Determinism

For an exact feasible assessment:

```text
J = price(Program machine work)
  + ResourceManager portfolio loss
```

The Program forms only the canonical transfer/prefill work and enumerates the supported physical recipes for checkpoint recovery;
the ResourceManager provides demand, retention, and shared credit; the runner prices and compares uniformly using the immutable
machine cost model of the same planning problem. The cost model does not enter the Program API; it can only change the exploration and selection
order of verified targets, and cannot change physical status, readiness, source protection, or target generation.

Under equal `J`, the preferences in order are:

1. fewer impacts on checkpoints with observed hits, keeping the most recent hits;
2. fewer owner evictions, checkpoint deletions, copy operations, and transferred bytes;
3. less remaining Text/Vision prefill;
4. more reused prompt tokens;
5. the current session binding;
6. the stable ordinal of candidate and target.

The stop reason describes only the actual boundary: `no_pressure`, `queue_exhausted`, `target_budget`,
`expansion_capacity`, `planning_budget`, `work_budget`, or `insufficient_expected_gain`.
`planning_budget` also covers the case where the next indivisible operation is predicted not to fit in the remaining margin. None of them claims global optimality of the current target graph or of the real
TTFT.

### 8.9 Readiness

There are only four final outcomes:

| Outcome | Meaning |
|---|---|
| `PermanentlyInfeasible` | The isolated root completion requirement exceeds the current Engine contract |
| `TemporarilyBlocked` | A single request is feasible, but the current active/lane/transaction state blocks it |
| `NeedsTransfer` | The target is feasible and needs an asynchronous transfer or pressure stages |
| `Ready` | The target is already Device-ready and can be published synchronously at the current boundary |

`TemporarilyBlocked` is rechecked only after a lane, FIFO protection, open transaction, or resource revision changes.
Ordinary decode does not rerun the planner.

---

## 9. Resource Transition

### 9.1 Three Objects

A terminal state that needs allocation, pressure, or transfer goes through:

```text
ResourcePlan
  -> RunningTransaction
  -> ResourceResult
```

- `ResourcePlan`: an immutable, move-only, revision-bound transition sealed by the Program;
- `RunningTransaction`: the sole global resource transition the Program is currently executing;
- `ResourceResult`: the complete stable result, either Committed or Aborted.

A finish, discard, or inactive release that is already covered by the active reservation and needs no new allocation/transfer can complete as a
zero-stage atomic transition, but still obeys the same serialization, revision, and complete-result rules.

### 9.2 Start

Before the first mutation, the Program re-validates:

1. the plan's `resource_revision`;
2. the capability generations of the source, victims, and destinations;
3. the logical publication capacity already reserved by the ResourceManager;
4. the current allocator's capacity and geometry for each ordered stage;
5. the source/victim dependencies and active protections.

A stale or no longer feasible plan has no physical side effects before start. After a successful start, the source, victims, and destinations are
claimed/pinned, the plan is linearly consumed, and the candidate or target is no longer replaced.

Before calling the Program start, the ResourceManager first establishes the unique logical transaction record and marks all sources/victims and
publication destinations as claimed/reserved. The Program completes its own preflight before the first physical mutation.
When a synchronous start returns Aborted, the ResourceManager rolls back the complete logical claim; after a successful start, the logical record and the Program
transaction coexist until stable result adoption or Engine-wide cleanup.

### 9.3 Progress

A transaction may advance across synchronous copies or CUDA events. Each replacement follows:

```text
destination reserved
  -> copy complete
  -> epoch/coverage verified
  -> replacement published
  -> old replica released when unreferenced
```

Materialization and active capture share one monotonic pressure phase:

```text
HostReleases -> CopyPreparation -> CopiesInFlight? -> CopyPublication -> Committed
```

The phase is the sole authority for the global pressure order. Each owner work item may store execution facts about whether the destination/copy has actually been committed and whether the
mutation has been published, used to form the absolute result; these facts cannot change or bypass the global phase. With no copy, it goes from
`CopyPreparation` directly to `CopyPublication`. Cancellation is adopted only at a stable phase boundary, and a Host
release or victim eviction that has already been published is reported through the absolute `ResourceResult`.

There is at most one global resource transition at a time. Existing active execution may interleave with a transfer only if it uses its own existing reservation
and does not touch the transaction mappings.

### 9.4 Commit

Commit publishes:

- the new active sequence or checkpoint;
- the selected source disposition;
- the committed owner/checkpoint degradation;
- stable State/KV placements;
- transaction pin/reservation cleanup;
- the necessary `resource_revision` change.

The `ResourceResult` contains the absolute result the ResourceManager needs to adopt the logical terminal state, and contains no
delta from which the upper layer could rebuild physical occupancy. Each owner claim is bound to the exact `CheckpointRef` deletion set, not merely the deletion count;
the ResourceManager verifies item by item that the final summary is exactly the original checkpoint set minus that set. A replacement with the same count but different
checkpoints therefore fails before any catalog mutation. The ResourceManager has reserved the adoption storage before start, so adoption after commit
cannot make any new capacity decision.

### 9.5 Abort

Cancellation or an execution failure before publication can yield a request-local abort, as long as the Program can still form a stable physical state.
Abort guarantees:

- the selected source is still valid;
- the target has no half-Active or half-published checkpoint;
- unused destinations, reservations, and pins are released;
- victim demotions/deletions that have safely completed are explicitly recorded in the `ResourceResult`.

A legal pressure degradation completed after a replacement has been published does not need to be copied back to the original placement. The ResourceManager
adopts the actual terminal state in the abort result, rather than replaying intermediate receipts.

If the Program can no longer form an interpretable stable state, it enters Engine-wide failure.

### 9.6 A Request That Ends Early

A request that its client closes between two calls, or that gives its lane up for want of KV, is catalogued as a finished one: its endpoint is the end of
the last call. An endpoint owns its StateImage without a checkpoint reference, and whoever releases the last reference frees the image. So an endpoint
stays only in an image that is its sequence's alone:

- between two calls, in a decode round, or after a capture to Host the lane has such an image;
- right after a capture on the Device it stands in the captured image. That is still the sequence's alone when the capture published its own checkpoints.
  When it published a shared prefix as well, no endpoint is kept: the prefix stands at this very token, and the same prompt goes on from it;
- before its first call a lane may still read an image it borrowed (a shared prefix, a retained conversation, an anchor). Nothing is catalogued then, and
  the owner keeps the image.

The next prompt's drafter has to go on from the endpoint as well. Whether it can is told by the place the drafter itself has come to, not by whether the
request drafts: every prompt takes the drafter along, an answer only while it is drafted.

| The drafter of the lane | What is catalogued |
|---|---|
| none | the endpoint and the checkpoints |
| MTP heads, at most one token behind the lane, with that token's hidden state | the same; the next prompt makes the key of that token again (`MtpBridgeMode`) |
| DFlash, level with the lane | the same |
| further behind: in an answer decoded plainly, or DFlash between two rounds | the checkpoints it has reached |

The hidden state is one column of the last call, kept in the sequence's image. A unit that does not end its prompt leaves it there with a copy of a few
KB on the card, because the next call of any lane writes over it. To read the last token once more at the resume instead would not do: the recurrent
state has taken it in already (DECISIONS 209).

---

## 10. Retention, Session, and Publication

### 10.1 Retention Policy

The private retention class says how soon a conversation is expected back before it has come back once (8.3), and provides no fixed eviction
order. The value of a shared owner comes from real demand and the not-yet-expired explicit credit. The planner may combine:

- deleting redundant replicas;
- demoting a Device KV replica to Host-only;
- deleting checkpoints or suffix coverage that are no longer retained;
- evicting a complete inactive owner.

If a placement change would delete a checkpoint's last complete State or required KV coverage, the same
target must first establish a replacement, or delete that checkpoint at the same time.

Placement changes only at the resource boundaries of admission, capture, finish, or explicit inactive release. Ordinary decode
runs no periodic promotion/demotion.

### 10.2 Session Ordering

The SessionKey belongs to the ResourceManager and provides only candidate lookup and binding. The Program does not read the SessionKey.

Each request that may update the SessionIndex receives a monotonic `publication_order`:

- a new result can replace the current binding only if its order is greater;
- an older request that completes later becomes an anonymous cache or is released per policy;
- a matching private source may consume-to-active when legal;
- a shared source always stays immutable;
- abort can restore only the former binding for which it still holds the exact claim.

The capability generation determines whether a handle is still valid, and the publication order determines which completed result updates the session; the two have different responsibilities.

### 10.3 Logical Publication Capacity

The ResourceManager must reserve the active/private/shared destination slot before the Program mutation. The logical
adoption after the Program commit no longer expands capacity or searches for slots.

A private Move can reuse the source descriptor; root or Fork needs a destination. An optional capture without a slot is skipped;
a terminal Finish without legal publication capacity adopts Discard.

---

## 11. Configuration Semantics and Boundedness

`ContextCacheOptions` is resolved into fixed capacities at Engine construction:

| Configuration axis | Architectural meaning |
|---|---|
| `device_state_slots` | Device checkpoint StateImages that may be retained beyond the active guarantee |
| `host_state_slots` | Complete Host StateImages |
| `host_kv_capacity_bytes` | Total capacity of the typed packed Host KV arena |
| `max_private_continuations` | Private owner/catalog capacity |
| `max_shared_prefixes` | Shared immutable owner/catalog capacity |
| `max_long_anchors_per_continuation` | Limit on retained long checkpoints per private history |

All stores, catalogs, the Program's unique-object scratch, and reusable planner frontiers are built to the resolved limits.
The target arena, hash, and assessment storage of each pressure planning session obtain their
capacity at the session start at fixed limits; target expansion must not exceed that capacity. The capacity required by logical claim manifests and adoption must be obtained before
the Program mutation. The external markers per request are fixed at most four, the Frontend candidates at most three, and the demand window is fixed at
32; these are product semantics and algorithmic boundedness, not tunable capacity axes.
The configuration must satisfy:

- the private continuation capacity covers at least all active requests;
- the total Device State capacity is `max_concurrency + device_state_slots`;
- Host State and Host KV are charged independently;
- logical counts, address-space counts, and storage sizes are representable;
- the Program can deliver the minimum active capacity and the selected backend requirements.

When the context cache is disabled, root-only semantics apply: inactive continuations are neither read nor published, the Device/Host checkpoint
capacity is zero, but the State/KV reservation required by active execution is unchanged.

Public defaults and startup commands are maintained by `EngineOptions`, the [CLI](../cli.md), and [Serving](../serving.md), and are not duplicated in this architecture
document.

---

## 12. Core Invariants

1. The Scheduler selects the request first; the resource layer cannot change request order by cache value.
2. The ResourceManager is the sole authority for logical cache policy, and the Program is the sole authority for physical state.
3. Physical occupancy is counted by unique allocations and concrete reservations, not counted repeatedly by logical references.
4. Reclaim, Move/Fork, and COW must be derived from the complete joint post-state.
5. Every ordered transition stage must satisfy capacity and allocator geometry.
6. A prefix hit must have exact identity, a complete StateImage, and all required typed KV coverage.
7. A published checkpoint is immutable; each active continuation has at most one mutable writer.
8. The active completion reservation cannot be borrowed or reclaimed before the terminal resource result is adopted.
9. There is at most one global resource transition at a time, and a sealed plan is bound to `resource_revision`.
10. A stale rejection before start has no physical side effects; after start the candidate or target cannot be replaced.
11. Program commit/abort both return a complete stable terminal state; the ResourceManager adoption is preallocated and cannot fail.
12. Root plus releasing all unprotected inactive cache is the correctness fallback outside the bounded search.
13. The planner cost model only orders feasible targets and does not participate in physical correctness.
14. A session binding accepts only a greater publication order.
15. Retention or capture failure must degrade to skip/release, so that the active lane has a finite terminal state.
16. Shared publication must be strictly better than the private-only baseline; a single demand can contribute only its maximum
    saving across nested prefixes.
17. Candidate selection is not a resource reservation; the actual capture target must re-prove the complete physical terminal state against the current revision after the frontier
    arrives.

---

## 13. Implementation Locations

| Responsibility | Primary location |
|---|---|
| logical catalog, claims, session policy | `src/runtime/engine/context_cache/resource_manager.h` |
| bounded target ledger and common search primitives | `src/runtime/engine/context_cache/resource_search.h` |
| cross-candidate bounded planner | `src/runtime/engine/context_cache/materialization_planner.h` |
| typed capture-publication bounded entrypoint (shared and private) | `src/runtime/engine/context_cache/capture_planner.h` |
| shared/private portfolio value | `src/runtime/engine/context_cache/context_portfolio_value.h` |
| how soon a conversation is expected back | `src/runtime/engine/context_cache/conversation_pace.h` |
| machine cost model | `src/runtime/engine/context_cache/context_cost.cpp` |
| prefill measurement signature | `src/models/qwen3_5/measurement.cpp` |
| common resource summaries | `src/runtime/contract/resources.h` |
| unique-object projection contract | `src/models/qwen3_5/program/planning/resource_projection.h` |
| target domain, projection, and transaction | `src/models/qwen3_5/program/planning/`, `src/models/qwen3_5/program/transactions/` |
| State stores | `src/models/qwen3_5/program/storage/state_store.h` |
| logical KV/address spaces | `src/models/qwen3_5/program/storage/kv_store.h` |
| Host KV extents | `src/models/qwen3_5/program/storage/host_kv_store.h` |
| public capacity options | `include/ninferno/types.h` |

The paths serve to locate the current implementation and do not change the ownership boundaries defined in this document.
