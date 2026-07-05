# Codebase-Aware Research Digest

*A daily research-monitoring system that understands what your team is actually building, filters the day's new papers against your real code, and tells you specifically how each relevant paper could help your current work.*

---

## 1. The Problem

Our moat as a startup is speed of iteration: finding, testing, and shipping the newest research before the big companies do. But keeping up with research has become a full-time job that nobody has time for.

The pain has three layers, each worse than the last:

**Discovery.** Hundreds of papers hit arXiv every day. In an active area like robotics or ML, a single sub-category can produce 50–100 papers daily. Impactful work gets buried simply because there is too much of it. We miss things not because we can't understand them, but because we never see them.

**Triage.** Even if we saw every paper, we couldn't read them all. We need someone to decide *which* handful actually matter to us — not to "robotics in general," but to the specific thing we are building this week.

**Application.** The hardest part. A relevant paper is only useful if someone connects it to our actual system: "this addresses the exact failure mode in our current pipeline, and here's how you'd try it." That connection normally requires a senior engineer who both reads the paper and knows our codebase intimately. That's the scarcest resource we have.

Existing tools help with layer 1 and partially with layer 2. **Nothing on the market touches layer 3**, which is where the real value is.

---

## 2. What Already Exists (and Why It's Not Enough)

We surveyed the current landscape. The better tools are genuinely intelligent — this is not a keyword-alert problem anymore — but they all share the same blind spot.

### The good tools are already semantic, not keyword-based

- **Scholar Inbox** embeds ~3M papers plus every new arXiv/bioRxiv submission and trains a *personalized classifier* on the papers you rate up or down. A niche like "VLAs for robotic arms to improve ACT" forms a real semantic cluster, so it surfaces neighbors even when they don't use your exact words. Free, academic.
- **PaperFlow** and **WisPaper** work on the same embedding-similarity principle, narrowing the daily firehose to a few highly relevant papers per your profile.
- **Semantic Scholar** (AI TLDRs + alerts), **Papers with Code** (links papers to implementations), and **ArXiv Sanity** (SVM-based recommendation) round out the mature options.

So the fear of "dumb keyword alerts" is already solved by the better products. That is *not* the gap.

### The real gaps — none of these tools close them

1. **No codebase awareness.** Every recommender models you from your *reading history and ratings*. None of them read your *code* — your repos, commits, open issues, or the actual problems you're stuck on. We searched specifically for this; the closest tool (`paper2repo`) runs the opposite direction (it finds repos for a given paper). Nothing reads *your* repo to understand where you are.

2. **No "you are here" mapping.** Because they can't see your progress, they rank by *similarity to your interests*, never by *fit to your current bottleneck*. They can tell you "this paper is about ACT." They cannot tell you "this paper's action-chunking change targets the exact stability problem in your `train.py`, and here's the two-line experiment to test it."

3. **Interest drift / staleness.** A ratings-trained classifier reflects what you liked over the past several months. When the project pivots mid-sprint, it lags. Your codebase, by contrast, always reflects where you are *today*.

**Conclusion:** the missing product is not a better paper *feed*. It's a layer on top of a feed that understands our code and translates papers into concrete, actionable next steps for our system. That layer doesn't exist as a product — so we build it.

---

## 3. The Idea

A **hybrid** system:

> Use a strong semantic recommender (or arXiv directly) as the raw daily input, then add an intelligence layer that (a) reads our repos to model where we actually are, (b) filters papers by fit to our *current problems* rather than general interest, and (c) annotates each keeper with a specific, code-aware "how this helps us and how to try it" note.

The recommender answers *"what's new and roughly relevant?"* Our layer answers the two questions that actually matter: *"does this help what I'm building right now?"* and *"what exactly do I do with it?"*

---

## 4. How It Works — Architecture

The system runs as an automated daily job with four stages.

### Stage 1 — Ingest (the raw feed)

Each morning, pull the day's new papers from the relevant sources and categories. Options, roughly in order of effort:

- **arXiv API directly** — pull new submissions in target categories (e.g. `cs.RO`, `cs.LG`, `cs.CV`, `cs.AI`). Free, no account, full control.
- **Semantic layer on top** — optionally use embeddings to pre-rank against our interest profile before the expensive per-paper analysis, to keep costs down.
- **Secondary sources** — Papers with Code (for papers that ship implementations — high value for us), major conference proceedings.

### Stage 2 — Model our state (the differentiator)

Read our codebase to build a living picture of where we actually are:

- Pull our repos (via the GitHub connector, or from public URLs).
- Extract signal from: README and docs (what the project is), recent commits (what we're actively changing), open issues and TODOs (what we're stuck on), model/training config and code structure (our current approach), and dependency manifests (our stack).
- Distil this into a compact **project state profile**: "We run ACT-style imitation learning on a 6-DoF arm. Current focus: improving action-chunk stability and sample efficiency. Known pain points: X, Y. Stack: PyTorch + Z."

This profile is regenerated periodically so it always reflects *today's* work, not a stale interest history. The GitHub access model that powers this stage — how the user grants it, what it reads, and how it feeds discovery — is detailed in **Section 5**.

### Stage 3 — Filter & rank (fit, not similarity)

For each new paper, judge it against the **project state profile**, not against a generic keyword list. Score on:

- **Relevance to current focus** — does it touch what we're building this sprint?
- **Actionability** — is there a concrete technique, result, or code we could adopt?
- **Impact-vs-effort** — how much could it move our metrics relative to integration cost?

Keep only the handful that clear the bar. A day with nothing genuinely relevant should return *nothing* — no filler.

### Stage 4 — Annotate & deliver (the "how to use it" layer)

For each keeper, produce a short, specific note:

- **What it is** — 2–3 sentence plain-language summary.
- **Why it matters to us** — tied to a specific part of our system or a known pain point.
- **How to try it** — the concrete next step: which file/module it touches, the minimal experiment to validate it, expected effect, and rough effort.
- **Links** — paper, and code/implementation if one exists.

Delivered as a digest each morning (file, email, Slack, or Notion — our choice), readable in a few minutes.

---

## 5. GitHub Repo Access — The Core of the System

Repo access is not a nice-to-have bolt-on; it is the engine that makes everything else work. It's what lets the project understand *exactly* what we're building, point at *specific* code when it suggests an improvement, and — most valuably — find papers we didn't even know to look for. This section spells out how the user grants access, what the system reads, and how that access improves every stage.

### 5.1 How the user grants access

The user should be in full control of what the project can see, and be able to change it at any time. Three supported paths, from least to most integrated:

1. **Public repo URLs (zero setup).** The user simply pastes one or more public GitHub URLs. The project pulls the code read-only. Good for a first run or for open-source projects — no authorization needed.
2. **GitHub connector (recommended).** The user authorizes the GitHub connector once (via connector settings). This grants the project read access to the specific repos the user selects — including private ones — and, crucially, keeps that access *live*, so the system always sees the latest commits, issues, and branches without re-uploading anything.
3. **Per-repo scoping.** Whether public or connected, the user picks exactly which repos (and optionally which branches or directories) are in scope. They can add a repo when a new workstream starts, or remove one when it's no longer relevant. Access is read-only by default — the system reads to understand, it does not write to our code.

The guiding principle: **the user grants, scopes, and revokes; the project only reads what it's been pointed at.**

### 5.2 What the system reads (and why each signal matters)

Once granted, the project builds and maintains an up-to-date model of our work by reading:

- **README, docs, design notes** — the *intent*: what this project is trying to do.
- **Recent commits and PRs** — the *motion*: what we're actively changing right now. This is what keeps the model current instead of stale.
- **Open issues, TODOs, `FIXME`s** — the *pain*: the specific problems and bottlenecks we're stuck on. These are gold for matching papers to real needs.
- **Model / training code and configs** — the *approach*: e.g. that we use an ACT-style policy with a particular encoder, chunk size, and sampling scheme.
- **Dependency manifests / lockfiles** — the *stack*: frameworks and versions, so suggestions are compatible with what we actually run.
- **Directory structure and module names** — the *map*: so the system can point to `policy/act_head.py` by name rather than speaking in generalities.

All of this is distilled into the compact **project state profile** from Stage 2, and refreshed as the repos change.

### 5.3 How repo access sharpens each stage

Granting repo access upgrades the whole pipeline, not just one step:

- **More accurate discovery.** Instead of a fixed keyword list or a months-old interest profile, the search is driven by what the code says we're doing *this week*. If our commits shift from data collection to inference latency, the paper search shifts with them automatically.
- **Precise, code-anchored suggestions.** The system can say "this technique replaces the sampling loop in `act_head.py` that issue #142 flagged as slow" instead of "this is relevant to action chunking." It points at real files, real issues, real config values.
- **Compatibility-aware recommendations.** Because it knows our stack, it can flag when a paper's method would (or wouldn't) drop cleanly into our framework, and estimate integration effort honestly.
- **Better filtering — and honest silence.** Fit is judged against our actual open problems, so low-value papers get dropped and a day with nothing relevant returns nothing.

### 5.4 Finding what we didn't know to look for

This is the payoff that keyword tools structurally cannot deliver. Because the system understands our *problems* — not just our stated interests — it can surface work from adjacent fields that we would never have searched for:

- A **latency** problem in our inference code might be best solved by a distillation or consistency-model paper from the *generative modeling* literature, not the robotics feed we normally watch.
- A **data-efficiency** bottleneck visible in our training logs might be addressed by a paper on augmentation or representation learning that never mentions robotic arms.
- A recurring **failure mode** described in our issues might match a technique from control theory or a different embodiment entirely.

By reasoning from "here is the problem this codebase is trying to solve" rather than "here are the words this team typed," the system connects our real bottlenecks to solutions across the literature — the serendipitous, cross-domain finds that are exactly where a competitive edge comes from.

### 5.5 Trust and control

- **Read-only.** The system reads repos to understand them; it never pushes changes to our code.
- **Scoped.** Only the repos (and branches/paths) the user selects are ever accessed.
- **Revocable.** Access can be narrowed or fully revoked at any time from connector settings; the project immediately loses visibility into anything removed.
- **Transparent.** The digest can cite *which* files, issues, or commits drove each recommendation, so we can always see why a paper was suggested.

---

## 6. Example Output (illustrative)

> **Paper:** *Consistency Policies for Faster Action Chunking* (arXiv:XXXX.XXXXX)
>
> **What it is:** Replaces the diffusion sampling step in action-chunked policies with a consistency-model formulation, cutting inference to a single forward pass with negligible success-rate loss on manipulation benchmarks.
>
> **Why it matters to us:** Our `policy/act_head.py` currently does multi-step sampling at inference — the latency bottleneck you flagged in issue #142. This targets exactly that.
>
> **How to try it:** Swap the sampling loop in `act_head.py` for the single-step consistency objective; retrain the head only (no need to touch the encoder). Est. ~1 day to prototype on the existing pick-place eval. Expected: ~3–5× faster inference at similar success rate.
>
> **Links:** [paper] · [official code]

This is the layer no existing product provides.

---

## 7. What We'd Need

- **GitHub access** — the GitHub connector authorized (currently not connected — enabled via connector settings), *or* public repo URLs to pull directly. The user scopes exactly which repos are in play and can revoke at any time. This is what powers Stage 2 and the whole differentiator (see **Section 5**).
- **A project description** — a short seed of what we're working on and our current priorities, to bootstrap the profile before code analysis refines it.
- **Delivery preference** — where the digest should land (markdown file, email, Slack, Notion).
- **Scope** — which arXiv categories/sources to watch, and how aggressive the filter should be (a few high-confidence hits vs. broader coverage).

---

## 8. Build Phases

**Phase 0 — Manual proof of value (today).**
A one-off run: point at our public repos, pull the last few days of papers in our categories, and produce a sample annotated digest by hand. Confirms the output is actually useful before automating.

**Phase 1 — Scheduled daily digest.**
Automate stages 1–4 as a daily task. Fixed category list, project profile from a seed + repo read, digest delivered each morning. This is the minimum viable version and is buildable now.

**Phase 2 — Live codebase modeling.**
Auto-refresh the project state profile from recent commits/issues on a cadence, so relevance tracks the work in real time without manual updates.

**Phase 3 — Feedback loop.**
Let us rate digest items; feed that back to sharpen the filter — combining the "fit to code" signal with a learned "what we found useful" signal.

**Phase 4 — Team-wide + memory.**
Multiple project profiles (per team/workstream), and a memory of what we've already read/tried so it stops resurfacing known work and can say "this builds on the paper you adopted last month."

---

## 9. Why This Is Worth Building

The market has solved *discovery* and mostly solved *triage*. The unsolved, highest-value problem — connecting new research to our specific codebase and turning it into a concrete next step — is exactly the thing that protects our iteration-speed moat. It's also the thing a generic product can't offer, because it requires access to *our* code and understanding of *our* progress. That's a durable advantage for us and a natural fit for an agent that can both read our repos and reason about the literature.

---

*Next step: authorize GitHub (or share repo URLs) and provide a one-paragraph description of current priorities, and we can run Phase 0 immediately.*
