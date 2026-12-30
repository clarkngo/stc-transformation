# stc-transformation

Static HTML documentation hub for STC (School of Technology and Computing, City University of Seattle). Every doc is a standalone, self-contained HTML file — no build step, no backend. `index.html` is the public homepage; `workroom.html` is the working index of everything else.

## Initiative Hubs

As of 2026-08-20 the site is organized around dedicated **Initiative Hub** pages — each one a curated, growing index of the meeting notes, briefings, research, and plans for one active STC initiative. They're linked from the "Initiative Hubs" section near the top of `workroom.html`.

| Hub file | Covers |
|---|---|
| `blue-tech-maritime-hub.html` | Blue Tech / maritime AI, the practitioner-publisher content model |
| `frontline-spd-hub.html` | Frontline workers / CityU × Seattle PD AI partnership |
| `cityux-hub.html` | CityUX — the open-ecosystem funnel, Open edX platform. **Also covers work filed under this initiative's earlier names: AILI (AI Lifelong Institute) and Applied Intelligence Center (AIC).** |
| `digital-twins-hub.html` | Digital Twins / Physical AI lab |
| `bsai-hub.html` | Bachelor of Science in AI (degree program) |
| `teaching-framework-hub.html` | STC's pedagogy — assessment/grading design, student engagement, faculty tooling, faculty-development learnings |
| `corporate-partnerships-hub.html` | Employer-facing AI-enablement / contract-training partnerships |
| `deospheres-hub.html` | DeoSpheres partnership (added 2026-10-14) — "AI Fluency for X" community courses (Korean American, Filipino/healthcare, trades), AI apprenticeships with Everett manufacturers on secure local AI, Microsoft Community First / Elevate funding |

### Convention: keep hubs current

**Whenever a new meeting-notes page, briefing, or research doc is created that belongs to one of these initiatives, update the relevant hub page(s) in the same piece of work — don't leave it to a later cleanup pass.**

1. Open the hub file(s) the new doc belongs to (a doc can belong to more than one — e.g. a president briefing that touches both Blue Tech and CityUX gets a row in both).
2. Add a `doc-row` entry inside the appropriate `<div class="group">` (or add a new group if it doesn't fit an existing one), following the existing markup pattern: title, one-line description, date.
3. Bump the hub's document count in its `meta-row` chip (`N documents`) to match.
4. If the new doc doesn't fit any of the initiatives, it's fine to leave it un-hubbed — not everything needs to belong to one (it can still live in `workroom.html`'s "Recently added" strip or an audience-band card as before).

This is separate from — and in addition to — the existing convention of adding new docs to the "Recently added" strip in `workroom.html`.

### Hub page template

Hub pages share one lightweight visual system (see `blue-tech-maritime-hub.html` for the clearest example): a `doc-header` (eyebrow, title, subtitle, meta chips, optional "Also known as" box for naming history), an `overview` prose block, and one or more `group` sections containing `doc-row` link rows. Keep new hubs or new sections within existing hubs consistent with this pattern rather than introducing new visual styles per-hub.

## Homepage and workroom

Since 2026-12-30 `index.html` is **public-facing only**: nothing internal goes on it (no meeting notes, briefings, plans, drafts, hubs or unlaunched initiatives), and it never links to `workroom.html` or to a page that does. Add an item there only when Clark asks.

`workroom.html` is the former homepage. It is unlisted (`noindex`), not private. Internal pages at the repo root use it as their "Home" link, not `index.html`.

`workroom.html` order: header → hero (`#hubs`/`#recent-added` anchor targets) → Initiative Hubs grid → live client-side search (filters hub cards, recent-items, audience-band cards, and archive cards by title/description) → "Recently added" strip → audience-band sections (Grant Research, Blue Tech, First Responders, Academic Affairs, Leadership & Strategy, Faculty, Students) → archived program history.

The audience-band sections predate the hub system and are kept as a complementary "browse by role" view — they are not being phased out, just supplemented.

## BSAI course design constraints

Standing rules for AI 410 / 420 / 430 / 440 live in `bsai-course-design-constraints.html`: (1) the official AAC-approved course description and outcomes are fixed, and materials adapt to them; (2) every hands-on unit runs in GitHub Codespaces; (3) free tiers and free resources first, and anything needing a paid key or billing account is optional only; (4) every HOS spans two weeks (Weeks 1–8), with checkpoints/reviews folded into Weeks 6 and 8 and the project in Weeks 9–10 — AI 410 is the reference schedule.

- **Meeting notes:** any meeting-notes page that discusses these courses (curriculum, tools, HOS, capstones) opens with a short reminder callout linking to `bsai-course-design-constraints.html`, and flags any decision in the meeting that conflicts with a rule.
- **New course/stack pages:** link to the constraints page near the top, as `courses/AI-410.html`, `courses/AI-420.html`, and `bsai-course-tech-stack-brainstorm.html` do.
