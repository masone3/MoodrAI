"""
catalogue_page.py
-----------------
Turn the catalogue database into one self-contained HTML page: a 3x3 mood map that doubles
as the filter, a search box, a "newly added" section and markers for corrected songs.
The local app (serve.py) adds the playlist buttons and the add-songs controls on top of it.
"""
import json
from datetime import datetime
from pathlib import Path

from codebase.moods import BORDERLINE_MARGIN, GRID

COLORS = {
    "intense": "#b4474f", "energetic": "#c9763c", "euphoric": "#c9a63a",
    "brooding": "#7a5f9a", "neutral": "#8c8a83", "cheerful": "#7f9f4e",
    "melancholy": "#4f6fa8", "mellow": "#4a9a8f", "serene": "#5aa0b8",
}


def song_rows(conn):
    rows = []
    for r in conn.execute("SELECT * FROM tracks"):
        pinned = bool(r["mood_override"])
        rows.append({
            "title": r["title"] or Path(r["file"]).stem,
            "artist": r["artist"] or "",
            "file": r["file"],
            "mood": r["mood"],
            "pinned": pinned,
            "borderline": (not pinned) and r["margin"] < BORDERLINE_MARGIN,
            "match": r["match_status"],
            "url": r["spotify_url"] or "",
            "added": r["added_at"],
        })
    return rows


def render_page(conn):
    # layout comes from moods.py, so the page can never drift from the real mood map
    layout = [[GRID[(arousal, valence)] for valence in ("low", "mid", "high")]
              for arousal in ("high", "mid", "low")]
    # "</" is escaped so a song title can never end the script block early
    data = json.dumps(song_rows(conn), ensure_ascii=False).replace("</", "<\\/")
    return (TEMPLATE
            .replace("__LAYOUT__", json.dumps(layout))
            .replace("__COLORS__", json.dumps(COLORS))
            .replace("__GENERATED__", datetime.now().strftime("%Y-%m-%d %H:%M"))
            .replace("__DATA__", data))  # last, so song text can't be mistaken for a placeholder


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Moodr</title>
<style>
:root{
  color-scheme:light dark;
  --bg:#fafaf9;--surface:#ffffff;--fg:#1c1917;--muted:#6b6560;
  --line:#e7e5e0;--line-strong:#d3d0ca;--ink:#1c1917;--on-ink:#fafaf9;--focus:#2563eb;
  --font:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",sans-serif;
  --s1:4px;--s2:8px;--s3:12px;--s4:16px;--s5:24px;--s6:32px;--s7:48px;
  --r:10px;--r-sm:6px;
}
@media (prefers-color-scheme:dark){:root{
  --bg:#131211;--surface:#1b1a18;--fg:#f3f1ed;--muted:#a09a92;
  --line:#2b2926;--line-strong:#3d3a36;--ink:#f3f1ed;--on-ink:#131211;--focus:#7db0ff}}
*{box-sizing:border-box}
[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--fg);font:400 15px/1.5 var(--font);
  -webkit-font-smoothing:antialiased}
main{max-width:960px;margin:0 auto;padding:var(--s7) var(--s4) 96px}
h1{margin:0;font-size:1.75rem;font-weight:600;letter-spacing:-.02em}
.sub{margin:var(--s1) 0 var(--s6);color:var(--muted)}
.eyebrow{margin:var(--s6) 0 var(--s3);font-size:.75rem;font-weight:600;letter-spacing:.06em;
  text-transform:uppercase;color:var(--muted)}
.hint{margin:var(--s3) 0 0;max-width:68ch;font-size:.8125rem;color:var(--muted)}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
a:focus-visible,button:focus-visible,input:focus-visible,select:focus-visible{
  outline:2px solid var(--focus);outline-offset:2px}
@media (prefers-reduced-motion:reduce){*{transition:none!important}}

.btn{display:inline-flex;align-items:center;justify-content:center;min-height:40px;
  padding:0 var(--s4);border:1px solid var(--line-strong);border-radius:var(--r-sm);
  background:transparent;color:var(--fg);font:inherit;font-weight:500;cursor:pointer;
  transition:border-color .15s,background .15s}
.btn:hover{border-color:var(--fg)}
.btn.primary{background:var(--ink);color:var(--on-ink);border-color:var(--ink)}
.btn.ghost{border-color:transparent;color:var(--muted)}
.btn.ghost:hover{color:var(--fg);border-color:var(--line-strong)}
.btn:disabled{opacity:.5;cursor:default}
input[type=search],select{min-height:40px;padding:0 var(--s3);border:1px solid var(--line-strong);
  border-radius:var(--r-sm);background:var(--surface);color:var(--fg);font:inherit}

.map{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:var(--s2)}
.cell{display:flex;align-items:center;gap:var(--s2);min-height:48px;padding:0 var(--s4);
  border:1px solid var(--line);border-radius:var(--r-sm);background:var(--surface);
  color:var(--fg);font:inherit;text-align:left;cursor:pointer;
  transition:border-color .15s,background .15s}
.cell:hover{border-color:var(--fg)}
.cell[aria-pressed="true"]{background:var(--ink);color:var(--on-ink);border-color:var(--ink)}
.cell .name{flex:1;text-transform:capitalize}
.cell .n{font-size:.875rem;font-variant-numeric:tabular-nums;color:var(--muted)}
.cell[aria-pressed="true"] .n{color:inherit;opacity:.7}
.dot{width:10px;height:10px;border-radius:50%;flex:none}

.tools{display:flex;gap:var(--s2);margin:var(--s6) 0 var(--s3)}
.tools input{flex:1;min-width:0}
.list{list-style:none;margin:0;padding:0}
.row{display:grid;grid-template-columns:minmax(0,1fr) auto 36px;gap:var(--s4);
  align-items:center;padding:var(--s4) 0;border-bottom:1px solid var(--line)}
.title{font-weight:500;overflow-wrap:anywhere}
.artist{font-size:.875rem;color:var(--muted)}
.meta{display:flex;flex-wrap:wrap;align-items:center;justify-content:flex-end;
  gap:var(--s2) var(--s3);font-size:.875rem}
.mood{display:inline-flex;align-items:center;gap:6px;text-transform:capitalize}
.mark{font-size:.6875rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.mark.strong{color:var(--fg)}
.pill{padding:1px var(--s2);border:1px solid var(--line-strong);border-radius:999px;
  font-size:.75rem;color:var(--muted)}
.pill.dashed{border-style:dashed}
.open{display:grid;place-items:center;width:32px;height:32px;border:1px solid var(--line-strong);
  border-radius:50%;color:var(--fg);text-decoration:none}
.open:hover{border-color:var(--fg)}
.empty{padding:var(--s5) 0;color:var(--muted)}
@media (max-width:640px){
  .map{grid-template-columns:1fr}
  .row{grid-template-columns:minmax(0,1fr) 36px}
  .meta{grid-column:1;justify-content:flex-start}
  .open,.slot{grid-column:2;grid-row:1}
}
</style>
</head>
<body>
<main>
<header>
  <h1>Moodr</h1>
  <p class="sub" id="sub"></p>
</header>
<div id="app-root"></div>
<section aria-labelledby="map-h">
  <h2 class="eyebrow" id="map-h">Browse by mood</h2>
  <div class="map" id="map" role="group" aria-label="Filter songs by mood"></div>
  <p class="hint">Rows run from high energy (top) to low energy (bottom). Columns run from darker (left) to brighter (right). Energy is the more reliable axis, so moods you pinned by hand are marked “corrected”.</p>
</section>
<div class="tools">
  <label class="sr" for="q">Search songs</label>
  <input id="q" type="search" placeholder="Search artist or title" autocomplete="off">
  <button class="btn ghost" id="clear" type="button">Clear</button>
</div>
<section id="new-wrap">
  <h2 class="eyebrow">Newly added</h2>
  <ul class="list" id="new"></ul>
</section>
<h2 class="eyebrow" id="count"></h2>
<ul class="list" id="list"></ul>
</main>
<script>
const D = __DATA__;
const LAYOUT = __LAYOUT__;
const COLORS = __COLORS__;
const PLAY = '<svg viewBox="0 0 24 24" width="12" height="12" aria-hidden="true"><path d="M8 5.5v13l11-6.5z" fill="currentColor"/></svg>';
let mood = null, q = "";
const $ = id => document.getElementById(id);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;   // textContent, never innerHTML: titles stay plain text
  return e;
};
const dot = m => { const d = el("span", "dot"); d.style.background = COLORS[m] || "gray"; return d; };
const counts = {};
D.forEach(t => counts[t.mood] = (counts[t.mood] || 0) + 1);

LAYOUT.forEach(r => r.forEach(m => {
  const b = el("button", "cell");
  b.type = "button";
  b.dataset.mood = m;
  b.setAttribute("aria-pressed", "false");
  b.append(dot(m), el("span", "name", m), el("span", "n", String(counts[m] || 0)));
  b.onclick = () => { mood = (mood === m) ? null : m; render(); };
  $("map").append(b);
}));

function row(t) {
  const li = el("li", "row");
  const info = el("div", "info");
  info.append(el("div", "title", t.title), el("div", "artist", t.artist));
  const meta = el("div", "meta");
  const mo = el("span", "mood");
  mo.append(dot(t.mood), t.mood);
  meta.append(mo);
  if (t.pinned) meta.append(el("span", "mark strong", "corrected"));
  else if (t.borderline) meta.append(el("span", "mark", "borderline"));
  if (t.match === "review") meta.append(el("span", "mark", "check match"));
  if (t.match === "no_match") meta.append(el("span", "mark", "no spotify match"));
  li.append(info, meta);
  if (t.url.startsWith("https://open.spotify.com/")) {
    const a = el("a", "open");
    a.innerHTML = PLAY;   // fixed icon markup only; no song data ever goes through innerHTML
    a.href = t.url; a.target = "_blank"; a.rel = "noopener";
    a.title = "Open in Spotify"; a.setAttribute("aria-label", "Open " + t.title + " in Spotify");
    li.append(a);
  } else {
    li.append(el("span", "slot"));
  }
  return li;
}

function fill(ul, items, empty) {
  if (!items.length) { ul.replaceChildren(el("li", "empty", empty || "No songs here yet.")); return; }
  ul.replaceChildren(...items.map(row));
}

function render() {
  document.querySelectorAll(".cell").forEach(b =>
    b.setAttribute("aria-pressed", String(b.dataset.mood === mood)));
  $("new-wrap").hidden = Boolean(mood || q) || !D.length;
  fill($("new"), [...D].sort((a, b) => b.added.localeCompare(a.added)).slice(0, 8));
  const list = D.filter(t => (!mood || t.mood === mood) &&
      (!q || (t.title + " " + t.artist + " " + t.file).toLowerCase().includes(q)))
    .sort((a, b) => (a.artist + a.title).localeCompare(b.artist + b.title));
  $("count").textContent = list.length + " of " + D.length + " songs" + (mood ? " · " + mood : "");
  fill($("list"), list, D.length ? "No songs match." : "No songs yet. Add some to get started.");
}

$("q").oninput = e => { q = e.target.value.trim().toLowerCase(); render(); };
$("clear").onclick = () => { mood = null; q = ""; $("q").value = ""; render(); };
$("sub").textContent = D.length + (D.length === 1 ? " song" : " songs") + " · " +
    D.filter(t => t.pinned).length + " corrected by you · generated __GENERATED__";
render();
</script>
</body>
</html>
"""