"""
catalogue_page.py

Turn the catalogue database into one self-contained HTML page.
"""

import sqlite3
import base64
import io
import json
import re
from functools import lru_cache
from pathlib import Path

from codebase.moods import BORDERLINE_MARGIN, GRID


ASSETS = Path(__file__).resolve().parent.parent / "assets"

LOGO_NAME = "moodraiclear"
LIGHT_LOGO_NAME = "moodraiclearlight"
ICON_NAME = "moodraim"
IMAGE_EXTS = {".png", ".webp"}

LOGO_MAX_HEIGHT = 320
ICON_MAX_HEIGHT = 256
SHOW_TITLE_TEXT = False

COLORS = {
    "intense": "#b4474f",
    "energetic": "#c9763c",
    "euphoric": "#c9a63a",
    "brooding": "#7a5f9a",
    "neutral": "#8c8a83",
    "cheerful": "#7f9f4e",
    "melancholy": "#4f6fa8",
    "mellow": "#4a9a8f",
    "serene": "#5aa0b8",
}


def song_rows(conn, allowlist=None):
    conn.row_factory = sqlite3.Row

    query = "SELECT * FROM catalogue"
    params = []

    if allowlist:
        query += " WHERE id IN (%s)" % ",".join("?" * len(allowlist))
        params = list(allowlist)

    rows = []

    for row in conn.execute(query, params):
        pinned = bool(row["mood"])
        margin = row["margin"]

        rows.append({
            "title": row["title"] or Path(row["file"]).stem,
            "artist": row["artist"] or "",
            "file": Path(row["file"]).name,   # don't leak local directories
            "mood": row["mood"],
            "pinned": pinned,
            "borderline": (
                not pinned
                and margin is not None
                and margin < BORDERLINE_MARGIN
            ),
            "match": row["match_status"],
            "url": row["spotify_url"] or "",
            "added": row["added_at"] or "",
        })

    return rows


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def find_asset(assets_dir, name):
    """Return the matching image asset, if one exists."""
    folder = Path(assets_dir)

    if not folder.is_dir():
        return None

    for path in sorted(folder.iterdir()):
        if (
            path.is_file()
            and path.suffix.lower() in IMAGE_EXTS
            and _norm(path.stem) == name
        ):
            return path

    return None


@lru_cache(maxsize=16)
def _encode(path, mtime_ns, max_height):
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGBA")

        if image.height > max_height:
            width = max(1, round(image.width * max_height / image.height))
            image = image.resize(
                (width, max_height),
                Image.Resampling.LANCZOS,
            )

        buffer = io.BytesIO()
        image.save(buffer, "PNG", optimize=True)

    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return "data:image/png;base64," + encoded


def asset_uri(path, max_height):
    """Return an embedded image URI, or an empty string if unavailable."""
    if path is None:
        return ""

    try:
        return _encode(str(path), path.stat().st_mtime_ns, max_height)
    except Exception:
        return ""


def render_page(conn, assets_dir=ASSETS, allowlist=None):
    layout = [
        [
            GRID[(arousal, valence)]
            for valence in ("low", "mid", "high")
        ]
        for arousal in ("high", "mid", "low")
    ]

    logo = asset_uri(
        find_asset(assets_dir, LOGO_NAME),
        LOGO_MAX_HEIGHT,
    )
    light_logo = asset_uri(
        find_asset(assets_dir, LIGHT_LOGO_NAME),
        LOGO_MAX_HEIGHT,
    )
    icon = asset_uri(
        find_asset(assets_dir, ICON_NAME),
        ICON_MAX_HEIGHT,
    )

    show_text = SHOW_TITLE_TEXT or not (logo or light_logo)

    if logo and light_logo:
        logo_tag = (
            f'<img class="logo" data-theme="light" src="{light_logo}" alt="">'
            f'<img class="logo" data-theme="dark" src="{logo}" alt="">'
        )
    else:
        logo_tag = (
            f'<img class="logo" src="{light_logo or logo}" alt="">'
            if light_logo or logo
            else ""
        )
    data = json.dumps(
        song_rows(conn, allowlist),
        ensure_ascii=False,
    ).replace("</", "<\\/")

    return (
        TEMPLATE
        .replace(
            "__ICON_TAG__",
            (
                f'<link rel="icon" type="image/png" href="{icon}">'
                if icon
                else ""
            ),
        )
        .replace(
            "__LOGO_TAG__",
            logo_tag,
        )
        .replace(
            "__LOGO_ONLY__",
            "false" if show_text else "true",
        )
        .replace(
            "__H1_CLASS__",
            "" if show_text else ' class="sr"',
        )
        .replace("__LAYOUT__", json.dumps(layout))
        .replace("__COLORS__", json.dumps(COLORS))
        .replace("__DATA__", data)
    )


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Moodr AI</title>
__ICON_TAG__
<style>
:root {
  color-scheme: light dark;
  --surface: #f8fafb;
  --focus: #2563eb;
  --selected-bg: #3b2f25;
  --selected-fg: #f1e6cf;
  --bg: #f0f3f4;
  --fg: #16181d;
  --muted: #5b6270;
  --line: #e3e6ea;
  --line-strong: #cdd2d9;
  --ink: #16181d;
  --on-ink: #f3f4f6;
  --mood-left-glow: rgba(71, 85, 105, .06);
  --mood-right-glow: rgba(59, 47, 37, .05);
  --grid: rgba(22, 24, 29, .05);
  --hover: #dce6eb;
  --mono: ui-monospace, "SF Mono", "JetBrains Mono", Menlo,
          Consolas, "Liberation Mono", monospace;
  --s1: 4px;
  --s2: 8px;
  --s3: 12px;
  --s4: 16px;
  --s5: 24px;
  --s6: 32px;
  --s7: 48px;
  --r: 0px;
  --r-sm: 0px;
}

@media (prefers-color-scheme: dark) {
  :root {
    --bg: #131211;
    --surface: #1b1a18;
    --fg: #f3f1ed;
    --muted: #a09a92;
    --line: #2b2926;
    --line-strong: #3d3a36;
    --ink: #f3f1ed;
    --on-ink: #131211;
    --focus: #7db0ff;
    --selected-bg: #f1e6cf;
    --selected-fg: #1c1917;
    --mood-left-glow: rgba(241, 230, 207, .08);
    --mood-right-glow: rgba(224, 166, 103, .08);
    --grid: rgba(243, 241, 237, .055);
    --hover: rgba(243, 241, 237, .05);
  }
}

* {
  box-sizing: border-box;
}

html,
body {
  overscroll-behavior-y: none;
}

[hidden] {
  display: none !important;
}

::selection {
  background: var(--ink);
  color: var(--on-ink);
}

body {
  margin: 0;
  color: var(--fg);
  font: 400 14px/1.55 var(--mono);
  -webkit-font-smoothing: antialiased;
  background-color: var(--bg);
  background-image:
    radial-gradient(circle at 12% 8%, var(--mood-left-glow), transparent 28%),
    radial-gradient(circle at 88% 72%, var(--mood-right-glow), transparent 30%);
  overflow-x: hidden;
}

#pixel-bg {
  position: fixed;
  inset: 0;
  width: 100%;
  height: 100%;
  z-index: 0;
  pointer-events: none;
  opacity: .8;
}

main {
  position: relative;
  z-index: 1;
  max-width: 960px;
  margin: 0 auto;
  padding: var(--s6) var(--s4) 96px;
}

.brand {
  display: flex;
  align-items: center;
  justify-content: center;
  flex-wrap: wrap;
  gap: var(--s5);
  margin: var(--s5) 0 var(--s4);
}

.logo {
  display: block;
  width: auto;
  max-width: 100%;
  height: clamp(64px, 10vw, 96px);
}

.logo[data-theme="dark"] {
  display: none;
}

@media (prefers-color-scheme: dark) {
  .logo[data-theme="light"] {
    display: none;
  }

  .logo[data-theme="dark"] {
    display: block;
  }
}

.brand[data-logo-only="true"] .logo {
  width: auto;
  height: auto;
  max-width: 100%;
  max-height: 350px;
}

h1 {
  margin: 0;
  padding-left: .22em;
  font: 700 clamp(2rem, 7vw, 3.75rem)/1 var(--mono);
  letter-spacing: .22em;
  text-transform: uppercase;
}

.sub {
  display: flex;
  align-items: center;
  gap: var(--s4);
  margin: 0 0 var(--s6);
  color: var(--muted);
  font-size: .75rem;
  letter-spacing: .14em;
  text-transform: uppercase;
  white-space: nowrap;
}

.sub::before,
.sub::after {
  content: "";
  flex: 1;
  height: 1px;
  background: var(--line-strong);
}

.action-title {
  font-family: var(--mono);
  letter-spacing: .04em;
  text-transform: uppercase;
}

.eyebrow {
  margin: var(--s6) 0 var(--s3);
  color: var(--muted);
  font: 600 .75rem/1.4 var(--mono);
  letter-spacing: .14em;
  text-transform: uppercase;
}

.hint {
  max-width: 72ch;
  margin: var(--s3) 0 0;
  color: var(--muted);
  font-size: .75rem;
}

.sr {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip: rect(0 0 0 0);
  white-space: nowrap;
}

a:focus-visible,
button:focus-visible,
input:focus-visible,
select:focus-visible {
  outline: 2px solid var(--focus);
  outline-offset: 2px;
}

@media (prefers-reduced-motion: reduce) {
  * {
    transition: none !important;
  }
}

.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  min-height: 40px;
  padding: 0 var(--s4);
  border: 1px solid var(--line-strong);
  border-radius: var(--r-sm);
  background: transparent;
  color: var(--fg);
  font: 600 .75rem var(--mono);
  letter-spacing: .1em;
  text-transform: uppercase;
  cursor: pointer;
  transition: border-color .15s, background .15s, transform .15s ease;
}

.btn:hover {
  border-color: var(--fg);
  background-color: var(--hover);
  transform: translateY(-1px);
}

.btn.primary:hover {
  background-color: var(--selected-bg);
}

.btn.primary {
  background-color: var(--selected-bg);
  color: var(--selected-fg);
  border-color: var(--selected-bg);
}

.btn.ghost {
  border-color: transparent;
  color: var(--muted);
}

.btn.ghost:hover {
  color: var(--fg);
  border-color: var(--line-strong);
}

.btn:disabled {
  opacity: .5;
  cursor: default;
}

#app-root {
  margin-bottom: var(--s6);
}

input[type="search"],
select {
  min-height: 40px;
  padding: 0 var(--s3);
  border: 1px solid var(--line-strong);
  border-radius: var(--r-sm);
  background: var(--surface);
  color: var(--fg);
  font: inherit;
  font-size: 16px;
}

.map .cell,
#app-root .action {
  background-color: var(--surface);
  background-image: none;
}

.map .cell[aria-pressed="true"],
#app-root .action[aria-pressed="true"] {
  background-color: var(--selected-bg);
  color: var(--selected-fg);
  border-color: var(--selected-bg);
}

.map {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: var(--s2);
}

section[aria-labelledby="map-h"] {
  margin-top: var(--s6);
}

.cell {
  display: flex;
  align-items: center;
  gap: var(--s2);
  min-height: 48px;
  padding: 0 var(--s4);
  border: 1px solid var(--line);
  border-radius: var(--r-sm);
  color: var(--fg);
  font: inherit;
  text-align: left;
  cursor: pointer;
  transition: border-color .15s, background .15s, transform .15s ease;
}

.cell:hover {
  border-color: var(--fg);
  background-color: var(--surface);
  transform: translateY(-1px);
}

.cell[aria-pressed="true"]:hover {
  background-color: var(--selected-bg);
}

.cell .name {
  flex: 1;
  font-size: .8125rem;
  letter-spacing: .06em;
  text-transform: uppercase;
}

.cell .n {
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}

.cell[aria-pressed="true"] .n {
  color: inherit;
  opacity: .7;
}

.dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  flex: none;
}

.tools {
  display: flex;
  gap: var(--s2);
  margin: var(--s6) 0 var(--s3);
  padding: var(--s3);
  border: 1px solid var(--line);
  background: var(--surface);
}

.tools input {
  flex: 1;
  min-width: 0;
}

.list {
  list-style: none;
  margin: 0;
  padding: 0;
  border: 1px solid var(--line);
  background: var(--surface);
}

.row {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto 36px;
  gap: var(--s4);
  align-items: center;
  padding: var(--s4) var(--s3);
  border-bottom: 1px solid var(--line);
  background: var(--surface);
}

.row:hover {
  background: var(--hover);
}

.title {
  font-weight: 600;
  overflow-wrap: anywhere;
}

.artist {
  color: var(--muted);
  font-size: .8125rem;
}

.meta {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: flex-end;
  gap: var(--s2) var(--s3);
  font-size: .8125rem;
}

.mood {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: .75rem;
  letter-spacing: .08em;
  text-transform: uppercase;
}

.mark {
  color: var(--muted);
  font-size: .6875rem;
  letter-spacing: .08em;
  text-transform: uppercase;
}

.mark.strong {
  color: var(--fg);
}

.pill {
  padding: 1px var(--s2);
  border: 1px solid var(--line-strong);
  border-radius: 999px;
  color: var(--muted);
  font-size: .6875rem;
}

.pill.dashed {
  border-style: dashed;
}

.open {
  display: grid;
  place-items: center;
  width: 32px;
  height: 32px;
  border: 1px solid var(--line-strong);
  border-radius: 50%;
  color: var(--fg);
  text-decoration: none;
}

.open:hover {
  border-color: var(--fg);
}

.empty {
  padding: var(--s5) 0;
  color: var(--muted);
}

.site-footer {
  max-width: 960px;
  margin: 0 auto;
  padding: 0 var(--s4) var(--s6);
  color: var(--muted);
  font-size: .75rem;
  letter-spacing: .08em;
  text-align: center;
  text-transform: uppercase;
  position: relative;
  z-index: 1;
}

#new-wrap {
  margin-top: var(--s7);
  padding-top: var(--s4);
  border-top: 1px solid var(--line);
}

#new-wrap .eyebrow {
  margin-top: 0;
}

#count {
  margin-top: var(--s7);
  padding-top: var(--s4);
  border-top: 1px solid var(--line);
}

@media (max-width: 640px) {
  .map {
    grid-template-columns: 1fr;
  }

  .row {
    grid-template-columns: minmax(0, 1fr) 36px;
  }

  .meta {
    grid-column: 1;
    justify-content: flex-start;
  }

  .open,
  .slot {
    grid-column: 2;
    grid-row: 1;
  }

  .sub {
    text-align: center;
    white-space: normal;
  }

  .btn,
  input[type="search"],
  select {
    min-height: 44px;
    font-size: 16px;
  }

}
</style>
</head>
<body>
<canvas id="pixel-bg" aria-hidden="true"></canvas>

<main>
<header class="brand" data-logo-only="__LOGO_ONLY__">
  __LOGO_TAG__
  <h1__H1_CLASS__>Moodr AI</h1>
</header>

<p class="sub" id="sub"></p>
<div id="app-root"></div>

<section aria-labelledby="map-h">
  <h2 class="eyebrow" id="map-h">Browse by mood</h2>
  <div class="map" id="map" role="group" aria-label="Filter songs by mood"></div>
  <p class="hint">
    Energy runs high to low; valence runs dark to bright.
  </p>
</section>

<div class="tools">
  <label class="sr" for="q">Search songs</label>
  <input
    id="q"
    type="search"
    placeholder="Search artist or title"
    autocomplete="off"
  >
  <button class="btn ghost" id="clear" type="button">Clear</button>
</div>

<section id="new-wrap">
  <h2 class="eyebrow">Newly added</h2>
  <ul class="list" id="new"></ul>
</section>

<h2 class="eyebrow" id="count"></h2>
<ul class="list" id="list"></ul>
</main>

<footer class="site-footer">
  &copy; 2026 Easton Mason · MIT License
</footer>

<script>
const D = __DATA__;
const LAYOUT = __LAYOUT__;
const COLORS = __COLORS__;
const darkMode = matchMedia("(prefers-color-scheme: dark)");
const DEFAULTS = {
  dark: {pixel: "241, 230, 207", highlight: "224, 166, 103", left: ".08", right: ".08"},
  light: {pixel: "71, 85, 105", highlight: "59, 47, 37", left: ".06", right: ".05"},
};
const themeDefaults = () => (darkMode.matches ? DEFAULTS.dark : DEFAULTS.light);

const PLAY =
  '<svg viewBox="0 0 24 24" width="12" height="12" aria-hidden="true">' +
  '<path d="M8 5.5v13l11-6.5z" fill="currentColor"/>' +
  '</svg>';

let mood = null;
let q = "";
let pixelRgb = themeDefaults().pixel;
let highlightRgb = themeDefaults().highlight;

const $ = id => document.getElementById(id);

const el = (tag, className, text) => {
  const element = document.createElement(tag);

  if (className) {
    element.className = className;
  }

  if (text !== undefined) {
    element.textContent = text;
  }

  return element;
};

const dot = moodName => {
  const element = el("span", "dot");
  element.style.background = COLORS[moodName] || "gray";
  return element;
};

function setMoodAccent(moodName) {
  const hex = COLORS[moodName];

    if (!hex) {
    const d = themeDefaults();
    pixelRgb = d.pixel;
    highlightRgb = d.highlight;
    document.documentElement.style.setProperty(
      "--mood-left-glow", `rgba(${d.pixel}, ${d.left})`);
    document.documentElement.style.setProperty(
      "--mood-right-glow", `rgba(${d.highlight}, ${d.right})`);
    return;
  }

  const value = hex.slice(1);
  const red = parseInt(value.slice(0, 2), 16);
  const green = parseInt(value.slice(2, 4), 16);
  const blue = parseInt(value.slice(4, 6), 16);
  pixelRgb = `${red}, ${green}, ${blue}`;
  highlightRgb = pixelRgb;

  document.documentElement.style.setProperty(
    "--mood-left-glow",
    `rgba(${pixelRgb}, .12)`,
  );
  document.documentElement.style.setProperty(
    "--mood-right-glow",
    `rgba(${pixelRgb}, .08)`,
  );
}

const counts = {};

D.forEach(track => {
  counts[track.mood] = (counts[track.mood] || 0) + 1;
});

LAYOUT.forEach(row => {
  row.forEach(moodName => {
    const button = el("button", "cell");

    button.type = "button";
    button.dataset.mood = moodName;
    button.setAttribute("aria-pressed", "false");

    button.append(
      dot(moodName),
      el("span", "name", moodName),
      el("span", "n", String(counts[moodName] || 0)),
    );

    button.onclick = () => {
      mood = mood === moodName ? null : moodName;
      render();
    };

    $("map").append(button);
  });
});

function row(track) {
  const listItem = el("li", "row");
  const info = el("div", "info");
  const meta = el("div", "meta");
  const moodElement = el("span", "mood");

  info.append(
    el("div", "title", track.title),
    el("div", "artist", track.artist),
  );

  moodElement.append(dot(track.mood), track.mood);
  meta.append(moodElement);

  if (track.pinned) {
    meta.append(el("span", "mark strong", "corrected"));
  } else if (track.borderline) {
    meta.append(el("span", "mark", "borderline"));
  }

  if (track.match === "review") {
    meta.append(el("span", "mark", "check match"));
  }

  if (track.match === "no_match") {
    meta.append(el("span", "mark", "no spotify match"));
  }

  listItem.append(info, meta);

  if (track.url.startsWith("https://open.spotify.com/")) {
    const link = el("a", "open");

    link.innerHTML = PLAY;
    link.href = track.url;
    link.target = "_blank";
    link.rel = "noopener";
    link.title = "Open in Spotify";
    link.setAttribute(
      "aria-label",
      "Open " + track.title + " in Spotify",
    );

    listItem.append(link);
  } else {
    listItem.append(el("span", "slot"));
  }

  return listItem;
}

function fill(list, items, emptyMessage) {
  if (!items.length) {
    list.replaceChildren(
      el("li", "empty", emptyMessage || "No songs here yet."),
    );
    return;
  }

  list.replaceChildren(...items.map(row));
}

function render() {
  setMoodAccent(mood);

  document.querySelectorAll(".cell").forEach(button => {
    button.setAttribute(
      "aria-pressed",
      String(button.dataset.mood === mood),
    );
  });

  $("new-wrap").hidden = Boolean(mood || q) || !D.length;
  fill(
    $("new"),
    [...D]
      .sort((a, b) => b.added.localeCompare(a.added))
      .slice(0, 8),
  );

  const list = D
    .filter(track => (
      (!mood || track.mood === mood) &&
      (
        !q ||
        (
          track.title +
          " " +
          track.artist +
          " " +
          track.file
        ).toLowerCase().includes(q)
      )
    ))
    .sort((a, b) => (
      a.artist + a.title
    ).localeCompare(b.artist + b.title));

  $("count").textContent =
    list.length +
    " of " +
    D.length +
    " songs" +
    (mood ? " · " + mood : "");

  fill(
    $("list"),
    list,
    D.length
      ? "No songs match."
      : "No songs yet. Add some to get started.",
  );
}

$("q").oninput = event => {
  q = event.target.value.trim().toLowerCase();
  render();
};

$("clear").onclick = () => {
  mood = null;
  q = "";
  $("q").value = "";
  render();
};

$("sub").textContent =
  "[ " +
  D.length +
  (D.length === 1 ? " song" : " songs") +
  " · " +
  D.filter(track => track.pinned).length +
  " corrected ]";

const bg = $("pixel-bg");
const ctx = bg.getContext("2d");
const pixels = [];
const mouse = {
  x: -9999,
  y: -9999,
};

function resizeBg() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);

  bg.width = innerWidth * dpr;
  bg.height = innerHeight * dpr;

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  pixels.length = 0;

  const spacing = 34;

  for (
    let y = spacing / 2;
    y < innerHeight;
    y += spacing
  ) {
    for (
      let x = spacing / 2;
      x < innerWidth;
      x += spacing
    ) {
      pixels.push({
        x,
        y,
        phase: Math.random() * Math.PI * 2,
        speed: .01 + Math.random() * .025,
        size: 2 + Math.random() * 3,
      });
    }
  }
}

const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

function drawBg(time = 0) {
  ctx.clearRect(0, 0, innerWidth, innerHeight);

  for (const pixel of pixels) {
    pixel.phase += pixel.speed;

    const dx = pixel.x - mouse.x;
    const dy = pixel.y - mouse.y;
    const distance = Math.hypot(dx, dy);
    const glow = Math.max(0, 1 - distance / 180);
    const pulse = (Math.sin(pixel.phase + time * .001) + 1) / 2;
    const alpha = .08 + pulse * .16 + glow * .65;

    const colorRgb = glow > .15 ? highlightRgb : pixelRgb;
    ctx.fillStyle = `rgba(${colorRgb}, ${alpha})`;

    const size = pixel.size + glow * 4;

    ctx.fillRect(
      pixel.x - size / 2,
      pixel.y - size / 2,
      size,
      size,
    );
  }

  if (!reducedMotion.matches) {
    requestAnimationFrame(drawBg);
  }
}

addEventListener("resize", resizeBg);

addEventListener("pointermove", event => {
  mouse.x = event.clientX;
  mouse.y = event.clientY;
});

darkMode.addEventListener("change", render);
resizeBg();
requestAnimationFrame(drawBg);
render();
</script>
</body>
</html>
"""