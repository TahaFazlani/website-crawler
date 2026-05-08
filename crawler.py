"""
Two-Phase Web Crawler
=====================
Phase 1: Discover all internal links on a website (fast, shallow)
Phase 2: Deep-crawl only the URLs you select, extracting only what you choose

Usage:
    python crawler.py ui                   # recommended: opens browser UI on port 8000
    python crawler.py discover https://example.com
    python crawler.py crawl https://example.com/a https://example.com/b --extract title meta images
"""

import argparse
import asyncio
import csv
import json
import logging
import sqlite3
import sys
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from playwright.async_api import async_playwright

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("crawler")

EXTRACT_OPTIONS = ["title", "meta", "og", "headings", "span", "links", "images", "text", "json_ld"]

# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def clean_url(url: str) -> str:
    p = urlparse(url)
    path = p.path.rstrip("/") or "/"
    return f"{p.scheme}://{p.netloc}{path}"


# ─────────────────────────────────────────────
# Phase 1 — Link Discovery
# ─────────────────────────────────────────────
async def discover_links(start_url: str, max_pages: int = 100, concurrency: int = 8, delay: float = 0.2, timeout: int = 20_000) -> list[dict]:
    domain = urlparse(start_url).netloc
    visited: set[str] = set()
    results: list[dict] = []
    queue: asyncio.Queue = asyncio.Queue()
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()

    await queue.put((clean_url(start_url), 0))

    async def worker(page):
        while True:
            url, depth = await queue.get()
            try:
                async with lock:
                    if url in visited or len(visited) >= max_pages:
                        return
                    visited.add(url)
                async with sem:
                    await asyncio.sleep(delay)
                    try:
                        resp = await page.goto(url, timeout=timeout, wait_until="domcontentloaded")
                        status = resp.status if resp else 0
                        html = await page.content()
                    except Exception as e:
                        log.warning("Skip %s: %s", url, e)
                        return

                soup = BeautifulSoup(html, "lxml")
                title = soup.title.get_text(strip=True) if soup.title else url
                results.append({"url": url, "title": title, "depth": depth, "status": status})
                log.info("[%d] %s", len(results), url)

                async with lock:
                    remaining = max_pages - len(visited)

                for a in soup.find_all("a", href=True):
                    href = a["href"].strip()
                    if not href or href.startswith(("javascript:", "mailto:", "tel:", "#")):
                        continue
                    full = clean_url(urljoin(url, href))
                    if urlparse(full).netloc == domain and full not in visited and remaining > 0:
                        await queue.put((full, depth + 1))
                        remaining -= 1
            finally:
                queue.task_done()

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        pages = [await browser.new_page() for _ in range(concurrency)]
        workers = [asyncio.create_task(worker(pg)) for pg in pages]
        await queue.join()
        for w in workers:
            w.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        await browser.close()

    return results


# ─────────────────────────────────────────────
# Phase 2 — Selective Deep Crawl
# ─────────────────────────────────────────────
@dataclass
class PageResult:
    url: str
    status: int = 0
    error: str = ""
    title: str = ""
    meta_description: str = ""
    meta_keywords: str = ""
    og_title: str = ""
    og_description: str = ""
    og_image: str = ""
    headings: dict = field(default_factory=dict)
    json_ld: list = field(default_factory=list)
    spans: list = field(default_factory=list)
    internal_links: list = field(default_factory=list)
    external_links: list = field(default_factory=list)
    images: list = field(default_factory=list)
    word_count: int = 0
    text: str = ""


def extract_page(url: str, html: str, status: int, domain: str, options: set[str]) -> PageResult:
    soup = BeautifulSoup(html, "lxml")
    r = PageResult(url=url, status=status)

    def _meta(name=None, prop=None):
        tag = (soup.find("meta", attrs={"name": name}) if name else soup.find("meta", attrs={"property": prop}))
        return (tag.get("content", "") if tag else "")[:512]

    if "title" in options:
        r.title = (soup.title.get_text(strip=True) if soup.title else "")[:512]
    if "meta" in options:
        r.meta_description = _meta(name="description")
        r.meta_keywords = _meta(name="keywords")
    if "og" in options:
        r.og_title = _meta(prop="og:title")
        r.og_description = _meta(prop="og:description")
        r.og_image = _meta(prop="og:image")
    if "headings" in options:
        r.headings = {f"h{i}": [h.get_text(strip=True) for h in soup.find_all(f"h{i}")] for i in range(1, 5)}
    if "span" in options:
        r.spans = [s.get_text(strip=True) for s in soup.find_all("span")]
    if "json_ld" in options:
        for tag in soup.find_all("script", type="application/ld+json"):
            try:
                r.json_ld.append(json.loads(tag.string or ""))
            except Exception:
                pass
    if "links" in options:
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if not href or href.startswith(("javascript:", "mailto:", "tel:", "#")):
                continue
            full = clean_url(urljoin(url, href))
            if urlparse(full).netloc == domain:
                r.internal_links.append(full)
            else:
                r.external_links.append(full)
        r.internal_links = list(dict.fromkeys(r.internal_links))
        r.external_links = list(dict.fromkeys(r.external_links))[:100]
    if "images" in options:
        r.images = [urljoin(url, img["src"]) for img in soup.find_all("img", src=True) if img["src"].strip()][:200]
    if "text" in options:
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = soup.get_text(separator=" ", strip=True)
        r.word_count = len(text.split())
        r.text = text[:5000]

    return r


async def deep_crawl(urls: list[str], options: set[str], concurrency: int = 5, delay: float = 0.5, timeout: int = 30_000, retries: int = 3) -> list[PageResult]:
    sem = asyncio.Semaphore(concurrency)

    async def fetch_one(browser, url):
        domain = urlparse(url).netloc
        page = await browser.new_page()
        try:
            for attempt in range(1, retries + 1):
                try:
                    async with sem:
                        await asyncio.sleep(delay)
                        resp = await page.goto(url, timeout=timeout, wait_until="networkidle")
                        status = resp.status if resp else 0
                        html = await page.content()
                    result = extract_page(url, html, status, domain, options)
                    log.info("Crawled: %s", url)
                    return result
                except Exception as e:
                    if attempt == retries:
                        log.error("Failed: %s — %s", url, e)
                        return PageResult(url=url, error=str(e))
                    await asyncio.sleep(2 ** attempt)
        finally:
            await page.close()

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        tasks = [fetch_one(browser, url) for url in urls]
        results = await asyncio.gather(*tasks)
        await browser.close()

    return list(results)


# ─────────────────────────────────────────────
# Exporters
# ─────────────────────────────────────────────
def export_results(results: list[PageResult], out_dir: Path, domain: str, fmt: list[str]):
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []

    if "json" in fmt:
        path = out_dir / f"{domain}_crawl.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in results], f, indent=2, ensure_ascii=False)
        files.append(str(path))

    if "csv" in fmt:
        path = out_dir / f"{domain}_crawl.csv"
        flat = ["url", "status", "title", "meta_description", "word_count", "error"]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=flat)
            w.writeheader()
            for r in results:
                w.writerow({k: getattr(r, k, "") for k in flat})
        files.append(str(path))

    if "sqlite" in fmt:
        path = out_dir / f"{domain}_crawl.db"
        con = sqlite3.connect(path)
        con.execute("""CREATE TABLE IF NOT EXISTS pages (
            url TEXT PRIMARY KEY, status INTEGER, title TEXT,
            meta_description TEXT, meta_keywords TEXT,
            og_title TEXT, og_description TEXT, og_image TEXT,
            headings TEXT, json_ld TEXT, internal_links TEXT,
            external_links TEXT, images TEXT,
            word_count INTEGER, text TEXT, error TEXT)""")
        for r in results:
            con.execute("INSERT OR REPLACE INTO pages VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                r.url, r.status, r.title, r.meta_description, r.meta_keywords,
                r.og_title, r.og_description, r.og_image,
                json.dumps(r.headings), json.dumps(r.json_ld),
                json.dumps(r.internal_links), json.dumps(r.external_links),
                json.dumps(r.images), r.word_count, r.text, r.error,
            ))
        con.commit(); con.close()
        files.append(str(path))

    return files


# ─────────────────────────────────────────────
# HTML UI (embedded)
# ─────────────────────────────────────────────
HTML_UI = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>CRAWLR</title>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;700;800&display=swap" rel="stylesheet">
<style>
:root{--bg:#0a0a0f;--sur:#12121a;--bdr:#1e1e2e;--acc:#00e5a0;--acc2:#005c40;--txt:#e0e0f0;--mut:#5a5a7a;--red:#ff4466;}
*{box-sizing:border-box;margin:0;padding:0;}
body{background:var(--bg);color:var(--txt);font-family:'Syne',sans-serif;min-height:100vh;}
header{padding:20px 32px;border-bottom:1px solid var(--bdr);display:flex;align-items:center;gap:14px;}
.logo{font-size:22px;font-weight:800;letter-spacing:-0.5px;}.logo span{color:var(--acc);}
.pbadge{background:var(--acc2);color:var(--acc);font-family:'JetBrains Mono',monospace;font-size:11px;padding:4px 10px;border-radius:4px;letter-spacing:1px;}
main{max-width:1100px;margin:0 auto;padding:32px;}
.phase{border:1px solid var(--bdr);border-radius:12px;background:var(--sur);margin-bottom:24px;overflow:hidden;transition:border-color .2s;}
.phase.active{border-color:var(--acc);}
.ph{padding:18px 24px;display:flex;align-items:center;gap:14px;border-bottom:1px solid var(--bdr);}
.pnum{width:32px;height:32px;border-radius:50%;background:var(--bdr);color:var(--mut);display:flex;align-items:center;justify-content:center;font-weight:700;font-size:13px;flex-shrink:0;transition:background .2s,color .2s;}
.phase.active .pnum{background:var(--acc);color:#000;}
.ptitle{font-weight:700;font-size:16px;}.psub{color:var(--mut);font-size:13px;margin-top:2px;}
.pb{padding:24px;}
.row{display:flex;gap:12px;flex-wrap:wrap;}
input[type=text],input[type=number]{background:var(--bg);border:1px solid var(--bdr);border-radius:8px;color:var(--txt);font-family:'JetBrains Mono',monospace;font-size:14px;padding:11px 14px;outline:none;transition:border-color .2s;}
input[type=text]:focus,input[type=number]:focus{border-color:var(--acc);}
.urlin{flex:1;min-width:200px;}input[type=number]{width:110px;}
.btn{padding:11px 22px;border-radius:8px;border:none;font-family:'Syne',sans-serif;font-weight:700;font-size:14px;cursor:pointer;transition:opacity .15s,transform .1s;}
.btn:active{transform:scale(0.97);}.btn:disabled{opacity:.4;cursor:not-allowed;}
.btnp{background:var(--acc);color:#000;}.btng{background:transparent;border:1px solid var(--bdr);color:var(--txt);}
.btng:hover{border-color:var(--acc);color:var(--acc);}.btnsm{padding:6px 13px;font-size:12px;}
.sbar{display:none;align-items:center;gap:10px;margin-top:14px;padding:11px 14px;border-radius:8px;background:var(--bg);border:1px solid var(--bdr);font-family:'JetBrains Mono',monospace;font-size:13px;color:var(--mut);}
.sbar.on{display:flex;}
.spin{width:14px;height:14px;border:2px solid var(--bdr);border-top-color:var(--acc);border-radius:50%;animation:sp .7s linear infinite;flex-shrink:0;}
@keyframes sp{to{transform:rotate(360deg);}}
.toolbar{display:flex;align-items:center;gap:10px;margin-bottom:12px;flex-wrap:wrap;}
.toolbar input{flex:1;min-width:140px;}
.cbadge{background:var(--bdr);border-radius:20px;padding:4px 12px;font-size:12px;font-family:'JetBrains Mono',monospace;color:var(--mut);white-space:nowrap;}.cbadge span{color:var(--acc);}
.twrap{max-height:380px;overflow-y:auto;border:1px solid var(--bdr);border-radius:8px;}
.twrap::-webkit-scrollbar{width:5px;}.twrap::-webkit-scrollbar-thumb{background:var(--bdr);border-radius:3px;}
table{width:100%;border-collapse:collapse;}
thead th{background:var(--bg);padding:9px 13px;text-align:left;font-size:11px;letter-spacing:1px;text-transform:uppercase;color:var(--mut);position:sticky;top:0;z-index:1;border-bottom:1px solid var(--bdr);}
thead th:first-child{width:38px;}
tbody tr{border-bottom:1px solid var(--bdr);transition:background .1s;}
tbody tr:last-child{border-bottom:none;}tbody tr:hover{background:rgba(0,229,160,.03);}
tbody td{padding:9px 13px;font-size:13px;}
.uc{font-family:'JetBrains Mono',monospace;font-size:12px;color:var(--acc);max-width:400px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.tc{color:var(--mut);font-size:12px;max-width:240px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.dp{background:var(--bdr);border-radius:4px;padding:2px 7px;font-size:11px;font-family:'JetBrains Mono',monospace;color:var(--mut);}
input[type=checkbox]{accent-color:var(--acc);width:15px;height:15px;cursor:pointer;}
.egrid{display:flex;flex-wrap:wrap;gap:10px;margin-top:6px;}
.eopt{display:flex;align-items:center;gap:8px;background:var(--bg);border:1px solid var(--bdr);border-radius:8px;padding:10px 14px;cursor:pointer;transition:border-color .15s,background .15s;user-select:none;}
.eopt:hover{border-color:var(--mut);}.eopt.sel{border-color:var(--acc);background:rgba(0,229,160,.06);}
.oi{font-size:18px;}.ol{font-size:13px;font-weight:700;}.od{font-size:11px;color:var(--mut);}
.frow{display:flex;gap:10px;flex-wrap:wrap;}
.fbtn{background:var(--bg);border:1px solid var(--bdr);border-radius:8px;padding:8px 18px;color:var(--mut);font-family:'JetBrains Mono',monospace;font-size:13px;cursor:pointer;transition:all .15s;}
.fbtn.sel{border-color:var(--acc);color:var(--acc);background:rgba(0,229,160,.06);}
.sgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:12px;margin-bottom:20px;}
.sc{background:var(--bg);border:1px solid var(--bdr);border-radius:8px;padding:16px;text-align:center;}
.sv{font-size:28px;font-weight:800;color:var(--acc);}.sl{font-size:11px;color:var(--mut);margin-top:4px;text-transform:uppercase;letter-spacing:1px;}
.ri{background:var(--bg);border:1px solid var(--bdr);border-radius:8px;padding:14px;margin-bottom:10px;}
.ru{font-family:'JetBrains Mono',monospace;font-size:12px;color:var(--acc);margin-bottom:6px;}
.rtitle{font-weight:700;font-size:15px;margin-bottom:6px;}
.rmeta{font-size:12px;color:var(--mut);margin-bottom:4px;}
.rtags{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px;}
.rt{background:var(--bdr);border-radius:4px;padding:3px 8px;font-size:11px;font-family:'JetBrains Mono',monospace;color:var(--mut);}
.rt.g{background:var(--acc2);color:var(--acc);}.rt.r{background:rgba(255,68,102,.15);color:var(--red);}
.dbar{display:flex;gap:10px;margin-top:14px;flex-wrap:wrap;align-items:center;}
.hidden{display:none!important;}.mt16{margin-top:16px;}.mt20{margin-top:20px;}
a.btn{text-decoration:none;display:inline-block;}
</style>
</head>
<body>
<header>
  <div class="logo">CRAWL<span>R</span></div>
  <div class="pbadge" id="pb">PHASE 1</div>
</header>
<main>

<!-- Phase 1 -->
<div class="phase active" id="p1">
  <div class="ph"><div class="pnum">1</div><div><div class="ptitle">Discover Links</div><div class="psub">Scan a website and collect all internal page URLs</div></div></div>
  <div class="pb">
    <div class="row">
      <input class="urlin" type="text" id="startUrl" placeholder="https://example.com" />
      <input type="number" id="maxPages" value="100" min="5" max="500" title="Max pages" />
      <button class="btn btnp" id="discBtn" onclick="startDiscover()">Discover →</button>
    </div>
    <div style="margin-top:8px;font-size:12px;color:var(--mut)">Max pages: how many links to find before stopping</div>
    <div class="sbar" id="ds"><div class="spin"></div><span id="dst">Starting...</span></div>
  </div>
</div>

<!-- Phase 2 -->
<div class="phase" id="p2">
  <div class="ph"><div class="pnum">2</div><div><div class="ptitle">Select Pages & Options</div><div class="psub">Choose which URLs to crawl and what data to extract</div></div></div>
  <div class="pb">
    <div class="toolbar">
      <input type="text" id="fi" placeholder="Filter URLs..." oninput="filterLinks()" />
      <div class="cbadge"><span id="sc">0</span> selected / <span id="tc">0</span> found</div>
      <button class="btn btng btnsm" onclick="selAll()">Select All</button>
      <button class="btn btng btnsm" onclick="selNone()">Clear</button>
      <button class="btn btng btnsm" onclick="selInv()">Invert</button>
    </div>
    <div class="twrap">
      <table>
        <thead><tr>
          <th><input type="checkbox" id="mc" onchange="toggleMaster(this)"></th>
          <th>URL</th><th>Title</th><th>Depth</th><th>Status</th>
        </tr></thead>
        <tbody id="lb"></tbody>
      </table>
    </div>

    <div class="mt20"><div style="font-weight:700;margin-bottom:12px;">What to extract</div>
      <div class="egrid" id="eopts">
        <div class="eopt sel" data-val="title"><span class="oi">🏷️</span><div><div class="ol">Title</div><div class="od">Page &lt;title&gt;</div></div></div>
        <div class="eopt sel" data-val="meta"><span class="oi">📋</span><div><div class="ol">Meta tags</div><div class="od">Description, keywords</div></div></div>
        <div class="eopt" data-val="og"><span class="oi">🌐</span><div><div class="ol">Open Graph</div><div class="od">og:title, og:image…</div></div></div>
        <div class="eopt" data-val="headings"><span class="oi">📑</span><div><div class="ol">Headings</div><div class="od">H1 – H4</div></div></div>
        <div class="eopt" data-val="span"><span class="oi">🔎</span><div><div class="ol">Spans</div><div class="od">Text inside &lt;span&gt; tags</div></div></div>
        <div class="eopt" data-val="links"><span class="oi">🔗</span><div><div class="ol">Links</div><div class="od">Internal & external</div></div></div>
        <div class="eopt" data-val="images"><span class="oi">🖼️</span><div><div class="ol">Images</div><div class="od">All img src URLs</div></div></div>
        <div class="eopt" data-val="text"><span class="oi">📄</span><div><div class="ol">Text</div><div class="od">Body text + word count</div></div></div>
        <div class="eopt" data-val="json_ld"><span class="oi">🧩</span><div><div class="ol">JSON-LD</div><div class="od">Structured data</div></div></div>
      </div>
    </div>

    <div class="mt20"><div style="font-weight:700;margin-bottom:12px;">Export format</div>
      <div class="frow">
        <div class="fbtn sel" data-fmt="json" onclick="this.classList.toggle('sel')">JSON</div>
        <div class="fbtn" data-fmt="csv" onclick="this.classList.toggle('sel')">CSV</div>
        <div class="fbtn" data-fmt="sqlite" onclick="this.classList.toggle('sel')">SQLite</div>
      </div>
    </div>

    <div class="mt20">
      <button class="btn btnp" id="crBtn" onclick="startCrawl()" disabled>Crawl Selected Pages →</button>
    </div>
    <div class="sbar" id="cs"><div class="spin"></div><span id="cst">Crawling...</span></div>
  </div>
</div>

<!-- Phase 3 -->
<div class="phase hidden" id="p3">
  <div class="ph"><div class="pnum">3</div><div><div class="ptitle">Results</div><div class="psub">Crawl complete — download your data below</div></div></div>
  <div class="pb">
    <div class="sgrid" id="rsum"></div>
    <div id="rbody"></div>
    <div class="dbar" id="dbar"></div>
  </div>
</div>

</main>
<script>
let allLinks=[], crawlResults=[];

document.querySelectorAll('.eopt').forEach(el=>{
  el.addEventListener('click',()=>{
    el.classList.toggle('sel');
  });
});

function getExtract(){return[...document.querySelectorAll('.eopt.sel')].map(e=>e.dataset.val);}
function getFormats(){return[...document.querySelectorAll('.fbtn.sel')].map(e=>e.dataset.fmt);}

async function startDiscover(){
  const url=document.getElementById('startUrl').value.trim();
  if(!url)return;
  const mp=parseInt(document.getElementById('maxPages').value)||100;
  document.getElementById('discBtn').disabled=true;
  const bar=document.getElementById('ds'); bar.classList.add('on');
  document.getElementById('dst').textContent='Discovering links on '+url+' ...';
  try{
    const r=await fetch('/api/discover',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url,max_pages:mp})});
    const d=await r.json();
    if(d.error)throw new Error(d.error);
    allLinks=d.links;
    renderTable(allLinks);
    document.getElementById('p2').classList.add('active');
    document.getElementById('pb').textContent='PHASE 2';
    document.getElementById('p2').scrollIntoView({behavior:'smooth',block:'start'});
  }catch(e){document.getElementById('dst').textContent='❌ '+e.message;document.getElementById('discBtn').disabled=false;return;}
  bar.classList.remove('on');
  document.getElementById('discBtn').disabled=false;
}

function renderTable(links){
  const tb=document.getElementById('lb');
  tb.innerHTML='';
  links.forEach((lk,i)=>{
    const sc=lk.status>=200&&lk.status<300?'var(--acc)':'var(--red)';
    const tr=document.createElement('tr');
    tr.dataset.idx=i;
    tr.innerHTML=`<td><input type="checkbox" class="rc" data-idx="${i}" onchange="updSel()"></td><td class="uc" title="${lk.url}">${lk.url}</td><td class="tc" title="${lk.title||''}">${lk.title||'—'}</td><td><span class="dp">${lk.depth}</span></td><td><span style="color:${sc};font-family:monospace;font-size:12px">${lk.status}</span></td>`;
    tb.appendChild(tr);
  });
  document.getElementById('tc').textContent=links.length;
  updSel();
}

function filterLinks(){
  const q=document.getElementById('fi').value.toLowerCase();
  document.querySelectorAll('#lb tr').forEach(tr=>{
    const u=tr.querySelector('.uc')?.textContent.toLowerCase()||'';
    const t=tr.querySelector('.tc')?.textContent.toLowerCase()||'';
    tr.style.display=(!q||u.includes(q)||t.includes(q))?'':'none';
  });
}

function vis(){return[...document.querySelectorAll('#lb tr')].filter(t=>t.style.display!=='none').map(t=>t.querySelector('.rc'));}
function selAll(){vis().forEach(c=>c.checked=true);updSel();}
function selNone(){vis().forEach(c=>c.checked=false);updSel();}
function selInv(){vis().forEach(c=>c.checked=!c.checked);updSel();}
function toggleMaster(cb){vis().forEach(c=>c.checked=cb.checked);updSel();}
function updSel(){
  const n=document.querySelectorAll('.rc:checked').length;
  document.getElementById('sc').textContent=n;
  document.getElementById('crBtn').disabled=n===0;
}

async function startCrawl(){
  const sel=[...document.querySelectorAll('.rc:checked')].map(c=>allLinks[parseInt(c.dataset.idx)].url);
  const extract=getExtract(); const formats=getFormats();
  if(!sel.length)return;
  if(!extract.length){alert('Select at least one extraction option.');return;}
  document.getElementById('crBtn').disabled=true;
  const bar=document.getElementById('cs'); bar.classList.add('on');
  document.getElementById('cst').textContent='Crawling '+sel.length+' pages...';
  try{
    const r=await fetch('/api/crawl',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({urls:sel,extract,formats})});
    const d=await r.json();
    if(d.error)throw new Error(d.error);
    crawlResults=d.results;
    renderResults(d);
    document.getElementById('p3').classList.remove('hidden');
    document.getElementById('p3').classList.add('active');
    document.getElementById('pb').textContent='DONE';
    document.getElementById('p3').scrollIntoView({behavior:'smooth',block:'start'});
  }catch(e){document.getElementById('cst').textContent='❌ '+e.message;document.getElementById('crBtn').disabled=false;return;}
  bar.classList.remove('on');
}

function renderResults(data){
  const rs=data.results;
  const ok=rs.filter(r=>r.status>=200&&r.status<300).length;
  const err=rs.filter(r=>r.error).length;
  const words=rs.reduce((a,r)=>a+(r.word_count||0),0);
  const imgs=rs.reduce((a,r)=>a+(r.images?.length||0),0);
  document.getElementById('rsum').innerHTML=`
    <div class="sc"><div class="sv">${rs.length}</div><div class="sl">Pages</div></div>
    <div class="sc"><div class="sv">${ok}</div><div class="sl">Success</div></div>
    <div class="sc"><div class="sv">${err}</div><div class="sl">Errors</div></div>
    <div class="sc"><div class="sv">${words.toLocaleString()}</div><div class="sl">Words</div></div>
    <div class="sc"><div class="sv">${imgs.toLocaleString()}</div><div class="sl">Images</div></div>`;
  const body=document.getElementById('rbody');
  body.innerHTML='';
  rs.forEach(r=>{
    const tags=[];
    if(r.status)tags.push(`<span class="rt ${r.status<400?'g':'r'}">${r.status}</span>`);
    if(r.word_count)tags.push(`<span class="rt">${r.word_count.toLocaleString()} words</span>`);
    if(r.images?.length)tags.push(`<span class="rt">${r.images.length} imgs</span>`);
    if(r.internal_links?.length)tags.push(`<span class="rt">${r.internal_links.length} int links</span>`);
    if(r.external_links?.length)tags.push(`<span class="rt">${r.external_links.length} ext links</span>`);
    if(r.error)tags.push(`<span class="rt r">Error</span>`);
    body.innerHTML+=`<div class="ri"><div class="ru">${r.url}</div><div class="rtitle">${r.title||'(no title)'}</div>${r.meta_description?`<div class="rmeta">${r.meta_description}</div>`:''}<div class="rtags">${tags.join('')}</div></div>`;
  });
  const db=document.getElementById('dbar');
  db.innerHTML='<span style="font-size:13px;color:var(--mut)">Download:</span>';
  (data.files||[]).forEach(f=>{
    db.innerHTML+=`<a href="/download?file=${encodeURIComponent(f.path)}" class="btn btng btnsm">${f.label}</a>`;
  });
}
</script>
</body>
</html>"""


# ─────────────────────────────────────────────
# HTTP Server
# ─────────────────────────────────────────────
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): pass

    def do_GET(self):
        from urllib.parse import urlparse as up, parse_qs
        parsed = up(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send(200, "text/html", HTML_UI.encode())
        elif parsed.path == "/download":
            params = parse_qs(parsed.query)
            fp = Path(params.get("file", [""])[0])
            if fp.exists():
                self._send(200, "application/octet-stream", fp.read_bytes(),
                           {"Content-Disposition": f'attachment; filename="{fp.name}"'})
            else:
                self._send(404, "text/plain", b"Not found")
        else:
            self._send(404, "text/plain", b"Not found")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length))

        if self.path == "/api/discover":
            result = asyncio.run(discover_links(body["url"], max_pages=body.get("max_pages", 100)))
            self._json({"links": result})

        elif self.path == "/api/crawl":
            urls = body["urls"]
            options = set(body.get("extract", EXTRACT_OPTIONS))
            formats = body.get("formats", ["json"])
            results = asyncio.run(deep_crawl(urls, options))
            domain = urlparse(urls[0]).netloc
            files_saved = export_results(results, Path("crawl_output"), domain, formats)
            files = [{"path": p, "label": Path(p).suffix[1:].upper()} for p in files_saved]
            self._json({"results": [asdict(r) for r in results], "files": files})
        else:
            self._send(404, "text/plain", b"Not found")

    def _json(self, data):
        self._send(200, "application/json", json.dumps(data).encode())

    def _send(self, code, ct, body, headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ct)
        self.send_header("Content-Length", len(body))
        if headers:
            for k, v in headers.items(): self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser(description="Two-phase web crawler")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("discover", help="Phase 1: find all links")
    d.add_argument("url"); d.add_argument("--max-pages", type=int, default=100)

    c = sub.add_parser("crawl", help="Phase 2: deep-crawl specific URLs")
    c.add_argument("urls", nargs="+")
    c.add_argument("--extract", nargs="*", choices=EXTRACT_OPTIONS)
    c.add_argument("--format", nargs="+", choices=["json","csv","sqlite"], default=["json"])

    u = sub.add_parser("ui", help="Launch browser UI (default port 8000)")
    u.add_argument("--port", type=int, default=8000)

    args = p.parse_args()

    if args.cmd == "discover":
        links = asyncio.run(discover_links(args.url, max_pages=args.max_pages))
        print(f"\nFound {len(links)} pages:")
        for lk in links:
            print(f"  [{lk['depth']}] {lk['url']}")
        out = Path("crawl_output") / f"{urlparse(args.url).netloc}_links.json"
        out.parent.mkdir(exist_ok=True)
        with open(out, "w") as f: json.dump(links, f, indent=2)
        print(f"\nSaved → {out}")

    elif args.cmd == "crawl":
        options = set(args.extract or EXTRACT_OPTIONS)
        results = asyncio.run(deep_crawl(args.urls, options))
        domain = urlparse(args.urls[0]).netloc
        export_results(results, Path("crawl_output"), domain, args.format)

    elif args.cmd == "ui":
        port = args.port
        print(f"\n  CRAWLR running at http://localhost:{port}")
        print("  Open that URL in your browser.\n")
        HTTPServer(("localhost", port), Handler).serve_forever()


if __name__ == "__main__":
    main()