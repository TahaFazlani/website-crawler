import json
from urllib.parse import urljoin, urlparse
from collections import deque

from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

visited = set()
website_data = {}


def clean_url(url):
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"


def crawl_website(start_url, max_pages=20):
    domain = urlparse(start_url).netloc
    queue = deque([start_url])

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        while queue and len(visited) < max_pages:
            url = queue.popleft()
            url = clean_url(url)

            if url in visited:
                continue

            print(f"Crawling: {url}")

            try:
                page.goto(url, timeout=60000, wait_until="networkidle")
                html = page.content()
            except Exception as e:
                print(f"Failed: {url} -> {e}")
                continue

            visited.add(url)

            soup = BeautifulSoup(html, "lxml")

            # Extract data
            title = soup.title.string.strip() if soup.title else ""

            meta_desc = ""
            meta = soup.find("meta", attrs={"name": "description"})
            if meta and meta.get("content"):
                meta_desc = meta["content"]

            headings = {
                "h1": [h.get_text(strip=True) for h in soup.find_all("h1")],
                "h2": [h.get_text(strip=True) for h in soup.find_all("h2")],
                "h3": [h.get_text(strip=True) for h in soup.find_all("h3")],
            }

            text_content = soup.get_text(separator=" ", strip=True)

            internal_links = []

            for a in soup.find_all("a", href=True):
                href = a["href"]

                full_url = urljoin(url, href)
                full_url = clean_url(full_url)

                parsed = urlparse(full_url)

                # Internal links only
                if parsed.netloc == domain:
                    internal_links.append(full_url)

                    if full_url not in visited:
                        queue.append(full_url)

            website_data[url] = {
                "title": title,
                "meta_description": meta_desc,
                "headings": headings,
                "text": text_content[:10000],
                "internal_links": list(set(internal_links)),
            }

        browser.close()

    return website_data


if __name__ == "__main__":
    website_url = input("Enter website URL: ").strip()

    domain = urlparse(website_url).netloc
    filename = f"{domain}.json"
    filepath = f"website_results/{filename}"

    data = crawl_website(website_url, max_pages=30)

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

    print("\nDone!")
    print(f"Pages crawled: {len(data)}")
    print(f"Saved to {filepath}")