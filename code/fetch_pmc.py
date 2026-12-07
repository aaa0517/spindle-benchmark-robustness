# -*- coding: utf-8 -*-
"""从 PMC 下载文章正文 PDF（顺带解决两个坑）。

用法：python fetch_pmc.py <PMCID> <输出路径>

坑 1：直接用 requests / ctx.request 打 pdf 地址 → 403。
      NCBI 只认完整浏览器上下文里的**真实点击**。
坑 2：文章页上往往有多个含 pdf 的链接，补充材料（supplement）体积更小、
      排在正文前面；盲点第一个会抱回一篇 "Supplementary Information"。
      判据：正文链接的可读文字是 "PDF (1.3 MB)" 这种；补充材料是文件名本身。
"""
import os
import sys
import time

import fitz
from playwright.sync_api import sync_playwright

PMCID = sys.argv[1]
OUT = sys.argv[2]
PROFILE = r"C:\Users\63898\AppData\Local\Temp\spdl\_pwprofile_pmc"
LANDING = "https://pmc.ncbi.nlm.nih.gov/articles/%s/" % PMCID
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")


def describe(p):
    try:
        d = fitz.open(p)
        head = " ".join(d[0].get_text().split())[:120]
        n = d.page_count
        d.close()
        return n, head
    except Exception as e:
        return -1, "(unreadable %s)" % type(e).__name__


with sync_playwright() as pw:
    ctx = pw.chromium.launch_persistent_context(
        PROFILE, headless=True, accept_downloads=True,
        viewport={"width": 1360, "height": 900}, user_agent=UA)
    pg = ctx.new_page()
    pg.goto(LANDING, wait_until="domcontentloaded", timeout=90000)
    time.sleep(4)

    loc = pg.locator('a[href*="pdf"]')
    n = loc.count()
    picks = []
    for j in range(n):
        el = loc.nth(j)
        try:
            txt = el.inner_text().strip()
        except Exception:
            txt = ""
        href = el.get_attribute("href") or ""
        # 正文链接的文字形如 "PDF (1.3 MB)"；补充材料是文件名
        score = 2 if ("PDF (" in txt or "PDF(" in txt) else 0
        picks.append((score, j, href, txt[:40]))
    picks.sort(key=lambda x: -x[0])
    print("候选（按疑似正文程度排序）:")
    for s, j, h, t in picks:
        print("   score=%d [%d] %-42s %s" % (s, j, h[:42], t))

    ok = False
    for s, j, h, t in picks:
        cand = OUT + ".tmp"
        try:
            el = loc.nth(j)
            el.scroll_into_view_if_needed(timeout=15000)
            with pg.expect_download(timeout=60000) as dl:
                el.click(timeout=20000)
            dl.value.save_as(cand)
            sz = os.path.getsize(cand)
            npages, head = describe(cand) if sz > 5000 else (-1, "")
            print("[%d] %8d B p=%s | %s" % (j, sz, npages, head))
            if sz > 40 * 1024 and npages > 3:
                os.replace(cand, OUT)
                print("OK ->", OUT, sz)
                ok = True
                break
        except Exception as e:
            print("[%d] fail: %s %s" % (j, type(e).__name__, str(e)[:90]))
        finally:
            if os.path.exists(cand) and os.path.exists(OUT):
                try:
                    os.remove(cand)
                except OSError:
                    pass
        time.sleep(1)

    ctx.close()

print("SUCCESS" if ok else "FAILED")
sys.exit(0 if ok else 1)
