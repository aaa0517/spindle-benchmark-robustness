# -*- coding: utf-8 -*-
# 校验 论文写作框架_零基础版.html 渲染是否正常
import asyncio, json, os
from playwright.async_api import async_playwright

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     '..', '03_输出结果', '01_报告文档'))
F = os.path.join(ROOT, '论文写作框架_零基础版.html')
URL = 'file:///' + F.replace('\\', '/').replace(' ', '%20')
SHOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_运行日志', 'fw_check.png')


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(headless=True)
        pg = await b.new_page(viewport={'width': 1280, 'height': 1000})
        errs = []
        pg.on('console', lambda m: errs.append(m.text) if m.type == 'error' else None)
        pg.on('pageerror', lambda e: errs.append(str(e)))
        await pg.goto(URL, wait_until='load')
        await pg.wait_for_timeout(900)

        r = await pg.evaluate('''() => {
            const ov = document.documentElement.scrollWidth > window.innerWidth + 2;
            const ext = [...document.querySelectorAll('link[rel=stylesheet],script[src],img[src]')]
                .map(e => e.getAttribute('href') || e.getAttribute('src'))
                .filter(u => u && /^https?:/i.test(u));
            return {
                cards: document.querySelectorAll('.card').length,
                typeboxes: document.querySelectorAll('.typebox').length,
                p1rows: document.querySelectorAll('table tbody tr').length,
                mistakes: document.querySelectorAll('.mis').length,
                checks: document.querySelectorAll('ul.checks li').length,
                h2: [...document.querySelectorAll('h2.sec')].map(e => e.textContent.trim().split('\\n')[0]),
                overflow: ov,
                external: ext,
                bodyW: document.documentElement.scrollWidth,
                viewW: window.innerWidth
            };
        }''')
        r['console_errors'] = errs
        r['file_kb'] = round(os.path.getsize(F) / 1024, 1)
        print(json.dumps(r, ensure_ascii=False, indent=1))

        # 截取首屏，便于目视确认
        await pg.screenshot(path=SHOT, clip={'x': 0, 'y': 0, 'width': 1280, 'height': 1200})
        await b.close()
    print('SHOT:', SHOT)


asyncio.run(main())
