# -*- coding: utf-8 -*-
"""MD -> 自包含单文件 HTML（通用版）
用法: python render_doc.py <input.md> [output.html]
"""
import os, sys
import markdown

CSS = """
:root{
  --ink:#1b2430; --ink2:#3d4c5c; --line:#dfe6ee;
  --bg:#f6f8fb; --card:#ffffff; --accent:#1b5e8c; --accent2:#0f7a63;
  --notebg:#eef5fb; --notebd:#c3d9ec;
}
*{box-sizing:border-box;}
body{margin:0;padding:0 16px 80px;background:var(--bg);color:var(--ink);
  font-family:"Segoe UI","PingFang SC","Microsoft YaHei",-apple-system,sans-serif;
  font-size:15.5px;line-height:1.75;}
.wrap{max-width:940px;margin:28px auto 0;background:var(--card);
  box-shadow:0 1px 3px rgba(16,32,48,.07),0 12px 40px rgba(16,32,48,.06);
  border-radius:10px;padding:44px 52px 60px;}
h1{font-size:26px;line-height:1.4;margin:0 0 6px;color:#12212f;
  border-bottom:3px solid var(--accent);padding-bottom:14px;}
h2{font-size:20px;margin:44px 0 14px;color:#123049;padding-left:12px;
  border-left:5px solid var(--accent);line-height:1.5;}
h3{font-size:16.5px;margin:28px 0 10px;color:var(--accent2);}
h2:first-of-type{margin-top:30px;}
p{margin:11px 0;color:var(--ink2);}
strong{color:#0f2438;}
a{color:var(--accent);}
hr{border:0;border-top:1px solid var(--line);margin:34px 0;}
ul,ol{padding-left:24px;margin:12px 0;color:var(--ink2);}
li{margin:6px 0;}
code{background:#eef2f7;color:#0f4468;padding:2px 6px;border-radius:4px;
  font-family:Consolas,"Cascadia Mono",monospace;font-size:13.5px;}
pre{background:#f3f6fa;border:1px solid var(--line);border-radius:8px;
  padding:14px 16px;overflow-x:auto;line-height:1.55;}
pre code{background:none;padding:0;font-size:13px;color:#26394c;}
blockquote{margin:16px 0;padding:14px 18px;background:var(--notebg);
  border-left:4px solid var(--notebd);border-radius:0 8px 8px 0;color:#20415c;}
blockquote p{margin:6px 0;color:#20415c;}
table{border-collapse:collapse;width:100%;margin:16px 0;font-size:14px;
  background:#fff;border-radius:8px;overflow:hidden;
  box-shadow:0 1px 2px rgba(16,32,48,.06);}
th{background:#eaf1f8;color:#123049;font-weight:600;text-align:left;
  padding:11px 12px;border:1px solid var(--line);font-size:13.5px;}
td{padding:10px 12px;border:1px solid var(--line);vertical-align:top;color:var(--ink2);}
tbody tr:nth-child(even){background:#fafcfe;}
tbody tr:hover{background:#f2f8fd;}
@media print{
  body{background:#fff;padding:0;font-size:11.5pt;}
  .wrap{box-shadow:none;margin:0;padding:0;max-width:none;}
  h2{page-break-after:avoid;} table,pre,blockquote{page-break-inside:avoid;}
}
@media(max-width:760px){
  .wrap{padding:26px 18px 40px;}
  h1{font-size:21px;} h2{font-size:17.5px;}
  table{font-size:12.5px;display:block;overflow-x:auto;}
  th,td{padding:8px 9px;}
}
"""

def render(src, out=None):
    if out is None:
        out = os.path.splitext(src)[0] + ".html"
    with open(src, "r", encoding="utf-8") as f:
        md_text = f.read()
    body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list", "toc"],
        output_format="html5",
    )
    title = "文档"
    for line in md_text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            break
    doc = ("<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n"
           "<meta charset=\"utf-8\">\n"
           "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
           "<title>%s</title>\n<style>%s</style>\n</head>\n<body>\n"
           "<div class=\"wrap\">\n%s\n</div>\n</body>\n</html>\n" % (title, CSS, body))
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc)
    print("OUT =", out)
    print("chars =", len(doc), " bytes =", os.path.getsize(out),
          " tables =", body.count("<table>"), " h2 =", body.count("<h2"))

if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
