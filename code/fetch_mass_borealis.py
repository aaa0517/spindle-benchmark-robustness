# -*- coding: utf-8 -*-
"""Borealis (Dataverse) MASS 数据取数脚本
用途：SS2 Biosignals + SS2 Sleep Annotations 的清单查看与批量下载；
      以及 SS1-SS5 五个 PSG 子集的权限探测
鉴权：Borealis 账号页 -> API Token 标签 -> 创建/复制 token。
      三种给法（优先级从高到低）：
        --token xxxx  >  环境变量 BOREALIS_TOKEN  >  token 文件
      token 文件默认 ~/.workbuddy/borealis_token.txt（纯文本一行，不进项目目录，
      不要贴进对话——对话正文走云端同步，曾出现取不回的情况）。

用法示例：
    python fetch_mass_borealis.py --list                 # 只看清单，不下载
    python fetch_mass_borealis.py --download             # 下载 SS2 两套
    python fetch_mass_borealis.py --download --only bio  # 只下 PSG（约 7.2 GB）
    python fetch_mass_borealis.py --download --only ann  # 只下标注（约 198 MB）
    python fetch_mass_borealis.py --list --probe         # 探测 SS2 两库权限
    python fetch_mass_borealis.py --all-subsets --whoami # ⭐ 一步定论：验身份 + 探五子集

注意：
  · ⚠️ 匿名请求对申请制文件必然 403，与「管理员是否已批准」无关——
    放行是绑定账号的，必须带 token 才能判断。不要把匿名 403 写成「未获批」。
  · 断点续传：已存在且大小一致的文件自动跳过
"""
import argparse, json, os, sys, time
import urllib.request, urllib.error, urllib.parse
import concurrent.futures as cf

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)                      # 论文一_工作区
OUT_ROOT = os.path.join(WORK, "01_数据集", "MASS_SS2")
BASE = "https://borealisdata.ca"

DATASETS = {
    "bio": ("doi:10.5683/SP3/K26LXJ", "Biosignals"),
    "ann": ("doi:10.5683/SP3/Y889CS", "Annotations"),
}

# 全量 V2.0 的五个 PSG 子集（对方 11-10 00:14 来信要求逐个子集提交申请）
DATASETS_ALL = [
    ("SS1", "doi:10.5683/SP3/OVISPE"),
    ("SS2", "doi:10.5683/SP3/K26LXJ"),
    ("SS3", "doi:10.5683/SP3/9MYUCS"),
    ("SS4", "doi:10.5683/SP3/MUELFO"),
    ("SS5", "doi:10.5683/SP3/WZQMAB"),
]

TOKEN_FILE = os.path.join(os.path.expanduser("~"), ".workbuddy", "borealis_token.txt")


def api_get(path, token=None, timeout=90):
    url = BASE + path
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0",
                                               "Accept": "application/json"})
    if token:
        req.add_header("X-Dataverse-key", token)
    return urllib.request.urlopen(req, timeout=timeout)


def list_files(doi, token=None):
    path = "/api/datasets/:persistentId/?persistentId=" + urllib.parse.quote(doi, safe=":/.")
    with api_get(path, token) as r:
        d = json.loads(r.read())
    ver = d["data"]["latestVersion"]
    out = []
    for f in ver.get("files", []):
        df = f.get("dataFile", {})
        # ⚠️ 关键：Dataverse 的「申请制」在 fileAccessRequest 字段，
        # 不在 restricted。只看 restricted 会把申请制数据集误显示为公开
        # （Biosignals 即 38/38 fileAccessRequest=true 而 restricted=false）。
        gate = "申请制" if (df.get("fileAccessRequest") or df.get("restricted")) else "公开"
        out.append({
            "id": df.get("id"),
            "name": df.get("filename"),
            "size": df.get("filesize") or 0,
            "dir": (f.get("directoryLabel") or "").strip("/"),
            "restricted": bool(df.get("restricted")),
            "access_req": bool(df.get("fileAccessRequest")),
            "gate": gate,
        })
    return out


def human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return "%.1f %s" % (n, u)
        n /= 1024.0


def _get_range(fid, token, start, end, part_path, retries=3):
    """下载 [start,end] 到 part_path（已存在则续传）"""
    for attempt in range(1, retries + 1):
        have = os.path.getsize(part_path) if os.path.exists(part_path) else 0
        want = end - start + 1
        if have >= want:
            return True
        try:
            req = urllib.request.Request(BASE + "/api/access/datafile/%s" % fid,
                                         headers={"User-Agent": "Mozilla/5.0",
                                                  "X-Dataverse-key": token,
                                                  "Range": "bytes=%d-%d" % (start + have, end)})
            with urllib.request.urlopen(req, timeout=180) as r, open(part_path, "ab") as fh:
                while True:
                    b = r.read(1024 * 256)
                    if not b:
                        break
                    fh.write(b)
            if os.path.getsize(part_path) >= want:
                return True
        except Exception:
            time.sleep(2 * attempt)
    return False


def chunked_download(fid, dest, token, size, chunks=8):
    """大文件分块并行下载，最后拼接并校验"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and abs(os.path.getsize(dest) - size) < 1024:
        print("   skip (exists) %s" % os.path.basename(dest))
        return True
    per = size // chunks
    parts = []
    for i in range(chunks):
        s = i * per
        e = size - 1 if i == chunks - 1 else (s + per - 1)
        parts.append((s, e, "%s.p%02d" % (dest, i)))
    with cf.ThreadPoolExecutor(max_workers=chunks) as ex:
        futs = [ex.submit(_get_range, fid, token, s, e, p) for s, e, p in parts]
        ok = all(f.result() for f in futs)
    if not ok:
        print("   ✗ 分块下载失败（可能 403：权限未批）")
        return False
    with open(dest, "wb") as out:
        for _, _, p in parts:
            with open(p, "rb") as fh:
                while True:
                    b = fh.read(1024 * 1024)
                    if not b:
                        break
                    out.write(b)
            os.remove(p)
    if abs(os.path.getsize(dest) - size) > 1024:
        print("   ✗ 大小不符：%d vs %d" % (os.path.getsize(dest), size))
        return False
    return True


def download(fid, dest, token, expect=None, retries=4):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and expect and abs(os.path.getsize(dest) - expect) < 1024:
        print("   skip (exists) %s" % os.path.basename(dest))
        return True
    part = dest + ".part"
    have = os.path.getsize(part) if os.path.exists(part) else 0
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(BASE + "/api/access/datafile/%s" % fid,
                                         headers={"User-Agent": "Mozilla/5.0",
                                                  "X-Dataverse-key": token})
            if have:
                req.add_header("Range", "bytes=%d-" % have)
            with urllib.request.urlopen(req, timeout=300) as r, open(part, "ab" if have else "wb") as fh:
                total = r.headers.get("Content-Length")
                chunk = 1024 * 512
                got = have
                t0 = time.time()
                while True:
                    b = r.read(chunk)
                    if not b:
                        break
                    fh.write(b)
                    got += len(b)
                    if expect and got % (20 * 1024 * 1024) < chunk:
                        pct = 100.0 * got / expect
                        sp = got / max(time.time() - t0, 1e-6) / 1048576.0
                        sys.stdout.write("\r      %5.1f%%  %s / %s  %.1f MB/s   "
                                         % (pct, human(got), human(expect), sp))
                        sys.stdout.flush()
            print()
            # ⚠️ 关键校验：服务端提前断流时 read() 返回 b'' 会正常跳出 while，
            # 残缺文件会被误判为"已完成"（曾致 3 个标注 EDF 半截落地却 skip）。
            # 必须在 replace 之前按 expect 严格核对，不足则滚回重试。
            got_size = os.path.getsize(part) if os.path.exists(part) else 0
            if expect and got_size < expect:
                print("   ✗ 不完整：%s / %s，第 %d 次重试"
                      % (human(got_size), human(expect), attempt))
                have = got_size
                time.sleep(2 * attempt)
                continue
            os.replace(part, dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 403:
                print("\n   ✗ 403 Forbidden —— 尚未获得该数据集权限（或 token 无效）")
                return False
            print("\n   HTTP %s，第 %d 次重试" % (e.code, attempt))
            have = os.path.getsize(part) if os.path.exists(part) else 0
            time.sleep(2 * attempt)
        except Exception as e:
            print("\n   ERR %s，第 %d 次重试" % (str(e)[:80], attempt))
            have = os.path.getsize(part) if os.path.exists(part) else 0
            time.sleep(2 * attempt)
    return False


def probe_access(fid, token=None, label=""):
    """对单个文件取 1 KB，返回 (状态码, 服务端原话)。
    用来区分三种情况：200=可下 / 403=权限未放行 / 400=需 Guestbook 应答。"""
    req = urllib.request.Request(BASE + "/api/access/datafile/%s" % fid,
                                headers={"User-Agent": "Mozilla/5.0",
                                         "Range": "bytes=0-1023"})
    if token:
        req.add_header("X-Dataverse-key", token)
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            r.read(16)
            return r.status, "可下载（200）"
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read().decode("utf-8", "ignore"))
            msg = body.get("message") or ""
        except Exception:
            msg = ""
        return e.code, msg[:160]
    except Exception as e:
        return -1, "%s: %s" % (type(e).__name__, str(e)[:80])


def whoami(token):
    """用 /api/users/:me 验证 token 是否有效，返回 (是否成功, 说明)。"""
    if not token:
        return False, "未提供 token"
    try:
        with api_get("/api/users/:me", token) as r:
            d = json.loads(r.read())
        user = (d.get("data") or {})
        ident = user.get("identifier") or user.get("email") or "?"
        name = user.get("displayName") or user.get("firstName") or ""
        return True, "%s (%s)" % (ident, name)
    except urllib.error.HTTPError as e:
        return False, "HTTP %s —— token 无效或已过期" % e.code
    except Exception as e:
        return False, "%s: %s" % (type(e).__name__, str(e)[:80])


def probe_all_subsets(token):
    """对 SS1-SS5 各取首个文件 1 KB，带身份探测放行状态。"""
    print("=" * 70)
    print("全量 V2.0 五子集权限探测  [%s]" % ("带 token" if token else "匿名"))
    if not token:
        print("⚠️ 匿名请求对申请制文件必然 403，结果不能用来判断「是否已获批」。")
    print("-" * 70)
    codes = []
    for name, doi in DATASETS_ALL:
        try:
            files = list_files(doi, token or None)
        except urllib.error.HTTPError as e:
            print("  %s  元数据请求失败 HTTP %s" % (name, e.code))
            codes.append(None)
            continue
        gated = sum(1 for f in files if f["access_req"])
        head = files[0]
        code, msg = probe_access(head["id"], token or None)
        verdict = ("✓ 可下载" if code == 200
                   else "✗ 403 无权限" if code == 403
                   else "✗ 400 需 Guestbook" if code == 400
                   else "✗ 异常")
        print("  %s  文件 %3d  申请制 %3d  首文件 %-24s HTTP %s  %s"
              % (name, len(files), gated, head["name"], code, verdict))
        if code != 200:
            print("        原话：%s" % msg[:130])
        codes.append(code)
    print("-" * 70)
    ok = [c for c in codes if c == 200]
    if token:
        print("结论：%d/5 个子集可下载。%s"
              % (len(ok), "放行已生效，可开工。" if len(ok) == 5
                 else "仍未全部放行（或 token 对应账号非申请账号）。"))
    else:
        print("结论：匿名探测不构成审批状态证据；请带 token 重跑本命令。")
    return codes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token", default="", help="直接传入 API token（优先级最高）")
    ap.add_argument("--token-file", default=TOKEN_FILE,
                    help="token 文件（纯文本一行），默认 %s" % TOKEN_FILE)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--only", choices=["bio", "ann"], default=None)
    ap.add_argument("--jobs", type=int, default=6, help="并发文件数（默认 6）")
    ap.add_argument("--probe", action="store_true",
                    help="只探测权限：对每个数据集取首个文件 1 KB，打印 200/403/400 与服务端原话")
    ap.add_argument("--all-subsets", action="store_true",
                    help="探测 SS1-SS5 五个 PSG 子集的权限（配合 token 才能定论）")
    ap.add_argument("--whoami", action="store_true",
                    help="调用 /api/users/:me 验证 token 身份，区分「token 无效」与「权限未放行」")
    ap.add_argument("--verify", action="store_true",
                    help="只校验已下载文件完整性（按服务端 size 逐字节核对），修复缺失/残缺")
    args = ap.parse_args()

    token = args.token or os.environ.get("BOREALIS_TOKEN", "")
    if not token and os.path.exists(args.token_file):
        with open(args.token_file, "r", encoding="utf-8") as fh:
            token = fh.read().strip()
    args.token = token

    only_global = bool(args.all_subsets or args.whoami) and not (
        args.list or args.download or args.probe or args.verify)
    if args.whoami or args.all_subsets:
        if args.whoami:
            good, desc = whoami(args.token)
            print("=" * 70)
            print("token 身份校验：%s  %s" % ("✓ 有效" if good else "✗ 失败", desc))
            if not good and args.all_subsets:
                print("⚠️ token 无效时后续 403 无法区分「账号不对」与「未放行」。")
        if args.all_subsets:
            probe_all_subsets(args.token)
    if only_global:
        return 0

    keys = [args.only] if args.only else ["bio", "ann"]
    if args.download and not args.token:
        print("需要 token：--token xxx / set BOREALIS_TOKEN=xxx / 写入 %s" % args.token_file)
        return 1
    if not (args.list or args.download or args.probe or args.verify):
        return 0

    for k in keys:
        doi, label = DATASETS[k]
        print("=" * 70)
        print("%s  (%s)" % (label, doi))
        try:
            files = list_files(doi, args.token or None)
        except urllib.error.HTTPError as e:
            print("  元数据请求失败：HTTP %s" % e.code)
            continue
        tot = sum(f["size"] for f in files)
        gated = sum(1 for f in files if f["access_req"])
        print("  文件 %d 个，合计 %s；其中申请制 %d 个" % (len(files), human(tot), gated))
        for f in files[:6]:
            print("    id=%-8s %-30s %9s  %s"
                  % (f["id"], f["name"], human(f["size"]), f["gate"]))
        if len(files) > 6:
            print("    ... 其余 %d 个" % (len(files) - 6))

        if args.probe and files:
            head = files[0]
            code, msg = probe_access(head["id"], args.token or None)
            if not args.token:
                verdict = ("✓ 可下载" if code == 200
                           else "✗ 匿名被拒（不代表未获批）" if code == 403
                           else "✗ 需 Guestbook 应答" if code == 400
                           else "✗ 探测异常")
            else:
                verdict = ("✓ 可下载" if code == 200
                           else "✗ 权限未放行 / token 账号不符" if code == 403
                           else "✗ 需 Guestbook 应答" if code == 400
                           else "✗ 探测异常")
            print("  探测 %-28s HTTP %s  %s" % (head["name"], code, verdict))
            print("       服务端原话：%s" % msg)
            if code == 403 and not args.token:
                print("       ⚠️ 放行绑定账号，匿名 403 不是审批状态证据；带 token 重跑才能定论。")

        if args.verify:
            dest_dir = os.path.join(OUT_ROOT, label)
            bad = []
            for f in files:
                sub = os.path.join(dest_dir, f["dir"]) if f["dir"] else dest_dir
                dest = os.path.join(sub, f["name"])
                if not os.path.exists(dest):
                    bad.append((f, "缺失"))
                elif abs(os.path.getsize(dest) - f["size"]) > 1024:
                    bad.append((f, "残缺 %s / %s"
                                % (human(os.path.getsize(dest)), human(f["size"]))))
            print("  校验：%d 个文件，异常 %d 个" % (len(files), len(bad)))
            for f, why in bad:
                print("    ✗ %-32s %s" % (f["name"], why))
            if not bad:
                print("    ✓ 全部完整")

        if args.download:
            dest_dir = os.path.join(OUT_ROOT, label)
            print("  下载到：%s" % dest_dir)

            def one(f):
                sub = os.path.join(dest_dir, f["dir"]) if f["dir"] else dest_dir
                dest = os.path.join(sub, f["name"])
                if f["size"] > 32 * 1024 * 1024:
                    return chunked_download(f["id"], dest, args.token, f["size"])
                return download(f["id"], dest, args.token, f["size"])

            t0 = time.time()
            if args.jobs > 1:
                with cf.ThreadPoolExecutor(max_workers=args.jobs) as ex:
                    results = list(ex.map(one, files))
            else:
                results = [one(f) for f in files]
            ok = sum(1 for r in results if r)
            got = sum(os.path.getsize(os.path.join(dest_dir, f["name"]))
                      for f in files if os.path.exists(os.path.join(dest_dir, f["name"])))
            print("  完成 %d/%d，共 %s，用时 %.1f 分钟"
                  % (ok, len(files), human(got), (time.time() - t0) / 60.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
