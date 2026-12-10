"""浏览器层全功能验证：离线假 LLM + 真实页面操作（Playwright + 本地 Chrome）。

跑法：python evals/browser_check.py
前提：无（自己起 server + fake LLM，全程离线）。
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

# **必须在 mkdtemp() 之前导入**：把临时目录收拢到 .sandbox/。
from support import tmpdirs  # noqa: E402,F401

FAILS = []


def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name +
          (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def main() -> int:
    from fake_llm_server import start_fake_llm

    fake, llm_url, llm_srv = start_fake_llm()
    base_dir = tempfile.mkdtemp(prefix="desk_ui_eval_")
    data = os.path.join(base_dir, "appdata")
    ws = os.path.join(base_dir, "ws")
    os.makedirs(data)
    os.makedirs(ws)
    port = 8871

    # **settings 必须在 server 启动前写好**：页面打开即就绪，
    # 不走「未配置」引导分支；server 的 load() 虽然每次读文件，
    # 但首屏 /api/settings 在浏览器加载时立刻触发，竞态不值得赌。
    with open(os.path.join(data, "settings.json"), "w", encoding="utf-8") as f:
        json.dump({"base_url": llm_url,
                   "api_key": "sk-fake", "model": "fake-chat",
                   "workspace": ws, "context_window": 65536,
                   "enable_cold_store": False, "enable_rerank": False,
                   "max_tool_rounds": 6}, f)

    # 剧本按页面动作的消耗顺序排列：
    #   1. 纯对话
    fake.push({"text": "你好，我是离线助手。"})
    #   2. 写文件任务：模型发起 write_file → 中断；同意后模型收尾
    fake.push({"tool_call": {"name": "write_file",
                             "args": {"path": "ui-note.txt",
                                      "content": "from browser"}}})
    fake.push({"text": "已写入 ui-note.txt。"})
    #   3. 第二次写文件（测 409 → 弹审批卡 → 放弃）：
    #      只 push 发起调用；放弃走 discard，需要模型对拒绝做收尾
    fake.push({"tool_call": {"name": "write_file",
                             "args": {"path": "drop.txt",
                                      "content": "dropped"}}})
    fake.push({"text": "好的，这轮作废。"})

    env = dict(os.environ, AGENT_DATA_DIR=data, AGENT_WORKSPACE=ws)
    proc = subprocess.Popen(
        # 用当前解释器 + src/server.py：CI 上没有 venv/，
        # 且 server.py 在 src/ 下而不是仓库根。
        [sys.executable,
         os.path.join(ROOT, "src", "server.py"),
         "--port", str(port), "--no-browser"],
        cwd=ROOT, env=env,
        stdout=open(os.path.join(base_dir, "run.log"), "w",
                    encoding="utf-8"),
        stderr=subprocess.STDOUT)
    js = os.path.join(base_dir, "check.js")
    out_prefix = os.path.join(base_dir, "shot")

    with open(js, "w", encoding="utf-8") as f:
        f.write(BROWSER_JS.replace("__PORT__", str(port))
                .replace("__WS__", ws.replace("\\", "/"))
                .replace("__OUT__", out_prefix.replace("\\", "/")))

    try:
        import urllib.request

        for _ in range(60):
            try:
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/", timeout=2):
                    break
            except Exception:
                time.sleep(0.5)
        r = subprocess.run(["node", js], capture_output=True, text=True,
                           timeout=300, cwd=base_dir, encoding="utf-8",
                           errors="replace")
        print(r.stdout)
        if r.returncode != 0:
            print("STDERR:", (r.stderr or "")[-1500:])
            FAILS.append("browser script exited non-zero")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        llm_srv.shutdown()
        shutil.rmtree(base_dir, ignore_errors=True)

    print("\n==== " + ("ALL PASS" if not FAILS else f"{len(FAILS)} FAIL: {FAILS}"))
    return 1 if FAILS else 0


BROWSER_JS = r"""
const { chromium } = require('D:/develop/ai-browser/node_modules/playwright');
const BASE = 'http://127.0.0.1:__PORT__';
const OUT = '__OUT__';
const WS = '__WS__';
const fails = [];
const check = (n, c, d) => {
  console.log((c ? 'PASS  ' : 'FAIL  ') + n + (c ? '' : '  [' + (d || '') + ']'));
  if (!c) fails.push(n);
};
const fs = require('fs');

(async () => {
  const browser = await chromium.launch({
    executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
    headless: true,
  });
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const errs = [];
  page.on('pageerror', (e) => errs.push(e.message));
  page.on('console', (m) => { if (m.type() === 'error') errs.push(m.text()); });

  await page.goto(BASE, { waitUntil: 'domcontentloaded' });
  await page.evaluate(() => localStorage.clear());
  await page.reload({ waitUntil: 'networkidle' });
  await page.waitForTimeout(1500);

  // 1. 首屏：离线配置已就绪
  check('运行时就绪', !(await page.locator('#banner').getAttribute('class') || '').includes('show'));
  check('空状态显示', await page.locator('#empty').isVisible());
  await page.screenshot({ path: OUT + '1_empty.png' });

  // 2. 纯对话（假 LLM 剧本一）
  await page.fill('#input', '打招呼');
  await page.click('#send');
  await page.waitForFunction(() => {
    const b = document.querySelector('#send');
    return b && !b.disabled && !document.querySelector('.thinking');
  }, { timeout: 60000 });
  const t = await page.locator('.row.assistant .bubble').last().textContent();
  check('对话有内容', (t || '').includes('离线助手'), t);

  // 3. 审批流：剧本（write_file → interrupt → 同意 → done）
  //    注意 server 端的 fake LLM 是共享的：浏览器点发送时剧本要提前 push。
  //    这里先通过 /api/chat 的剧本由 Python 侧控制不了 —— 改为直接
  //    在页面里发起写文件任务，剧本已在 Python 侧 push。
  //    （Python 侧在启动浏览器前 push 了两个剧本：第一纯文本已用掉，
  //     write_file 的在下面这个动作里被消费。）
  await page.fill('#input', '写文件');
  await page.click('#send');
  await page.waitForSelector('.approve', { timeout: 60000 });
  check('审批卡出现', true);
  const preview = await page.textContent('.approve pre');
  // preview 是要写入的内容；路径在标题行里。两个都看。
  const head = await page.textContent('.approve .cmd');
  check('审批卡有预览', /from browser/.test(preview || '')
        && /ui-note/.test(head || ''), `${head} / ${preview}`);
  check('确认前不落盘', !fs.existsSync(WS + '/ui-note.txt'));
  await page.screenshot({ path: OUT + '2_approval.png' });

  // 4. 同意 → 落盘
  await page.click('.approve button.primary');
  await page.waitForFunction(() => {
    const b = document.querySelector('#send');
    return b && !b.disabled && !document.querySelector('.approve')
           && !document.querySelector('.thinking');
  }, { timeout: 60000 });
  await page.waitForTimeout(800);
  check('同意后落盘', fs.existsSync(WS + '/ui-note.txt'));
  if (fs.existsSync(WS + '/ui-note.txt')) {
    check('内容正确', /from browser/.test(fs.readFileSync(WS + '/ui-note.txt', 'utf8')));
  }

  // 5. 侧栏「待确认」标记：当前会话已完成 → 不应有 badge
  await page.waitForTimeout(1000);
  check('无待确认误标', (await page.locator('.sess .badge').count()) === 0);

  // 6. 残留中断 → 409 → 前端弹审批卡（本轮新修复的行为）
  //    剧本：write_file（挂着）→ **挂着的状态下再发消息** →
  //    后端 409 pending_approval → 前端必须弹审批卡，而不是笼统报错。
  //    （只在正常路径等 .approve 出现测不到 409 分支 —— 实测破坏
  //    前端 409 处理后这里照样绿，是假保护。）
  await page.fill('#input', '再写一个');
  await page.click('#send');
  await page.waitForSelector('.approve', { timeout: 60000 });
  check('写任务挂起审批卡', true);
  // 挂着确认时再发一条 → 应该出现第二张审批卡（409 路径）
  await page.fill('#input', '此时再问一句');
  await page.click('#send');
  await page.waitForFunction(
    () => document.querySelectorAll('.approve').length >= 2,
    { timeout: 30000 });
  check('409 时弹出新审批卡', true);
  // 不应出现红色错误提示（笼统报错说明 409 分支没接住）
  const errCount = await page.locator('.sys.error').count();
  let errText = '';
  if (errCount > 0) errText = await page.locator('.sys.error').first().textContent();
  check('409 未当错误提示', errCount === 0, errText);

  // 7. 放弃按钮（本轮新加）→ 会话回到可发消息状态。
  //    409 路径会再弹一张审批卡（同一次挂起），点掉所有卡后
  //    只按最后一张的「放弃」。
  const dropBtn = page.locator('.approve button.danger', { hasText: '放弃这轮' });
  check('有「放弃这轮」按钮', await dropBtn.count() >= 1);
  // 先移除旧卡（409 弹出的第二张与第一张描述同一挂起，重复展示）
  const cards = await page.locator('.approve').all();
  for (let i = 0; i < cards.length - 1; i++) await cards[i].evaluate(n => n.remove());
  await dropBtn.last().click();
  await page.waitForFunction(() => {
    const b = document.querySelector('#send');
    return b && !b.disabled && !document.querySelector('.approve')
           && !document.querySelector('.thinking');
  }, { timeout: 60000 });
  check('放弃后输入恢复', !(await page.locator('#input').isDisabled()));
  await page.screenshot({ path: OUT + '3_after_drop.png' });

  // 8. 刷新恢复
  await page.reload({ waitUntil: 'networkidle' });
  await page.waitForTimeout(2000);
  check('刷新恢复用户消息', (await page.locator('.row.user').count()) >= 2,
        String(await page.locator('.row.user').count()));
  check('刷新恢复工具卡', (await page.locator('.tool').count()) >= 1);

  // 9. 新会话
  await page.click('#newChat');
  await page.waitForTimeout(500);
  check('新会话清空', (await page.locator('.row').count()) === 0);
  check('新会话空状态', await page.locator('#empty').isVisible());

  // 409 是预期响应（测残留中断时故意触发），浏览器会把它记为
  // console error —— 排除「Failed to load resource ... 409」这类噪音，
  // 只关心真正的 JS 错误。
  const realErrs = errs.filter((e) =>
    !/Failed to load resource.*40[9]/.test(e));
  check('无控制台错误', realErrs.length === 0, realErrs.slice(0, 2).join(' | '));
  await browser.close();
  console.log('==== ' + (fails.length ? fails.length + ' FAIL: ' + fails.join(',') : 'BROWSER ALL PASS'));
  process.exit(fails.length ? 1 : 0);
})().catch((e) => { console.error('CRASH', e.message); process.exit(2); });
"""


if __name__ == "__main__":
    sys.exit(main())
