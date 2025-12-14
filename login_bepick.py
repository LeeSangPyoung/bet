import asyncio
import os
import pandas as pd
import time
import requests
import re
from datetime import datetime
from playwright.async_api import async_playwright


# ========================
# 기본 설정
# ========================
URL = "http://v-333.com/login.asp"
USER_ID = "tkatlqdbr"
USER_PW = "dltkdvud!@34"
PREDICTION_FILE = "powerball_next_prediction.csv"
HISTORY_FILE = "powerball_history_all.csv"

BET_LEVELS = [5000, 10000]
current_level = 0
last_choice = None

TELEGRAM_BOT_TOKEN = "8208279790:AAFE29o7q875F0SpdIh0pxyFaC7zJsh6HEU"
TELEGRAM_CHAT_ID = "1448862790"


# ========================
# 텔레그램
# ========================
def send_telegram_message(text: str):
    try:
        requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
            data={"chat_id": TELEGRAM_CHAT_ID, "text": text},
            timeout=5
        )
    except Exception as e:
        print(f"❌ 텔레그램 전송 실패: {e}")


def read_prediction():
    try:
        df = pd.read_csv(PREDICTION_FILE)
        return df.iloc[-1].to_dict()
    except:
        return None


def read_history_df():
    try:
        df = pd.read_csv(HISTORY_FILE)
        return df if not df.empty else None
    except:
        return None


# ========================
# 🔥 금액만 total_rows 기준으로 변경
# ========================
def get_bet_amount_by_total_rows(prediction):
    try:
        total = int(prediction.get("total_rows", 0))
        if total % 2 == 1:
            return 10000
        else:
            return 5000
    except:
        return 5000


# ============================================================
# 🎯 행운 숫자 클릭
# ============================================================
async def click_lucky_button(page, round_no, choice):
    print(f"🔍 회차 {round_no}, 선택 {choice} 탐색 시작")

    await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
    await asyncio.sleep(0.3)

    cells = page.locator("td.name, td.name_ls, td.nameIs")
    count = await cells.count()

    candidates = []

    for i in range(count):
        cell = cells.nth(i)
        text = await cell.inner_text()

        if f"{round_no}회차" not in text:
            continue
        if choice not in text:
            continue

        candidates.append(cell)

    print(f"📌 조건(회차+홀/짝)을 만족하는 td 갯수 = {len(candidates)}")

    if len(candidates) < 4:
        print("❌ 클릭할 후보가 충분하지 않음 (index=3 없음)")
        return False

    target = candidates[3]

    print("👉 행운숫자 클릭 시도...")

    try:
        await target.scroll_into_view_if_needed()
        await target.click(force=True)
        print("🔥 행운숫자 클릭 성공!")
    except Exception as e:
        print("⚠ 클릭 실패 → bounding box 시도:", e)
        box = await target.bounding_box()
        if box:
            await page.mouse.click(
                box["x"] + box["width"] / 2,
                box["y"] + box["height"] / 2
            )
            print("🔥 좌표 클릭 성공")
        else:
            print("❌ 클릭 완전 실패")

    return True


# ============================================================
# 🎯 run_betting을 5번만 실행 (재시도 없음)
# ============================================================
async def run_10_times(prediction):
    for i in range(1, 6):
        print("\n===================================")
        print(f"🔥 전체 배팅 루프 {i}/5 시작")
        print("===================================")

        try:
            await run_betting(prediction)
            msg = f"✅ {i}/5 실행 완료"
            print(msg)
            send_telegram_message(msg)

        except Exception as e:
            msg = f"❌ {i}/5 실행 중 오류 발생: {e}"
            print(msg)
            send_telegram_message(msg)

        await asyncio.sleep(1)


# ================================
# 🎯 Playwright 자동 배팅
# ================================
async def run_betting(prediction):
    history_df = read_history_df()
    choice = prediction.get("next_odd_even", "").strip()

    bet_amount = get_bet_amount_by_total_rows(prediction)

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        context = await browser.new_context(viewport={"width": 1280, "height": 900})
        page = await context.new_page()

        # dialog 자동 클릭 핸들러 (대기 방식 포함)
        page.on("dialog", lambda dialog: asyncio.create_task(dialog.accept()))

        print(f"🌐 {URL} 접속 중...")
        await page.goto(URL, timeout=60000)
        await page.click("#login-btn1")
        await asyncio.sleep(1)
        await page.fill("#userid", USER_ID)
        await page.fill("#passwd", USER_PW)
        await page.click("#login-btn")
        await asyncio.sleep(3)

        await page.click('div.txt:has-text("미니게임")')
        await asyncio.sleep(1.5)
        await page.click('img[src="/html/vcasino/images/casino/minigg588.jpg"]')
        await page.wait_for_load_state("networkidle")

        text_cell = await page.query_selector("td.name, td.name_ls, td.nameIs")
        raw_text = await text_cell.inner_text()
        match = re.search(r"(\d+)회차", raw_text)
        round_no = match.group(1)
        print("📌 현재 회차 =", round_no)

        await click_lucky_button(page, round_no, choice)

        await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        await asyncio.sleep(0.4)

        await page.fill("#price", str(bet_amount))
        await asyncio.sleep(0.3)
        await page.keyboard.press("Enter")

        await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        await asyncio.sleep(0.5)

        btn = page.locator("#btnBett")

        try:
            await btn.wait_for(state="visible", timeout=5000)
            await btn.scroll_into_view_if_needed()
            await asyncio.sleep(0.3)
        except:
            print("❌ 배팅 버튼이 활성화되지 않음")
            return

        print("💰 배팅 버튼 클릭 → confirm 자동 OK")

        try:
            await btn.click(force=True)

            # 🔥 confirm(팝업)이 뜰 때까지 기다렸다가 accept
            try:
                dialog = await page.wait_for_event("dialog", timeout=5000)
                await dialog.accept()
                print("🟢 confirm 자동 클릭 완료!")
            except:
                print("⚠ confirm 창이 뜨지 않음")

            await asyncio.sleep(1.0)

        except Exception as e:
            print(f"⚠ 배팅 버튼 클릭 오류: {e}")

        send_telegram_message(
            f"✅ 자동 배팅 완료\n"
            f"선택: {choice}\n"
            f"금액: {bet_amount}원\n"
            f"시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )

        await asyncio.sleep(2)
        await browser.close()


# ================================
# ⭐ 메인 루프
# ================================
print("🚀 Powerball Auto Betting 시작됨")
send_telegram_message("🟢 Auto Betting 시작됨")

last_total_rows = None

while True:
    try:
        time.sleep(5)

        prediction = read_prediction()
        if not prediction:
            print("⚠ prediction 파일 읽기 실패")
            continue

        current_total = prediction.get("total_rows")

        if current_total is None:
            print("⚠ total_rows 없음 (CSV 확인 필요)")
            continue

        if last_total_rows is None:
            last_total_rows = current_total
            print(f"⏳ 첫 실행: total_rows={current_total}, 변화 대기…")
            continue

        # 🔥 total_rows 변화 감지 → 5회 강제 배팅 실행
        if current_total != last_total_rows:
            print(f"🎯 total_rows 변화 감지: {last_total_rows} → {current_total}")

            asyncio.run(run_10_times(prediction))

            last_total_rows = current_total

        else:
            print(f"⏳ {datetime.now().strftime('%H:%M:%S')} - 변화 없음 (total_rows={current_total})")

    except KeyboardInterrupt:
        send_telegram_message("🔴 Auto Betting 중단됨")
        break

    except Exception as e:
        send_telegram_message(f"⚠ 오류 발생: {e}")
        time.sleep(10)
