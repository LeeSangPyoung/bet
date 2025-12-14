# =======================================================
# ⚡ bepick_speedkeno_auto_collector.py
#   - CSV 저장 1분 딜레이 버전
# =======================================================

import asyncio
import pandas as pd
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
from pathlib import Path
from playwright.async_api import async_playwright
import time
import traceback

TODAY = datetime.now().strftime("%Y-%m-%d")
FROM_DATE = TODAY
TO_DATE = TODAY

FINAL_CSV = "powerball_history_all.csv"
CLICK_DELAY = 0.03


# -------------------------------------------------------------
# 🎯 아이콘 → 텍스트 변환
# -------------------------------------------------------------
def parse_icon(classes):
    cls = " ".join(classes)

    mapping = {
        "speedkeno_fd1_1": "홀",
        "speedkeno_fd1_2": "짝",
        "speedkeno_fd2_1": "언더",
        "speedkeno_fd2_2": "오버",
        "speedkeno_fd3_1": "홀",
        "speedkeno_fd3_2": "짝",
        "speedkeno_fd4_1": "언더",
        "speedkeno_fd4_2": "오버",
    }

    for key, val in mapping.items():
        if key in cls:
            return val

    return ""


# -------------------------------------------------------------
# 🎯 SpeedKeno 수집 함수
# -------------------------------------------------------------
async def fetch_bepick_speedkeno(from_date, to_date, delay=0.03, headless=True):

    base_url = "https://bepick.net/main.p#/game/daily/speedkeno/"

    start_date = datetime.strptime(from_date, "%Y-%m-%d").date()
    end_date = datetime.strptime(to_date, "%Y-%m-%d").date()

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=headless)
        context = await browser.new_context(viewport={"width": 1920, "height": 1080})
        page = await context.new_page()

        all_data = []

        for offset in range((end_date - start_date).days + 1):
            cur_date = start_date + timedelta(days=offset)
            url = base_url + str(cur_date)

            print(f"\n📅 {cur_date} 데이터 수집 중...")
            await page.goto(url, timeout=60000)
            await page.wait_for_timeout(1500)

            # 팝업
            try:
                btn = page.locator("span.btn_all")
                if await btn.is_visible():
                    await btn.click()
                    await page.wait_for_timeout(300)
            except:
                pass

            # 새로고침
            await page.reload()
            await page.wait_for_timeout(1500)

            # iframe
            await page.wait_for_selector("iframe#contentFrame")
            frame = page.frame(name="contentFrame")

            await frame.wait_for_selector("#dt_more", timeout=30000)

            # 더보기
            while True:
                btn = frame.locator("#dt_more")
                if not await btn.is_visible():
                    break
                await btn.click(force=True)
                await page.wait_for_timeout(900)

            # BeautifulSoup 파싱
            html = await frame.content()
            soup = BeautifulSoup(html, "html.parser")
            rows = soup.select("table#dt_list tbody tr.tlist")

            for row in rows:
                cols = row.find_all("td")
                if len(cols) < 10:
                    continue

                date_val = cols[0].select_one("span.time").get_text(strip=True)
                round_val = cols[0].select_one("strong").get_text(strip=True)

                numbers = cols[2].get_text(strip=True)
                powerball = cols[3].get_text(strip=True)

                odd_even = parse_icon(cols[4].find("span").get("class", []))
                under_over = parse_icon(cols[5].find("span").get("class", []))
                result_group = cols[6].get_text(strip=True)

                sum_odd_even = parse_icon(cols[8].find("span").get("class", []))
                sum_under_over = parse_icon(cols[9].find("span").get("class", []))

                all_data.append({
                    "date": date_val,
                    "round": int(round_val),
                    "numbers": numbers,
                    "powerball": powerball,
                    "odd_even": odd_even,
                    "under_over": under_over,
                    "result_group": result_group,
                    "sum_odd_even": sum_odd_even,
                    "sum_under_over": sum_under_over
                })

        # -------------------------------------------------------------
        # 🔥 CSV 저장 1분 뒤 실행
        # -------------------------------------------------------------
        print("⏳ CSV 저장 1분 후 실행 예정...")
        await asyncio.sleep(10)

        new_df = pd.DataFrame(all_data)
        if new_df.empty:
            print("⚠ 신규 데이터 없음")
            await browser.close()
            return

        if Path(FINAL_CSV).exists():
            old_df = pd.read_csv(FINAL_CSV, dtype={"round": int})
            combined = pd.concat([old_df, new_df], ignore_index=True)
        else:
            combined = new_df

        combined.drop_duplicates(
            subset=["date", "round", "numbers"],
            keep="last",
            inplace=True
        )

        combined.sort_values(by=["date", "round"], inplace=True)
        combined.to_csv(FINAL_CSV, index=False, encoding="utf-8-sig")

        print(f"🎯 CSV 저장 완료 → {FINAL_CSV} (총 {len(combined)}건)")

        await browser.close()


# -------------------------------------------------------------
# 🎯 1분마다 정각 실행
# -------------------------------------------------------------
def run_every_minute():
    print("🚀 SpeedKeno 자동 수집기 시작됨 (1분 정각 실행)\n")

    while True:
        try:
            now = datetime.now()
            next_run = (now + timedelta(minutes=1)).replace(second=0, microsecond=0)
            sleep_sec = (next_run - now).total_seconds()

            print(f"🕑 실행 시작: {now.strftime('%Y-%m-%d %H:%M:%S')}")
            asyncio.run(fetch_bepick_speedkeno(FROM_DATE, TO_DATE))

            print("⏳ 다음 정각까지 대기...")
            time.sleep(sleep_sec)

        except Exception as e:
            print(f"❌ 오류: {e}")
            traceback.print_exc()
            print("🔁 30초 후 재시도...")
            time.sleep(30)


if __name__ == "__main__":
    run_every_minute()
