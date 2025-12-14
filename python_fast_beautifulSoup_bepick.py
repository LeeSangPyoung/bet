# ntry_powerball_collector_incremental.py
import asyncio
import pandas as pd
from bs4 import BeautifulSoup
from datetime import datetime, timedelta
from pathlib import Path
from playwright.async_api import async_playwright

# 🔧 수집 날짜 범위 지정 (YYYY-MM-DD 형식)
FROM_DATE = "2025-12-09"
TO_DATE = "2025-12-09"

# 🔧 더보기 클릭 간격 (초)
CLICK_DELAY = 0.05

# 🔧 최종 병합 파일명 (고정)
FINAL_CSV = "powerball_history_all.csv"


# -------------------------------------------------------------
# 🎯 speedkeno 아이콘 → 텍스트 변환 (확장 완료)
# -------------------------------------------------------------
def parse_icon(classes):
    cls = " ".join(classes)

    # 개별 홀/짝
    if "speedkeno_fd1_1" in cls:
        return "홀"
    if "speedkeno_fd1_2" in cls:
        return "짝"

    # 개별 언더/오버
    if "speedkeno_fd2_1" in cls:
        return "언더"
    if "speedkeno_fd2_2" in cls:
        return "오버"

    # 합계 홀/짝
    if "speedkeno_fd3_1" in cls:
        return "홀"
    if "speedkeno_fd3_2" in cls:
        return "짝"

    # 합계 언더/오버
    if "speedkeno_fd4_1" in cls:
        return "언더"
    if "speedkeno_fd4_2" in cls:
        return "오버"

    return ""


async def fetch_ntry_powerball(from_date: str, to_date: str, delay: float = 0.05, headless=False):

    base_url = "https://bepick.net/main.p#/game/daily/speedkeno/"

    start_date = datetime.strptime(from_date, "%Y-%m-%d").date()
    end_date = datetime.strptime(to_date, "%Y-%m-%d").date()

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=headless)
        context = await browser.new_context(viewport={"width": 1920, "height": 1080})
        page = await context.new_page()

        all_data = []

        total_days = (end_date - start_date).days + 1

        for d in range(total_days):
            cur_date = start_date + timedelta(days=d)
            url = base_url + str(cur_date)

            print(f"\n📅 {cur_date} 데이터 수집 중...")
            print(url)

            # ------------------------------------------------------
            # 🔥 날짜 페이지 이동
            # ------------------------------------------------------
            await page.goto(url, timeout=60000)

            print("🔄 강제 page.reload() 실행...")
            await page.reload()  # ← 핵심
            await page.wait_for_timeout(2000)
            # 🔥 처음 뜨는 팝업 닫기
            try:
                close_btn = page.locator("span.btn_all")
                if await close_btn.is_visible():
                    print("🔒 초기 팝업 감지 → 닫기 실행")
                    await close_btn.click()
                    await page.wait_for_timeout(500)
            except:
                pass

            # ------------------------------------------------------
            # 🔥 iframe 재로딩
            # ------------------------------------------------------
            await page.wait_for_selector("iframe#contentFrame")
            frame = page.frame(name="contentFrame")
            print("📌 iframe 재로드 완료")

            # ------------------------------------------------------
            # 🔥 리스트 로딩 기준 #dt_more
            # ------------------------------------------------------
            await frame.wait_for_selector("#dt_more", timeout=30000)
            print("📌 데이터 리스트 로딩 완료 (#dt_more 감지)")

            # ------------------------------------------------------
            # 🔥 더보기 반복 클릭
            # ------------------------------------------------------
            click_count = 0

            while True:
                btn = frame.locator("#dt_more")

                if not await btn.is_visible():
                    print("❌ '데이터 더보기' 없음 → 종료")
                    break

                await btn.scroll_into_view_if_needed()

                try:
                    await btn.click(force=True)
                except Exception as e:
                    print("❌ 클릭 실패:", e)
                    break

                click_count += 1
                print(f"👉 {click_count}회 클릭 완료")

                await page.wait_for_timeout(500)

            print(f"🎉 총 클릭: {click_count}회 완료")

            # ------------------------------------------------------
            # 🔥 iframe 내부 HTML 파싱
            # ------------------------------------------------------
            html = await frame.content()
            soup = BeautifulSoup(html, "html.parser")

            rows = soup.select("table#dt_list tbody tr.tlist")
            data = []

            for row in rows:
                tds = row.find_all("td")
                if len(tds) < 10:
                    continue

                # 날짜 + 회차
                date_text = tds[0].select_one("span.time")
                date_val = date_text.get_text(strip=True) if date_text else ""

                round_text = tds[0].select_one("strong")
                round_val = round_text.get_text(strip=True) if round_text else ""

                # 번호 조합
                numbers = tds[2].get_text(strip=True)

                # 파워볼
                powerball = tds[3].get_text(strip=True)

                # 홀/짝 아이콘
                odd_icon = tds[4].find("span")
                odd_even = parse_icon(odd_icon.get("class", [])) if odd_icon else ""

                # 언더/오버 아이콘
                uo_icon = tds[5].find("span")
                under_over = parse_icon(uo_icon.get("class", [])) if uo_icon else ""

                # 그룹
                result_group = tds[6].get_text(strip=True)

                # 합계 홀/짝
                sum_icon_oe = tds[8].find("span")
                sum_odd_even = parse_icon(sum_icon_oe.get("class", [])) if sum_icon_oe else ""

                # 합계 언더/오버
                sum_icon_uo = tds[9].find("span")
                sum_under_over = parse_icon(sum_icon_uo.get("class", [])) if sum_icon_uo else ""

                data.append({
                    "date": date_val,
                    "round": round_val,
                    "numbers": numbers,
                    "powerball": powerball,
                    "odd_even": odd_even,
                    "under_over": under_over,
                    "result_group": result_group,
                    "sum_odd_even": sum_odd_even,
                    "sum_under_over": sum_under_over
                })

            if not data:
                print(f"⚠️ {cur_date} 데이터 없음.")
                continue

            print(f"✅ {cur_date} 완료 → {len(data)}건 수집")
            all_data.extend(data)

        await browser.close()

    # ------------------------------------------------------
    # 🔥 CSV 저장 및 기존 데이터와 병합
    # ------------------------------------------------------
    new_df = pd.DataFrame(all_data)
    if new_df.empty:
        print("⚠️ 신규 데이터 없음.")
        return

    if Path(FINAL_CSV).exists():
        old_df = pd.read_csv(FINAL_CSV)
        combined_df = pd.concat([old_df, new_df], ignore_index=True)
        combined_df.drop_duplicates(subset=["date", "round"], inplace=True, keep="last")
    else:
        combined_df = new_df

    combined_df.sort_values(by=["date", "round"], ascending=[True, True], inplace=True)
    combined_df.to_csv(FINAL_CSV, index=False, encoding="utf-8-sig")

    print(f"\n🎯 전체 병합 완료 → {FINAL_CSV} ({len(combined_df)}건 저장)")
    print("✅ 최근 날짜 데이터가 파일의 맨 아래에 위치합니다.")


if __name__ == "__main__":
    asyncio.run(fetch_ntry_powerball(FROM_DATE, TO_DATE, CLICK_DELAY))
