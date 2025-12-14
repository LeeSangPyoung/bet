# =======================================================
# ⚡ Powerball Auto Predictor (Incremental Learning + Next Prediction + Telegram Notify)
# =======================================================
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import os
import json
import time
import requests
from datetime import datetime

# =======================================================
# ✅ 설정값
# =======================================================
SEQ_LEN = 3000
EPOCHS = 50
LR = 0.0002
BATCH_SIZE = 64
BASE_ALPHA = 0.8
PATTERN_MAX = 10
PATTERN_MIN = 6
HAMMING_TOLERANCE = 2
PATTERN_SEARCH_LIMIT = 500
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_FILE = "powerball_history_all.csv"
MODEL_FILE = "powerball_model_v8.pt"
META_FILE = "powerball_model_v8.meta"
RESULT_FILE = "powerball_next_prediction.csv"

CHECK_INTERVAL = 60  # 1분마다 확인
TELEGRAM_BOT_TOKEN = "8208279790:AAFE29o7q875F0SpdIh0pxyFaC7zJsh6HEU"  # 봇 토큰 입력
TELEGRAM_CHAT_ID = "1448862790"  # 본인 채팅 ID 입력

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
print(f"🚀 Using device: {DEVICE}")


# =======================================================
# ✅ 텔레그램 메시지 전송 함수
# =======================================================
def send_telegram_message(text: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": text}
    try:
        requests.post(url, data=payload, timeout=5)
    except Exception as e:
        print(f"❌ 텔레그램 전송 실패: {e}")


# =======================================================
# ✅ 모델 정의
# =======================================================
class PowerballLSTM(nn.Module):
    def __init__(self, input_size=2, hidden_size=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, 2)
        self.fc2 = nn.Linear(hidden_size, 2)
    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.fc1(last), self.fc2(last)


# =======================================================
# ✅ 패턴 예측 함수
# =======================================================
def fast_pattern_predict(series, max_len=10, min_len=6, tolerance=2):
    total_score, weighted_sum = 0.0, 0.0
    if len(series) < max_len + 1:
        return 0.5
    recent_window = np.array(series[-PATTERN_SEARCH_LIMIT:])
    for length in range(max_len, min_len - 1, -1):
        if len(recent_window) <= length:
            continue
        recent = recent_window[-length:]
        matches = []
        for i in range(len(recent_window) - length - 1):
            past_seq = np.array(recent_window[i:i+length])
            distance = np.sum(past_seq != recent)
            if distance <= tolerance:
                next_val = recent_window[i+length]
                matches.append(next_val)
        if matches:
            prob = np.mean(matches)
            score = length / max_len
            total_score += score
            weighted_sum += prob * score
    if total_score == 0:
        return 0.5
    return weighted_sum / total_score


# =======================================================
# ✅ Incremental Predictor (모델 업데이트 + 예측)
# =======================================================
def run_predictor():
    if not os.path.exists(DATA_FILE):
        print("❌ 데이터 파일 없음")
        return None

    data = pd.read_csv(DATA_FILE)
    data["odd_even_bin"] = (data["odd_even"] == "홀").astype(int)
    data["under_over_bin"] = (data["under_over"] == "언더").astype(int)
    vals1 = data["odd_even_bin"].values
    vals2 = data["under_over_bin"].values
    total_rows = len(data)

    model = PowerballLSTM().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    last_trained_rows = 0
    if os.path.exists(MODEL_FILE):
        model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
        if os.path.exists(META_FILE):
            with open(META_FILE, "r") as f:
                meta = json.load(f)
                last_trained_rows = meta.get("last_trained_rows", 0)
    else:
        print("⚠️ 최초 학습 시작...")

    # 신규 데이터 감지
    if total_rows > last_trained_rows:
        new_start = max(0, last_trained_rows - SEQ_LEN)
        print(f"🔁 Incremental Fine-tuning ({total_rows - last_trained_rows}행)")
        model.train()
        for i in range(new_start, total_rows - SEQ_LEN):
            X = np.column_stack([vals1[i:i+SEQ_LEN], vals2[i:i+SEQ_LEN]])
            y1 = vals1[i+SEQ_LEN]
            y2 = vals2[i+SEQ_LEN]
            X_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(0).to(DEVICE)
            y1_tensor = torch.tensor([y1], dtype=torch.long).to(DEVICE)
            y2_tensor = torch.tensor([y2], dtype=torch.long).to(DEVICE)
            optimizer.zero_grad()
            out1, out2 = model(X_tensor)
            loss = criterion(out1, y1_tensor) + criterion(out2, y2_tensor)
            loss.backward()
            optimizer.step()

        torch.save(model.state_dict(), MODEL_FILE)
        with open(META_FILE, "w") as f:
            json.dump({"last_trained_rows": total_rows}, f)
        print("✅ 모델 업데이트 완료")

    # 예측 수행
    model.eval()
    X_seq = np.column_stack([vals1[-SEQ_LEN:], vals2[-SEQ_LEN:]])
    X_tensor = torch.tensor(X_seq, dtype=torch.float32).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        out1, out2 = model(X_tensor)
        prob1 = torch.softmax(out1, dim=1)[0, 1].item()
        prob2 = torch.softmax(out2, dim=1)[0, 1].item()

    pattern_prob_odd = fast_pattern_predict(vals1)
    pattern_prob_under = fast_pattern_predict(vals2)

    hybrid_prob_odd = BASE_ALPHA * prob1 + (1 - BASE_ALPHA) * pattern_prob_odd
    hybrid_prob_under = BASE_ALPHA * prob2 + (1 - BASE_ALPHA) * pattern_prob_under

    next_odd = "홀" if hybrid_prob_odd >= 0.5 else "짝"
    next_under = "언더" if hybrid_prob_under >= 0.5 else "오버"

    result = {
        "next_odd_even": next_odd,
        "odd_prob": round(hybrid_prob_odd, 3),
        "next_under_over": next_under,
        "under_prob": round(hybrid_prob_under, 3),
        "total_rows": total_rows
    }

    pd.DataFrame([result]).to_csv(RESULT_FILE, index=False, encoding="utf-8-sig")
    print(f"\n🔮 [다음 회차 예측 결과]")
    print(f"🎯 홀/짝 예측 : {next_odd} ({hybrid_prob_odd:.3f})")
    print(f"🎯 언더/오버 예측 : {next_under} ({hybrid_prob_under:.3f})")
    print("📁 결과 저장 →", RESULT_FILE)

    return result


# =======================================================
# ✅ 메인 감시 루프
# =======================================================
def get_row_count():
    try:
        df = pd.read_csv(DATA_FILE)
        return len(df)
    except Exception:
        return 0


print("🚀 Powerball Auto Predictor 시작됨")
send_telegram_message("🟢 Powerball Auto Predictor가 시작되었습니다.")

last_rows = get_row_count()

while True:
    try:
        time.sleep(CHECK_INTERVAL)
        current_rows = get_row_count()

        if current_rows > last_rows:
            added = current_rows - last_rows
            print(f"🆕 신규 데이터 감지: {added}행 ({datetime.now().strftime('%H:%M:%S')})")

            result = run_predictor()
            if result:
                msg = (
                    f"🔮 [Powerball 신규 데이터 감지]\n"
                    f"📅 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                    f"🆕 신규 행: {added}\n\n"
                    f"🎯 홀/짝 예측 : {result['next_odd_even']} ({result['odd_prob']})\n"
                    f"🎯 언더/오버 예측 : {result['next_under_over']} ({result['under_prob']})\n\n"
                    f"✅ 자동 예측 완료."
                )
                send_telegram_message(msg)
                print("📤 텔레그램 전송 완료!")

            last_rows = current_rows
        else:
            print(f"⏳ {datetime.now().strftime('%H:%M:%S')} - 변경 없음 ({current_rows}행)")

    except KeyboardInterrupt:
        print("\n🛑 감시 중단됨.")
        send_telegram_message("🛑 Powerball Auto Predictor가 중단되었습니다.")
        break
    except Exception as e:
        print(f"⚠️ 오류 발생: {e}")
        send_telegram_message(f"⚠️ Powerball Auto Predictor 오류 발생: {e}")
        time.sleep(30)
